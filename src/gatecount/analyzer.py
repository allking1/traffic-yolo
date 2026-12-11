"""Chạy model trên video cho giao diện demo và scripts/count_video.py (hai nơi dùng chung đúng một code).

Hai chế độ:
  DetectJob: `predict` từng frame -> số box mỗi lớp trong từng frame (MẬT ĐỘ).
  CountJob : `track` (ByteTrack) + LineCounter -> số lượt VÀO / RA qua vạch (LƯU LƯỢNG).

Mỗi job có `run()` là generator: xử lý xong frame nào thì trả về một `Step` (ảnh đã vẽ + số liệu) ngay,
nên giao diện hiện kết quả song song với lúc xử lý. Trên CPU, exp06 chạy ~142 ms/frame ở imgsz 960
(~7 fps) -> không kịp thời gian thực; dùng stride để bỏ bớt frame.

Tọa độ:
  - "frame": tọa độ pixel của frame đang xử lý.
  - "tham chiếu" (ref): tọa độ của frame mà người dùng vẽ vạch / ROI. Không bù rung thì hai hệ trùng nhau.
    Bù rung: Stabilizer tìm H (frame -> ref) mỗi frame; điểm neo đưa sang ref để xét qua vạch / trong ROI,
    còn vạch / ROI đưa ngược ra frame (H^-1) để vẽ.
"""
from __future__ import annotations

import csv
import json
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np
import yaml

from gatecount.counting import CLASSES, GROUPS, IN, OUT, Line, LineCounter, Obs, anchor_of, transform_pt
from gatecount.models import ClassMap, load_model
from gatecount.paths import REPO

BASE_TRACKER = REPO / "configs" / "tracker" / "bytetrack.yaml"
TRACK_CONF = 0.1   # conf đưa vào tracker: ByteTrack cần cả box yếu cho tầng ghép thứ 2
CLASS_COLORS = {"person": (60, 200, 60), "bicycle": (255, 190, 0), "motorbike": (200, 60, 255)}       # BGR
GROUP_COLORS = {"pedestrian": (60, 200, 60), "rider": (0, 165, 255), "bicycle": (255, 190, 0),
                "motorbike": (200, 60, 255)}
CLASS_VI = {"person": "Người", "bicycle": "Xe đạp", "motorbike": "Xe máy"}


# ====================================================================== cấu hình
@dataclass
class RunConfig:
    weights: str
    conf: float
    model_key: str = ""
    imgsz: int = 960
    stride: int = 1
    start: float = 0.0
    duration: float = 0.0              # 0 = tới hết video
    roi: list | None = None            # đa giác [[x, y], ...] trong hệ tham chiếu; None = cả khung
    roi_blackout: bool = False         # tô đen ngoài ROI trước khi detect (giống ảnh lúc train)
    device: str | None = None
    # --- chỉ dùng cho đếm qua vạch
    line: dict | None = None           # {"p1": [x, y], "p2": [x, y]} trong hệ tham chiếu
    ref_frame: int = 0                 # frame dùng để vẽ vạch / ROI (= ảnh tham chiếu khi bù rung)
    margin: float | None = None        # nửa bề rộng dải trễ (px); None = 1% chiều cao frame
    k: int = 5
    confirm: int = 2
    stabilize: bool = False
    stab_every: int = 5                # bù rung: tính lại H mỗi n frame xử lý
    track_buffer: int = 60
    iou: float = 0.7                   # ngưỡng IoU của NMS
    # --- output
    save_video: bool = False
    out_width: int = 1280

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> "RunConfig":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class Step:
    vis: np.ndarray                 # BGR, đã vẽ, cỡ hiển thị
    n_done: int                     # số frame đã xử lý
    frame: int
    t: float
    progress: float                 # 0..1
    fps: float                      # tốc độ xử lý (frame/giây)
    speed: float                    # so với thời gian thực của video (1 = kịp thời gian thực)
    frame_counts: dict | None = None
    new_events: list = field(default_factory=list)
    done: bool = False
    outputs: dict = field(default_factory=dict)


# ====================================================================== tiện ích
def iter_frames(video: str | Path, start: float = 0.0, duration: float = 0.0, stride: int = 1
                ) -> Iterator[tuple[int, float, np.ndarray]]:
    """(chỉ số frame, giây, ảnh BGR) của mỗi frame thứ `stride` trong [start, start+duration)."""
    if stride < 1:
        raise ValueError("stride phải >= 1")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = int(round(start * fps))
    f1 = min(total, f0 + int(round(duration * fps))) if duration > 0 else total
    try:
        if f0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        for fi in range(f0, f1):
            if (fi - f0) % stride:
                if not cap.grab():          # grab: bỏ qua frame mà không giải mã ảnh -> nhanh hơn read
                    break
                continue
            ok, img = cap.read()
            if not ok:
                break
            yield fi, fi / fps, img
    finally:
        cap.release()


def video_meta(video: str | Path) -> dict:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {video}")
    m = {"w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
         "fps": float(cap.get(cv2.CAP_PROP_FPS) or 30.0), "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    cap.release()
    m["duration"] = m["frames"] / m["fps"] if m["fps"] else 0.0
    return m


def read_frame(video: str | Path, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(index)))
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Không đọc được frame {index} của {video}")
    return img


def make_tracker_yaml(out_path: Path, conf: float, track_buffer: int = 60, base: Path = BASE_TRACKER) -> Path:
    """File ByteTrack tạm = configs/tracker/bytetrack.yaml + ngưỡng của model đang dùng.
    conf (chọn theo F1 trên val) -> track_high_thresh và new_track_thresh; track_low_thresh giữ 0.1."""
    cfg = yaml.safe_load(Path(base).read_text(encoding="utf-8"))
    cfg["track_high_thresh"] = float(conf)
    cfg["new_track_thresh"] = float(conf)
    cfg["track_low_thresh"] = min(float(cfg.get("track_low_thresh", 0.1)), float(conf))
    cfg["track_buffer"] = int(track_buffer)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out_path


def in_polygon(pt, poly: np.ndarray | None) -> bool:
    if poly is None:
        return True
    return cv2.pointPolygonTest(poly.astype(np.float32), (float(pt[0]), float(pt[1])), False) >= 0


def project(pts, H_inv: np.ndarray | None) -> np.ndarray:
    """Điểm hệ tham chiếu -> hệ frame (H_inv = H^-1). None = không đổi."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    if H_inv is None:
        return pts
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H_inv).reshape(-1, 2)


def preset_roi(video: str | Path, frame: np.ndarray) -> list | None:
    """ROI khai báo sẵn (configs/videos.yaml + configs/roi/gate.yaml), đưa về đúng frame người dùng đang vẽ:
    khớp frame với ảnh tham chiếu của setup bằng Stabilizer rồi chiếu đa giác qua H^-1.
    Trả về None nếu video chưa đăng ký."""
    from gatecount.roi import make_stabilizer, roi_for_setup
    from gatecount.videos import video_entry
    try:
        setup = video_entry(Path(video).name).roi_setup
    except Exception:  # noqa: BLE001  video ngoài danh sách
        return None
    roi = roi_for_setup(setup)
    h, w = frame.shape[:2]
    H = None
    try:
        reg = make_stabilizer(setup).register(frame)
        H = reg.H if reg.ok else None
    except Exception:  # noqa: BLE001  thiếu ảnh tham chiếu -> dùng đa giác gốc
        pass
    return roi.polygon_in_frame(w, h, H).tolist()


class FrameStabilizer:
    """Bù rung tổng quát: ảnh tham chiếu = frame vẽ vạch; keypoint lấy ở mọi chỗ TRỪ các box detect được
    trên ảnh đó (người, xe đang di chuyển không phải nền tĩnh). Không cần ROI vẽ sẵn."""

    def __init__(self, ref_img: np.ndarray, ref_boxes: np.ndarray, every: int = 5):
        """every: tính lại H mỗi `every` frame xử lý, các frame giữa dùng lại H gần nhất. Camera trôi chậm
        (vài chục px mỗi phút) nên sai số không đáng kể, còn chi phí ORB + RANSAC (~150 ms/frame) giảm `every` lần."""
        from gatecount.stabilize import Stabilizer
        h, w = ref_img.shape[:2]
        mask = np.full((h, w), 255, np.uint8)
        for x1, y1, x2, y2 in np.asarray(ref_boxes).reshape(-1, 4).astype(int):
            pad = int(0.1 * max(x2 - x1, y2 - y1))
            cv2.rectangle(mask, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad), 0, -1)
        self.stab = Stabilizer(ref_img, mask)
        self.last_H: np.ndarray | None = np.eye(3)
        self.n_fail = 0
        self.every = max(1, int(every))
        self.n = 0

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        self.n += 1
        if (self.n - 1) % self.every:
            return self.last_H
        reg = self.stab.register(frame)
        if reg.ok:
            self.last_H = reg.H
        else:
            self.n_fail += 1        # khớp thất bại -> dùng lại H của frame trước
        return self.last_H


# ====================================================================== vẽ
_FONT_CACHE: dict = {}


def _font(size: int):
    from PIL import ImageFont
    if size not in _FONT_CACHE:
        try:
            _FONT_CACHE[size] = ImageFont.truetype("arial.ttf", size)
        except OSError:
            try:
                _FONT_CACHE[size] = ImageFont.truetype("DejaVuSans.ttf", size)
            except OSError:
                _FONT_CACHE[size] = ImageFont.load_default()
    return _FONT_CACHE[size]


def draw_panel(img: np.ndarray, lines: list[tuple[str, tuple]], org=(12, 12), size: int | None = None) -> None:
    """Khung chữ (có dấu tiếng Việt, qua PIL) nền tối ở góc ảnh. lines: [(chuỗi, màu BGR), ...]. Sửa tại chỗ."""
    from PIL import Image, ImageDraw
    if not lines:
        return
    size = size or max(14, img.shape[0] // 36)
    font = _font(size)
    pad, gap = size // 2, size // 4
    widths = [font.getbbox(s)[2] for s, _ in lines]
    box_w, box_h = max(widths) + 2 * pad, len(lines) * (size + gap) + 2 * pad - gap
    x0, y0 = max(0, int(org[0])), max(0, int(org[1]))
    x1, y1 = min(img.shape[1], x0 + box_w), min(img.shape[0], y0 + box_h)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    roi[:] = (roi * 0.35).astype(np.uint8)
    pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for i, (s, col) in enumerate(lines):
        d.text((pad, pad + i * (size + gap)), s, font=font, fill=(col[2], col[1], col[0]))
    img[y0:y1, x0:x1] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def draw_box(img, xyxy, color, label: str | None, thick: int) -> None:
    x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
    if label:
        fs = thick * 0.4
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)


def draw_roi(img, poly_frame: np.ndarray | None) -> None:
    if poly_frame is not None:
        cv2.polylines(img, [np.round(poly_frame).astype(np.int32)], True, (0, 255, 255),
                      max(2, img.shape[1] // 800), cv2.LINE_AA)


def draw_line(img, line: Line, margin: float, H_inv: np.ndarray | None = None, flash: bool = False) -> None:
    """Vạch + dải trễ (tô mờ) + mũi tên chỉ phía VÀO. Mọi tọa độ trong hệ tham chiếu, chiếu ra frame qua H_inv."""
    p1, p2 = np.array(line.p1, float), np.array(line.p2, float)
    n = line.normal
    band = project([p1 + n * margin, p2 + n * margin, p2 - n * margin, p1 - n * margin], H_inv)
    over = img.copy()
    cv2.fillPoly(over, [np.round(band).astype(np.int32)], (0, 255, 255))
    cv2.addWeighted(over, 0.25, img, 0.75, 0, dst=img)
    a, b = np.round(project([p1, p2], H_inv)).astype(int)
    th = max(2, img.shape[1] // 500)
    cv2.line(img, tuple(a), tuple(b), (0, 255, 0) if flash else (0, 255, 255), th + (2 if flash else 0), cv2.LINE_AA)
    mid = (p1 + p2) / 2
    L = max(40.0, line.length * 0.12)
    s, e = np.round(project([mid, mid + n * L], H_inv)).astype(int)
    cv2.arrowedLine(img, tuple(s), tuple(e), (0, 255, 255), th, cv2.LINE_AA, tipLength=0.3)
    draw_panel(img, [("VÀO", (0, 255, 255))], org=(int(np.clip(e[0] + 6, 0, img.shape[1] - 80)),
                                                    int(np.clip(e[1] - 10, 0, img.shape[0] - 40))),
               size=max(14, img.shape[0] // 45))


def resize_w(img: np.ndarray, width: int) -> np.ndarray:
    if img.shape[1] <= width:
        return img
    s = width / img.shape[1]
    return cv2.resize(img, (int(img.shape[1] * s) // 2 * 2, int(img.shape[0] * s) // 2 * 2), interpolation=cv2.INTER_AREA)


# ====================================================================== job chung
class _Job:
    mode = "?"

    def __init__(self, video: str | Path, cfg: RunConfig, out_dir: Path, display_width: int = 1280):
        self.video, self.cfg, self.out_dir = Path(video), cfg, Path(out_dir)
        self.meta = video_meta(self.video)
        self.display_width = display_width
        self.model = load_model(str(cfg.weights))
        self.cmap = ClassMap(self.model.names)
        self.roi = None if not cfg.roi else np.asarray(cfg.roi, np.float64)
        self.writer = None
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def _range(self) -> tuple[int, int]:
        fps, total = self.meta["fps"], self.meta["frames"]
        f0 = int(round(self.cfg.start * fps))
        f1 = min(total, f0 + int(round(self.cfg.duration * fps))) if self.cfg.duration > 0 else total
        return f0, f1

    def _input(self, img: np.ndarray, H_inv: np.ndarray | None) -> np.ndarray:
        """Ảnh đưa vào model: tô đen ngoài ROI nếu được chọn (ROI dời theo camera khi bù rung)."""
        if self.roi is None or not self.cfg.roi_blackout:
            return img
        m = np.zeros(img.shape[:2], np.uint8)
        cv2.fillPoly(m, [np.round(project(self.roi, H_inv)).astype(np.int32)], 255)
        out = img.copy()
        out[m == 0] = 0
        return out

    def _write(self, vis: np.ndarray) -> None:
        if not self.cfg.save_video:
            return
        frame = resize_w(vis, self.cfg.out_width)
        if self.writer is None:
            p = self.out_dir / f"{self.mode}_{self.video.stem.replace(' ', '_')}.mp4"
            fps = self.meta["fps"] / self.cfg.stride
            self.writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0]))
            self.video_path = p
        self.writer.write(frame)

    def _loop(self, process: Callable, should_stop: Callable[[], bool] | None) -> Iterator[Step]:
        f0, f1 = self._range()
        n_total = max(1, (f1 - f0 + self.cfg.stride - 1) // self.cfg.stride)
        t0, n = time.time(), 0
        fps_video = self.meta["fps"]
        last_fi, last_t = -1, 0.0
        try:
            for fi, t, img in iter_frames(self.video, self.cfg.start, self.cfg.duration, self.cfg.stride):
                if should_stop and should_stop():
                    break
                vis, extra = process(fi, t, img)
                n += 1
                last_fi, last_t = fi, t
                self._write(vis)
                dt = max(1e-6, time.time() - t0)
                fps = n / dt
                yield Step(resize_w(vis, self.display_width), n, fi, t, min(1.0, n / n_total), fps,
                           fps * self.cfg.stride / fps_video, **extra)
        finally:
            if self.writer is not None:
                self.writer.release()
        outputs = self.finish()
        if self.writer is not None:
            outputs["video"] = self.video_path
        cfg_path = self.out_dir / "run_config.json"
        self.cfg.to_json(cfg_path)
        outputs["config"] = cfg_path
        last = getattr(self, "_last_vis", np.zeros((10, 10, 3), np.uint8))
        fps = n / max(1e-6, time.time() - t0)
        yield Step(resize_w(last, self.display_width), n, last_fi, last_t, 1.0, fps, fps * self.cfg.stride / fps_video,
                   done=True, outputs=outputs)

    def finish(self) -> dict:
        return {}


# ====================================================================== chức năng 1: detect
class DetectJob(_Job):
    """Số box mỗi lớp trong từng frame (không tracker)."""
    mode = "detect"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.rows: list[dict] = []

    def run(self, should_stop: Callable[[], bool] | None = None) -> Iterator[Step]:
        return self._loop(self._process, should_stop)

    def _process(self, fi: int, t: float, img: np.ndarray):
        c = self.cfg
        r = self.model.predict(self._input(img, None), conf=c.conf, iou=c.iou, imgsz=c.imgsz,
                               classes=self.cmap.ids, device=c.device, verbose=False)[0]
        counts = {k: 0 for k in CLASSES}
        vis = img.copy()
        th = max(2, img.shape[1] // 700)
        b = r.boxes
        for xyxy, ci, cf in zip(b.xyxy.tolist(), b.cls.int().tolist(), b.conf.tolist()):
            name = self.cmap(ci)
            if name is None or not in_polygon(anchor_of(xyxy), self.roi):
                continue
            counts[name] += 1
            draw_box(vis, xyxy, CLASS_COLORS[name], f"{cf:.2f}", th)
        draw_roi(vis, self.roi)
        row = {"frame": fi, "t_sec": round(t, 3), **counts, "total": sum(counts.values())}
        self.rows.append(row)
        draw_panel(vis, [(f"t = {t:6.1f} s   frame {fi}", (255, 255, 255))] +
                   [(f"{CLASS_VI[k]}: {counts[k]}", CLASS_COLORS[k]) for k in CLASSES] +
                   [(f"Tổng: {row['total']}", (255, 255, 255))])
        self._last_vis = vis
        return vis, {"frame_counts": row}

    def summary(self) -> list[dict]:
        return detect_summary(self.rows)

    def finish(self) -> dict:
        p = self.out_dir / "per_frame_counts.csv"
        write_csv(p, self.rows, ["frame", "t_sec", *CLASSES, "total"])
        s = self.out_dir / "summary.csv"
        write_csv(s, self.summary(), ["class", "mean", "median", "max", "frame_of_max", "t_of_max"])
        return {"per_frame": p, "summary": s}


def detect_summary(rows: list[dict]) -> list[dict]:
    out = []
    for k in (*CLASSES, "total"):
        if not rows:
            break
        v = np.array([r[k] for r in rows], float)
        i = int(v.argmax())
        out.append({"class": k, "mean": round(float(v.mean()), 2), "median": float(np.median(v)), "max": int(v.max()),
                    "frame_of_max": rows[i]["frame"], "t_of_max": rows[i]["t_sec"]})
    return out


# ====================================================================== chức năng 2: đếm qua vạch
class CountJob(_Job):
    """Track (ByteTrack) + đếm lượt qua vạch."""
    mode = "count"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        c = self.cfg
        if not c.line:
            raise ValueError("Chưa có vạch: cần 2 điểm p1, p2")
        self.line = Line.from_dict(c.line)
        margin = c.margin if c.margin is not None else 0.01 * self.meta["h"]
        self.counter = LineCounter(self.line, margin, k=c.k, confirm=c.confirm, lost_after=c.track_buffer + 1)
        self.tracker_yaml = make_tracker_yaml(self.out_dir / "bytetrack_run.yaml", c.conf, c.track_buffer)
        self.trails: dict[int, deque] = {}
        self.track_rows: list[list] = []
        self.H_rows: list[list] = []
        self.stab = None
        if c.stabilize:
            ref = read_frame(self.video, c.ref_frame)
            r = self.model.predict(ref, conf=c.conf, imgsz=c.imgsz, classes=self.cmap.ids, device=c.device,
                                   verbose=False)[0]
            self.stab = FrameStabilizer(ref, r.boxes.xyxy.cpu().numpy(), every=c.stab_every)
        self._first = True
        self._flash = 0

    def run(self, should_stop: Callable[[], bool] | None = None) -> Iterator[Step]:
        return self._loop(self._process, should_stop)

    def _process(self, fi: int, t: float, img: np.ndarray):
        c = self.cfg
        H = self.stab(img) if self.stab else None
        H_inv = np.linalg.inv(H) if H is not None else None
        r = self.model.track(self._input(img, H_inv), persist=not self._first, tracker=str(self.tracker_yaml),
                             conf=TRACK_CONF, iou=c.iou, imgsz=c.imgsz, classes=self.cmap.ids, device=c.device,
                             verbose=False)[0]
        self._first = False                     # frame đầu: persist=False -> tạo tracker mới cho lần chạy này
        obs = []
        b = r.boxes
        if b is not None and b.id is not None:
            for tid, ci, cf, xyxy in zip(b.id.int().tolist(), b.cls.int().tolist(), b.conf.tolist(), b.xyxy.tolist()):
                name = self.cmap(ci)
                if name is None:
                    continue
                if not in_polygon(transform_pt(anchor_of(xyxy), H), self.roi):
                    continue
                obs.append(Obs(tid, name, cf, tuple(xyxy)))
                self.track_rows.append([fi, round(t, 3), tid, name, round(cf, 3), *[round(v, 1) for v in xyxy]])
        if H is not None:
            self.H_rows.append([fi, *np.round(H.ravel(), 8).tolist()])
        new = self.counter.update(fi, t, obs, H)
        if new:
            self._flash = 3
        vis = self._draw(img, obs, H_inv, t, fi)
        self._flash = max(0, self._flash - 1)
        self._last_vis = vis
        return vis, {"new_events": new}

    def _draw(self, img, obs, H_inv, t, fi):
        vis = img.copy()
        th = max(2, img.shape[1] // 700)
        if self.roi is not None:
            draw_roi(vis, project(self.roi, H_inv))
        draw_line(vis, self.line, self.counter.margin, H_inv, flash=self._flash > 0)
        alive = set()
        for o in obs:
            st = self.counter.tracks[o.tid]
            g = st.group(self.counter.rider_frac)
            col = GROUP_COLORS[g]
            a = anchor_of(o.xyxy)
            tr = self.trails.setdefault(o.tid, deque(maxlen=20))
            tr.append(a)
            alive.add(o.tid)
            if len(tr) > 1:
                cv2.polylines(vis, [np.round(np.array(tr)).astype(np.int32)], False, col, th, cv2.LINE_AA)
            counted = any(e.status == "counted" for e in st.events)
            draw_box(vis, o.xyxy, col, f"{o.tid}{'*' if counted else ''}", th)
            cv2.circle(vis, (int(a[0]), int(a[1])), th + 2, col, -1)
        for tid in [k for k in self.trails if k not in alive and self.counter.tracks.get(k, None) is not None
                    and self.counter.tracks[k].finished]:
            del self.trails[tid]
        lines = [(f"t = {t:6.1f} s   frame {fi}", (255, 255, 255)), ("Nhóm        VÀO   RA   RÒNG", (200, 200, 200))]
        for row in self.counter.table():
            lines.append((f"{row['name']:<14}{row['in']:>4}{row['out']:>5}{row['net']:>6}", GROUP_COLORS[row["group"]]))
        draw_panel(vis, lines)
        return vis

    def finish(self) -> dict:
        self.counter.finish()
        d = self.out_dir
        ev = d / "events.csv"
        write_csv(ev, [e.as_row() for e in self.counter.events],
                  ["t_sec", "frame", "track_id", "direction", "group", "final_group", "uturn", "status", "x", "y"])
        ct = d / "counts.csv"
        write_csv(ct, self.counter.table(), ["group", "name", "in", "out", "net"])
        pm = d / "summary_per_minute.csv"
        write_csv(pm, self.counter.per_minute(), ["t_start", *[f"{g}_{x}" for g in GROUPS for x in (IN, OUT)]])
        tr = d / "tracks.csv"
        with open(tr, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["frame", "t_sec", "track_id", "cls", "conf", "x1", "y1", "x2", "y2"])
            w.writerows(self.track_rows)
        out = {"events": ev, "counts": ct, "per_minute": pm, "tracks": tr}
        if self.H_rows:
            hp = d / "homography.csv"
            with open(hp, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["frame", *[f"h{i}{j}" for i in range(3) for j in range(3)]])
                w.writerows(self.H_rows)
            out["homography"] = hp
        return out


def recount_from_tracks(tracks_csv: Path, line: Line, margin: float, k: int = 5, confirm: int = 2,
                        lost_after: int = 61, roi: list | None = None, homography_csv: Path | None = None,
                        stride_frames: int | None = None) -> LineCounter:
    """Đếm lại từ tracks.csv (không chạy model): dùng để quét k, confirm, margin, vị trí vạch ở bước I.
    Các frame không có box nào vẫn phải được tính là một bước (để track hết hạn đúng lúc): truyền
    stride_frames = stride lúc chạy, hoặc để None thì suy ra từ khoảng cách nhỏ nhất giữa các frame."""
    import pandas as pd
    df = pd.read_csv(tracks_csv)
    Hs = {}
    if homography_csv and Path(homography_csv).is_file():
        for _, r in pd.read_csv(homography_csv).iterrows():
            Hs[int(r["frame"])] = r.iloc[1:].to_numpy(float).reshape(3, 3)
    frames = sorted(df["frame"].unique()) if len(df) else []
    if stride_frames is None:
        stride_frames = int(np.diff(frames).min()) if len(frames) > 1 else 1
    poly = None if not roi else np.asarray(roi, float)
    c = LineCounter(line, margin, k=k, confirm=confirm, lost_after=lost_after)
    groups = {f: g for f, g in df.groupby("frame")}
    all_frames = sorted(set(Hs) | set(frames))
    if all_frames:
        all_frames = list(range(int(all_frames[0]), int(all_frames[-1]) + 1, stride_frames))
    for f in all_frames:
        H = Hs.get(f)
        g = groups.get(f)
        obs = []
        t = f
        if g is not None:
            t = float(g["t_sec"].iloc[0])
            for _, r in g.iterrows():
                xyxy = (r.x1, r.y1, r.x2, r.y2)
                if in_polygon(transform_pt(anchor_of(xyxy), H), poly):
                    obs.append(Obs(int(r.track_id), r.cls, float(r.conf), xyxy))
        c.update(int(f), t, obs, H)
    c.finish()
    return c


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
