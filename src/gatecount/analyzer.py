"""Chạy model trên video cho giao diện demo và scripts/count_video.py (hai nơi dùng chung đúng một code).

Hai chế độ:
  DetectJob: `predict` từng frame -> số box mỗi lớp trong từng frame (MẬT ĐỘ).
  CountJob : `predict` + ByteTrack RIÊNG của job + LineCounter -> số lượt VÀO / RA qua vạch (LƯU LƯỢNG).

Mỗi job có `run()` là generator: xử lý xong frame nào thì trả về một `Step` (ảnh đã vẽ + số liệu) ngay,
nên giao diện hiện kết quả song song với lúc xử lý.

TẠM DỪNG / CHẠY TIẾP
  - `run(should_stop)`: should_stop() trả True -> job TẠM DỪNG (Step.paused): giữ vị trí trong video, tracker,
    bộ đếm, video kết quả đang ghi; ghi file kết quả tạm tới frame hiện tại. Gọi lại `run()` -> chạy tiếp từ
    frame kế. Hết đoạn video -> tự kết thúc (Step.done). `finalize()` kết thúc khi đang tạm dừng.
  - `apply(cfg_mới)` trước khi chạy tiếp:
      k, c, m, vạch, ROI (CountJob): ĐẾM LẠI TỪ ĐẦU bằng quỹ đạo đã lưu trong bộ nhớ (không chạy lại model),
        kết quả y hệt như chạy từ đầu với thông số mới — vì tracker không phụ thuộc các thông số này.
      model, thiết bị, imgsz, conf, stride, bù rung, tô đen ROI, độ dài, ghi video: áp dụng TỪ CHỖ DỪNG,
        phần đã chạy giữ nguyên. Tracker vẫn là của job nên ID không đổi khi đổi model.
      bắt đầu, frame vẽ (mốc bù rung): không đổi được, phải chạy lại từ đầu.
  - Vì sao CountJob không dùng `model.track`: tracker của ultralytics nằm trong predictor của model, mà model
    được cache dùng chung giữa các job (models.load_model). Job khác gọi `track` sẽ tạo lại tracker đó ->
    job đang tạm dừng mất trạng thái. Ở đây mỗi job có một BYTETracker riêng, nhận đúng box như `track`
    (predict với conf = TRACK_CONF rồi tracker.update — cùng cách callback của ultralytics làm).

Tốc độ (đo trên Core Ultra 5 125H, exp06, imgsz 960): model PyTorch CPU ~140-175 ms/frame là nút thắt;
OpenVINO trên iGPU ~32 ms; GPU NVIDIA vài ms. Phần còn lại được giữ nhỏ:
  - vẽ trên ảnh ĐÃ thu về cỡ hiển thị (mặc định rộng 1280), không vẽ trên ảnh 1920x1080 gốc;
  - bù rung (ORB + RANSAC ~140 ms một lần) chỉ tính lại mỗi `stab_every` = 10 frame;
  - video kết quả ghi H.264 qua imageio-ffmpeg (~4 ms/frame, trình duyệt phát được).
Thời gian từng công đoạn được đo và trả về trong Step.timings để thấy chỗ chậm.

Tọa độ:
  - "frame": pixel của frame gốc đang xử lý.
  - "tham chiếu" (ref): pixel của frame người dùng vẽ vạch / ROI. Không bù rung thì trùng "frame".
    Bù rung: H (frame -> ref) mỗi frame; điểm neo đưa sang ref để xét qua vạch / trong ROI.
  - "canvas": ảnh hiển thị = frame thu nhỏ theo tỉ lệ S. Vạch / ROI vẽ lên canvas qua M = S · H^-1.
"""
from __future__ import annotations

import copy
import csv
import json
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field, fields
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
# Một đối tượng YOLO được cache dùng chung giữa các job (tab Mật độ và Lưu lượng có thể chạy cùng lúc);
# predictor của ultralytics không an toàn khi hai luồng gọi đồng thời -> mỗi lần suy luận giữ khóa này.
INFER_LOCK = threading.Lock()
# Thông số RunConfig theo cách đổi khi chạy tiếp (xem docstring đầu file).
RESTART_FIELDS = ("start", "ref_frame")
RECOUNT_FIELDS = ("line", "margin", "k", "confirm", "roi")
MODEL_FIELDS = ("weights", "model_key", "backend", "device", "imgsz", "framework", "class_names", "model_options")
VIEW_FIELDS = ("realtime", "show_ids", "show_trails", "show_conf", "out_width")
CLASS_COLORS = {"person": (80, 200, 80), "bicycle": (255, 170, 30), "motorbike": (220, 90, 230)}      # BGR
GROUP_COLORS = {"pedestrian": (80, 200, 80), "rider": (0, 165, 255), "bicycle": (255, 170, 30),
                "motorbike": (220, 90, 230)}
CLASS_VI = {"person": "Người", "bicycle": "Xe đạp", "motorbike": "Xe máy"}
GROUP_SHORT = {"pedestrian": "Đi bộ", "rider": "Trên xe", "bicycle": "Xe đạp", "motorbike": "Xe máy"}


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
    backend: str = "torch"             # torch | openvino
    framework: str = "ultralytics"     # ultralytics | torchvision | rfdetr | custom (gatecount/detectors.py)
    class_names: dict | None = None    # model ngoài ultralytics: {id đầu ra: tên lớp}
    model_options: dict | None = None  # model ngoài ultralytics: tùy chọn của adapter
    device: str | None = None          # tham số device của ultralytics: None (tự chọn), "cpu", "0", "intel:gpu"
    # --- chỉ dùng cho đếm qua vạch
    line: dict | None = None           # {"p1": [x, y], "p2": [x, y]} trong hệ tham chiếu
    ref_frame: int = 0                 # frame dùng để vẽ vạch / ROI (= ảnh tham chiếu khi bù rung)
    margin: float | None = None        # nửa bề rộng dải trễ (px); None = 1% chiều cao frame
    k: int = 5
    confirm: int = 2
    stabilize: bool = False
    stab_every: int = 10               # bù rung: tính lại H mỗi n frame xử lý
    track_buffer: int = 60
    iou: float = 0.7                   # ngưỡng IoU của NMS
    # --- hiển thị / output
    realtime: bool = False             # chờ cho khớp thời gian thực nếu máy nhanh hơn (xem như phát video)
    show_ids: bool = True
    show_trails: bool = True
    show_conf: bool = False
    save_video: bool = False
    out_width: int = 1280              # chiều rộng ảnh hiển thị và video kết quả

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
    timings: dict = field(default_factory=dict)   # ms trung bình mỗi công đoạn
    done: bool = False
    paused: bool = False            # bị dừng giữa chừng, chạy tiếp được (outputs = file kết quả tạm)
    outputs: dict = field(default_factory=dict)


# ====================================================================== tiện ích
def iter_frames(video: str | Path, start: float = 0.0, duration: float = 0.0, stride: int = 1
                ) -> Iterator[tuple[int, float, np.ndarray]]:
    """(chỉ số frame, giây, ảnh BGR) của mỗi frame thứ `stride` trong [start, start+duration)."""
    if stride < 1:
        raise ValueError("stride phải >= 1")
    m = video_meta(video)
    f0 = int(round(start * m["fps"]))
    f1 = min(m["frames"], f0 + int(round(duration * m["fps"]))) if duration > 0 else m["frames"]
    yield from iter_frame_range(video, f0, f1, stride)


def iter_frame_range(video: str | Path, f0: int, f1: int, stride: int = 1
                     ) -> Iterator[tuple[int, float, np.ndarray]]:
    """Các frame f0, f0 + stride, ... < f1 (chỉ số frame tuyệt đối). Dùng để chạy tiếp từ giữa video."""
    if stride < 1:
        raise ValueError("stride phải >= 1")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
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
    cfg = tracker_args(conf, track_buffer, base)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out_path


def tracker_args(conf: float, track_buffer: int = 60, base: Path = BASE_TRACKER) -> dict:
    """Thông số ByteTrack = configs/tracker/bytetrack.yaml + ngưỡng conf của model đang dùng."""
    cfg = yaml.safe_load(Path(base).read_text(encoding="utf-8"))
    cfg["track_high_thresh"] = float(conf)
    cfg["new_track_thresh"] = float(conf)
    cfg["track_low_thresh"] = min(float(cfg.get("track_low_thresh", 0.1)), float(conf))
    cfg["track_buffer"] = int(track_buffer)
    return cfg


def make_tracker(conf: float, track_buffer: int = 60):
    """Một BYTETracker riêng (không nằm trong predictor của model dùng chung)."""
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace
    return BYTETracker(IterableSimpleNamespace(**tracker_args(conf, track_buffer)))


class DetArray:
    """Box detect dạng numpy với đúng những gì BYTETracker.update đọc: conf, cls, xywh, lọc bằng mask."""

    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.asarray(xyxy, np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, np.float32).reshape(-1)
        self.cls = np.asarray(cls, np.float32).reshape(-1)

    @classmethod
    def from_boxes(cls, b) -> "DetArray":
        if b is None or len(b) == 0:
            return cls(np.zeros((0, 4)), [], [])
        return cls(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy())

    @property
    def xywh(self) -> np.ndarray:
        x1, y1, x2, y2 = self.xyxy.T
        return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx) -> "DetArray":
        return DetArray(self.xyxy[idx], self.conf[idx], self.cls[idx])


def in_polygon(pt, poly: np.ndarray | None) -> bool:
    if poly is None:
        return True
    return cv2.pointPolygonTest(poly.astype(np.float32), (float(pt[0]), float(pt[1])), False) >= 0


def project(pts, M: np.ndarray | None) -> np.ndarray:
    """Biến đổi điểm qua ma trận 3x3 M (vd. tham chiếu -> frame = H^-1, hoặc -> canvas = S · H^-1)."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    if M is None:
        return pts
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), M).reshape(-1, 2)


def pace_delay(video_elapsed: float, wall_elapsed: float, max_sleep: float = 1.0) -> float:
    """Số giây cần chờ để video không chạy nhanh hơn thời gian thực (máy GPU mạnh). Máy chậm -> 0."""
    return float(max(0.0, min(max_sleep, video_elapsed - wall_elapsed)))


def preset_roi(video: str | Path, frame: np.ndarray) -> list | None:
    """ROI khai báo sẵn (configs/videos.yaml + configs/roi/gate.yaml), đưa về đúng frame người dùng đang vẽ:
    khớp frame với ảnh tham chiếu của setup bằng Stabilizer rồi chiếu đa giác qua H^-1.
    Trả về None nếu video chưa đăng ký. Thiếu ảnh tham chiếu (máy khác) -> dùng đa giác gốc."""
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
    except Exception:  # noqa: BLE001
        pass
    return roi.polygon_in_frame(w, h, H).tolist()


class FrameStabilizer:
    """Bù rung tổng quát: ảnh tham chiếu = frame vẽ vạch; keypoint lấy ở mọi chỗ TRỪ các box detect được
    trên ảnh đó (người, xe đang di chuyển không phải nền tĩnh). Không cần ROI vẽ sẵn."""

    def __init__(self, ref_img: np.ndarray, ref_boxes: np.ndarray, every: int = 10, work_w: int = 960,
                 n_features: int = 5000):
        """every: tính lại H mỗi `every` frame xử lý, các frame giữa dùng lại H gần nhất. Camera trôi chậm
        (vài chục px mỗi phút) nên sai số không đáng kể.
        work_w / n_features: đo trên 60 frame v12, 960/5000 khớp 60/60 (ít nhất 79 inlier, ~140 ms một lần);
        640/3000 chỉ khớp 15/60 -> giữ 960/5000 và giảm chi phí bằng `every` (trung bình ~14 ms/frame)."""
        from gatecount.stabilize import Stabilizer
        h, w = ref_img.shape[:2]
        mask = np.full((h, w), 255, np.uint8)
        for x1, y1, x2, y2 in np.asarray(ref_boxes).reshape(-1, 4).astype(int):
            pad = int(0.1 * max(x2 - x1, y2 - y1))
            cv2.rectangle(mask, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad), 0, -1)
        self.stab = Stabilizer(ref_img, mask, work_w=work_w, n_features=n_features)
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


class VideoSink:
    """Ghi video kết quả. Ưu tiên H.264 (imageio-ffmpeg, trình duyệt phát được); thiếu thì mp4v của OpenCV."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int]):
        self.path, self.h264 = Path(path).with_suffix(".mp4"), False
        try:
            import imageio_ffmpeg
            self._w = imageio_ffmpeg.write_frames(
                str(self.path), size, pix_fmt_in="bgr24", pix_fmt_out="yuv420p", fps=fps, codec="libx264",
                quality=None, macro_block_size=2, ffmpeg_log_level="error",
                output_params=["-crf", "23", "-preset", "veryfast", "-movflags", "+faststart"])
            self._w.send(None)
            self.h264 = True
        except ImportError:
            self._w = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, frame: np.ndarray) -> None:
        if self.h264:
            self._w.send(np.ascontiguousarray(frame))
        else:
            self._w.write(frame)

    def close(self) -> None:
        """Gọi nhiều lần vẫn an toàn (kết thúc sau khi đã đóng vì lỗi)."""
        if self._w is None:
            return
        if self.h264:
            self._w.close()
        else:
            self._w.release()
        self._w = None


# ====================================================================== vẽ
_FONT_CACHE: dict = {}


def _font(size: int):
    from PIL import ImageFont
    if size not in _FONT_CACHE:
        for name in ("arial.ttf", "Arial.ttf", "DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
            try:
                _FONT_CACHE[size] = ImageFont.truetype(name, size)
                break
            except OSError:
                continue
        else:
            _FONT_CACHE[size] = ImageFont.load_default()
    return _FONT_CACHE[size]


def draw_panel(img: np.ndarray, lines: list[tuple[str, tuple]], org=(10, 10), size: int | None = None) -> None:
    """Khung chữ (có dấu tiếng Việt, qua PIL) nền tối ở góc ảnh. lines: [(chuỗi, màu BGR), ...]. Sửa tại chỗ."""
    from PIL import Image, ImageDraw
    if not lines:
        return
    size = size or max(14, img.shape[0] // 32)
    font = _font(size)
    pad, gap = size // 2, size // 4
    widths = [font.getbbox(s)[2] for s, _ in lines]
    box_w, box_h = max(widths) + 2 * pad, len(lines) * (size + gap) + 2 * pad - gap
    x0, y0 = max(0, int(org[0])), max(0, int(org[1]))
    x1, y1 = min(img.shape[1], x0 + box_w), min(img.shape[0], y0 + box_h)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    roi[:] = (roi * 0.3).astype(np.uint8)
    pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for i, (s, col) in enumerate(lines):
        d.text((pad, pad + i * (size + gap)), s, font=font, fill=(col[2], col[1], col[0]))
    img[y0:y1, x0:x1] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def draw_box(img, xyxy, color, label: str | None, thick: int, highlight: bool = False) -> None:
    x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
    if highlight:
        cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (255, 255, 255), thick + 2, cv2.LINE_AA)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
    if label:
        fs = 0.45
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        cv2.rectangle(img, (x1, y1 - th - 5), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)


def draw_roi(img, poly: np.ndarray | None) -> None:
    if poly is not None:
        cv2.polylines(img, [np.round(poly).astype(np.int32)], True, (0, 230, 255), 2, cv2.LINE_AA)


def draw_line(img, line: Line, margin: float, M: np.ndarray | None = None, flash: bool = False) -> None:
    """Vạch + dải trễ (tô mờ) + mũi tên chỉ phía VÀO. Tọa độ trong hệ tham chiếu, chiếu lên ảnh qua M.
    Chỉ hòa trộn màu trong hình chữ nhật bao quanh dải (nhanh hơn hòa trộn cả ảnh)."""
    p1, p2 = np.array(line.p1, float), np.array(line.p2, float)
    n = line.normal
    band = np.round(project([p1 + n * margin, p2 + n * margin, p2 - n * margin, p1 - n * margin], M)).astype(np.int32)
    h, w = img.shape[:2]
    bx0, by0 = np.clip(band.min(0), 0, [w, h])
    bx1, by1 = np.clip(band.max(0) + 1, 0, [w, h])
    if bx1 > bx0 and by1 > by0:
        sub = img[by0:by1, bx0:bx1]
        over = sub.copy()
        cv2.fillPoly(over, [band - [bx0, by0]], (0, 255, 255))
        cv2.addWeighted(over, 0.25, sub, 0.75, 0, dst=sub)
    a, b = np.round(project([p1, p2], M)).astype(int)
    th = max(2, w // 500)
    cv2.line(img, tuple(a), tuple(b), (0, 255, 0) if flash else (0, 255, 255), th + (2 if flash else 0), cv2.LINE_AA)
    mid = (p1 + p2) / 2
    L = max(40.0, line.length * 0.12)
    s, e = np.round(project([mid, mid + n * L], M)).astype(int)
    cv2.arrowedLine(img, tuple(s), tuple(e), (0, 255, 255), th, cv2.LINE_AA, tipLength=0.3)
    draw_panel(img, [("VÀO", (0, 255, 255))], org=(int(np.clip(e[0] + 6, 0, w - 60)), int(np.clip(e[1] - 10, 0, h - 30))),
               size=max(14, h // 40))


def resize_w(img: np.ndarray, width: int) -> np.ndarray:
    if img.shape[1] <= width:
        return img
    s = width / img.shape[1]
    return cv2.resize(img, (int(img.shape[1] * s) // 2 * 2, int(img.shape[0] * s) // 2 * 2), interpolation=cv2.INTER_AREA)


class Timer:
    """Thời gian trung bình trượt (EMA) của từng công đoạn, tính bằng ms."""

    def __init__(self, alpha: float = 0.1):
        self.alpha, self.ms = alpha, {}

    def add(self, name: str, seconds: float) -> None:
        v = seconds * 1000
        self.ms[name] = v if name not in self.ms else (1 - self.alpha) * self.ms[name] + self.alpha * v

    def snapshot(self) -> dict:
        return {k: round(v, 1) for k, v in self.ms.items()}


# ====================================================================== job chung
class _Job:
    """Một lần chạy trên một video. Chạy được nhiều đoạn: run() -> tạm dừng -> apply() -> run() -> ... -> kết thúc."""
    mode = "?"

    def __init__(self, video: str | Path, cfg: RunConfig, out_dir: Path, display_width: int | None = None):
        self.video, self.cfg, self.out_dir = Path(video), cfg, Path(out_dir)
        self.meta = video_meta(self.video)
        if display_width:
            cfg.out_width = display_width
        w, h = self.meta["w"], self.meta["h"]
        s = min(1.0, cfg.out_width / w)
        self.canvas_size = (max(2, int(w * s) // 2 * 2), max(2, int(h * s) // 2 * 2))
        self.S = np.diag([self.canvas_size[0] / w, self.canvas_size[1] / h, 1.0])   # frame -> canvas
        self._resolve_backend(cfg)
        self._load_model()
        self.roi = None if not cfg.roi else np.asarray(cfg.roi, np.float64)
        self.sink: VideoSink | None = None
        self.timer = Timer()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.f0, self.f_end = self._range()
        self.next_fi = self.f0                  # frame sẽ đọc tiếp theo (chạy tiếp bắt đầu từ đây)
        self.n_done = 0
        self.last_fi, self.last_t = -1, float(cfg.start)
        self.done = False
        self.outputs: dict = {}
        self.changes: list[dict] = []           # các lần đổi thông số khi chạy tiếp (ghi vào run_config.json)
        self._busy = threading.Lock()           # chỉ một vòng run() dùng job tại một thời điểm

    # ---------------------------------------------------------------- model
    @staticmethod
    def _resolve_backend(cfg: RunConfig) -> None:
        if cfg.backend == "openvino" and not cfg.device:
            cfg.device = "intel:gpu"

    def _load_model(self) -> None:
        cfg = self.cfg
        if cfg.framework not in ("", "ultralytics"):   # Faster R-CNN, RF-DETR, ...: gatecount/detectors.py (RF-DETR tự chạy OpenVINO khi device intel:*)
            from gatecount.detectors import load_external
            self.model = load_external(cfg.framework, cfg.weights, cfg.class_names or {}, cfg.model_options)
            self.cmap = ClassMap(self.model.names)
            return
        weights = cfg.weights
        if cfg.backend == "openvino":
            from gatecount.devices import openvino_weights
            weights = openvino_weights(cfg.weights, cfg.imgsz, cfg.model_key)
        self.model = load_model(str(weights))
        self.cmap = ClassMap(self.model.names)

    def _infer(self, img: np.ndarray, conf: float):
        c = self.cfg
        with INFER_LOCK:
            return self.model.predict(img, conf=conf, iou=c.iou, imgsz=c.imgsz, classes=self.cmap.ids,
                                      device=c.device, verbose=False)[0]

    # ---------------------------------------------------------------- tiện ích
    def _range(self) -> tuple[int, int]:
        fps, total = self.meta["fps"], self.meta["frames"]
        f0 = int(round(self.cfg.start * fps))
        f1 = min(total, f0 + int(round(self.cfg.duration * fps))) if self.cfg.duration > 0 else total
        return f0, f1

    @property
    def progress(self) -> float:
        if self.done:
            return 1.0
        if self.last_fi < 0:
            return 0.0
        return float(min(1.0, (self.last_fi - self.f0 + 1) / max(1, self.f_end - self.f0)))

    def _input(self, img: np.ndarray, H_inv: np.ndarray | None) -> np.ndarray:
        """Ảnh đưa vào model: tô đen ngoài ROI nếu được chọn (ROI dời theo camera khi bù rung)."""
        if self.roi is None or not self.cfg.roi_blackout:
            return img
        m = np.zeros(img.shape[:2], np.uint8)
        cv2.fillPoly(m, [np.round(project(self.roi, H_inv)).astype(np.int32)], 255)
        out = img.copy()
        out[m == 0] = 0
        return out

    def _canvas(self, img: np.ndarray) -> np.ndarray:
        return cv2.resize(img, self.canvas_size, interpolation=cv2.INTER_AREA) if self.S[0, 0] < 1 else img.copy()

    def _write(self, vis: np.ndarray, fi: int) -> None:
        """Ghi theo thời gian video: nhịp ghi = stride lúc mở file. Đổi stride khi chạy tiếp thì bỏ bớt / lặp
        lại ảnh cho khớp nhịp, để video kết quả vẫn phát đúng tốc độ."""
        if not self.cfg.save_video:
            self._sink_paused = True             # tắt ghi giữa chừng: bật lại thì nối tiếp, không lấp khoảng trống
            return
        if self.sink is None:
            p = self.out_dir / f"{self.mode}_{self.video.stem.replace(' ', '_')}"
            self.sink = VideoSink(p, self.meta["fps"] / self.cfg.stride, (vis.shape[1], vis.shape[0]))
            self._sink_step, self._sink_next = self.cfg.stride, fi
        if getattr(self, "_sink_paused", False):
            self._sink_next, self._sink_paused = fi, False
        while self._sink_next <= fi:
            self.sink.write(vis)
            self._sink_next += self._sink_step

    def _last_vis_or_blank(self) -> np.ndarray:
        last = getattr(self, "_last_vis", None)
        if last is None:
            last = np.zeros((self.canvas_size[1], self.canvas_size[0], 3), np.uint8)
        return last

    # ---------------------------------------------------------------- chạy / tạm dừng / kết thúc
    def run(self, should_stop: Callable[[], bool] | None = None) -> Iterator[Step]:
        """Chạy từ frame kế tiếp. should_stop() = True -> tạm dừng (Step.paused); gọi lại run() để chạy tiếp."""
        if not self._busy.acquire(timeout=60):
            raise RuntimeError("Job đang được chạy ở một vòng lặp khác")
        try:
            yield from self._loop(self._process, should_stop)
        finally:
            self._busy.release()

    def _loop(self, process: Callable, should_stop: Callable[[], bool] | None) -> Iterator[Step]:
        fps_video = self.meta["fps"]
        stride = self.cfg.stride                 # stride mới (nếu đổi khi tạm dừng) áp dụng cho cả đoạn này
        seg_f0 = self.next_fi
        t0, n = None, 0
        t_prev = time.time()
        pace0 = None      # (đồng hồ, giây video) lúc bật "phát đúng tốc độ"; bật giữa chừng thì tính lại mốc
        stopped = False
        try:
            for fi, t, img in iter_frame_range(self.video, self.next_fi, self.f_end, stride):
                now = time.time()
                self.timer.add("đọc", now - t_prev)
                if t0 is None:
                    t0 = now                         # bắt đầu đồng hồ từ frame đầu (không tính lúc nạp model)
                if should_stop and should_stop():
                    stopped = True
                    break
                vis, extra = process(fi, t, img)
                tw = time.time()
                self._write(vis, fi)
                self.timer.add("ghi video", time.time() - tw)
                n += 1
                self.n_done += 1
                self.last_fi, self.last_t, self.next_fi = fi, t, fi + stride
                wall = time.time() - t0
                if self.cfg.realtime:            # cfg có thể bị giao diện đổi giữa lúc chạy (áp dụng ngay)
                    if pace0 is None:            # bật từ đầu đoạn: mốc = frame đầu; bật giữa chừng: mốc = frame này
                        pace0 = (t0, 0.0) if n == 1 else (time.time(), (fi - seg_f0) / fps_video)
                    d = pace_delay((fi - seg_f0) / fps_video - pace0[1], time.time() - pace0[0])
                    if d > 0:
                        time.sleep(d)
                        wall += d
                else:
                    pace0 = None
                fps = n / max(1e-6, wall)
                yield Step(vis, self.n_done, fi, t, self.progress, fps, fps * stride / fps_video,
                           timings=self.timer.snapshot(), **extra)
                t_prev = time.time()
        except Exception:
            self._close_sink()                   # lỗi giữa chừng: đóng video để file không hỏng
            raise
        fps = n / max(1e-6, time.time() - (t0 or time.time()))
        if stopped:
            outputs = self.snapshot()
            yield Step(self._last_vis_or_blank(), self.n_done, self.last_fi, self.last_t, self.progress, fps,
                       fps * stride / fps_video, timings=self.timer.snapshot(), paused=True, outputs=outputs)
            return
        outputs = self.finalize()
        yield Step(self._last_vis_or_blank(), self.n_done, self.last_fi, self.last_t, 1.0, fps,
                   fps * stride / fps_video, timings=self.timer.snapshot(), done=True, outputs=outputs)

    def _close_sink(self) -> None:
        if self.sink is not None:
            self.sink.close()

    def snapshot(self) -> dict:
        """File kết quả TẠM tới frame hiện tại (khi tạm dừng). Không đóng video, chạy tiếp được."""
        out = self._write_results(final=False)
        out["config"] = self._write_config()
        return out

    def finalize(self) -> dict:
        """Kết thúc: đóng video kết quả, ghi file kết quả cuối. Gọi nhiều lần vẫn an toàn."""
        if self.done:
            return self.outputs
        self._close_sink()
        out = self._write_results(final=True)
        if self.sink is not None:
            out["video"] = self.sink.path
        out["config"] = self._write_config()
        self.done, self.outputs = True, out
        return out

    def _write_config(self) -> Path:
        p = self.out_dir / "run_config.json"
        d = asdict(self.cfg)
        if self.changes:
            d["changes_during_run"] = self.changes
        p.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    def _write_results(self, final: bool) -> dict:
        return {}

    # ---------------------------------------------------------------- đổi thông số khi tạm dừng
    def apply(self, new: RunConfig) -> dict:
        """Đổi thông số trước khi chạy tiếp. Trả về {tên: (cũ, mới)} của các thông số ảnh hưởng kết quả.
        Thông số hiển thị (VIEW_FIELDS) cũng được nhận nhưng không ghi vào lịch sử thay đổi."""
        if self.done:
            raise RuntimeError("Lần chạy này đã kết thúc")
        new = copy.copy(new)
        self._resolve_backend(new)
        new.out_width = self.cfg.out_width
        old = self.cfg
        for f in RESTART_FIELDS:
            if getattr(new, f) != getattr(old, f):
                raise ValueError(f"Không đổi được '{f}' khi chạy tiếp: phải chạy lại từ đầu")
        diff = {f.name: (getattr(old, f.name), getattr(new, f.name)) for f in fields(RunConfig)
                if getattr(old, f.name) != getattr(new, f.name)}
        self.cfg = new
        if any(k in diff for k in MODEL_FIELDS):
            self._load_model()
        if "duration" in diff:
            self.f_end = self._range()[1]
        if "roi" in diff:
            self.roi = None if not new.roi else np.asarray(new.roi, np.float64)
        self._on_apply(diff)
        changed = {k: v for k, v in diff.items() if k not in VIEW_FIELDS}
        if changed:
            self.changes.append({"from_frame": self.next_fi, "from_t": round(self.next_fi / self.meta["fps"], 3),
                                 "changed": {k: [a, b] for k, (a, b) in changed.items()}})
        return changed

    def _on_apply(self, diff: dict) -> None:
        pass


# ====================================================================== chức năng 1: detect
class DetectJob(_Job):
    """Số box mỗi lớp trong từng frame (không tracker)."""
    mode = "detect"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.rows: list[dict] = []

    def _process(self, fi: int, t: float, img: np.ndarray):
        c = self.cfg
        tm = time.time()
        r = self._infer(self._input(img, None), c.conf)
        self.timer.add("model", time.time() - tm)
        td = time.time()
        counts = {k: 0 for k in CLASSES}
        vis = self._canvas(img)
        s = self.S[0, 0]
        b = r.boxes
        for xyxy, ci, cf in zip(b.xyxy.tolist(), b.cls.int().tolist(), b.conf.tolist()):
            name = self.cmap(ci)
            if name is None or not in_polygon(anchor_of(xyxy), self.roi):
                continue
            counts[name] += 1
            draw_box(vis, [v * s for v in xyxy], CLASS_COLORS[name], f"{cf:.2f}" if c.show_conf else None, 2)
        if self.roi is not None:
            draw_roi(vis, project(self.roi, self.S))
        row = {"frame": fi, "t_sec": round(t, 3), **counts, "total": sum(counts.values())}
        self.rows.append(row)
        draw_panel(vis, [(f"{t:6.1f} s", (255, 255, 255))] +
                   [(f"{CLASS_VI[k]}: {counts[k]}", CLASS_COLORS[k]) for k in CLASSES] +
                   [(f"Tổng: {row['total']}", (255, 255, 255))])
        self.timer.add("vẽ", time.time() - td)
        self._last_vis = vis
        return vis, {"frame_counts": row}

    def summary(self) -> list[dict]:
        return detect_summary(self.rows)

    def _write_results(self, final: bool) -> dict:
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
    """ByteTrack (riêng của job) + đếm lượt qua vạch.

    frames_log giữ quỹ đạo của MỌI frame đã xử lý (kể cả frame không có box): (frame, t, mảng N x 7
    [tid, chỉ số lớp trong CLASSES, conf, x1, y1, x2, y2] chưa lọc ROI, H, stride lúc xử lý). Đổi k, c, m, vạch
    hoặc ROI khi tạm dừng -> đếm lại từ frames_log, giống hệt chạy lại từ đầu (tracker không phụ thuộc các thông
    số này). Đổi stride cũng đếm lại: k, c tính theo bước ở stride hiện tại, frame xử lý ở stride khác được tính
    trọng số stride_frame / stride_hiện_tại (LineCounter.update(w=...)) để k, c giữ đúng ý nghĩa thời gian."""
    mode = "count"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        c = self.cfg
        if not c.line:
            raise ValueError("Chưa có vạch: cần 2 điểm p1, p2")
        self.line = Line.from_dict(c.line)
        self.counter = self._new_counter()
        self.tracker = make_tracker(c.conf, c.track_buffer)
        self.tracker_yaml = make_tracker_yaml(self.out_dir / "bytetrack_run.yaml", c.conf, c.track_buffer)
        self.trails: dict[int, deque] = {}
        self.frames_log: list[tuple[int, float, np.ndarray, np.ndarray | None, int]] = []
        self.flash: dict[int, int] = {}          # tid vừa được đếm -> số frame còn tô sáng
        self.stab = self._make_stab() if c.stabilize else None

    def _margin(self) -> float:
        return self.cfg.margin if self.cfg.margin is not None else 0.01 * self.meta["h"]

    def _new_counter(self) -> LineCounter:
        c = self.cfg
        return LineCounter(self.line, self._margin(), k=c.k, confirm=c.confirm, lost_after=c.track_buffer + 1)

    def _make_stab(self) -> FrameStabilizer:
        c = self.cfg
        ref = read_frame(self.video, c.ref_frame)
        r = self._infer(ref, c.conf)
        return FrameStabilizer(ref, r.boxes.xyxy.cpu().numpy(), every=c.stab_every)

    def _obs(self, dets: np.ndarray, H: np.ndarray | None) -> list[Obs]:
        """Quan sát đưa vào bộ đếm: chỉ những box có điểm neo (đổi sang hệ tham chiếu) nằm trong ROI."""
        out = []
        for tid, ci, cf, x1, y1, x2, y2 in dets:
            xyxy = (float(x1), float(y1), float(x2), float(y2))
            if in_polygon(transform_pt(anchor_of(xyxy), H), self.roi):
                out.append(Obs(int(tid), CLASSES[int(ci)], float(cf), xyxy))
        return out

    def _process(self, fi: int, t: float, img: np.ndarray):
        c = self.cfg
        ts = time.time()
        H = self.stab(img) if self.stab else None
        H_inv = np.linalg.inv(H) if H is not None else None
        if self.stab:
            self.timer.add("bù rung", time.time() - ts)
        tm = time.time()
        r = self._infer(self._input(img, H_inv), TRACK_CONF)
        tracks = self.tracker.update(DetArray.from_boxes(r.boxes), img)   # hàng: x1 y1 x2 y2 id conf lớp idx
        self.timer.add("model", time.time() - tm)
        tracks = np.asarray(tracks, np.float64).reshape(-1, 8)
        h, w = img.shape[:2]                     # như model.track: box (dự đoán Kalman) cắt theo khung ảnh
        tracks[:, [0, 2]] = tracks[:, [0, 2]].clip(0, w)
        tracks[:, [1, 3]] = tracks[:, [1, 3]].clip(0, h)
        rows = []
        for x1, y1, x2, y2, tid, cf, ci, _ in tracks:
            name = self.cmap(int(ci))
            if name is not None:
                rows.append([tid, CLASSES.index(name), cf, x1, y1, x2, y2])
        dets = np.asarray(rows, np.float64).reshape(-1, 7)
        self.frames_log.append((fi, t, dets, H, c.stride))
        obs = self._obs(dets, H)
        new = self.counter.update(fi, t, obs, H)
        for e in new:
            self.flash[e.tid] = 4
        td = time.time()
        vis = self._draw(img, obs, H_inv, t, flash_line=bool(new))
        self.timer.add("vẽ", time.time() - td)
        self.flash = {k: v - 1 for k, v in self.flash.items() if v > 1}
        self._last_vis = vis
        return vis, {"new_events": new}

    def _on_apply(self, diff: dict) -> None:
        c = self.cfg
        if "conf" in diff:                       # đổi ngưỡng của tracker đang chạy, giữ nguyên các track
            for key, val in tracker_args(c.conf, c.track_buffer).items():
                setattr(self.tracker.args, key, val)
            self.tracker_yaml = make_tracker_yaml(self.out_dir / "bytetrack_run.yaml", c.conf, c.track_buffer)
        if "stabilize" in diff:
            self.stab = self._make_stab() if c.stabilize else None
        if any(k in diff for k in (*RECOUNT_FIELDS, "stride")):
            if not c.line:
                raise ValueError("Chưa có vạch: cần 2 điểm p1, p2")
            self.line = Line.from_dict(c.line)
            self.counter = self.recount()
            self.flash = {}

    def recount(self) -> LineCounter:
        """Đếm lại từ đầu bằng quỹ đạo đã lưu với vạch / k / c / m / ROI hiện tại (không chạy model)."""
        counter = self._new_counter()
        for fi, t, dets, H, stride in self.frames_log:
            counter.update(fi, t, self._obs(dets, H), H, w=stride / self.cfg.stride)
        return counter

    def _draw(self, img, obs, H_inv, t, flash_line=False):
        c = self.cfg
        vis = self._canvas(img)
        S = self.S
        M = S @ H_inv if H_inv is not None else S           # tham chiếu -> canvas
        s = S[0, 0]
        if self.roi is not None:
            draw_roi(vis, project(self.roi, M))
        draw_line(vis, self.line, self.counter.margin, M, flash=flash_line)
        alive = set()
        for o in obs:
            st = self.counter.tracks[o.tid]
            col = GROUP_COLORS[st.group(self.counter.rider_frac)]
            a = anchor_of(o.xyxy) * s
            alive.add(o.tid)
            if c.show_trails:
                tr = self.trails.setdefault(o.tid, deque(maxlen=10))
                tr.append(a)
                if len(tr) > 1:
                    cv2.polylines(vis, [np.round(np.array(tr)).astype(np.int32)], False, col, 2, cv2.LINE_AA)
            draw_box(vis, [v * s for v in o.xyxy], col, str(o.tid) if c.show_ids else None, 2,
                     highlight=o.tid in self.flash)
            cv2.circle(vis, (int(a[0]), int(a[1])), 3, col, -1)
        for tid in [k for k in self.trails if k not in alive and self.counter.tracks.get(k) is not None
                    and self.counter.tracks[k].finished]:
            del self.trails[tid]
        lines = [(f"{t:6.1f} s", (255, 255, 255))]
        for row in self.counter.table():
            lines.append((f"{GROUP_SHORT[row['group']]}: VÀO {row['in']} · RA {row['out']}", GROUP_COLORS[row["group"]]))
        draw_panel(vis, lines)
        return vis

    def _write_results(self, final: bool) -> dict:
        """final = False (tạm dừng): ghi từ BẢN SAO bộ đếm, vì `finish` hủy các lượt còn chờ và chốt nhóm,
        còn job phải chạy tiếp được. final = True: kết thúc thật trên bộ đếm của job."""
        counter = self.counter if final else copy.deepcopy(self.counter)
        counter.finish()
        d = self.out_dir
        ev = d / "events.csv"
        write_csv(ev, [e.as_row() for e in counter.events],
                  ["t_sec", "frame", "track_id", "direction", "group", "final_group", "uturn", "status", "x", "y"])
        ct = d / "counts.csv"
        write_csv(ct, counter.table(), ["group", "name", "in", "out", "net"])
        pm = d / "summary_per_minute.csv"
        write_csv(pm, counter.per_minute(), ["t_start", *[f"{g}_{x}" for g in GROUPS for x in (IN, OUT)]])
        tr = d / "tracks.csv"
        H_rows = []
        with open(tr, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["frame", "t_sec", "track_id", "cls", "conf", "x1", "y1", "x2", "y2"])
            for fi, t, dets, H, _ in self.frames_log:
                for o in self._obs(dets, H):           # giống bộ đếm: chỉ box có điểm neo trong ROI
                    w.writerow([fi, round(t, 3), o.tid, o.cls, round(o.conf, 3), *[round(v, 1) for v in o.xyxy]])
                if H is not None:
                    H_rows.append([fi, *np.round(H.ravel(), 8).tolist()])
        out = {"events": ev, "counts": ct, "per_minute": pm, "tracks": tr}
        if H_rows:
            hp = d / "homography.csv"
            with open(hp, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["frame", *[f"h{i}{j}" for i in range(3) for j in range(3)]])
                w.writerows(H_rows)
            out["homography"] = hp
        return out


def recount_from_tracks(tracks_csv: Path, line: Line, margin: float, k: int = 5, confirm: int = 2,
                        lost_after: int = 61, roi: list | None = None, homography_csv: Path | None = None,
                        stride_frames: int | None = None) -> LineCounter:
    """Đếm lại từ tracks.csv (không chạy model): dùng để quét k, confirm, margin, vị trí vạch ở bước I.
    Các frame không có box nào vẫn phải được tính là một bước (để track hết hạn đúng lúc): truyền
    stride_frames = stride lúc chạy, hoặc để None thì suy ra từ khoảng cách nhỏ nhất giữa các frame.
    Homography chỉ được ghi mỗi frame xử lý; frame nào thiếu thì dùng H gần nhất trước đó."""
    frames = load_track_frames(tracks_csv, roi=roi, homography_csv=homography_csv, stride_frames=stride_frames)
    return count_frames(frames, line, margin, k=k, confirm=confirm, lost_after=lost_after)


def load_track_frames(tracks_csv: Path, roi: list | None = None, homography_csv: Path | None = None,
                      stride_frames: int | None = None) -> list[tuple[int, float, list, np.ndarray | None]]:
    """Đọc tracks.csv (+ homography.csv) thành danh sách (frame, t, obs, H) theo đúng nhịp xử lý lúc chạy.
    Tách riêng để quét nhiều vạch / k / c / m mà chỉ đọc file một lần (scripts/tune_line.py)."""
    import pandas as pd
    df = pd.read_csv(tracks_csv)
    Hs = {}
    if homography_csv and Path(homography_csv).is_file():
        hd = pd.read_csv(homography_csv)
        for f, row in zip(hd["frame"].astype(int), hd.iloc[:, 1:].to_numpy(float)):
            Hs[int(f)] = row.reshape(3, 3)
    frames = sorted(df["frame"].unique()) if len(df) else []
    if stride_frames is None:
        stride_frames = int(np.diff(frames).min()) if len(frames) > 1 else 1
    poly = None if not roi else np.asarray(roi, float)
    groups = {int(f): g for f, g in df.groupby("frame")}
    all_frames = sorted(set(Hs) | set(int(f) for f in frames))
    if all_frames:
        all_frames = list(range(int(all_frames[0]), int(all_frames[-1]) + 1, stride_frames))
    out = []
    H = None
    for f in all_frames:
        H = Hs.get(f, H)
        g = groups.get(f)
        obs = []
        t = float(f)
        if g is not None:
            t = float(g["t_sec"].iloc[0])
            for tid, cls, cf, x1, y1, x2, y2 in zip(g.track_id, g.cls, g.conf, g.x1, g.y1, g.x2, g.y2):
                xyxy = (float(x1), float(y1), float(x2), float(y2))
                if in_polygon(transform_pt(anchor_of(xyxy), H), poly):
                    obs.append(Obs(int(tid), cls, float(cf), xyxy))
        out.append((int(f), t, obs, H))
    return out


def count_frames(frames, line: Line, margin: float, k: int = 5, confirm: int = 2, lost_after: int = 61) -> LineCounter:
    c = LineCounter(line, margin, k=k, confirm=confirm, lost_after=lost_after)
    for f, t, obs, H in frames:
        c.update(f, t, obs, H)
    c.finish()
    return c


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
