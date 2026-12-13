"""Xuất clip để nhóm ĐẾM TAY số lượt qua vạch (ground truth cho benchmark tracker, docs/tracker_bench.md).

Clip chỉ vẽ vạch, dải trễ và mũi tên phía VÀO, KHÔNG vẽ box hay ID của mô hình, để người đếm không bị
ảnh hưởng bởi kết quả của máy. Vạch được bù rung giống hệt bộ đếm: vạch khai báo trên frame tham chiếu,
mỗi frame ước lượng H (frame -> tham chiếu) bằng FrameStabilizer rồi chiếu vạch qua H^-1, nên vạch luôn
dính vào cùng một chỗ trên mặt đất kể cả khi camera trôi.

Góc trên bên trái có đồng hồ t (giây, tính từ đầu đoạn) để ghi vào file CSV. Clip được ghi ở tốc độ
--slow (mặc định 0.5 = chậm một nửa) để đếm cảnh đông dễ hơn.

Ví dụ (hai đoạn dùng cho benchmark):
  python -X utf8 scripts/make_handcount_clips.py --preset v12 --out exports/handcount
  python -X utf8 scripts/make_handcount_clips.py --preset v1 --out exports/handcount
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401

from gatecount.analyzer import (FrameStabilizer, VideoSink, draw_line, draw_panel, iter_frames, project, read_frame,
                                resize_w, video_meta)
from gatecount.counting import Line

REPO = Path(__file__).resolve().parents[1]

# Hai đoạn ground truth của benchmark. Vạch v12 = "trong sân, sau gốc cây" (Bảng 4.25 của báo cáo);
# vạch v1 = vạch gợi ý trong configs/count_presets.yaml. Tọa độ pixel gốc của frame tham chiếu.
PRESETS = {
    "v12": dict(video="video/video 12.mp4", line=(1050, 330, 1150, 1000), ref_frame=0, start=0.0, duration=30.0,
                margin=11.0, note="v12 (cổng góc cao, đông), 30 giây đầu"),
    "v1": dict(video="video/video 1.mp4", line=(684.7, 272.1, 1323.3, 556.9), ref_frame=150, start=0.0,
               duration=60.0, margin=5.4, note="v1 (cổng, sáng, thưa), 60 giây đầu"),
}

CSV_FIELDS = ["video", "t_giay", "lop", "chieu", "nguoi_dem", "ghi_chu"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS), help="một trong các đoạn đã chọn cho benchmark")
    ap.add_argument("--video", type=Path)
    ap.add_argument("--line", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
    ap.add_argument("--ref-frame", type=int)
    ap.add_argument("--start", type=float)
    ap.add_argument("--duration", type=float)
    ap.add_argument("--margin", type=float, help="nửa bề rộng dải trễ vẽ trên clip (px)")
    ap.add_argument("--slow", type=float, default=0.5, help="tốc độ phát của clip (0.5 = chậm một nửa)")
    ap.add_argument("--width", type=int, default=1280, help="chiều rộng clip xuất ra")
    ap.add_argument("--weights", default=str(REPO / "weights" / "exp06.pt"),
                    help="model chỉ dùng để che người/xe trên frame tham chiếu khi lấy điểm đặc trưng bù rung")
    ap.add_argument("--no-stabilize", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0, help="chỉ để chạy thử nhanh")
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args(argv)


def resolve(a) -> dict:
    cfg = dict(PRESETS[a.preset]) if a.preset else {}
    for k in ("video", "line", "ref_frame", "start", "duration", "margin"):
        v = getattr(a, k)
        if v is not None:
            cfg[k] = v
    missing = [k for k in ("video", "line") if k not in cfg]
    if missing:
        raise SystemExit(f"[LỖI] Thiếu {missing}: dùng --preset hoặc khai báo đủ --video --line")
    cfg.setdefault("ref_frame", 0)
    cfg.setdefault("start", 0.0)
    cfg.setdefault("duration", 30.0)
    cfg.setdefault("margin", 8.0)
    cfg.setdefault("note", Path(cfg["video"]).stem)
    cfg["video"] = Path(cfg["video"]) if Path(cfg["video"]).is_absolute() else REPO / cfg["video"]
    cfg["name"] = a.preset or Path(cfg["video"]).stem.replace(" ", "")
    return cfg


def ref_boxes(ref_img: np.ndarray, weights: str) -> np.ndarray:
    """Box người/xe trên frame tham chiếu: vùng bị loại khi lấy điểm đặc trưng nền tĩnh cho bù rung."""
    from ultralytics import YOLO
    r = YOLO(weights).predict(ref_img, imgsz=960, conf=0.25, verbose=False)[0]
    return r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))


def make_clip(cfg: dict, out_dir: Path, slow: float, width: int, weights: str, stabilize: bool,
              max_frames: int = 0) -> Path:
    meta = video_meta(cfg["video"])
    line = Line(tuple(cfg["line"][:2]), tuple(cfg["line"][2:]))
    stab = None
    if stabilize:
        ref = read_frame(cfg["video"], cfg["ref_frame"])
        stab = FrameStabilizer(ref, ref_boxes(ref, weights), every=5)
    s = width / meta["w"] if meta["w"] > width else 1.0
    size = (int(meta["w"] * s) // 2 * 2, int(meta["h"] * s) // 2 * 2)
    out = out_dir / f"handcount_{cfg['name']}_{int(cfg['start'])}-{int(cfg['start'] + cfg['duration'])}s_x{slow:g}.mp4"
    sink = VideoSink(out, fps=meta["fps"] * slow, size=size)
    n = 0
    try:
        for fi, t, img in iter_frames(cfg["video"], cfg["start"], cfg["duration"]):
            M = None
            if stab is not None:
                H = stab(img)                      # frame -> tham chiếu
                M = np.linalg.inv(H) if H is not None else None
            draw_line(img, line, cfg["margin"], M)
            # nhãn RA ở phía đối diện mũi tên VÀO (draw_line chỉ vẽ nhãn VÀO)
            mid = (np.array(line.p1, float) + np.array(line.p2, float)) / 2
            ra = project([mid - line.normal * max(40.0, line.length * 0.12)], M)[0]
            draw_panel(img, [("RA", (255, 160, 60))], org=(int(ra[0]) - 30, int(ra[1]) - 10), size=max(14, img.shape[0] // 40))
            frame = resize_w(img, width)
            draw_panel(frame, [(f"t = {t - cfg['start']:5.1f} s", (255, 255, 255)),
                               (cfg["note"], (200, 200, 200))], org=(10, 10), size=max(18, frame.shape[0] // 26))
            sink.write(frame)
            n += 1
            if max_frames and n >= max_frames:
                break
    finally:
        sink.close()
    if stab is not None and stab.n_fail:
        print(f"[CẢNH BÁO] {stab.n_fail} lần khớp bù rung thất bại (dùng lại H của frame trước)")
    print(f"Đã ghi {n} frame -> {out}")
    return out


def write_template(out_dir: Path) -> Path:
    p = out_dir / "handcount_template.csv"
    if not p.exists():
        with open(p, "w", newline="", encoding="utf-8-sig") as f:   # utf-8-sig: Excel mở đúng dấu
            w = csv.writer(f)
            w.writerow(CSV_FIELDS)
            w.writerow(["v12", "3.4", "xe_may", "RA", "Toan", "vi du, xoa dong nay"])
    return p


def main(argv=None):
    a = parse_args(argv)
    cfg = resolve(a)
    a.out.mkdir(parents=True, exist_ok=True)
    make_clip(cfg, a.out, a.slow, a.width, a.weights, not a.no_stabilize, a.max_frames)
    print(f"Mẫu CSV: {write_template(a.out)}")


if __name__ == "__main__":
    main()
