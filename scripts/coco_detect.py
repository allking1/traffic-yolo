"""Chạy YOLO COCO (mặc định yolo11x) trên frame GỐC, lấy person/bicycle/motorcycle làm một nguồn nhãn khởi đầu.

Vì sao chạy trên ảnh gốc chứ không phải ảnh đã tô đen: vật vắt qua mép ROI vẫn được nhìn trọn, box sát hơn;
phần nằm ngoài ROI được đo bằng `vis` (tỉ lệ pixel không đen trong box, đo trên ảnh đã tô) để lọc ở bước gộp.
Vì sao chạy 2 lượt (imgsz 1280 và 1920): vật nhỏ ở xa chỉ hiện ra ở độ phân giải cao, còn vật gần thì lượt 1280
cho box ổn định hơn. Bước gộp (scripts/fuse_labels.py) NMS 2 lượt với nhau.

Output JSON: {tên ảnh: [[x1, y1, x2, y2, conf, lớp, vis], ...]}, lớp là person / bicycle / motorbike.

Ví dụ:
  python -X utf8 scripts/coco_detect.py --frames-dir work/gate_frames_1207/test --imgsz 1280 --conf 0.10
  python -X utf8 scripts/coco_detect.py --frames-dir work/gate_frames_1207/test --imgsz 1920 --conf 0.05
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from gatecount.labelfuse import COCO_CLS
from gatecount.paths import get_paths


def visible_fraction(masked: np.ndarray, box) -> float:
    """Tỉ lệ pixel trong box không bị tô đen (nằm trong ROI)."""
    x1, y1, x2, y2 = (int(v) for v in box)
    crop = masked[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
    return float((crop.max(axis=2) > 10).mean()) if crop.size else 0.0


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames-dir", type=Path, required=True, help="thư mục của extract_frames.py (images/, images_raw/)")
    ap.add_argument("--weights", default=str(get_paths()["work"] / "weights" / "yolo11x.pt"))
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=None, help="mặc định <frames-dir>/coco_<imgsz>.json")
    args = ap.parse_args(argv)
    from ultralytics import YOLO

    out = args.out or args.frames_dir / f"coco_{args.imgsz}.json"
    model = YOLO(args.weights)
    files = sorted((args.frames_dir / "images_raw").glob("*.jpg"))
    if not files:
        raise SystemExit(f"[LỖI] Không có ảnh trong {args.frames_dir / 'images_raw'}")
    res, t0 = {}, time.time()
    for i, f in enumerate(files):
        raw = cv2.imread(str(f))
        masked = cv2.imread(str(args.frames_dir / "images" / f.name))
        r = model.predict(raw, imgsz=args.imgsz, conf=args.conf, classes=list(COCO_CLS), device=args.device,
                          verbose=False)[0]
        res[f.name] = [[round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1), round(c, 3), COCO_CLS[int(k)],
                        round(visible_fraction(masked, (x1, y1, x2, y2)), 2)]
                       for (x1, y1, x2, y2), c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(),
                                                          r.boxes.cls.tolist())]
        if i % 25 == 0:
            print(f"{i}/{len(files)} {f.name}: {len(res[f.name])} box, {time.time() - t0:.0f} s", flush=True)
    out.write_text(json.dumps(res), encoding="utf-8")
    print(f"[xong] {len(res)} ảnh -> {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
