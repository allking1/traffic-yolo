"""Vẽ box nhãn YOLO lên ảnh để kiểm tra bằng mắt (nghĩa id lớp, quy ước box người lái...).

Dùng:  python scripts/viz_labels.py --images DIR [--labels DIR] --out DIR [--n 12] [--names a b c]
Nếu --labels bỏ trống: tìm file .txt cùng tên cạnh ảnh, hoặc ../labels/ (layout Roboflow).
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2

COLORS = [(255, 56, 56), (50, 205, 50), (0, 128, 255), (255, 0, 255), (0, 255, 255),
          (255, 165, 0), (128, 0, 128), (0, 0, 255)]


def label_path(img: Path, labels: Path | None) -> Path:
    if labels:
        return labels / f"{img.stem}.txt"
    side = img.with_suffix(".txt")
    return side if side.exists() else img.parent.parent / "labels" / f"{img.stem}.txt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--labels", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    imgs = sorted(args.images.glob("*.jpg"))
    random.Random(args.seed).shuffle(imgs)
    for img in imgs[: args.n]:
        im = cv2.imread(str(img))
        h, w = im.shape[:2]
        lp = label_path(img, args.labels)
        for line in lp.read_text().splitlines() if lp.exists() else []:
            c, x, y, bw, bh = line.split()[:5]
            c = int(c)
            x1, y1 = int((float(x) - float(bw) / 2) * w), int((float(y) - float(bh) / 2) * h)
            x2, y2 = int((float(x) + float(bw) / 2) * w), int((float(y) + float(bh) / 2) * h)
            col = COLORS[c % len(COLORS)]
            cv2.rectangle(im, (x1, y1), (x2, y2), col, 2)
            name = args.names[c] if args.names and c < len(args.names) else str(c)
            cv2.putText(im, name, (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        cv2.imwrite(str(args.out / img.name), im)
    print(f"Đã vẽ {min(args.n, len(imgs))} ảnh -> {args.out}")


if __name__ == "__main__":
    main()
