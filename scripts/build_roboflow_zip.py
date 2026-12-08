"""Đóng zip ảnh + nhãn YOLO để upload lên Roboflow (tạo ảnh mới, hoặc ghi đè nhãn ảnh đã có với annotation_overwrite).

Lưu ý tên file: Roboflow đổi dấu '.' trong tên thành '-' (v3_f006356_t106.0s.jpg -> v3_f006356_t106-0s.jpg). Zip dùng
luôn tên kiểu Roboflow, để lần upload đè sau khớp đúng ảnh cũ thay vì tạo ảnh trùng.
Thứ tự lớp trong data.yaml là thứ tự Roboflow export (bicycle, motorbike, person).
Split trên Roboflow lấy từ thư mục trong zip (train/, valid/, test/): mỗi ảnh vào thư mục theo cột `split` của
manifest.csv (val -> valid), để tập trên Roboflow khớp đúng configs/videos.yaml. Manifest cũ không có cột split -> train.

Ví dụ:
  # chỉ ảnh, chưa có nhãn (upload lần đầu để chạy Auto Label):
  python -X utf8 scripts/build_roboflow_zip.py --frames-dir work/gate_frames_1207/test --out work/gate_frames_1207/test_images.zip
  # ảnh + nhãn đã gộp (upload ghi đè), bỏ ảnh nhóm đã sửa tay:
  python -X utf8 scripts/build_roboflow_zip.py --frames-dir work/gate_frames_1207/train \\
      --labels work/gate_frames_1207/train/fused/labels --out work/gate_frames_1207/train_fused.zip --skip <ảnh>
"""
from __future__ import annotations

import argparse
import csv
import zipfile
from pathlib import Path

import _bootstrap  # noqa: F401

from gatecount.labelfuse import CLASSES, rf_name

RF_SPLIT = {"train": "train", "val": "valid", "test": "test", "": "train"}


def split_of(frames_dir: Path) -> dict[str, str]:
    """tên ảnh -> thư mục split trong zip (train / valid / test), theo cột split của manifest.csv."""
    mf = frames_dir / "manifest.csv"
    if not mf.is_file():
        return {}
    with open(mf, encoding="utf-8") as f:
        return {r["file"]: RF_SPLIT[r.get("split") or ""] for r in csv.DictReader(f)}


def build(frames_dir: Path, out: Path, labels: Path | None = None, skip: set[str] | None = None,
          only: set[str] | None = None) -> dict[str, int]:
    """Đóng zip, trả số ảnh theo split. only: chỉ đưa các ảnh này (tên local)."""
    skip = skip or set()
    sp = split_of(frames_dir)
    n: dict[str, int] = {}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:  # JPEG đã nén sẵn
        z.writestr("data.yaml", f"names: [{', '.join(CLASSES)}]\nnc: {len(CLASSES)}\n")
        for img in sorted((frames_dir / "images").glob("*.jpg")):
            if img.name in skip or (only is not None and img.name not in only):
                continue
            d = sp.get(img.name, "train")
            rn = rf_name(img.name)
            if labels is not None:
                lab = labels / (img.stem + ".txt")
                if not lab.is_file():
                    continue
                z.writestr(f"{d}/labels/{rn[:-4]}.txt", lab.read_text(encoding="utf-8"))
            z.write(img, f"{d}/images/{rn}")
            n[d] = n.get(d, 0) + 1
    return n


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames-dir", type=Path, required=True)
    ap.add_argument("--labels", type=Path, default=None, help="thư mục labels/*.txt; bỏ trống = chỉ ảnh")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--skip", nargs="*", default=[], help="tên ảnh (local) không đưa vào zip")
    ap.add_argument("--only", nargs="*", default=None, help="chỉ đưa các ảnh này (tên local)")
    args = ap.parse_args(argv)
    n = build(args.frames_dir, args.out, args.labels, set(args.skip), None if args.only is None else set(args.only))
    print(f"[xong] {sum(n.values())} ảnh {n} -> {args.out} ({args.out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
