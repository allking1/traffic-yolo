"""Gộp nhãn khởi đầu: Auto Label Roboflow + YOLO COCO (scripts/coco_detect.py), lọc, xuất nhãn YOLO để upload đè lên
Roboflow. Thuật toán và lý do: src/gatecount/labelfuse.py.

Đầu vào:
  --frames-dir  thư mục của extract_frames.py: images/ (đã tô đen), manifest.csv (cột roi_setup), homographies.json
                (ROI dời theo camera từng frame, giống hệt lúc tô đen).
  --rf          JSON nhãn Auto Label tải về: {tên ảnh local: {id, boxes: [[lớp, cx, cy, w, h], ...]}} (pixel).
  --coco        1 hoặc nhiều JSON của coco_detect.py (thường là lượt 1280 và 1920).
  --skip        ảnh nhóm đã sửa tay trên Roboflow (annotation_group_version lớn hơn bản mình upload): giữ nguyên nhãn
                trong --rf, không gộp lại, để không xóa công sửa của nhóm.

Đầu ra (--out): labels/*.txt (thứ tự lớp bicycle, motorbike, person như Roboflow), fused.json, stats.json,
  và nếu có --montage: ảnh ghép crop các box theo lớp/nguồn/tỉ lệ diện tích để duyệt luật lọc bằng mắt.

Ví dụ:
  python -X utf8 scripts/fuse_labels.py --frames-dir work/gate_frames_1207/test --rf work/gate_frames_1207/test/rf.json \\
      --coco work/gate_frames_1207/test/coco_1280.json work/gate_frames_1207/test/coco_1920.json \\
      --out work/gate_frames_1207/test/fused --write --montage motorbike:any:0:0.4 person:yolo_only:0:0.4
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from gatecount import labelfuse as F
from gatecount.roi import roi_for_setup


def load_frames_meta(frames_dir: Path) -> tuple[dict[str, str], dict[str, np.ndarray | None]]:
    """(tên ảnh -> roi_setup, tên ảnh -> H frame->tham chiếu)."""
    with open(frames_dir / "manifest.csv", encoding="utf-8") as f:
        setup = {r["file"]: r["roi_setup"] for r in csv.DictReader(f)}
    hp = frames_dir / "homographies.json"
    raw = json.loads(hp.read_text(encoding="utf-8")) if hp.is_file() else {}
    H = {n: None if raw.get(n) is None else np.asarray(raw[n], dtype=np.float64) for n in setup}
    return setup, H


def montage(items: list[tuple[str, dict]], img_dir: Path, path: Path, n: int = 48) -> int:
    random.seed(0)
    items = list(items)
    random.shuffle(items)
    tiles = []
    for name, d in items[:n]:
        img = cv2.imread(str(img_dir / name))
        x1, y1, x2, y2 = d["box"]
        w, h = x2 - x1, y2 - y1
        cx1, cy1 = int(max(0, x1 - w)), int(max(0, y1 - h))
        cx2, cy2 = int(min(img.shape[1], x2 + w)), int(min(img.shape[0], y2 + h))
        crop = img[cy1:cy2, cx1:cx2].copy()
        cv2.rectangle(crop, (int(x1 - cx1), int(y1 - cy1)), (int(x2 - cx1), int(y2 - cy1)), (0, 255, 255), 2)
        crop = cv2.resize(crop, (200, 200))
        r = d.get("ratio")
        lab = f"{'-' if r is None else f'{r:.2f}'} {d['src'][:4]} {d['conf']:.2f}"
        cv2.putText(crop, lab, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        tiles.append(crop)
    if not tiles:
        return 0
    while len(tiles) % 8:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return len(items[:n])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames-dir", type=Path, required=True)
    ap.add_argument("--rf", type=Path, required=True)
    ap.add_argument("--coco", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--skip", nargs="*", default=[], help="tên ảnh (local) nhóm đã sửa tay: giữ nguyên nhãn")
    ap.add_argument("--frag", type=float, default=0.22, help="ngưỡng mảnh vụn cho motorbike (diện tích / kỳ vọng)")
    ap.add_argument("--frag-person", type=float, default=0.25)
    ap.add_argument("--frag-bicycle", type=float, default=0.0,
                    help="bỏ box xe đạp có diện tích < ngưỡng x kỳ vọng của xe máy (0 = tắt; video 07/12 dùng 0.2)")
    ap.add_argument("--keep-head-cut", action="store_true",
                    help="giữ người bị mép cắt mà vẫn thấy đầu+vai: mép trên nguyên, conf >= 0.5, chỉ mép dưới bị cắt "
                         "hoặc box dẹt (video 08/12, 10/12; xem labelfuse.filter_fragments)")
    ap.add_argument("--montage", nargs="*", default=[], metavar="LỚP:NGUỒN:LO:HI",
                    help="ảnh ghép box có ratio trong [LO, HI); NGUỒN = both/rf_only/yolo_only/any")
    ap.add_argument("--write", action="store_true", help="ghi labels/ và fused.json (không có thì chỉ in thống kê)")
    args = ap.parse_args(argv)

    setup, Hs = load_frames_meta(args.frames_dir)
    rf = F.load_rf(args.rf)
    missing = sorted(set(rf) - set(setup))
    if missing:
        raise SystemExit(f"[LỖI] {len(missing)} ảnh trong --rf không có trong manifest, ví dụ {missing[:3]}")
    runs = [json.loads(c.read_text(encoding="utf-8")) for c in args.coco]
    rois, masks = {}, {}

    def mask_of(name: str) -> np.ndarray:
        if name not in masks:
            s = setup[name]
            rois.setdefault(s, roi_for_setup(s))
            masks[name] = rois[s].mask(F.IMG_W, F.IMG_H, Hs.get(name))
        return masks[name]

    st, per = Counter(), {}
    for name, rfb in rf.items():
        if name in args.skip:
            per[name] = [{"cls": lb, "box": b, "src": "human", "conf": 0.0} for lb, b in rfb]
            continue
        per[name] = F.fuse_image(rfb, runs, name, mask_of(name), st)
        masks.pop(name, None)  # mỗi mask ~2 MB; chỉ giữ lại khi bước mảnh vụn cần
    sm, dropped = F.filter_fragments(per, setup.get, mask_of, args.frag, args.frag_person, st, args.frag_bicycle,
                                     args.keep_head_cut)

    print("size model:", {f"{k[0]}/{k[1]}": tuple(round(x, 4) for x in v) for k, v in sm.coef.items()})
    for k in sorted(st):
        print(f"  {k}: {st[k]}")
    final = Counter(d["cls"] for bs in per.values() for d in bs)
    print("final:", dict(final), f"trên {len(per)} ảnh")

    args.out.mkdir(parents=True, exist_ok=True)
    for spec in args.montage:
        cls, src, lo, hi = spec.split(":")
        items = [(n, d) for n, bs in per.items() for d in bs
                 if d["cls"] == cls and (src == "any" or d["src"] == src)
                 and d.get("ratio") is not None and float(lo) <= d["ratio"] < float(hi)]
        k = montage(items, args.frames_dir / "images", args.out / f"montage_{cls}_{src}_{lo}_{hi}.jpg")
        print("montage", spec, k)
    if dropped:
        montage([x for x in dropped if x[1]["drop"] == "cut"], args.frames_dir / "images",
                args.out / "montage_dropped_cut.jpg")

    (args.out / "stats.json").write_text(json.dumps({"counts": dict(st), "final": dict(final),
                                                     "images": len(per), "skipped_human": args.skip},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
    if args.write:
        (args.out / "labels").mkdir(exist_ok=True)
        for n, bs in per.items():
            (args.out / "labels" / (n.rsplit(".", 1)[0] + ".txt")).write_text("\n".join(F.yolo_lines(bs)) + "\n",
                                                                               encoding="utf-8")
        json.dump({n: [[d["cls"], *[round(float(v), 1) for v in d["box"]], d["src"], round(float(d["conf"]), 3)]
                       for d in bs] for n, bs in per.items()},
                  open(args.out / "fused.json", "w", encoding="utf-8"))
        print(f"[ghi] {len(per)} file nhãn -> {args.out / 'labels'}")


if __name__ == "__main__":
    main()
