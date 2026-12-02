"""Dựng dataset train từ 2 dataset công khai (Intersection Traffic + SoICT-24), ghi thẳng ra zip.

Các bước và lý do:
1. Khử trùng lặp: Roboflow nhân mỗi frame thành nhiều bản augment (`<base>_jpg.rf.<hash>.jpg`).
   Giữ đúng 1 bản / frame gốc, ưu tiên bản KHÔNG augment (nằm trong valid/test của IT).
2. Ánh xạ lớp theo configs/classmap/<classmap>.yaml (một nguồn sự thật duy nhất cho thứ tự lớp).
3. Kiểm tra tọa độ: cắt về [0,1], bỏ box có w/h ~ 0.
4. Chia train/val THEO NHÓM (camera / đoạn video), không theo frame -> tránh rò rỉ do frame liền kề.
5. SoICT lấy 1 frame mỗi `--soict-step` frame: frame liền nhau gần như giống hệt, giữ hết chỉ tốn
   thời gian train mà không thêm thông tin.
6. Ghi thẳng vào zip (ZIP_STORED vì jpg đã nén) -> không tạo bản sao trung gian trên ổ cứng.

Dùng:
  python scripts/build_public_dataset.py --name public_v0 --classmap vehicles_v0
  (mặc định ghi vào <drive>/datasets/<name>.zip; thêm --dry-run để chỉ xem thống kê)
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import yaml

from gatecount.paths import get_paths

RF_RE = re.compile(r"_(jpg|jpeg|png)\.rf\.[0-9a-f]+$")


def base_name(stem: str) -> str:
    """'cam_03_00001_jpg.rf.ab12' -> 'cam_03_00001'."""
    return RF_RE.sub("", stem)


def it_group(base: str) -> str:
    """Nhóm = đoạn video.
    '12h_10_9_22_mp4-0000' -> '12h_10_9_22'
    'Lang-Ha_16h30-15-9-22_0017' -> 'Lang-Ha_16h30-15-9-22'
    """
    g = re.sub(r"[_-]\d+$", "", base)
    return re.sub(r"_mp4$", "", g)


def read_labels(path: Path, cmap: dict[int, int], stats: Counter) -> list[str]:
    out = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        c = int(parts[0])
        if c not in cmap:
            stats["dropped_unmapped"] += 1
            continue
        x, y, w, h = map(float, parts[1:5])
        x1, y1 = max(0.0, x - w / 2), max(0.0, y - h / 2)
        x2, y2 = min(1.0, x + w / 2), min(1.0, y + h / 2)
        if x2 - x1 < 1e-3 or y2 - y1 < 1e-3:
            stats["dropped_degenerate"] += 1
            continue
        if (x1, y1, x2, y2) != (x - w / 2, y - h / 2, x + w / 2, y + h / 2):
            stats["clipped"] += 1
        out.append(f"{cmap[c]} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
    return out


def collect_it(root: Path) -> list[dict]:
    """Ưu tiên valid/test (không augment) rồi mới tới train (mosaic augment)."""
    items: dict[str, dict] = {}
    for split in ["valid", "test", "train"]:
        for img in sorted((root / split / "images").glob("*.jpg")):
            b = base_name(img.stem)
            if b in items:
                continue
            items[b] = dict(src="intersection_traffic", img=img,
                            lbl=root / split / "labels" / f"{img.stem}.txt",
                            base=b, group="it:" + it_group(b), augmented=(split == "train"))
    return list(items.values())


def collect_soict(root: Path, step: int) -> list[dict]:
    items: dict[str, dict] = {}
    for sub in ["daytime", "nighttime"]:
        for img in sorted((root / sub).glob("*.jpg")):
            b = base_name(img.stem)
            if b in items:
                continue
            items[b] = dict(src="soict24", img=img, lbl=img.with_suffix(".txt"), base=b,
                            group="soict:" + b[:6], augmented=False)
    return [items[b] for b in sorted(items) if int(b.rsplit("_", 1)[1]) % step == 0]


def main() -> None:
    p = get_paths()
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="public_v0")
    ap.add_argument("--classmap", default="vehicles_v0")
    ap.add_argument("--out", type=Path, default=(p["drive"] / "datasets") if p["drive"] else None)
    ap.add_argument("--soict-step", type=int, default=2)
    ap.add_argument("--val-frac", type=float, default=0.12, help="tỉ lệ NHÓM đưa vào val")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="chỉ in thống kê, không ghi zip")
    args = ap.parse_args()

    cm = yaml.safe_load((p["repo"] / "configs" / "classmap" / f"{args.classmap}.yaml").read_text(encoding="utf-8"))
    names = cm["names"]
    cmaps = {src: {int(k): names.index(v) for k, v in m.items()} for src, m in cm["sources"].items()}

    raw = p["raw_data"]
    items = collect_it(raw / "Intersection Traffic") + collect_soict(raw / "soict-24" / "train_20241023", args.soict_step)

    # Chia theo nhóm, chọn val riêng cho từng nguồn để val có cả 2 loại cảnh.
    rng = random.Random(args.seed)
    by_src: dict[str, list[str]] = defaultdict(list)
    for src, g in sorted({(it["src"], it["group"]) for it in items}):
        by_src[src].append(g)
    val_groups: set[str] = set()
    for src, groups in by_src.items():
        rng.shuffle(groups)
        val_groups.update(groups[: max(1, round(len(groups) * args.val_frac))])

    stats: Counter = Counter()
    inst = {s: Counter() for s in ["train", "val"]}
    n_img: Counter = Counter()
    n_src: Counter = Counter()
    manifest = []

    zf = zpath = None
    if not args.dry_run:
        args.out.mkdir(parents=True, exist_ok=True)
        zpath = args.out / f"{args.name}.zip"
        zf = zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED)

    for it in items:
        split = "val" if it["group"] in val_groups else "train"
        if it["lbl"].exists():
            lines = read_labels(it["lbl"], cmaps[it["src"]], stats)
        else:
            lines = []
            stats["missing_label_file"] += 1
        if not lines:
            stats["empty_images"] += 1
        new = f"{'it' if it['src'] == 'intersection_traffic' else 'soict'}_{it['base']}"
        for ln in lines:
            inst[split][names[int(ln.split()[0])]] += 1
        n_img[split] += 1
        n_src[f"{split}/{it['src']}"] += 1
        manifest.append([new, split, it["src"], it["group"], it["augmented"], len(lines), str(it["img"])])
        if zf:
            zf.write(it["img"], f"{args.name}/images/{split}/{new}.jpg")
            zf.writestr(f"{args.name}/labels/{split}/{new}.txt", "\n".join(lines) + ("\n" if lines else ""))

    summary = dict(
        name=args.name, classmap=args.classmap, names=names, soict_step=args.soict_step,
        images=dict(n_img), images_by_source=dict(n_src),
        instances={s: dict(c) for s, c in inst.items()},
        val_groups=sorted(val_groups), n_groups={k: len(v) for k, v in by_src.items()},
        label_fixes=dict(stats),
    )
    data_yaml = dict(path=".", train="images/train", val="images/val", names=dict(enumerate(names)))

    if zf:
        buf = io.StringIO()
        csv.writer(buf).writerows([["file", "split", "source", "group", "augmented", "n_boxes", "orig_path"], *manifest])
        zf.writestr(f"{args.name}/manifest.csv", buf.getvalue())
        zf.writestr(f"{args.name}/summary.json", json.dumps(summary, indent=2, ensure_ascii=False))
        zf.writestr(f"{args.name}/data.yaml", yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True))
        zf.close()
        print(f"Đã ghi {zpath} ({zpath.stat().st_size / 1e9:.2f} GB)")
        # Thống kê nhỏ lưu vào repo để báo cáo dùng.
        (p["repo"] / "docs" / f"{args.name}_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({k: summary[k] for k in ["images", "images_by_source", "instances", "n_groups", "label_fixes"]},
                     indent=2, ensure_ascii=False))
    print("val groups:", summary["val_groups"])


if __name__ == "__main__":
    main()
