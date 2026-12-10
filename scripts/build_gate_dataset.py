"""Dựng dataset cổng trường gate_vN từ bản export YOLO của Roboflow (bước D trong PLAN.md).

Việc script làm, theo thứ tự:
  1. Đọc export Roboflow (thư mục hoặc zip; chỉ đọc). Đổi tên file về tên gốc trong manifest
     (`..._t000-0s_jpg.rf.<hash>.jpg` -> `..._t000.0s.jpg`).
  2. Ghép với manifest lúc trích frame để biết video và giây. Tính tập của ảnh từ configs/videos.yaml
     (`VideoEntry.split_at`) rồi ĐỐI CHIẾU với thư mục của Roboflow (train/valid/test). Lệch là dừng:
     chia tập theo video/khối thời gian là điều kiện để mAP không bị ảo do rò rỉ.
  3. Ánh xạ lớp THEO TÊN về thứ tự chính thức configs/data/gate_classes.yaml (Roboflow xếp theo chữ cái).
  4. Kiểm tra: ảnh nào cũng có file nhãn, tọa độ hợp lệ, không có frame ở hai tập.
  5. Ghi <work>/datasets/<name>/ (images|labels/{train,val,test}, data.yaml, manifest.csv có cột scene,
     stats.json, stats.md), nén thành <name>.zip (thư mục gốc trong zip là <name>/) và copy lên <drive>/datasets/.
  6. Nếu train có cảnh khác cổng (từ gate_v2): ghi thêm các danh sách ảnh (.txt, dòng dạng ./images/...,
     ultralytics đọc được) và data yaml tương ứng:
       train_ctrl480.txt + data_ctrl480.yaml   train của exp07 (đối chứng): đúng bằng số ảnh train cổng của
                                               exp02, gồm mọi ảnh train cảnh mới + phần còn lại là ảnh cổng
                                               lấy ngẫu nhiên (seed 0), chia theo tỉ lệ từng video.
       test_<scene>.txt + data_test_<scene>.yaml  tập test tách theo cảnh (gate, gatehigh, basement).

Dùng:
  python -X utf8 scripts/build_gate_dataset.py                          # export mặc định -> gate_v1
  python -X utf8 scripts/build_gate_dataset.py --src x.zip --name gate_v2
  python -X utf8 scripts/build_gate_dataset.py --no-upload              # chỉ dựng ở work, không copy lên Drive
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import statistics
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import yaml
from PIL import Image

from gatecount.gatedata import RF_DIR_TO_SPLIT, remap_label_lines, roboflow_to_manifest_name, video_id_of
from gatecount.paths import REPO, get_paths
from gatecount.videos import SPLITS, load_registry

DEFAULT_SRC = REPO / "dataset_roboflow_v1" / "hust-traffic-cnt1.v1i.yolov11"   # gate_v1; gate_v2: --src dataset_roboflow_v2
CLASSES_CFG = REPO / "configs" / "data" / "gate_classes.yaml"
IMG_EXT = {".jpg", ".jpeg", ".png"}


def find_export_root(src: Path) -> Path:
    """Thư mục chứa data.yaml của export (cho phép src là thư mục cha một cấp)."""
    if (src / "data.yaml").is_file():
        return src
    hits = sorted(src.glob("*/data.yaml"))
    if len(hits) != 1:
        raise SystemExit(f"[LỖI] Không tìm được đúng một data.yaml trong {src} (thấy {len(hits)}).")
    return hits[0].parent


def load_manifests(paths: list[Path]) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for p in paths:
        if not p.is_file():
            raise SystemExit(f"[LỖI] Không thấy manifest {p}")
        with open(p, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["file"] in rows:
                    raise SystemExit(f"[LỖI] Frame {r['file']} có mặt ở hai manifest")
                rows[r["file"]] = r
    return rows


def default_manifests(work: Path) -> list[Path]:
    """300 frame cũ + 3 tập 07/12 + (nếu đã trích) 3 tập 10/12 của video v11-v16."""
    paths = [work / "gate_frames" / "manifest.csv"] + [work / "gate_frames_1207" / s / "manifest.csv"
                                                       for s in ("train", "val", "test")]
    extra = [work / "gate_frames_1210" / s / "manifest.csv" for s in ("train", "val", "test")]
    return paths + [m for m in extra if m.is_file()]


def collect(root: Path, manifests: dict[str, dict], dst_names: list[str]) -> list[dict]:
    """Đọc, kiểm tra và ánh xạ toàn bộ export. Trả về danh sách bản ghi, chưa ghi gì ra đĩa."""
    src_cfg = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    src_names = list(src_cfg["names"].values()) if isinstance(src_cfg["names"], dict) else list(src_cfg["names"])
    registry = {e.id: e for e in load_registry().values()}
    items, errors, seen = [], [], {}
    for rf_dir, split in RF_DIR_TO_SPLIT.items():
        img_dir = root / rf_dir / "images"
        if not img_dir.is_dir():
            continue
        for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT):
            name = roboflow_to_manifest_name(img.name)
            if name in seen:
                errors.append(f"{name}: có ở cả {seen[name]} và {split} (frame trùng giữa các tập)")
                continue
            seen[name] = split
            row = manifests.get(name)
            if row is None:
                errors.append(f"{name}: không có trong manifest nào")
                continue
            vid = row.get("video_id") or video_id_of(name)
            entry = registry.get(vid)
            if entry is None:
                errors.append(f"{name}: video {vid} chưa khai báo trong configs/videos.yaml")
                continue
            t = float(row["t_sec"])
            expect = entry.split_at(t)
            if expect != split:
                errors.append(f"{name}: Roboflow để ở '{split}' nhưng videos.yaml nói "
                              f"'{expect or 'vùng đệm'}' ({vid} @ {t:.1f}s)")
            lbl = root / rf_dir / "labels" / (img.stem + ".txt")
            if not lbl.is_file():
                errors.append(f"{name}: thiếu file nhãn {lbl.name}")
                continue
            try:
                lines = remap_label_lines(lbl.read_text(encoding="utf-8").splitlines(), src_names, dst_names)
            except ValueError as e:
                errors.append(f"{name}: {e}")
                continue
            with Image.open(img) as im:
                size = im.size
            items.append(dict(src=img, name=name, split=split, video_id=vid, scene=entry.scene, t_sec=t,
                              wallclock=row.get("wallclock", ""), roboflow_name=img.name, lines=lines, size=size))
    if errors:
        head = "\n  ".join(errors[:30])
        more = f"\n  ... và {len(errors) - 30} lỗi khác" if len(errors) > 30 else ""
        raise SystemExit(f"[LỖI] {len(errors)} vấn đề trong export, chưa ghi gì ra đĩa:\n  {head}{more}")
    missing = [s for s in SPLITS if not any(it["split"] == s for it in items)]
    if missing:
        raise SystemExit(f"[LỖI] Export không có ảnh cho tập {missing}")
    return items


def compute_stats(items: list[dict], names: list[str], imgsz: int) -> dict:
    """Thống kê theo INSTANCE (không theo ảnh), theo tập, theo video, và kích thước box ở thang imgsz."""
    by_split = defaultdict(Counter)
    by_video = defaultdict(Counter)
    n_img = Counter()
    per_img = defaultdict(list)
    heights = defaultdict(list)
    for it in items:
        n_img[it["split"]] += 1
        by_video[(it["split"], it["video_id"])]["_images"] += 1
        per_img[it["split"]].append(len(it["lines"]))
        w_img, h_img = it["size"]
        scale = imgsz / max(w_img, h_img)
        for ln in it["lines"]:
            c, _, _, _, h = ln.split()
            cname = names[int(c)]
            by_split[it["split"]][cname] += 1
            by_video[(it["split"], it["video_id"])][cname] += 1
            heights[cname].append(float(h) * h_img * scale)

    def q(v, p):
        v = sorted(v)
        return round(v[min(len(v) - 1, int(p * len(v)))], 1)

    return {
        "imgsz_for_box_stats": imgsz,
        "images": dict(n_img),
        "instances": {s: {n: by_split[s][n] for n in names} for s in SPLITS},
        "objects_per_image": {s: {"mean": round(statistics.mean(per_img[s]), 1), "max": max(per_img[s])}
                              for s in SPLITS},
        "per_video": [{"split": s, "video": v, "images": c["_images"], **{n: c[n] for n in names}}
                      for (s, v), c in sorted(by_video.items(), key=lambda kv: (SPLITS.index(kv[0][0]),
                                                                               int(kv[0][1][1:])))],
        "box_height_px": {n: {"p10": q(v, .1), "median": q(v, .5), "p90": q(v, .9),
                              "lt16": sum(1 for x in v if x < 16), "lt32": sum(1 for x in v if x < 32),
                              "n": len(v)} for n, v in heights.items()},
    }


def _n(x: int) -> str:
    return f"{x:,}".replace(",", " ")


def stats_markdown(st: dict, names: list[str]) -> str:
    L = ["| Tập | Ảnh | " + " | ".join(names) + " | Vật/ảnh (TB, max) |", "|---" * (len(names) + 3) + "|"]
    for s in SPLITS:
        inst = st["instances"][s]
        o = st["objects_per_image"][s]
        L.append(f"| {s} | {st['images'][s]} | " + " | ".join(_n(inst[n]) for n in names)
                 + f" | {o['mean']}, {o['max']} |")
    L += ["", "| Tập | Video | Ảnh | " + " | ".join(names) + " |", "|---" * (len(names) + 3) + "|"]
    for r in st["per_video"]:
        L.append(f"| {r['split']} | {r['video']} | {r['images']} | " + " | ".join(_n(r[n]) for n in names) + " |")
    L += ["", f"Chiều cao box (px) khi ảnh được resize về imgsz {st['imgsz_for_box_stats']}:", "",
          "| Lớp | p10 | Trung vị | p90 | < 16 px | < 32 px | Tổng box |", "|---|---|---|---|---|---|---|"]
    for n in names:
        b = st["box_height_px"].get(n)
        if b:
            L.append(f"| {n} | {b['p10']} | {b['median']} | {b['p90']} | {b['lt16']} | {b['lt32']} | {_n(b['n'])} |")
    return "\n".join(L) + "\n"


def write_dataset(items: list[dict], out: Path, names: list[str], st: dict) -> None:
    for s in SPLITS:
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)
    for it in items:
        shutil.copy2(it["src"], out / "images" / it["split"] / it["name"])
        txt = "\n".join(it["lines"]) + ("\n" if it["lines"] else "")
        (out / "labels" / it["split"] / (Path(it["name"]).stem + ".txt")).write_text(txt, encoding="utf-8")
    data = {"path": ".", "train": "images/train", "val": "images/val", "test": "images/test",
            "nc": len(names), "names": names}
    (out / "data.yaml").write_text(
        "# Sinh bởi scripts/build_gate_dataset.py. Thứ tự lớp lấy từ configs/data/gate_classes.yaml.\n"
        + yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "split", "video_id", "scene", "t_sec", "wallclock", "n_boxes", "roboflow_name"])
        for it in sorted(items, key=lambda i: (SPLITS.index(i["split"]), i["name"])):
            w.writerow([it["name"], it["split"], it["video_id"], it["scene"], it["t_sec"], it["wallclock"],
                        len(it["lines"]), it["roboflow_name"]])
    (out / "stats.json").write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "stats.md").write_text(stats_markdown(st, names), encoding="utf-8")


def stratified_subset(names_by_video: dict[str, list[str]], n: int, seed: int = 0) -> list[str]:
    """Chọn n ảnh, chia cho từng video theo tỉ lệ số ảnh của video đó (phần dư làm tròn theo phần thập phân
    lớn nhất), trong mỗi video chọn ngẫu nhiên bằng seed cố định. Tái lập được, không phụ thuộc kết quả nào."""
    total = sum(len(v) for v in names_by_video.values())
    if not 0 < n <= total:
        raise ValueError(f"n={n} phải trong (0, {total}]")
    vids = sorted(names_by_video, key=lambda v: (len(v), v))       # thứ tự cố định: v1, v2, ..., v10
    exact = {v: n * len(names_by_video[v]) / total for v in vids}
    quota = {v: int(exact[v]) for v in vids}
    for v in sorted(vids, key=lambda v: (-(exact[v] - quota[v]), vids.index(v)))[: n - sum(quota.values())]:
        quota[v] += 1
    rng = random.Random(seed)
    out = []
    for v in vids:
        out += sorted(rng.sample(sorted(names_by_video[v]), quota[v]))
    return out


def write_lists(items: list[dict], out: Path, seed: int = 0) -> dict[str, int]:
    """Danh sách ảnh cho exp07 và cho test theo cảnh (mục 6 ở đầu file). Trả về {tên file: số ảnh}."""
    train_new = [it for it in items if it["split"] == "train" and it["scene"] != "gate"]
    if not train_new:
        return {}
    gate_train = defaultdict(list)
    for it in items:
        if it["split"] == "train" and it["scene"] == "gate":
            gate_train[it["video_id"]].append(it["name"])
    n_gate = sum(len(v) for v in gate_train.values())
    pick = stratified_subset(gate_train, n_gate - len(train_new), seed)
    lists = {"train_ctrl480": [f"./images/train/{n}" for n in pick]
             + [f"./images/train/{it['name']}" for it in sorted(train_new, key=lambda i: i["name"])]}
    for sc in sorted({it["scene"] for it in items if it["split"] == "test"}):
        lists[f"test_{sc}"] = [f"./images/test/{it['name']}" for it in sorted(items, key=lambda i: i["name"])
                               if it["split"] == "test" and it["scene"] == sc]
    base = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
    for key, lines in lists.items():
        (out / f"{key}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        cfg = dict(base)
        if key.startswith("train_"):
            cfg["train"] = f"{key}.txt"
            yname = "data_" + key.removeprefix("train_")
        else:
            cfg["test"] = f"{key}.txt"
            yname = f"data_{key}"
        (out / f"{yname}.yaml").write_text(
            f"# Sinh bởi scripts/build_gate_dataset.py: giống data.yaml, chỉ đổi danh sách ảnh ({key}.txt).\n"
            + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return {k: len(v) for k, v in lists.items()}


def zip_dir(folder: Path, dst: Path) -> None:
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as zf:  # jpg đã nén sẵn, nén thêm chỉ tốn thời gian
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                zf.write(f, Path(folder.name) / f.relative_to(folder))


def main(argv: list[str] | None = None) -> None:
    p = get_paths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC, help="export Roboflow (thư mục hoặc .zip)")
    ap.add_argument("--name", default="gate_v1")
    ap.add_argument("--manifest", type=Path, nargs="*", help="mặc định: manifest của 300 frame cũ + 3 tập 07/12 + 3 tập 10/12")
    ap.add_argument("--imgsz", type=int, default=960, help="thang để thống kê kích thước box")
    ap.add_argument("--no-upload", action="store_true", help="không copy zip lên <drive>/datasets")
    ap.add_argument("--overwrite", action="store_true", help="cho phép ghi đè bản đã có (mặc định: chặn)")
    args = ap.parse_args(argv)

    names = yaml.safe_load(CLASSES_CFG.read_text(encoding="utf-8"))["names"]
    out = p["work"] / "datasets" / args.name
    out_zip = p["work"] / "datasets" / f"{args.name}.zip"
    drive_zip = p["drive"] / "datasets" / f"{args.name}.zip"
    for f in (out, out_zip) + (() if args.no_upload else (drive_zip,)):
        if f.exists() and not args.overwrite:
            raise SystemExit(f"[LỖI] {f} đã tồn tại. Dataset có version: đổi --name (gate_v2...) "
                             "hoặc thêm --overwrite nếu chắc chắn chưa train run nào trên bản cũ.")

    with tempfile.TemporaryDirectory() as tmp:
        src = args.src
        if src.suffix.lower() == ".zip":
            with zipfile.ZipFile(src) as zf:
                zf.extractall(tmp)
            src = Path(tmp)
        root = find_export_root(src)
        manifests = load_manifests(args.manifest or default_manifests(p["work"]))
        items = collect(root, manifests, names)
        st = compute_stats(items, names, args.imgsz)
        if out.exists():
            shutil.rmtree(out)
        write_dataset(items, out, names, st)
        lists = write_lists(items, out)

    zip_dir(out, out_zip)
    print(f"Đã dựng {out} ({len(items)} ảnh) và {out_zip} ({out_zip.stat().st_size / 1e6:.0f} MB)\n")
    print(stats_markdown(st, names))
    for k, n in lists.items():
        print(f"  {k}.txt: {n} ảnh")
    if not args.no_upload:
        drive_zip.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_zip, drive_zip)
        print(f"Đã copy lên {drive_zip}")


if __name__ == "__main__":
    main()
