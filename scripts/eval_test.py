"""Đánh giá trên tập test cổng trường: Baseline 0 (COCO chưa fine-tune), đánh giá lại run, bảng tổng hợp.

Ba việc, làm được riêng hoặc cùng lúc:
  --coco yolov8s.pt yolo26s.pt   Baseline 0: model COCO zero-shot trên test. Từ 06/12 nhãn theo quy ước COCO
                                 (người lái có box person riêng, box xe chỉ bao xe), nên so sánh là công bằng.
                                 Cách làm: sinh bản test với id lớp COCO (person 0, bicycle 1, motorbike -> 3)
                                 và đủ 80 tên lớp, rồi val với classes=[0,1,3] (bỏ dự đoán của 77 lớp còn lại).
                                 Kết quả: <drive>/runs/baseline0_<model>_<imgsz>_test/test_metrics.json
  --runs exp02_... exp03_...     Đánh giá lại best.pt của các run đã train (thường không cần: train.py tự làm).
  --summary                      Gom mọi runs/*/test_metrics.json thành bảng markdown + csv ở
                                 <drive>/exports/tables/<data>_test.md

  --scenes                       (gate_v2) Chấm --runs và --coco trên từng cảnh của tập test (data_test_<cảnh>.yaml)
                                 bằng model.val: số chính thức theo cảnh, cùng cách tính với Kaggle.

Dùng:
  python scripts/eval_test.py --coco yolov8s.pt yolo26s.pt --summary
  python scripts/eval_test.py --summary
  python scripts/eval_test.py --data gate_v2 --scenes --device cpu --coco yolov8s.pt \\
      --runs exp02_y8s_960_gatev1_coco exp06_y8s_960_gatev2_coco exp07_y8s_960_gatev2ctrl480_coco \\
      --runs-root DL-traffic_kaggle_output-exp06-07/DL-traffic/runs DL-traffic-kaggle-output-exp02-05/runs
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import _bootstrap  # noqa: F401
import yaml

from gatecount.evaluate import METRICS_FILE, evaluate_split
from gatecount.paths import get_paths
from train import prepare_dataset, read_results

GATE_TO_COCO = {"person": "person", "bicycle": "bicycle", "motorbike": "motorcycle"}


def list_images(root: Path, entry: str) -> list[Path]:
    """Ảnh của một tập: thư mục (images/test) hoặc file danh sách .txt (dòng ./images/test/x.jpg)."""
    p = root / entry
    if p.is_file() and p.suffix == ".txt":
        return [root / ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return sorted(p.glob("*.jpg"))


def make_coco_id_test(data_yaml: Path, coco_names: dict[int, str], out: Path) -> Path:
    """Bản sao tập test với chỉ số lớp COCO. Ảnh dùng chung (copy), nhãn đổi chỉ số theo tên."""
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(cfg["path"])
    gate_names = cfg["names"] if isinstance(cfg["names"], list) else [cfg["names"][i] for i in sorted(cfg["names"])]
    inv = {v: k for k, v in coco_names.items()}
    idx = {i: inv[GATE_TO_COCO[n]] for i, n in enumerate(gate_names)}
    if out.exists():
        shutil.rmtree(out)
    img_dst, lbl_dst = out / "images" / "test", out / "labels" / "test"
    img_dst.mkdir(parents=True)
    lbl_dst.mkdir(parents=True)
    for img in list_images(root, cfg["test"]):
        shutil.copy2(img, img_dst / img.name)
        lbl = img.parent.parent.parent / "labels" / img.parent.name / f"{img.stem}.txt"   # images/<s>/x -> labels/<s>/x
        lines = [ln.split() for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        (lbl_dst / f"{img.stem}.txt").write_text("".join(f"{idx[int(p[0])]} {' '.join(p[1:])}\n" for p in lines),
                                                 encoding="utf-8")
    data = {"path": str(out.resolve()), "train": "images/test", "val": "images/test", "test": "images/test",
            "nc": len(coco_names), "names": [coco_names[i] for i in range(len(coco_names))]}
    y = out / "data_abs.yaml"
    y.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return y


def run_coco_baselines(models: list[str], data_yaml: Path, p: dict, imgsz: int, batch: int, device) -> None:
    from ultralytics import YOLO
    for w in models:
        m = YOLO(w)
        coco_names = m.names
        if len(coco_names) != 80:
            raise SystemExit(f"[LỖI] {w} không phải model COCO 80 lớp (có {len(coco_names)} lớp)")
        test_yaml = make_coco_id_test(data_yaml, coco_names, p["work"] / "datasets" / "gate_test_cocoids")
        keep = sorted({k for k, v in coco_names.items() if v in GATE_TO_COCO.values()})
        name = f"baseline0_{Path(w).stem}_{imgsz}_test"
        evaluate_split(w, test_yaml, p["drive"] / "runs" / name, split="test", imgsz=imgsz, batch=batch,
                       device=device, classes=keep,
                       rename={v: k for k, v in GATE_TO_COCO.items()},
                       extra={"run": name, "init": "coco-zeroshot", "model_cfg": w})


def rerun_tests(runs: list[str], data_yaml: Path, p: dict, imgsz: int, batch: int, device) -> None:
    for r in runs:
        run_dir = p["drive"] / "runs" / r
        w = run_dir / "weights" / "best.pt"
        if not w.is_file():
            raise SystemExit(f"[LỖI] Không thấy {w}")
        meta_f = run_dir / "run_meta.json"
        meta = json.loads(meta_f.read_text(encoding="utf-8")) if meta_f.is_file() else {}
        evaluate_split(w, data_yaml, run_dir, split="test", imgsz=imgsz, batch=batch, device=device,
                       extra={"run": r, "init": meta.get("init", "?"),
                              "model_cfg": meta.get("config", {}).get("model", "?")})


def run_scenes(data: str, runs: list[str], runs_roots: list[Path], coco: list[str], p: dict, imgsz: int,
               batch: int, device) -> Path:
    """Số CHÍNH THỨC theo cảnh (model.val, cùng cách tính với Kaggle) trên các data_test_<cảnh>.yaml của dataset
    (gate_v2: gate, gatehigh, basement). Kết quả: <drive>/exports/analysis_<data>/official/<model>/<cảnh>/
    test_metrics.json và bảng <drive>/exports/tables/<data>_test_official.md. Không chọn gì theo kết quả này."""
    root = p["work"] / "datasets" / data
    scene_yamls = sorted(root.glob("data_test_*.yaml"), key=lambda f: ["gate", "gatehigh", "basement"].index(
        f.stem.removeprefix("data_test_")) if f.stem.removeprefix("data_test_") in ("gate", "gatehigh", "basement") else 9)
    scene_yamls = [f for f in scene_yamls if not f.stem.endswith("_abs")]
    if not scene_yamls:
        raise SystemExit(f"[LỖI] {root} không có data_test_<cảnh>.yaml (dataset dựng trước 11/12?)")
    out_root = p["drive"] / "exports" / f"analysis_{data}" / "official"
    from ultralytics import YOLO
    res = {}
    for f in scene_yamls:
        sc = f.stem.removeprefix("data_test_")
        cfg = yaml.safe_load(f.read_text(encoding="utf-8"))
        cfg["path"] = str(root.resolve())
        y = root / f"{f.stem}_abs.yaml"
        y.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        for r in runs:
            run_dir = next((Path(rr) / r for rr in runs_roots if (Path(rr) / r / "weights" / "best.pt").is_file()), None)
            if run_dir is None:
                raise SystemExit(f"[LỖI] Không thấy {r}/weights/best.pt trong {runs_roots}")
            res[(r, sc)] = evaluate_split(run_dir / "weights" / "best.pt", y, out_root / r / sc, split="test",
                                          imgsz=imgsz, batch=batch, device=device, extra={"run": r, "scene": sc})
        for w in coco:
            names = YOLO(w).names
            ty = make_coco_id_test(y, names, p["work"] / "datasets" / f"{data}_test_{sc}_cocoids")
            keep = sorted({k for k, v in names.items() if v in GATE_TO_COCO.values()})
            name = f"baseline0_{Path(w).stem}_{imgsz}"
            res[(name, sc)] = evaluate_split(w, ty, out_root / name / sc, split="test", imgsz=imgsz, batch=batch,
                                             device=device, classes=keep, rename={v: k for k, v in GATE_TO_COCO.items()},
                                             extra={"run": name, "scene": sc, "init": "coco-zeroshot"})
    classes = yaml.safe_load((p["repo"] / "configs/data/gate_classes.yaml").read_text(encoding="utf-8"))["names"]
    md = [f"# {data}: test theo cảnh, số chính thức (model.val, imgsz {imgsz}; sinh bởi eval_test.py --scenes)", "",
          "| Cảnh | Model | mAP50 | mAP50-95 | mAP50-95 person+motorbike | " + " | ".join(f"AP50-95 {c}" for c in classes)
          + " | P | R |", "|---" * (7 + len(classes)) + "|"]
    for (m, sc), t in res.items():
        pc = t["per_class"]
        pm = (pc["person"]["AP50-95"] + pc["motorbike"]["AP50-95"]) / 2
        md.append(f"| {sc} | {m} | {t['mAP50']} | {t['mAP50-95']} | {pm:.4f} | "
                  + " | ".join(str(pc.get(c, {}).get("AP50-95", "–")) for c in classes) + f" | {t['P']} | {t['R']} |")
    out = p["drive"] / "exports" / "tables" / f"{data}_test_official.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"Đã ghi {out}")
    return out


def collect_rows(runs_root: Path, classes: list[str]) -> list[dict]:
    rows = []
    for f in sorted(runs_root.glob(f"*/{METRICS_FILE}")):
        run_dir = f.parent
        if run_dir.name.endswith("_smoke"):
            continue
        m = json.loads(f.read_text(encoding="utf-8"))
        meta_f = run_dir / "run_meta.json"
        meta = json.loads(meta_f.read_text(encoding="utf-8")) if meta_f.is_file() else {}
        res = read_results(run_dir)
        row = {"run": run_dir.name, "init": m.get("init", meta.get("init", "?")),
               "model": m.get("model_cfg", "?"), "mAP50": m["mAP50"], "mAP50-95": m["mAP50-95"],
               "P": m["P"], "R": m["R"]}
        for c in classes:
            pc = m["per_class"].get(c, {})
            row[f"AP50 {c}"] = pc.get("AP50", "")
            row[f"AP50-95 {c}"] = pc.get("AP50-95", "")
        row.update({"params_M": m.get("params_M", ""), "GFLOPs": m.get("gflops", ""),
                    "ms/ảnh": m.get("speed_ms_per_img", {}).get("inference", ""),
                    "epoch tốt nhất": (meta.get("best") or {}).get("epoch", ""),
                    "epoch đã chạy": meta.get("epochs_run", len(res) or ""),
                    "phút train": round(meta["train_seconds"] / 60) if meta.get("train_seconds") else ""})
        rows.append(row)
    return rows


def write_summary(rows: list[dict], out_md: Path) -> str:
    if not rows:
        return "(chưa có test_metrics.json nào)"
    cols = list(rows[0].keys())
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        md.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    text = "\n".join(md) + "\n"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(text, encoding="utf-8")
    with open(out_md.with_suffix(".csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return text


def main(argv: list[str] | None = None) -> None:
    p = get_paths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="gate_v1")
    ap.add_argument("--coco", nargs="*", default=[], help="trọng số COCO để chạy Baseline 0 (yolov8s.pt yolo26s.pt)")
    ap.add_argument("--runs", nargs="*", default=[], help="tên run cần đánh giá lại trên test")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--scenes", action="store_true",
                    help="chấm --runs và --coco trên từng data_test_<cảnh>.yaml của --data (gate_v2), bằng model.val")
    ap.add_argument("--runs-root", type=Path, nargs="*", default=None,
                    help="với --scenes: các thư mục runs/ chứa --runs (mặc định <drive>/runs)")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    if not (args.coco or args.runs or args.summary):
        ap.error("chọn ít nhất một trong --coco, --runs, --summary")

    if args.scenes:
        run_scenes(args.data, args.runs, args.runs_root or [p["drive"] / "runs"], args.coco, p, args.imgsz,
                   args.batch, args.device)
        return
    if args.coco or args.runs:
        data_yaml = prepare_dataset(args.data, p["drive"], p["work"], p.get("kaggle_input"))
        if args.coco:
            run_coco_baselines(args.coco, data_yaml, p, args.imgsz, args.batch, args.device)
        if args.runs:
            rerun_tests(args.runs, data_yaml, p, args.imgsz, args.batch, args.device)
    if args.summary:
        classes = yaml.safe_load((p["repo"] / "configs/data/gate_classes.yaml").read_text(encoding="utf-8"))["names"]
        out = p["drive"] / "exports" / "tables" / f"{args.data}_test.md"
        print(write_summary(collect_rows(p["drive"] / "runs", classes), out))
        print(f"Đã ghi {out} và {out.with_suffix('.csv').name}")


if __name__ == "__main__":
    main()
