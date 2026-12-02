"""Train YOLO theo một file config thí nghiệm (configs/experiments/expNN.yaml).

Chạy trên Colab (GPU). Script tự làm:
  1. Tìm <drive>/datasets/<data>.zip, copy vào <work> (/content/work) rồi giải nén (nếu chưa có).
     Lý do: đọc hàng chục nghìn file nhỏ trực tiếp từ Drive chậm hơn rất nhiều.
  2. Ghi data.yaml với đường dẫn tuyệt đối tới bản giải nén.
  3. Train, output vào <drive>/runs/<name> (Drive giữ lại kết quả khi Colab bị ngắt).
  4. Ghi run_meta.json: git commit, config, thời gian train, metric tốt nhất
     -> mọi con số trong báo cáo truy ngược được về đúng code và config.

Dùng:
  python scripts/train.py configs/experiments/exp01.yaml            # train đầy đủ
  python scripts/train.py configs/experiments/exp01.yaml --smoke    # ~100 ảnh, 3 epoch, đo thời gian
  python scripts/train.py configs/experiments/exp01.yaml --resume   # tiếp tục từ last.pt khi bị ngắt
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import _bootstrap  # noqa: F401
import yaml

from gatecount.paths import get_paths

DONE_MARK = ".extracted_ok"


def prepare_dataset(name: str, drive: Path, work: Path) -> Path:
    """Trả về đường dẫn data.yaml (tuyệt đối) của dataset đã giải nén trong `work`."""
    root = work / "datasets" / name
    if not (root / DONE_MARK).exists():
        zsrc = drive / "datasets" / f"{name}.zip"
        if not zsrc.is_file():
            raise SystemExit(f"[LỖI] Không thấy dataset {zsrc}\n"
                             "  -> Kiểm tra file zip đã nằm trong My Drive/DL-traffic/datasets.")
        work.mkdir(parents=True, exist_ok=True)
        local_zip = work / f"{name}.zip"
        if not local_zip.exists() or local_zip.stat().st_size != zsrc.stat().st_size:
            print(f"Copy {zsrc} -> {local_zip} ({zsrc.stat().st_size / 1e6:.0f} MB)")
            shutil.copy2(zsrc, local_zip)
        if root.exists():  # lần giải nén trước bị dở dang
            shutil.rmtree(root)
        print(f"Giải nén {local_zip}")
        with zipfile.ZipFile(local_zip) as zf:
            zf.extractall(work / "datasets")
        if not (root / "data.yaml").is_file():
            raise SystemExit(f"[LỖI] Zip không có {name}/data.yaml — zip sai cấu trúc.")
        (root / DONE_MARK).touch()
    cfg = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    cfg["path"] = str(root.resolve())
    for split in ("train", "val"):
        n = sum(1 for _ in (root / cfg[split]).glob("*.jpg"))
        print(f"  {split}: {n} ảnh")
        if n == 0:
            raise SystemExit(f"[LỖI] Không có ảnh trong {root / cfg[split]}")
    out = root / "data_abs.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def git_commit(repo: Path) -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def best_metrics(results_csv: Path) -> dict:
    """Dòng có mAP50-95 cao nhất trong results.csv của ultralytics."""
    if not results_csv.is_file():
        return {}
    with open(results_csv, encoding="utf-8") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    key = "metrics/mAP50-95(B)"
    rows = [r for r in rows if r.get(key)]
    if not rows:
        return {}
    best = max(rows, key=lambda r: float(r[key]))
    keep = ["epoch", "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", key]
    return {k: (float(best[k]) if k != "epoch" else int(float(best[k]))) for k in keep if k in best}


def main(argv: list[str] | None = None) -> None:
    p = get_paths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--smoke", action="store_true", help="~100 ảnh, 3 epoch: kiểm tra pipeline + đo thời gian")
    ap.add_argument("--resume", action="store_true", help="tiếp tục run bị ngắt từ weights/last.pt")
    args = ap.parse_args(argv)
    if not args.config.is_file():
        raise SystemExit(f"[LỖI] Không thấy config {args.config}")

    exp = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    name = exp["name"] + ("_smoke" if args.smoke else "")
    project = p["drive"] / "runs"
    run_dir = project / name
    last = run_dir / "weights" / "last.pt"

    from ultralytics import YOLO  # import muộn để lỗi cấu hình báo ngay

    if args.resume:
        if not last.is_file():
            raise SystemExit(f"[LỖI] Không có {last} để resume. Chạy train bình thường (không --resume).")
        print(f"Resume từ {last}")
        YOLO(str(last)).train(resume=True)
        return

    if last.is_file() and not args.smoke:
        raise SystemExit(f"[LỖI] Run {run_dir} đã có trọng số.\n"
                         "  -> Nếu bị ngắt giữa chừng: thêm --resume.\n"
                         "  -> Nếu muốn train lại từ đầu: đổi `name` trong config (mỗi thí nghiệm một tên).")

    data_yaml = prepare_dataset(exp["data"], p["drive"], p["work"])
    train_kw = dict(exp.get("train", {}))
    if args.smoke:
        n_train = sum(1 for _ in (data_yaml.parent / "images" / "train").glob("*.jpg"))
        train_kw.update(epochs=3, fraction=min(1.0, 100 / n_train), patience=0, plots=False)

    model = YOLO(exp["model"])
    t0 = time.time()
    # exist_ok=True: ghi vào đúng runs/<name> (không tự tạo <name>2, <name>3 làm lệch đường dẫn ở bước sau).
    model.train(data=str(data_yaml), project=str(project), name=name, exist_ok=True, **train_kw)
    dt = time.time() - t0

    save_dir = Path(model.trainer.save_dir)
    epochs_run = model.trainer.epoch + 1
    meta = dict(config=exp, config_file=str(args.config).replace("\\", "/"), smoke=args.smoke,
                git_commit=git_commit(p["repo"]), train_seconds=round(dt), epochs_run=epochs_run,
                seconds_per_epoch=round(dt / epochs_run, 1), best=best_metrics(save_dir / "results.csv"))
    (save_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nXong: {save_dir}")
    print(f"  {epochs_run} epoch, {dt / 60:.1f} phút, ~{meta['seconds_per_epoch']} s/epoch")
    print(f"  best: {meta['best']}")


if __name__ == "__main__":
    main()
