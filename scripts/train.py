"""Train YOLO theo một file config thí nghiệm (configs/experiments/expNN.yaml).

Chạy trên Colab (GPU). Script tự làm:
  1. Tìm <drive>/datasets/<data>.zip, copy vào <work> (/content/work) rồi giải nén (nếu chưa có).
     Lý do: đọc hàng chục nghìn file nhỏ trực tiếp từ Drive chậm hơn rất nhiều.
  2. Ghi data.yaml với đường dẫn tuyệt đối tới bản giải nén.
  3. Train, output vào <drive>/runs/<name> (Drive giữ lại kết quả khi Colab bị ngắt).
  4. Ghi run_meta.json: git commit, config, thời gian train -> mọi con số trong báo cáo truy ngược được.

Dùng:
  python scripts/train.py configs/experiments/exp01.yaml            # train đầy đủ
  python scripts/train.py configs/experiments/exp01.yaml --smoke    # ~100 ảnh, 3 epoch, đo thời gian
  python scripts/train.py configs/experiments/exp01.yaml --resume   # tiếp tục từ last.pt khi bị ngắt
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import _bootstrap  # noqa: F401
import yaml

from gatecount.paths import get_paths


def prepare_dataset(name: str, drive: Path, work: Path) -> Path:
    """Trả về đường dẫn data.yaml (tuyệt đối) của dataset đã giải nén trong `work`."""
    root = work / "datasets" / name
    if not (root / "data.yaml").exists():
        zsrc = drive / "datasets" / f"{name}.zip"
        if not zsrc.exists():
            raise FileNotFoundError(f"Không thấy {zsrc}")
        local_zip = work / f"{name}.zip"
        work.mkdir(parents=True, exist_ok=True)
        if not local_zip.exists():
            print(f"Copy {zsrc} -> {local_zip}")
            shutil.copy2(zsrc, local_zip)
        print(f"Giải nén {local_zip}")
        with zipfile.ZipFile(local_zip) as zf:
            zf.extractall(work / "datasets")
    cfg = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    cfg["path"] = str(root.resolve())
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


def main() -> None:
    p = get_paths()
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    from ultralytics import YOLO  # import muộn để --help chạy nhanh

    exp = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    name = exp["name"] + ("_smoke" if args.smoke else "")
    project = p["drive"] / "runs"

    if args.resume:
        last = project / name / "weights" / "last.pt"
        print(f"Resume từ {last}")
        YOLO(str(last)).train(resume=True)
        return

    data_yaml = prepare_dataset(exp["data"], p["drive"], p["work"])
    train_kw = dict(exp.get("train", {}))
    if args.smoke:
        n_train = sum(1 for _ in (data_yaml.parent / "images" / "train").glob("*.jpg"))
        train_kw.update(epochs=3, fraction=min(1.0, 100 / max(1, n_train)), patience=0, plots=False)

    model = YOLO(exp["model"])
    t0 = time.time()
    model.train(data=str(data_yaml), project=str(project), name=name, exist_ok=args.smoke, **train_kw)
    dt = time.time() - t0

    save_dir = Path(model.trainer.save_dir)
    meta = dict(config=exp, config_file=str(args.config), smoke=args.smoke, git_commit=git_commit(p["repo"]),
                train_seconds=round(dt), epochs_run=model.trainer.epoch + 1,
                seconds_per_epoch=round(dt / (model.trainer.epoch + 1), 1))
    (save_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Xong: {save_dir}  ({dt / 60:.1f} phút, ~{meta['seconds_per_epoch']} s/epoch)")


if __name__ == "__main__":
    main()
