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
    rows = read_results(results_csv.parent)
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
        try:
            model = YOLO(str(last))
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"[LỖI] {last} bị hỏng, không đọc được ({type(e).__name__}).\n"
                             "  -> Có thể do bị ngắt đúng lúc đang ghi file. Đổi `name` trong config và train lại.") from e
        ck = model.ckpt or {}
        if ck.get("epoch", -1) < 0 or ck.get("optimizer") is None:
            # Run đã kết thúc (đủ epoch hoặc dừng sớm): ultralytics đã xóa optimizer khỏi last.pt.
            # Nếu vẫn gọi resume, ultralytics KHÔNG báo lỗi mà lặng lẽ train mới trên dataset mặc định (coco8).
            done, total = progress(run_dir)
            raise SystemExit(f"[OK] Run {run_dir.name} đã train XONG ({done}/{total} epoch, có thể dừng sớm nhờ patience).\n"
                             "  -> Không cần resume. Xem kết quả ở ô 5b, chạy video ở ô 7.")
        # Phiên Colab mới thì /content/work trống: giải nén lại dataset vào đúng chỗ cũ,
        # vì checkpoint lưu đường dẫn data tuyệt đối (/content/work/datasets/<data>/data_abs.yaml).
        prepare_dataset(exp["data"], p["drive"], p["work"])
        done, total = progress(run_dir)
        print(f"Resume từ {last} (đã xong {done}/{total} epoch)")
        t0 = time.time()
        model.train(resume=True)
        write_meta(model, exp, args, p["repo"], time.time() - t0, resumed=True)
        return

    if last.is_file() and not args.smoke:
        done, total = progress(run_dir)
        raise SystemExit(f"[LỖI] Run {run_dir.name} đã tồn tại, đã train {done}/{total} epoch.\n"
                         "  -> Nếu bị ngắt giữa chừng: chạy ô 6 (--resume) để train tiếp, KHÔNG mất phần đã train.\n"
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
    write_meta(model, exp, args, p["repo"], time.time() - t0, resumed=False)


def read_results(run_dir: Path) -> list[dict]:
    f = run_dir / "results.csv"
    if not f.is_file():
        return []
    with open(f, encoding="utf-8") as fh:
        return [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(fh)]


def progress(run_dir: Path) -> tuple[int, str]:
    """(số epoch đã xong, tổng số epoch dự kiến) đọc từ results.csv và args.yaml của run."""
    rows = read_results(run_dir)
    done = int(float(rows[-1]["epoch"])) if rows else 0
    total = "?"
    args_f = run_dir / "args.yaml"
    if args_f.is_file():
        total = str(yaml.safe_load(args_f.read_text(encoding="utf-8")).get("epochs", "?"))
    return done, total


def write_meta(model, exp: dict, args: argparse.Namespace, repo: Path, dt: float, resumed: bool) -> None:
    save_dir = Path(model.trainer.save_dir)
    rows = read_results(save_dir)
    epochs_run = int(float(rows[-1]["epoch"])) if rows else model.trainer.epoch + 1
    # Cột `time` của results.csv là thời gian cộng dồn (gồm cả các lần resume) -> tổng thời gian thật.
    total_s = float(rows[-1]["time"]) if rows and rows[-1].get("time") else dt
    meta = dict(config=exp, config_file=str(args.config).replace("\\", "/"), smoke=args.smoke,
                resumed=resumed, git_commit=git_commit(repo), train_seconds=round(total_s),
                epochs_run=epochs_run, seconds_per_epoch=round(total_s / max(1, epochs_run), 1),
                best=best_metrics(save_dir / "results.csv"))
    (save_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nXong: {save_dir}")
    print(f"  {epochs_run} epoch, {total_s / 60:.1f} phút, ~{meta['seconds_per_epoch']} s/epoch")
    print(f"  best: {meta['best']}")


if __name__ == "__main__":
    main()
