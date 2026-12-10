"""Train YOLO theo một file config thí nghiệm (configs/experiments/expNN.yaml).

Chạy trên Colab hoặc Kaggle (GPU). Script tự làm:
  1. Chuẩn bị dataset trong <work>:
     - Colab/local: copy <drive>/datasets/<data>.zip vào <work> rồi giải nén (đọc hàng nghìn file nhỏ
       trực tiếp từ Drive rất chậm).
     - Kaggle: không có zip mà có dataset đã giải nén sẵn dưới /kaggle/input (chỉ đọc) -> copy vào <work>.
  2. Ghi data_abs.yaml với đường dẫn tuyệt đối tới bản giải nén.
  3. Train, output vào <drive>/runs/<name> (Colab: Drive giữ kết quả khi bị ngắt; Kaggle: thành Output).
  4. Đánh giá best.pt trên tập TEST (không dùng để chọn epoch) -> runs/<name>/test_metrics.json.
  5. Ghi run_meta.json: git commit, config, init (scratch/coco), thời gian, metric val tốt nhất, metric test
     -> mọi con số trong báo cáo truy ngược được về đúng code và config.

Dùng:
  python scripts/train.py configs/experiments/exp02.yaml            # train đầy đủ
  python scripts/train.py configs/experiments/exp02.yaml --smoke    # ~100 ảnh, 3 epoch, đo thời gian
  python scripts/train.py configs/experiments/exp02.yaml --resume   # tiếp tục từ last.pt khi bị ngắt
  python scripts/train.py configs/experiments/exp02.yaml --auto     # tự chọn: train mới / resume / chỉ
                                                                    # đánh giá test / bỏ qua (dùng trong hàng đợi)
  python scripts/train.py ... --device 1                            # chọn GPU (Kaggle T4 x2: mỗi hàng đợi 1 GPU)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import _bootstrap  # noqa: F401
import yaml

from gatecount.evaluate import METRICS_FILE, evaluate_split
from gatecount.paths import get_paths

DONE_MARK = ".extracted_ok"


def find_extracted(search_root: Path, name: str) -> Path | None:
    """Tìm thư mục dataset `name` đã giải nén (có data.yaml) dưới search_root (Kaggle: /kaggle/input).
    Kaggle tự giải nén zip khi upload và đường dẫn mount có thể khác nhau giữa các đời Kaggle, nên tìm đệ quy."""
    if not search_root or not Path(search_root).is_dir():
        return None
    hits = sorted(p.parent for p in Path(search_root).rglob("data.yaml") if p.parent.name == name)
    if len(hits) > 1:
        raise SystemExit(f"[LỖI] Thấy {len(hits)} bản dataset '{name}' dưới {search_root}: "
                         + ", ".join(map(str, hits)) + "\n  -> Chỉ để một bản làm input của notebook.")
    return hits[0] if hits else None


def count_images(root: Path, entry: str) -> int:
    """Số ảnh của một tập trong data yaml: thư mục ảnh (images/train) hoặc file danh sách (.txt, mỗi dòng một
    ảnh, dạng ./images/train/x.jpg như ultralytics đọc). Với danh sách, kiểm tra luôn mọi ảnh có thật."""
    p = root / entry
    if p.is_file() and p.suffix == ".txt":
        lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        missing = [ln for ln in lines if not (root / ln).is_file()]
        if missing:
            raise SystemExit(f"[LỖI] {p.name}: {len(missing)} ảnh không tồn tại, ví dụ {missing[0]}")
        return len(lines)
    return sum(1 for _ in p.glob("*.jpg"))


def prepare_dataset(name: str, drive: Path, work: Path, kaggle_input: Path | None = None,
                    yaml_file: str = "data.yaml") -> Path:
    """Trả về đường dẫn data yaml (tuyệt đối) của dataset đã chuẩn bị trong `work`.
    yaml_file: file data yaml trong dataset (mặc định data.yaml; exp07 dùng data_ctrl480.yaml, cùng thư mục
    ảnh nhưng train là một danh sách con). Bản tuyệt đối ghi ra <stem>_abs.yaml."""
    root = work / "datasets" / name
    if not (root / DONE_MARK).exists():
        zsrc = drive / "datasets" / f"{name}.zip"
        extracted = None if zsrc.is_file() else find_extracted(kaggle_input, name)
        if root.exists():  # lần chuẩn bị trước bị dở dang
            shutil.rmtree(root)
        if zsrc.is_file():
            work.mkdir(parents=True, exist_ok=True)
            local_zip = work / f"{name}.zip"
            if not local_zip.exists() or local_zip.stat().st_size != zsrc.stat().st_size:
                print(f"Copy {zsrc} -> {local_zip} ({zsrc.stat().st_size / 1e6:.0f} MB)")
                shutil.copy2(zsrc, local_zip)
            print(f"Giải nén {local_zip}")
            with zipfile.ZipFile(local_zip) as zf:
                zf.extractall(work / "datasets")
        elif extracted is not None:
            print(f"Copy dataset đã giải nén {extracted} -> {root}")
            tmp = root.with_name(f"{root.name}.tmp{os.getpid()}")  # copy xong mới đổi tên: không để lại bản dở
            shutil.copytree(extracted, tmp)
            os.replace(tmp, root)
        else:
            hint = (f"\n  -> Kaggle: thêm dataset chứa thư mục {name}/ (có data.yaml) làm input của notebook."
                    if kaggle_input else "")
            raise SystemExit(f"[LỖI] Không thấy dataset {zsrc}\n"
                             f"  -> Kiểm tra file zip đã nằm trong My Drive/DL-traffic/datasets.{hint}")
        if not (root / "data.yaml").is_file():
            raise SystemExit(f"[LỖI] Không có {name}/data.yaml — zip sai cấu trúc.")
        (root / DONE_MARK).touch()
    if not (root / yaml_file).is_file():
        raise SystemExit(f"[LỖI] Dataset {name} không có {yaml_file} (bản dataset cũ? cần dựng lại).")
    cfg = yaml.safe_load((root / yaml_file).read_text(encoding="utf-8"))
    cfg["path"] = str(root.resolve())
    print(f"  {name}/{yaml_file}")
    for split in ("train", "val", "test"):
        if split not in cfg:
            if split == "test":
                print("  test: (dataset không có tập test)")
                continue
            raise SystemExit(f"[LỖI] {yaml_file} của {name} thiếu khóa '{split}'")
        n = count_images(root, cfg[split])
        print(f"  {split}: {n} ảnh ({cfg[split]})")
        if n == 0:
            raise SystemExit(f"[LỖI] Không có ảnh trong {root / cfg[split]}")
    out = root / f"{Path(yaml_file).stem}_abs.yaml"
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


def model_init(exp: dict) -> str:
    """'scratch' (khởi tạo ngẫu nhiên từ .yaml kiến trúc) hoặc 'coco' (trọng số .pt pretrained).
    Bắt buộc khai báo tường minh để không train nhầm: với .yaml phải có `pretrained: false`."""
    model = str(exp["model"])
    pretrained = exp.get("train", {}).get("pretrained", True)
    if model.endswith(".yaml"):
        if pretrained is not False:
            raise SystemExit(f"[LỖI] {exp['name']}: model là kiến trúc {model} (train from scratch) nhưng "
                             "train.pretrained không phải false. Khai báo `pretrained: false` cho rõ ràng.")
        return "scratch"
    if pretrained is False:
        raise SystemExit(f"[LỖI] {exp['name']}: model {model} là trọng số pretrained nhưng `pretrained: false`. "
                         "Muốn train from scratch thì dùng file .yaml kiến trúc (ví dụ yolov8s.yaml).")
    return "coco"


def load_last(last: Path):
    """YOLO(last.pt); báo rõ nếu file hỏng."""
    from ultralytics import YOLO
    try:
        return YOLO(str(last))
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"[LỖI] {last} bị hỏng, không đọc được ({type(e).__name__}).\n"
                         "  -> Có thể do bị ngắt đúng lúc đang ghi file. Đổi `name` trong config và train lại.") from e


def is_finished(model) -> bool:
    """Run đã kết thúc (đủ epoch hoặc dừng sớm): ultralytics đã xóa optimizer khỏi last.pt."""
    ck = model.ckpt or {}
    return ck.get("epoch", -1) < 0 or ck.get("optimizer") is None


def main(argv: list[str] | None = None) -> None:
    p = get_paths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="~100 ảnh, 3 epoch: kiểm tra pipeline + đo thời gian")
    mode.add_argument("--resume", action="store_true", help="tiếp tục run bị ngắt từ weights/last.pt")
    mode.add_argument("--auto", action="store_true",
                      help="chưa có run -> train; dở dang -> resume; xong mà chưa có test -> đánh giá; xong hết -> bỏ qua")
    ap.add_argument("--device", default=None, help="ghi đè train.device (ví dụ 0, 1, cpu); không phải yếu tố thí nghiệm")
    args = ap.parse_args(argv)
    if not args.config.is_file():
        raise SystemExit(f"[LỖI] Không thấy config {args.config}")

    exp = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    init = model_init(exp)
    name = exp["name"] + ("_smoke" if args.smoke else "")
    project = p["drive"] / "runs"
    run_dir = project / name
    last = run_dir / "weights" / "last.pt"
    ds = lambda: prepare_dataset(exp["data"], p["drive"], p["work"], p.get("kaggle_input"),  # noqa: E731
                                 exp.get("data_yaml", "data.yaml"))

    if args.auto:
        if not last.is_file():
            print(f"[auto] {name}: chưa có run -> train mới")
        else:
            model = load_last(last)
            if not is_finished(model):
                print(f"[auto] {name}: run dở dang -> resume")
                args.resume = True
            elif (run_dir / METRICS_FILE).is_file():
                done, total = progress(run_dir)
                print(f"[auto] {name}: đã train xong ({done}/{total} epoch) và đã có {METRICS_FILE} -> bỏ qua")
                return
            else:
                print(f"[auto] {name}: đã train xong nhưng chưa đánh giá test -> đánh giá")
                data_yaml = ds()
                test = run_test(run_dir, data_yaml, exp, args.device, init)
                update_meta(run_dir, test)
                return

    if args.resume:
        if not last.is_file():
            raise SystemExit(f"[LỖI] Không có {last} để resume. Chạy train bình thường (không --resume).")
        model = load_last(last)
        if is_finished(model):
            # Nếu vẫn gọi resume, ultralytics KHÔNG báo lỗi mà lặng lẽ train mới trên dataset mặc định (coco8).
            done, total = progress(run_dir)
            raise SystemExit(f"[OK] Run {run_dir.name} đã train XONG ({done}/{total} epoch, có thể dừng sớm nhờ patience).\n"
                             "  -> Không cần resume. Xem kết quả ở ô 5b, chạy video ở ô 7.")
        # Phiên mới thì <work> trống: chuẩn bị lại dataset vào đúng chỗ cũ,
        # vì checkpoint lưu đường dẫn data tuyệt đối (<work>/datasets/<data>/data_abs.yaml).
        data_yaml = ds()
        done, total = progress(run_dir)
        print(f"Resume từ {last} (đã xong {done}/{total} epoch)")
        t0 = time.time()
        kw = {"device": args.device} if args.device is not None else {}
        model.train(resume=True, **kw)
        test = run_test(run_dir, data_yaml, exp, args.device, init)
        write_meta(model, exp, args, p, time.time() - t0, resumed=True, init=init, test=test)
        return

    if last.is_file() and not args.smoke:
        done, total = progress(run_dir)
        raise SystemExit(f"[LỖI] Run {run_dir.name} đã tồn tại, đã train {done}/{total} epoch.\n"
                         "  -> Nếu bị ngắt giữa chừng: chạy ô 6 (--resume) để train tiếp, KHÔNG mất phần đã train.\n"
                         "  -> Nếu muốn train lại từ đầu: đổi `name` trong config (mỗi thí nghiệm một tên).")

    data_yaml = ds()
    train_kw = dict(exp.get("train", {}))
    if args.device is not None:
        train_kw["device"] = args.device
    if args.smoke:
        dcfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
        n_train = count_images(Path(dcfg["path"]), dcfg["train"])
        train_kw.update(epochs=3, fraction=min(1.0, 100 / max(1, n_train)), patience=0, plots=False)

    from ultralytics import YOLO  # import muộn để lỗi cấu hình báo ngay
    model = YOLO(exp["model"])
    print(f"Init: {init} ({exp['model']})")
    t0 = time.time()
    # exist_ok=True: ghi vào đúng runs/<name> (không tự tạo <name>2, <name>3 làm lệch đường dẫn ở bước sau).
    model.train(data=str(data_yaml), project=str(project), name=name, exist_ok=True, **train_kw)
    test = run_test(Path(model.trainer.save_dir), data_yaml, exp, args.device, init)
    write_meta(model, exp, args, p, time.time() - t0, resumed=False, init=init, test=test)


def run_test(run_dir: Path, data_yaml: Path, exp: dict, device, init: str) -> dict | None:
    """Đánh giá best.pt (hoặc last.pt nếu không có best) trên tập test, nếu dataset có tập test."""
    cfg = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    if "test" not in cfg:
        return None
    w = run_dir / "weights" / "best.pt"
    if not w.is_file():
        w = run_dir / "weights" / "last.pt"
    tr = exp.get("train", {})
    dev = device if device is not None else tr.get("device")
    return evaluate_split(w, data_yaml, run_dir, split="test", imgsz=tr.get("imgsz", 640),
                          batch=tr.get("batch", 16), device=dev,
                          extra={"run": run_dir.name, "init": init, "model_cfg": str(exp["model"])})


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


def _test_brief(test: dict | None) -> dict | None:
    if not test:
        return None
    return {k: test[k] for k in ("mAP50", "mAP50-95", "P", "R", "per_class", "params_M", "gflops") if k in test}


def write_meta(model, exp: dict, args: argparse.Namespace, p: dict, dt: float, resumed: bool,
               init: str = "coco", test: dict | None = None) -> None:
    save_dir = Path(model.trainer.save_dir)
    rows = read_results(save_dir)
    epochs_run = int(float(rows[-1]["epoch"])) if rows else model.trainer.epoch + 1
    # Cột `time` của results.csv là thời gian cộng dồn (gồm cả các lần resume) -> tổng thời gian thật.
    total_s = float(rows[-1]["time"]) if rows and rows[-1].get("time") else dt
    meta = dict(config=exp, config_file=str(args.config).replace("\\", "/"), smoke=args.smoke,
                resumed=resumed, init=init, env=p.get("env"), device=args.device,
                git_commit=git_commit(p["repo"]), train_seconds=round(total_s),
                epochs_run=epochs_run, seconds_per_epoch=round(total_s / max(1, epochs_run), 1),
                best=best_metrics(save_dir / "results.csv"), test=_test_brief(test))
    (save_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nXong: {save_dir}")
    print(f"  {epochs_run} epoch, {total_s / 60:.1f} phút, ~{meta['seconds_per_epoch']} s/epoch")
    print(f"  best (val): {meta['best']}")
    if test:
        print(f"  test: mAP50={test['mAP50']} mAP50-95={test['mAP50-95']}")


def update_meta(run_dir: Path, test: dict | None) -> None:
    """Bổ sung metric test vào run_meta.json có sẵn (nhánh --auto khi run đã xong từ trước)."""
    f = run_dir / "run_meta.json"
    meta = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
    meta["test"] = _test_brief(test)
    f.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
