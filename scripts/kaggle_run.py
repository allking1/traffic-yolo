"""Toàn bộ quy trình train trên Kaggle trong một script, để notebook Kaggle chỉ còn vài ô ngắn, ASCII.

Vì sao gom vào script (sau lỗi 08/12): ô notebook có tiếng Việt có dấu bị cắt hỏng khi đưa lên Kaggle
(ô chỉ còn "(kh" -> _IncompleteInputError). Code trong script không đi qua bước import notebook nên không bị
ảnh hưởng; notebook chỉ còn gọi `python scripts/kaggle_run.py --mode smoke|train`.

Các bước:
  1. Kiểm tra: GPU (số lượng, tên), dataset mà các config cần (gate_v1 hoặc gate_v2) trong /kaggle/input, Internet.
     Thiếu thì dừng, nói rõ cách sửa.
  2. Nối tiếp: copy run của version trước (nếu có trong input) vào /kaggle/working/DL-traffic/runs.
  3a. --mode smoke: smoke test (khoảng 100 ảnh, 3 epoch), in s/epoch và ƯỚC TÍNH thời gian train đầy đủ so với
      giới hạn 12 giờ của Kaggle. Bộ exp02-05: chạy đại diện exp03 (YOLO26 COCO) và exp04 (YOLOv8 scratch);
      bộ khác: chạy smoke từng config.
  3b. --mode train: các config chia vòng tròn cho các GPU (mỗi GPU một hàng đợi, chạy song song, run_queues.py).
      Bộ exp02-05 thêm Baseline 0 + bảng tổng hợp (eval_test.py); bộ khác (exp06,exp07) chỉ train + đánh giá
      test gộp tự động trong train.py, phần chấm theo cảnh làm sau ở máy local.
      Cuối cùng nén DL-traffic thành /kaggle/working/DL-traffic_kaggle_output.zip để tải về.

Dùng (trong notebook Kaggle):  !python scripts/kaggle_run.py --mode smoke
                                !python scripts/kaggle_run.py --mode train --exps exp06,exp07
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import _bootstrap  # noqa: F401
import yaml

from gatecount.paths import REPO, get_paths

SCRIPTS = Path(__file__).resolve().parent
E = "configs/experiments/"
EXPS = ["exp02", "exp03", "exp04", "exp05"]   # mặc định của --exps (lần train 08/12)
SMOKE = ["exp03", "exp04"]          # đại diện của bộ mặc định: YOLO26 (nhánh .pt) và YOLOv8 (nhánh .yaml scratch)
SMOKE_TRAIN_IMAGES = 100            # train.py --smoke dùng khoảng 100 ảnh train
KAGGLE_LIMIT_H = 12.0


def queues_for(n_gpu: int, device_override: str | None = None, E: str = E,
               exps: list[str] | None = None) -> list[str]:
    """Chia config vòng tròn cho các GPU: config thứ i vào GPU i % n_gpu, mỗi GPU một hàng đợi chạy lần lượt.
    exp02-05 trên 2 GPU: GPU 0 = exp02, exp04 (YOLOv8), GPU 1 = exp03, exp05 (YOLO26).
    exp06,exp07 trên 2 GPU: mỗi GPU một run. 1 GPU (hoặc ép device): tất cả lần lượt trên một device."""
    exps = exps or EXPS
    if device_override is not None:
        return [f"{device_override}:" + ",".join(f"{E}{e}.yaml" for e in exps)]
    n = max(1, min(n_gpu, len(exps)))
    return [f"{g}:" + ",".join(f"{E}{e}.yaml" for e in exps[g::n]) for g in range(n)]


def datasets_of(exps: list[str], E: str = E) -> list[str]:
    """Tên dataset (khóa `data`) mà các config cần, không trùng."""
    return sorted({yaml.safe_load((REPO / E / f"{e}.yaml").read_text(encoding="utf-8"))["data"] for e in exps})


def check_environment(kaggle_input: Path | None, data_names: list[str], n_runs: int) -> int:
    """In thông tin GPU/dataset/Internet; dừng với hướng dẫn cụ thể nếu thiếu. Trả về số GPU."""
    print("== 1. Kiem tra moi truong")
    try:
        import torch
        n_gpu = torch.cuda.device_count()
        names = [torch.cuda.get_device_name(i) for i in range(n_gpu)]
    except Exception:  # noqa: BLE001
        n_gpu, names = 0, []
    print(f"  GPU: {n_gpu} {names}")
    if n_gpu == 0:
        raise SystemExit("[LỖI] Không có GPU. Cột phải > Session options > Accelerator > chọn 'GPU T4 x2', "
                         "rồi chạy lại từ ô đầu.")
    if n_gpu == 1 and n_runs > 1:
        print(f"  [CHÚ Ý] Chỉ có 1 GPU: {n_runs} run sẽ chạy lần lượt (lâu gấp đôi). Nên chọn 'GPU T4 x2'.")
    for name in data_names:
        hits = sorted(p.parent for p in Path(kaggle_input).rglob("data.yaml")
                      if p.parent.name == name) if kaggle_input and Path(kaggle_input).is_dir() else []
        print(f"  Dataset {name}: {[str(h) for h in hits]}")
        if len(hits) != 1:
            slug = name.replace("_", "-")
            raise SystemExit(f"[LỖI] Cần đúng 1 thư mục {name}/ (có data.yaml) trong Input. Cột phải > Input > "
                             f"Add Input > tab Your Work/Datasets > chọn dataset {slug}." if not hits else
                             f"[LỖI] Thấy {len(hits)} bản {name} trong Input: gỡ bớt, chỉ giữ một.")
    try:
        urllib.request.urlopen("https://github.com", timeout=15)
        print("  Internet: OK")
    except Exception as e:  # noqa: BLE001
        raise SystemExit("[LỖI] Không có Internet. Cột phải > Session options > Internet > bật On "
                         "(tài khoản Kaggle phải xác minh số điện thoại).") from e
    return n_gpu


def run(cmd: list[str]) -> int:
    print("\n$ " + " ".join(cmd), flush=True)
    return subprocess.run([sys.executable, "-X", "utf8", *cmd], cwd=REPO).returncode


def _arch(exp: dict) -> str:
    return "yolo26" if "26" in str(exp["model"]) else "yolov8"


def smoke_estimate(runs_root: Path, n_train: int | dict[str, int], epochs: int, n_gpu: int, E: str = E,
                   exps: list[str] | None = None, smoke: list[str] | None = None) -> list[str]:
    """Từ run_meta.json của các run smoke, ước tính s/epoch khi train đủ ảnh và tổng giờ (trường hợp xấu nhất:
    không run nào dừng sớm). Ước tính thô: coi thời gian mỗi epoch tỉ lệ với số ảnh train.
    n_train: một số cho mọi config, hoặc {exp: số ảnh train}. Config không chạy smoke (exp02, exp05 của bộ
    mặc định) dùng s/epoch của config smoke cùng kiến trúc."""
    exps, smoke = exps or EXPS, smoke or SMOKE
    ntr = (lambda e: n_train[e]) if isinstance(n_train, dict) else (lambda e: n_train)  # noqa: E731
    cfg = {e: yaml.safe_load((REPO / E / f"{e}.yaml").read_text(encoding="utf-8")) for e in set(exps) | set(smoke)}
    lines, per_img = [], {}     # giây/epoch/ảnh train, theo config smoke và theo kiến trúc
    for e in smoke:
        meta_f = runs_root / f"{cfg[e]['name']}_smoke" / "run_meta.json"
        if not meta_f.is_file():
            lines.append(f"  {e}: chưa có {meta_f} (smoke lỗi?)")
            continue
        s = json.loads(meta_f.read_text(encoding="utf-8"))["seconds_per_epoch"]
        per_img[e] = s / min(SMOKE_TRAIN_IMAGES, ntr(e))
        per_img.setdefault(_arch(cfg[e]), per_img[e])
        lines.append(f"  {e} ({cfg[e]['model']}): smoke {s:.1f} s/epoch -> train đủ {ntr(e)} ảnh khoảng "
                     f"{per_img[e] * ntr(e):.0f} s/epoch")
    est = {e: (per_img.get(e) or per_img.get(_arch(cfg[e]))) for e in exps}
    if all(est.values()):
        hours = {e: epochs * est[e] * ntr(e) / 3600 for e in exps}
        queues = [exps[g::max(1, min(n_gpu, len(exps)))] for g in range(max(1, min(n_gpu, len(exps))))]
        worst = max(sum(hours[e] for e in q) for q in queues)
        lines.append(f"  Trường hợp xấu nhất (không run nào dừng sớm, {epochs} epoch/run): khoảng {worst:.1f} giờ "
                     f"(giới hạn một lần Commit trên Kaggle: {KAGGLE_LIMIT_H:.0f} giờ).")
        if worst > KAGGLE_LIMIT_H - 1:
            lines.append("  [CHÚ Ý] Có thể vượt 12 giờ. Không sao: version sau sẽ train tiếp (xem hướng dẫn), "
                         "hoặc báo để giảm số epoch cho cả 4 config.")
        else:
            lines.append("  -> Vừa trong một lần Commit.")
    return lines


def zip_outputs(drive: Path) -> Path | None:
    working = drive.parent
    logs = working / "logs"
    if logs.is_dir():
        shutil.copytree(logs, drive / "logs_kaggle", dirs_exist_ok=True)
    if not drive.is_dir():
        return None
    z = Path(shutil.make_archive(str(working / "DL-traffic_kaggle_output"), "zip", str(working), drive.name))
    print(f"\nĐã nén {z} ({z.stat().st_size / 1e6:.0f} MB). Tải ở tab Output, giải nén theo docs/kaggle_guide.md mục 7")
    return z


def n_train_of(e: str, work: Path, E: str = E) -> int | None:
    """Số ảnh train của config e, đọc từ bản data yaml tuyệt đối mà train.py đã ghi (None nếu chưa có)."""
    from train import count_images
    exp = yaml.safe_load((REPO / E / f"{e}.yaml").read_text(encoding="utf-8"))
    f = work / "datasets" / exp["data"] / f"{Path(exp.get('data_yaml', 'data.yaml')).stem}_abs.yaml"
    if not f.is_file():
        return None
    cfg = yaml.safe_load(f.read_text(encoding="utf-8"))
    return count_images(Path(cfg["path"]), cfg["train"])


def print_run_summary(runs_root: Path, exps: list[str], E: str = E) -> None:
    """Một dòng mỗi run: số epoch, thời gian, mAP val tốt nhất, mAP trên test gộp (đọc run_meta.json)."""
    for e in exps:
        name = yaml.safe_load((REPO / E / f"{e}.yaml").read_text(encoding="utf-8"))["name"]
        f = runs_root / name / "run_meta.json"
        if not f.is_file():
            print(f"  {name}: chưa có run_meta.json")
            continue
        m = json.loads(f.read_text(encoding="utf-8"))
        b, t = m.get("best") or {}, m.get("test") or {}
        print(f"  {name}: {m.get('epochs_run')} epoch, {m.get('train_seconds', 0) / 60:.0f} phút, "
              f"best epoch {b.get('epoch')} val mAP50-95 {b.get('metrics/mAP50-95(B)', float('nan')):.3f}, "
              f"test(gộp) mAP50 {t.get('mAP50')} mAP50-95 {t.get('mAP50-95')}")


def main(argv: list[str] | None = None) -> int:
    p = get_paths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["smoke", "train"], required=True)
    ap.add_argument("--exps", default=",".join(EXPS),
                    help="các config cần chạy, cách nhau bởi dấu phẩy (mặc định exp02-05; lần 12/12: exp06,exp07)")
    ap.add_argument("--no-check", action="store_true", help=argparse.SUPPRESS)        # chỉ để test trên máy local
    ap.add_argument("--device-override", default=None, help=argparse.SUPPRESS)        # ví dụ cpu, để test
    ap.add_argument("--exp-dir", default=None, help=argparse.SUPPRESS)                   # config thu nhỏ, để test
    args = ap.parse_args(argv)
    edir = (args.exp_dir.rstrip("/\\") + "/") if args.exp_dir else E
    exps = [e.strip() for e in args.exps.split(",") if e.strip()]
    for e in exps:
        if not (REPO / edir / f"{e}.yaml").is_file():
            raise SystemExit(f"[LỖI] Không thấy config {edir}{e}.yaml (kiểm tra --exps, ví dụ exp06,exp07)")
    default_set = sorted(exps) == sorted(EXPS)
    smoke = SMOKE if default_set else exps
    print(f"Config: {', '.join(exps)}")

    n_gpu = 0 if args.no_check else check_environment(p.get("kaggle_input"), datasets_of(exps, edir), len(exps))
    import run_queues  # noqa: E402  (import muộn: nhẹ, không cần ultralytics)
    print("\n== 2. Noi tiep tu version truoc (neu co)")
    names = [yaml.safe_load((REPO / edir / f"{e}.yaml").read_text(encoding="utf-8"))["name"] for e in exps]
    got = run_queues.restore_runs(p.get("kaggle_input"), p["drive"] / "runs", only=names)
    print(f"  Đã copy {len(got)} run cũ." if got else "  Không có run cũ (của các config này) trong Input.")
    dev = args.device_override if args.device_override is not None else "0"

    if args.mode == "smoke":
        print("\n== 3. Smoke test (khoang 100 anh, 3 epoch moi config)")
        rcs = [run([str(SCRIPTS / "train.py"), f"{edir}{e}.yaml", "--smoke", "--device", dev]) for e in smoke]
        n_train = {e: n_train_of(e, p["work"], edir) or 480 for e in set(exps) | set(smoke)}
        epochs = yaml.safe_load((REPO / edir / f"{exps[0]}.yaml").read_text(encoding="utf-8"))["train"]["epochs"]
        print("\n== KET QUA SMOKE (bao lai cac dong nay)")
        for ln in smoke_estimate(p["drive"] / "runs", n_train, epochs, n_gpu or 1, edir, exps, smoke):
            print(ln)
        if any(rcs):
            print("\n[LỖI] Có smoke test thất bại: xem log phía trên.")
            return 1
        print("\nSmoke OK. Bước tiếp: đặt RUN_SMOKE = False, rồi Save Version > Save & Run All (Commit).")
        return 0

    print(f"\n== 3. Train {len(exps)} config")
    qargs = []
    for q in queues_for(n_gpu, args.device_override, edir, exps):
        qargs += ["--queue", q]
    rc_train = run([str(SCRIPTS / "run_queues.py"), *qargs])
    rc_eval = 0
    if default_set:
        print("\n== 4. Baseline 0 (COCO chua fine-tune) + bang tong hop")
        rc_eval = run([str(SCRIPTS / "eval_test.py"), "--coco", "yolov8s.pt", "yolo26s.pt", "--summary",
                       "--device", dev])
    else:
        print("\n== 4. Tom tat (cham theo canh lam sau o may local)")
        print_run_summary(p["drive"] / "runs", exps, edir)
    print("\n== 5. Nen ket qua")
    zip_outputs(p["drive"])
    if rc_train or rc_eval:
        print("\n[LỖI] Có bước thất bại (mã train=%d, eval=%d): xem log phía trên và /kaggle/working/logs/." % (rc_train, rc_eval))
        return 1
    print("\nXONG. Tải DL-traffic_kaggle_output.zip ở tab Output.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
