"""Toàn bộ quy trình train trên Kaggle trong một script, để notebook Kaggle chỉ còn vài ô ngắn, ASCII.

Vì sao gom vào script (sau lỗi 08/12): ô notebook có tiếng Việt có dấu bị cắt hỏng khi đưa lên Kaggle
(ô chỉ còn "(kh" -> _IncompleteInputError). Code trong script không đi qua bước import notebook nên không bị
ảnh hưởng; notebook chỉ còn gọi `python scripts/kaggle_run.py --mode smoke|train`.

Các bước:
  1. Kiểm tra: GPU (số lượng, tên), dataset gate_v1 trong /kaggle/input, Internet. Thiếu thì dừng, nói rõ cách sửa.
  2. Nối tiếp: copy run của version trước (nếu có trong input) vào /kaggle/working/DL-traffic/runs.
  3a. --mode smoke: smoke test exp03 (YOLO26 COCO) và exp04 (YOLOv8 scratch), in s/epoch và ƯỚC TÍNH thời gian
      train đầy đủ so với giới hạn 12 giờ của Kaggle.
  3b. --mode train: 2 hàng đợi song song (run_queues.py), Baseline 0 + bảng tổng hợp (eval_test.py),
      nén DL-traffic thành /kaggle/working/DL-traffic_kaggle_output.zip để tải về.

Dùng (trong notebook Kaggle):  !python scripts/kaggle_run.py --mode smoke
                                !python scripts/kaggle_run.py --mode train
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
EXPS = ["exp02", "exp03", "exp04", "exp05"]
SMOKE = ["exp03", "exp04"]          # đại diện: YOLO26 (nhánh .pt) và YOLOv8 (nhánh .yaml scratch)
SMOKE_TRAIN_IMAGES = 100            # train.py --smoke dùng khoảng 100 ảnh train
KAGGLE_LIMIT_H = 12.0


def queues_for(n_gpu: int, device_override: str | None = None, E: str = E) -> list[str]:
    """2 GPU trở lên: mỗi GPU một kiến trúc (v8 / 26), mỗi hàng đợi 1 run COCO rồi 1 run scratch.
    1 GPU (hoặc ép device): cả 4 config lần lượt trên một device."""
    if device_override is not None:
        return [f"{device_override}:" + ",".join(f"{E}{e}.yaml" for e in EXPS)]
    if n_gpu >= 2:
        return [f"0:{E}exp02.yaml,{E}exp04.yaml", f"1:{E}exp03.yaml,{E}exp05.yaml"]
    return ["0:" + ",".join(f"{E}{e}.yaml" for e in EXPS)]


def check_environment(kaggle_input: Path | None) -> int:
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
    if n_gpu == 1:
        print("  [CHÚ Ý] Chỉ có 1 GPU: 4 run sẽ chạy lần lượt (lâu gấp đôi). Nên chọn 'GPU T4 x2'.")
    hits = sorted(p.parent for p in Path(kaggle_input).rglob("data.yaml")
                  if p.parent.name == "gate_v1") if kaggle_input and Path(kaggle_input).is_dir() else []
    print(f"  Dataset gate_v1: {[str(h) for h in hits]}")
    if len(hits) != 1:
        raise SystemExit("[LỖI] Cần đúng 1 thư mục gate_v1/ (có data.yaml) trong Input. Cột phải > Input > "
                         "Add Input > tab Your Work/Datasets > chọn dataset gate-v1." if not hits else
                         f"[LỖI] Thấy {len(hits)} bản gate_v1 trong Input: gỡ bớt, chỉ giữ một.")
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


def smoke_estimate(runs_root: Path, n_train: int, epochs: int, n_gpu: int, E: str = E) -> list[str]:
    """Từ run_meta.json của 2 run smoke, ước tính s/epoch khi train đủ ảnh và tổng giờ (trường hợp xấu nhất:
    không run nào dừng sớm). Ước tính thô: coi thời gian mỗi epoch tỉ lệ với số ảnh train."""
    lines, per_epoch = [], {}
    for e in SMOKE:
        exp = yaml.safe_load((REPO / E / f"{e}.yaml").read_text(encoding="utf-8"))
        meta_f = runs_root / f"{exp['name']}_smoke" / "run_meta.json"
        if not meta_f.is_file():
            lines.append(f"  {e}: chưa có {meta_f} (smoke lỗi?)")
            continue
        s = json.loads(meta_f.read_text(encoding="utf-8"))["seconds_per_epoch"]
        full = s * n_train / min(SMOKE_TRAIN_IMAGES, n_train)
        arch = "yolo26" if "26" in str(exp["model"]) else "yolov8"
        per_epoch[arch] = full
        lines.append(f"  {e} ({exp['model']}): smoke {s:.1f} s/epoch -> train đủ {n_train} ảnh khoảng {full:.0f} s/epoch")
    if len(per_epoch) == 2:
        if n_gpu >= 2:   # mỗi GPU một kiến trúc, mỗi hàng đợi 2 run
            worst = max(2 * epochs * v for v in per_epoch.values()) / 3600
        else:
            worst = 2 * epochs * sum(per_epoch.values()) / 3600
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
    print(f"\nĐã nén {z} ({z.stat().st_size / 1e6:.0f} MB). Tải ở tab Output, giải nén vào G:/My Drive/")
    return z


def main(argv: list[str] | None = None) -> int:
    p = get_paths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["smoke", "train"], required=True)
    ap.add_argument("--no-check", action="store_true", help=argparse.SUPPRESS)        # chỉ để test trên máy local
    ap.add_argument("--device-override", default=None, help=argparse.SUPPRESS)        # ví dụ cpu, để test
    ap.add_argument("--exp-dir", default=None, help=argparse.SUPPRESS)                   # config thu nhỏ, để test
    args = ap.parse_args(argv)
    edir = (args.exp_dir.rstrip("/\\") + "/") if args.exp_dir else E

    n_gpu = 0 if args.no_check else check_environment(p.get("kaggle_input"))
    import run_queues  # noqa: E402  (import muộn: nhẹ, không cần ultralytics)
    print("\n== 2. Noi tiep tu version truoc (neu co)")
    got = run_queues.restore_runs(p.get("kaggle_input"), p["drive"] / "runs")
    print(f"  Đã copy {len(got)} run cũ." if got else "  Không có run cũ trong Input.")
    dev = args.device_override if args.device_override is not None else "0"

    if args.mode == "smoke":
        print("\n== 3. Smoke test (khoang 100 anh, 3 epoch moi config)")
        rcs = [run([str(SCRIPTS / "train.py"), f"{edir}{e}.yaml", "--smoke", "--device", dev]) for e in SMOKE]
        exp = yaml.safe_load((REPO / edir / "exp02.yaml").read_text(encoding="utf-8"))
        data_yaml = p["work"] / "datasets" / exp["data"] / "data_abs.yaml"
        cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) if data_yaml.is_file() else {}
        n_train = sum(1 for _ in (Path(cfg["path"]) / cfg["train"]).glob("*.jpg")) if cfg else 480
        print("\n== KET QUA SMOKE (bao lai cac dong nay)")
        for ln in smoke_estimate(p["drive"] / "runs", n_train, exp["train"]["epochs"], n_gpu or 1, edir):
            print(ln)
        if any(rcs):
            print("\n[LỖI] Có smoke test thất bại: xem log phía trên.")
            return 1
        print("\nSmoke OK. Bước tiếp: đặt RUN_SMOKE = False, rồi Save Version > Save & Run All (Commit).")
        return 0

    print("\n== 3. Train 4 config")
    qargs = []
    for q in queues_for(n_gpu, args.device_override, edir):
        qargs += ["--queue", q]
    rc_train = run([str(SCRIPTS / "run_queues.py"), *qargs])
    print("\n== 4. Baseline 0 (COCO chua fine-tune) + bang tong hop")
    rc_eval = run([str(SCRIPTS / "eval_test.py"), "--coco", "yolov8s.pt", "yolo26s.pt", "--summary", "--device", dev])
    print("\n== 5. Nen ket qua")
    zip_outputs(p["drive"])
    if rc_train or rc_eval:
        print("\n[LỖI] Có bước thất bại (mã train=%d, eval=%d): xem log phía trên và /kaggle/working/logs/." % (rc_train, rc_eval))
        return 1
    print("\nXONG. Tải DL-traffic_kaggle_output.zip ở tab Output.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
