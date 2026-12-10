"""Chạy nhiều hàng đợi train song song, mỗi hàng đợi một GPU (Kaggle "GPU T4 x2"), và nối tiếp run cũ.

Vì sao hai hàng đợi single-GPU thay vì DDP trên 2 GPU:
- Mỗi run vẫn đúng thiết lập single-GPU (batch, BatchNorm, seed) như khi chạy Colab -> số liệu so sánh được.
- Không dính các lỗi DDP trong notebook. Thời gian chờ vẫn giảm gần một nửa.

Mỗi hàng đợi chạy lần lượt `train.py <config> --auto --device <gpu>`: run chưa có thì train, dở dang thì resume,
xong rồi thì chỉ đánh giá test hoặc bỏ qua. Log của từng hàng đợi ghi vào <log-dir>/queue<i>_device<gpu>.log; tiến trình
chính in phần cuối log định kỳ (thấy được trong output của notebook khi chạy Commit).

--restore: tìm các run của version notebook trước (Kaggle: output của version cũ được thêm làm input, nằm dưới
/kaggle/input/.../DL-traffic/runs/<run>) và copy vào <drive>/runs nếu ở đó chưa có. Đường dẫn trong checkpoint
(/tmp/work/..., /kaggle/working/...) giống hệt ở phiên mới nên resume được.

Dùng:
  python scripts/run_queues.py --restore-only
  python scripts/run_queues.py --restore --queue 0:configs/experiments/exp02.yaml,configs/experiments/exp04.yaml \\
                                         --queue 1:configs/experiments/exp03.yaml,configs/experiments/exp05.yaml
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import yaml

from gatecount.paths import get_paths

ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
TRAIN = Path(__file__).resolve().parent / "train.py"


def parse_queue(spec: str) -> tuple[str, list[Path]]:
    """'0:a.yaml,b.yaml' -> ('0', [a.yaml, b.yaml])."""
    dev, sep, cfgs = spec.partition(":")
    if not sep or not dev or not cfgs:
        raise SystemExit(f"[LỖI] --queue phải có dạng <gpu>:<config1>,<config2>..., nhận {spec!r}")
    paths = [Path(c) for c in cfgs.split(",") if c]
    for c in paths:
        if not c.is_file():
            raise SystemExit(f"[LỖI] Không thấy config {c}")
    return dev, paths


def restore_runs(search_root: Path | None, runs_dst: Path, only: list[str] | None = None) -> list[str]:
    """Copy runs/<run>/ (có weights/last.pt) từ output version trước sang runs_dst nếu chưa có ở đó.
    only: chỉ copy các run có tên trong danh sách (để Output không ôm lại run cũ của thí nghiệm khác)."""
    if not search_root or not Path(search_root).is_dir():
        return []
    runs_dst = Path(runs_dst)
    restored = []
    for last in sorted(Path(search_root).rglob("weights/last.pt")):
        run = last.parent.parent
        if run.parent.name != "runs" or (only is not None and run.name not in only):
            continue
        dst = runs_dst / run.name
        if dst.exists():
            print(f"[restore] {run.name}: đã có ở {runs_dst}, giữ bản hiện tại")
            continue
        shutil.copytree(run, dst)
        restored.append(run.name)
        print(f"[restore] {run.name}: copy từ {run}")
    return restored


def last_lines(path: Path, n: int) -> list[str]:
    """n dòng cuối của log, bỏ mã màu và các bản cập nhật thanh tiến trình (\\r)."""
    if not path.is_file():
        return []
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        fh.seek(max(0, size - 200_000))
        text = fh.read().decode("utf-8", "replace")
    lines = []
    for raw in text.split("\n"):
        seg = ANSI.sub("", raw.rstrip("\r").split("\r")[-1]).rstrip()
        if seg.strip():
            lines.append(seg)
    return lines[-n:]


def run_queue(dev: str, cfgs: list[Path], log: Path, results: dict) -> None:
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    with open(log, "a", encoding="utf-8") as fh:
        for cfg in cfgs:
            fh.write(f"\n===== [{time.strftime('%H:%M:%S')}] {cfg.name} trên device {dev}\n")
            fh.flush()
            rc = subprocess.run([sys.executable, "-X", "utf8", str(TRAIN), str(cfg), "--auto", "--device", dev],
                                stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
            results[cfg.name] = rc
            fh.write(f"===== [{time.strftime('%H:%M:%S')}] {cfg.name} kết thúc, mã thoát {rc}\n")
            fh.flush()


def main(argv: list[str] | None = None) -> int:
    p = get_paths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queue", action="append", default=[], help="<gpu>:<cfg1>,<cfg2>,... (lặp lại cho mỗi GPU)")
    ap.add_argument("--restore", action="store_true", help="copy run của version trước (dưới kaggle_input) trước khi chạy")
    ap.add_argument("--restore-only", action="store_true")
    ap.add_argument("--restore-from", type=Path, default=None, help="mặc định: kaggle_input trong configs/paths.yaml")
    ap.add_argument("--log-dir", type=Path, default=None, help="mặc định: <drive>/../logs")
    ap.add_argument("--poll", type=float, default=300, help="giây giữa hai lần in log")
    ap.add_argument("--tail", type=int, default=12)
    ap.add_argument("--allow-shared-device", action="store_true", help=argparse.SUPPRESS)  # chỉ để test trên CPU
    args = ap.parse_args(argv)

    runs = p["drive"] / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    if args.restore or args.restore_only:
        src = args.restore_from or p.get("kaggle_input")
        got = restore_runs(src, runs)
        print(f"[restore] đã copy {len(got)} run từ {src}" if src else "[restore] không có nơi tìm run cũ")
        if args.restore_only:
            return 0
    if not args.queue:
        raise SystemExit("[LỖI] Cần ít nhất một --queue")

    queues = [parse_queue(q) for q in args.queue]
    devs = [d for d, _ in queues]
    if len(set(devs)) != len(devs) and not args.allow_shared_device:
        raise SystemExit(f"[LỖI] Hai hàng đợi cùng một device {devs}: sẽ tranh nhau GPU")
    # Chuẩn bị dataset MỘT LẦN trước khi khởi động các hàng đợi: nếu để mỗi hàng đợi tự chuẩn bị, hai tiến
    # trình cùng copy/giải nén vào một thư mục sẽ giẫm lên nhau (đã gặp khi giả lập).
    from train import prepare_dataset
    exps = [yaml.safe_load(c.read_text(encoding="utf-8")) for _, cfgs in queues for c in cfgs]
    for data, yf in sorted({(e["data"], e.get("data_yaml", "data.yaml")) for e in exps}):
        prepare_dataset(data, p["drive"], p["work"], p.get("kaggle_input"), yf)

    log_dir = args.log_dir or p["drive"].parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, int] = {}
    threads = []
    for i, (dev, cfgs) in enumerate(queues):
        log = log_dir / f"queue{i}_device{dev}.log"
        print(f"Hàng đợi device {dev}: {', '.join(c.stem for c in cfgs)}  -> log {log}")
        t = threading.Thread(target=run_queue, args=(dev, cfgs, log, results), daemon=True)
        t.start()
        threads.append((dev, t, log))

    t0 = time.time()
    while any(t.is_alive() for _, t, _ in threads):
        for _, t, _ in threads:
            t.join(timeout=args.poll / max(1, len(threads)))
        print(f"\n----- {time.strftime('%H:%M:%S')} (đã chạy {(time.time() - t0) / 60:.0f} phút) -----")
        for dev, t, log in threads:
            print(f"[device {dev}] {'đang chạy' if t.is_alive() else 'xong'}")
            for ln in last_lines(log, args.tail):
                print("   ", ln[:200])
        sys.stdout.flush()

    print("\nKết quả:")
    for name, rc in results.items():
        print(f"  {name}: {'OK' if rc == 0 else f'LỖI (mã {rc}) - xem log'}")
    return 0 if all(rc == 0 for rc in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
