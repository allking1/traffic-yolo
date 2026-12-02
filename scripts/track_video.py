"""Chạy detect + ByteTrack trên video, xuất video có vẽ box/ID và file CSV các track.

Ví dụ (model COCO, 20 giây đầu video 1):
  python scripts/track_video.py --weights yolo11s.pt --video "video/video 1.mp4" \
      --duration 20 --classes 0 1 2 3 5 7 --out work/track/coco_v1

Tham số chính:
  --stride  : xử lý 1 frame mỗi `stride` frame. Video 60 fps -> stride 2 vẫn còn 30 fps hiệu dụng.
              Stride lớn chạy nhanh hơn nhưng box nhảy xa hơn giữa 2 frame -> tracker dễ đổi ID.
  --conf/--iou : ngưỡng conf và ngưỡng IoU của NMS (xem CLAUDE.md mục 4).

Output được ghi ra thư mục tạm trên máy đang chạy rồi mới chép sang --out. Lý do: --out thường là
Google Drive (mount qua mạng); ghi video từng frame thẳng vào đó chậm và dễ hỏng file nếu bị ngắt.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import tempfile
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2

from gatecount.paths import get_paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = get_paths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="yolo11s.pt",
                    help="đường dẫn .pt, hoặc tên model chuẩn (yolo11s.pt) để ultralytics tự tải")
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="thư mục output")
    ap.add_argument("--start", type=float, default=0.0, help="giây bắt đầu")
    ap.add_argument("--duration", type=float, default=0.0, help="số giây xử lý (0 = tới hết)")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--classes", type=int, nargs="*", default=None)
    ap.add_argument("--tracker", default=str(p["repo"] / "configs" / "tracker" / "bytetrack.yaml"))
    ap.add_argument("--out-width", type=int, default=1280, help="chiều rộng video output")
    ap.add_argument("--device", default=None, help="'0' = GPU đầu tiên, 'cpu' = CPU, bỏ trống = tự chọn")
    args = ap.parse_args(argv)
    if args.stride < 1:
        ap.error("--stride phải >= 1")
    return args


def check_inputs(args: argparse.Namespace) -> None:
    """Kiểm tra đầu vào trước khi nạp model, để lỗi thiếu file báo rõ ràng."""
    if not args.video.is_file():
        raise SystemExit(f"[LỖI] Không thấy video: {args.video}\n"
                         "  -> Kiểm tra video đã nằm trong My Drive/DL-traffic/videos và Drive đã upload xong.")
    w = Path(args.weights)
    is_path = len(w.parts) > 1  # 'yolo11s.pt' (tên chuẩn) thì để ultralytics tự tải
    if is_path and not w.is_file():
        raise SystemExit(f"[LỖI] Không thấy trọng số: {w}\n"
                         "  -> Đã train xong chưa? best.pt nằm ở runs/<tên run>/weights/.")
    if not Path(args.tracker).is_file():
        raise SystemExit(f"[LỖI] Không thấy file cấu hình tracker: {args.tracker}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    check_inputs(args)

    cap = cv2.VideoCapture(str(args.video))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or w == 0 or h == 0 or fps <= 0:
        raise SystemExit(f"[LỖI] OpenCV không đọc được video (codec?): {args.video}")

    from ultralytics import YOLO  # import muộn: lỗi đầu vào báo ngay, không chờ nạp torch

    model = YOLO(args.weights)
    names = model.names
    f0 = int(args.start * fps)
    f1 = min(total, f0 + int(args.duration * fps)) if args.duration > 0 else total
    if f0 >= total:
        raise SystemExit(f"[LỖI] --start {args.start}s vượt quá độ dài video ({total / fps:.1f}s)")
    if f0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)

    scale = min(1.0, args.out_width / w)
    out_size = (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2)  # codec cần kích thước chẵn
    stem = args.video.stem.replace(" ", "_")
    print(f"Video: {args.video.name} {w}x{h} @ {fps:.2f} fps, xử lý frame {f0}..{f1} stride {args.stride}")
    print(f"Model: {args.weights}  lớp: {list(names.values())}")

    tmp_dir = Path(tempfile.mkdtemp(prefix="track_"))
    tmp_video = tmp_dir / f"{stem}_track.mp4"
    tmp_csv = tmp_dir / f"{stem}_tracks.csv"
    writer = cv2.VideoWriter(str(tmp_video), cv2.VideoWriter_fourcc(*"mp4v"), fps / args.stride, out_size)
    if not writer.isOpened():
        raise SystemExit("[LỖI] Không tạo được file video output (codec mp4v).")

    ids_seen: set[int] = set()
    n_proc, t0 = 0, time.time()
    with open(tmp_csv, "w", newline="", encoding="utf-8") as csv_f:
        wr = csv.writer(csv_f)
        wr.writerow(["frame", "t_sec", "track_id", "cls", "cls_name", "conf", "x1", "y1", "x2", "y2"])
        for fi in range(f0, f1):
            ok, frame = cap.read()
            if not ok:
                break
            if (fi - f0) % args.stride:
                continue
            r = model.track(frame, persist=True, tracker=args.tracker, conf=args.conf, iou=args.iou,
                            imgsz=args.imgsz, classes=args.classes, device=args.device, verbose=False)[0]
            b = r.boxes
            if b is not None and b.id is not None:
                for tid, c, cf, xyxy in zip(b.id.int().tolist(), b.cls.int().tolist(),
                                            b.conf.tolist(), b.xyxy.tolist()):
                    ids_seen.add(tid)
                    wr.writerow([fi, round(fi / fps, 3), tid, c, names[c], round(cf, 3),
                                 *[round(v, 1) for v in xyxy]])
            vis = r.plot(line_width=2, font_size=12)
            n_boxes = 0 if b is None else len(b)
            cv2.putText(vis, f"t={fi / fps:6.1f}s  boxes={n_boxes}  unique_ids={len(ids_seen)}",
                        (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
            writer.write(cv2.resize(vis, out_size))
            n_proc += 1
            if n_proc % 100 == 0:
                print(f"  frame {fi}/{f1}  {n_proc / max(1e-6, time.time() - t0):.1f} fps xử lý")
    cap.release()
    writer.release()

    args.out.mkdir(parents=True, exist_ok=True)
    for f in (tmp_video, tmp_csv):
        shutil.copy2(f, args.out / f.name)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    dt = max(1e-6, time.time() - t0)
    print(f"Xong {n_proc} frame trong {dt:.0f}s ({n_proc / dt:.1f} fps). "
          f"Số track ID khác nhau: {len(ids_seen)}.\nOutput: {args.out / tmp_video.name}")


if __name__ == "__main__":
    main()
