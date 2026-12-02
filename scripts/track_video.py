"""Chạy detect + ByteTrack trên video, xuất video có vẽ box/ID và file CSV các track.

Ví dụ (model COCO, 20 giây đầu video 1):
  python scripts/track_video.py --weights yolo11s.pt --video "video/video 1.mp4" \
      --duration 20 --classes 0 1 2 3 5 7 --out work/track/coco_v1

Tham số chính:
  --stride  : xử lý 1 frame mỗi `stride` frame. Video 60 fps -> stride 2 vẫn còn 30 fps hiệu dụng.
              Stride lớn chạy nhanh hơn nhưng box nhảy xa hơn giữa 2 frame -> tracker dễ đổi ID.
  --conf/--iou : ngưỡng conf và ngưỡng IoU của NMS (xem CLAUDE.md mục 4).
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
from ultralytics import YOLO

from gatecount.paths import get_paths


def main() -> None:
    p = get_paths()
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo11s.pt")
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
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    # Kiểm tra đầu vào trước, để lỗi thiếu file báo rõ ràng thay vì traceback khó hiểu.
    if not args.video.is_file():
        raise SystemExit(f"[LỖI] Không thấy video: {args.video}\n"
                         "  -> Kiểm tra video đã nằm trong My Drive/DL-traffic/videos và Drive đã upload xong.")
    w_path = Path(args.weights)
    if (w_path.suffix == ".pt" and len(w_path.parts) > 1) and not w_path.is_file():
        raise SystemExit(f"[LỖI] Không thấy trọng số: {w_path}\n"
                         "  -> Đã train xong chưa? best.pt nằm ở runs/<tên run>/weights/.")
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 0:
        raise SystemExit(f"[LỖI] OpenCV không đọc được video (codec?): {args.video}")
    args.out.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    names = model.names
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = int(args.start * fps)
    f1 = min(total, f0 + int(args.duration * fps)) if args.duration > 0 else total
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, args.out_width / w)
    out_size = (int(w * scale), int(h * scale))
    stem = args.video.stem.replace(" ", "_")
    writer = cv2.VideoWriter(str(args.out / f"{stem}_track.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps / args.stride, out_size)
    csv_f = open(args.out / f"{stem}_tracks.csv", "w", newline="", encoding="utf-8")
    wr = csv.writer(csv_f)
    wr.writerow(["frame", "t_sec", "track_id", "cls", "cls_name", "conf", "x1", "y1", "x2", "y2"])

    ids_seen: set[int] = set()
    n_proc, t0 = 0, time.time()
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
        writer.write(cv2.resize(vis, out_size) if scale < 1 else vis)
        n_proc += 1
        if n_proc % 50 == 0:
            print(f"  frame {fi}/{f1}  {n_proc / (time.time() - t0):.1f} fps xử lý")

    cap.release()
    writer.release()
    csv_f.close()
    dt = time.time() - t0
    print(f"Xong {n_proc} frame trong {dt:.0f}s ({n_proc / dt:.1f} fps). "
          f"Số track ID khác nhau: {len(ids_seen)}. Output: {args.out}")


if __name__ == "__main__":
    main()
