"""So sánh output tracking (CSV từ track_video.py) của nhiều model trên cùng một video.

Không cần ground truth, nên đây là các chỉ số GIÁN TIẾP, chỉ dùng để so sánh tương đối giữa model:
- box/frame theo lớp: model nào thấy nhiều đối tượng hơn (nhưng nhiều hơn chưa chắc đúng hơn);
- số track, tỉ lệ track ngắn (< min_len frame): track ngắn nhiều = detect chập chờn / đổi ID;
- độ dài track trung vị, conf trung vị.
Ngoài ra vẽ box của từng model lên cùng một frame gốc để so sánh bằng mắt.

Dùng:
  python scripts/compare_tracks.py --video "video/video 3.MOV" \
      --csv exp01=path/video_3_tracks.csv coco=path/video_3_tracks.csv \
      --frames 1800 5400 9000 --out docs/figures/exp01_vs_coco_v3
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import pandas as pd

# COCO -> tên lớp chung để so sánh (person giữ nguyên, model fine-tune không có lớp này).
COCO2COMMON = {"motorcycle": "motorbike", "bus": "large_vehicle", "truck": "large_vehicle"}
COLORS = {"motorbike": (0, 165, 255), "car": (0, 200, 0), "large_vehicle": (255, 0, 255),
          "bicycle": (255, 128, 0), "person": (60, 60, 255)}


def load(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["cls_name"] = d["cls_name"].replace(COCO2COMMON)
    return d


def summarize(d: pd.DataFrame, min_len: int) -> pd.DataFrame:
    n_frames = d["frame"].nunique()
    tr = d.groupby("track_id").agg(cls=("cls_name", lambda s: s.mode()[0]), n=("frame", "size"))
    rows = []
    for c, g in d.groupby("cls_name"):
        t = tr[tr.cls == c]
        rows.append(dict(cls=c, box_per_frame=round(len(g) / n_frames, 2), tracks=len(t),
                         short_track_pct=round(100 * (t.n < min_len).mean(), 1) if len(t) else 0.0,
                         median_track_len=int(t.n.median()) if len(t) else 0,
                         median_conf=round(g["conf"].median(), 3)))
    return pd.DataFrame(rows).set_index("cls")


def draw(video: Path, frame_no: int, d: pd.DataFrame, title: str) -> "cv2.Mat":
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    ok, im = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Không đọc được frame {frame_no}")
    # CSV chỉ có các frame đã xử lý (theo stride): lấy frame gần nhất
    near = d.loc[(d.frame - frame_no).abs().idxmin(), "frame"] if len(d) else frame_no
    sub = d[d.frame == near]
    for r in sub.itertuples():
        col = COLORS.get(r.cls_name, (200, 200, 200))
        cv2.rectangle(im, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), col, 3)
    counts = sub.cls_name.value_counts().to_dict()
    cv2.rectangle(im, (0, 0), (im.shape[1], 70), (0, 0, 0), -1)
    cv2.putText(im, f"{title}  frame {near}  {counts}", (15, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                (255, 255, 255), 3)
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--csv", nargs="+", required=True, help="nhan=duong_dan.csv")
    ap.add_argument("--frames", type=int, nargs="*", default=[])
    ap.add_argument("--min-len", type=int, default=10, help="track ngắn hơn số frame (đã xử lý) này = track ngắn")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    data = {}
    for item in args.csv:
        label, path = item.split("=", 1)
        data[label] = load(Path(path))

    tables = []
    for label, d in data.items():
        s = summarize(d, args.min_len)
        s.columns = pd.MultiIndex.from_product([[label], s.columns])
        tables.append(s)
    table = pd.concat(tables, axis=1)
    print(table.to_string())
    (args.out / "summary.md").write_text(table.to_markdown(), encoding="utf-8")

    for f in args.frames:
        ims = [draw(args.video, f, d, label) for label, d in data.items()]
        both = cv2.vconcat([cv2.resize(i, (1280, 720)) for i in ims])
        cv2.imwrite(str(args.out / f"frame_{f}.jpg"), both, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"Đã ghi {args.out}")


if __name__ == "__main__":
    main()
