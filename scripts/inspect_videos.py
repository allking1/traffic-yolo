"""Đo độ phân giải / fps / số frame của các video cổng trường và lưu 1 frame mẫu mỗi video.

Dùng:  python scripts/inspect_videos.py [--videos DIR] [--out docs/videos]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2

from gatecount.paths import get_paths
from gatecount.videoio import probe

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv"}


def main() -> None:
    p = get_paths()
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=Path, default=p["raw_videos"])
    ap.add_argument("--out", type=Path, default=p["repo"] / "docs" / "videos")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    infos = []
    for v in sorted(args.videos.iterdir()):
        if v.suffix.lower() not in VIDEO_EXT:
            continue
        info = probe(v)
        infos.append(info.as_dict())
        print(f"{v.name:15s} {info.width}x{info.height} @ {info.fps:.2f} fps, "
              f"{info.frames} frames, {info.duration_s:.1f}s, codec={info.fourcc}")
        cap = cv2.VideoCapture(str(v))
        cap.set(cv2.CAP_PROP_POS_FRAMES, info.frames // 2)  # frame giữa video
        ok, frame = cap.read()
        cap.release()
        if ok:
            scale = 1280 / max(frame.shape[:2])
            small = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
            cv2.imwrite(str(args.out / f"{v.stem.replace(' ', '_')}_mid.jpg"), small)
    (args.out / "videos.json").write_text(json.dumps(infos, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
