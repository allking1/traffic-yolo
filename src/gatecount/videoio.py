"""Đọc thông tin video bằng OpenCV."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import cv2


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frames: int
    duration_s: float
    fourcc: str

    def as_dict(self) -> dict:
        return asdict(self)


def probe(path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join(chr((code >> 8 * i) & 0xFF) for i in range(4))
    cap.release()
    return VideoInfo(str(path), w, h, fps, n, n / fps if fps else 0.0, fourcc)
