"""Registry video cổng trường (configs/videos.yaml): mã video, giờ quay, setup ROI."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import yaml

from gatecount.paths import REPO

DEFAULT_CFG = REPO / "configs" / "videos.yaml"


@dataclass
class VideoEntry:
    file: str
    id: str
    recorded_at: datetime
    roi_setup: str


def load_registry(path: str | Path = DEFAULT_CFG) -> dict[str, VideoEntry]:
    """Trả về dict tên-file-viết-thường -> VideoEntry."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    out: dict[str, VideoEntry] = {}
    ids: set[str] = set()
    for name, e in cfg["videos"].items():
        if e["id"] in ids:
            raise ValueError(f"Mã video '{e['id']}' bị trùng trong {path}")
        ids.add(e["id"])
        out[name.lower()] = VideoEntry(name, e["id"], datetime.fromisoformat(str(e["recorded_at"])), e["roi_setup"])
    return out


def video_entry(video: str | Path, registry: dict[str, VideoEntry] | None = None) -> VideoEntry:
    reg = registry if registry is not None else load_registry()
    name = Path(video).name
    if name.lower() not in reg:
        raise KeyError(f"Video '{name}' chưa được khai báo trong configs/videos.yaml. "
                       "Thêm một dòng (id, recorded_at, roi_setup) rồi chạy lại.")
    return reg[name.lower()]
