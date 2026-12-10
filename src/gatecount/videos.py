"""Registry video (configs/videos.yaml): mã video, giờ quay, setup ROI, bối cảnh, tập train/val/test."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

from gatecount.paths import REPO

DEFAULT_CFG = REPO / "configs" / "videos.yaml"
SPLITS = ("train", "val", "test")
SCENES = ("gate", "gatehigh", "lane", "basement")


@dataclass
class Segment:
    split: str
    start: float = 0.0         # giây trong video
    end: float | None = None   # None = tới hết video

    def contains(self, t: float) -> bool:
        return t >= self.start and (self.end is None or t < self.end)


@dataclass
class VideoEntry:
    file: str
    id: str
    recorded_at: datetime
    roi_setup: str
    segments: list[Segment] = field(default_factory=list)
    scene: str = "gate"        # bối cảnh, xem SCENES

    def segments_for(self, split: str) -> list[Segment]:
        return [s for s in self.segments if s.split == split]

    def split_at(self, t: float) -> str | None:
        """Tập của giây t trong video; None nếu t nằm trong vùng đệm (không thuộc tập nào)."""
        return next((s.split for s in self.segments if s.contains(t)), None)


def parse_split(value, name: str = "?") -> list[Segment]:
    """`split: train` -> cả video; `split: [[train, 0, 420], [val, 480, null]]` -> theo khối thời gian.
    Báo lỗi nếu tên tập sai hoặc các khối chồng nhau."""
    if value is None:
        return []
    raw = [[value, 0, None]] if isinstance(value, str) else value
    segs = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise ValueError(f"{name}: mỗi khối split phải là [tập, giây_đầu, giây_cuối], nhận {item!r}")
        sp, a, b = item
        if sp not in SPLITS:
            raise ValueError(f"{name}: tập '{sp}' không hợp lệ (chỉ {', '.join(SPLITS)})")
        a = float(a or 0)
        b = None if b is None else float(b)
        if b is not None and b <= a:
            raise ValueError(f"{name}: khối [{sp}, {a}, {b}] có giây_cuối <= giây_đầu")
        segs.append(Segment(sp, a, b))
    segs.sort(key=lambda s: s.start)
    for s1, s2 in zip(segs, segs[1:]):
        if s1.end is None or s1.end > s2.start:
            raise ValueError(f"{name}: khối {s1.split} và {s2.split} chồng nhau")
    return segs


def load_registry(path: str | Path = DEFAULT_CFG) -> dict[str, VideoEntry]:
    """Trả về dict tên-file-viết-thường -> VideoEntry."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    out: dict[str, VideoEntry] = {}
    ids: set[str] = set()
    for name, e in cfg["videos"].items():
        if e["id"] in ids:
            raise ValueError(f"Mã video '{e['id']}' bị trùng trong {path}")
        ids.add(e["id"])
        scene = e.get("scene", "gate")
        if scene not in SCENES:
            raise ValueError(f"{name}: scene '{scene}' không hợp lệ (chỉ {', '.join(SCENES)})")
        out[name.lower()] = VideoEntry(name, e["id"], datetime.fromisoformat(str(e["recorded_at"])), e["roi_setup"],
                                       parse_split(e.get("split"), name), scene)
    return out


def video_entry(video: str | Path, registry: dict[str, VideoEntry] | None = None) -> VideoEntry:
    reg = registry if registry is not None else load_registry()
    name = Path(video).name
    if name.lower() not in reg:
        raise KeyError(f"Video '{name}' chưa được khai báo trong configs/videos.yaml. "
                       "Thêm một dòng (id, recorded_at, roi_setup) rồi chạy lại.")
    return reg[name.lower()]
