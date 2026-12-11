"""Cấu hình gợi ý cho từng video (configs/count_presets.yaml) và cấu hình người dùng tự lưu (work/demo/saved/).

Thứ tự ưu tiên khi chọn một video trên giao diện:
  1. cấu hình người dùng đã lưu cho video đó (nút "Lưu cấu hình"),
  2. cấu hình gợi ý trong configs/count_presets.yaml (do scripts/tune_line.py tìm ra),
  3. mặc định (không có vạch, k = 5, c = 2, m tự động).

k và c trong file gợi ý ghi theo GIÂY (k_sec, confirm_sec) chứ không theo frame: "5 frame" nghĩa là 0,5 s nếu xử lý
10 frame/giây nhưng chỉ 0,08 s nếu xử lý 60 frame/giây (máy GPU mạnh, stride 1). Đổi ra frame bằng frames_for()
theo fps của video và stride đang dùng, nên gợi ý đúng trên mọi máy.
Vạch và ROI ghi theo pixel gốc của frame ref_frame (frame dùng để vẽ, cũng là mốc bù rung), nên không cần ảnh
tham chiếu ROI (không có trong repo vì có học sinh) mà vẫn đặt đúng chỗ.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
PRESETS_PATH = REPO / "configs" / "count_presets.yaml"
SAVED_DIR = REPO / "work" / "demo" / "saved"


def frames_for(seconds: float, fps: float, stride: int, minimum: int = 1) -> int:
    """Số frame XỬ LÝ tương ứng `seconds` giây video (mỗi frame xử lý cách nhau stride / fps giây)."""
    return max(minimum, int(round(float(seconds) * float(fps) / max(1, int(stride)))))


def seconds_for(frames: int, fps: float, stride: int) -> float:
    return float(frames) * max(1, int(stride)) / float(fps or 30.0)


@dataclass
class Preset:
    video: str
    ref_frame: int = 0
    line: list | None = None            # [[x1, y1], [x2, y2]] pixel gốc của ref_frame; VÀO = bên phải P1 -> P2
    roi: list | None = None             # đa giác pixel gốc của ref_frame
    k_sec: float = 0.5
    confirm_sec: float = 0.2
    margin_px: float | None = None      # None = tự động (1% chiều cao)
    model: str | None = None
    inside: str = ""                    # phía VÀO là phía nào (mô tả)
    note: str = ""
    metrics: dict = field(default_factory=dict)

    def k_frames(self, fps: float, stride: int) -> int:
        return frames_for(self.k_sec, fps, stride)

    def confirm_frames(self, fps: float, stride: int) -> int:
        return frames_for(self.confirm_sec, fps, stride)


def load_presets(path: Path | None = None) -> dict[str, Preset]:
    path = PRESETS_PATH if path is None else path
    if not Path(path).is_file():
        return {}
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    out = {}
    for name, d in (data.get("videos") or {}).items():       # khóa viết thường: "video 3.MOV" = "video 3.mov"
        out[name.lower()] = Preset(video=name, **{k: v for k, v in d.items() if k in Preset.__dataclass_fields__})
    return out


def preset_for(video: str | Path, presets: dict[str, Preset] | None = None) -> Preset | None:
    """Gợi ý cho một video (so tên file, không phân biệt hoa thường; Windows cũng vậy)."""
    presets = load_presets() if presets is None else presets
    return presets.get(Path(video).name.lower())


# ---------------------------------------------------------------- cấu hình người dùng tự lưu
def saved_path(video: str | Path, root: Path | None = None) -> Path:
    root = SAVED_DIR if root is None else root
    name = "".join(c if c.isalnum() or c in "-_." else "_" for c in Path(video).name)
    return Path(root) / f"{name}.json"


def save_user(video: str | Path, values: dict, root: Path | None = None) -> Path:
    p = saved_path(video, root)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"video": Path(video).name, "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), **values}
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return p


def load_user(video: str | Path, root: Path | None = None) -> dict | None:
    p = saved_path(video, root)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
