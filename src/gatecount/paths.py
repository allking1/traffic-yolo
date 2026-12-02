"""Chọn đường dẫn theo môi trường (local Windows hay Colab).

Lý do: cùng một script phải chạy được ở cả hai nơi mà không sửa tay đường dẫn.
Nhận diện Colab bằng sự tồn tại của thư mục /content.
"""
from __future__ import annotations

from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def is_colab() -> bool:
    return Path("/content").is_dir()


def get_paths() -> dict[str, Path | None]:
    cfg = yaml.safe_load((REPO / "configs" / "paths.yaml").read_text(encoding="utf-8"))
    env = cfg["colab" if is_colab() else "local"]
    out: dict[str, Path | None] = {k: (Path(v) if v else None) for k, v in env.items()}
    out["repo"] = REPO
    return out
