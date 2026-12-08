"""Chọn đường dẫn theo môi trường (local Windows, Colab hay Kaggle).

Lý do: cùng một script phải chạy được ở cả ba nơi mà không sửa tay đường dẫn.
- Kaggle: có biến môi trường KAGGLE_KERNEL_RUN_TYPE (Kaggle tự đặt) hoặc thư mục /kaggle/working.
  Kiểm tra Kaggle TRƯỚC Colab.
- Colab: có thư mục /content.
- Biến GATECOUNT_ENV=local|colab|kaggle ép chọn khối (dùng để giả lập Kaggle khi test trên máy local).
- Biến môi trường GATECOUNT_<KEY> (ví dụ GATECOUNT_DRIVE, GATECOUNT_WORK) ghi đè giá trị trong
  configs/paths.yaml. Dùng cho test tự động hoặc khi Drive nằm ở chỗ khác.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
ENVS = ("local", "colab", "kaggle")


def is_kaggle() -> bool:
    return "KAGGLE_KERNEL_RUN_TYPE" in os.environ or Path("/kaggle/working").is_dir()


def is_colab() -> bool:
    return Path("/content").is_dir()


def current_env() -> str:
    forced = os.environ.get("GATECOUNT_ENV")
    if forced:
        if forced not in ENVS:
            raise ValueError(f"GATECOUNT_ENV={forced!r} không hợp lệ (chỉ {', '.join(ENVS)})")
        return forced
    if is_kaggle():
        return "kaggle"
    return "colab" if is_colab() else "local"


def get_paths() -> dict[str, Path | str | None]:
    cfg = yaml.safe_load((REPO / "configs" / "paths.yaml").read_text(encoding="utf-8"))
    env = current_env()
    out: dict[str, Path | str | None] = {}
    for k, v in cfg[env].items():
        v = os.environ.get(f"GATECOUNT_{k.upper()}", v)
        out[k] = Path(v) if v else None
    out["repo"] = REPO
    out["env"] = env
    return out
