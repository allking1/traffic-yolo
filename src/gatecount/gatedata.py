"""Hàm thuần để dựng dataset cổng trường (gate_vN) từ bản export YOLO của Roboflow.

Vì sao cần bước này thay vì train thẳng bằng export của Roboflow:
- Roboflow xếp lớp theo **thứ tự chữ cái** (bicycle, motorbike, person), còn thứ tự chính thức của dự án là
  configs/data/gate_classes.yaml (person, bicycle, motorbike). Model chỉ biết chỉ số lớp, nên phải ánh xạ
  **theo tên**; nếu không, mọi metric theo lớp sẽ sai mà không có cảnh báo.
- Tên file bị Roboflow đổi (`.0s` -> `-0s`, thêm `_jpg.rf.<hash>`), nên phải đổi lại để ghép với manifest
  (video, giây, giờ quay thực tế).
- Tập của mỗi ảnh được tính lại từ configs/videos.yaml rồi đối chiếu với thư mục của Roboflow, để chắc chắn
  không có frame nào lọt sai tập (rò rỉ dữ liệu).
"""
from __future__ import annotations

import re

RF_DIR_TO_SPLIT = {"train": "train", "valid": "val", "val": "val", "test": "test"}

_RF_SUFFIX = re.compile(r"_(jpg|jpeg|png)\.rf\.[0-9a-f]+\.(jpg|jpeg|png)$", re.IGNORECASE)
_TIME_PART = re.compile(r"_t(\d+)-(\d+)s$")


def roboflow_to_manifest_name(name: str) -> str:
    """`v1_f000000_t000-0s_jpg.rf.<hash>.jpg` -> `v1_f000000_t000.0s.jpg`.

    Roboflow đổi mọi dấu `.` trong phần tên thành `-` (xem scripts/build_roboflow_zip.py), nên chỉ phần
    `_t<giây>-<thập phân>s` ở cuối được đổi lại thành dấu chấm.
    """
    m = _RF_SUFFIX.search(name)
    if not m:
        raise ValueError(f"Tên file không theo mẫu export của Roboflow: {name!r}")
    stem = name[: m.start()]
    ext = m.group(1).lower()
    stem = _TIME_PART.sub(lambda t: f"_t{t.group(1)}.{t.group(2)}s", stem)
    return f"{stem}.{ext}"


def video_id_of(name: str) -> str:
    """`v10_f000180_t003.0s.jpg` -> `v10` (không dùng name[:2]: v10 sẽ bị hiểu thành v1)."""
    return name.split("_", 1)[0]


def check_label_line(parts: list[str], nc: int) -> str | None:
    """Trả về mô tả lỗi, hoặc None nếu dòng nhãn hợp lệ (format YOLO: cls cx cy w h, chuẩn hóa 0..1)."""
    if len(parts) != 5:
        return f"cần 5 trường, có {len(parts)}"
    try:
        c = int(parts[0])
        x, y, w, h = map(float, parts[1:])
    except ValueError:
        return "không đọc được số"
    if not 0 <= c < nc:
        return f"chỉ số lớp {c} ngoài khoảng 0..{nc - 1}"
    if not (0 <= x <= 1 and 0 <= y <= 1):
        return "tâm box ngoài khoảng [0, 1]"
    if not (0 < w <= 1 and 0 < h <= 1):
        return "w/h phải trong (0, 1]"
    return None


def remap_label_lines(lines: list[str], src_names: list[str], dst_names: list[str]) -> list[str]:
    """Đổi chỉ số lớp từ thứ tự của nguồn sang thứ tự đích, **theo tên lớp**.

    Báo lỗi nếu nguồn có lớp không có trong đích (thà dừng còn hơn lặng lẽ bỏ box hay gán nhầm lớp),
    hoặc nếu dòng nhãn sai format.
    """
    unknown = [n for n in src_names if n not in dst_names]
    if unknown:
        raise ValueError(f"Lớp {unknown} có trong export nhưng không có trong bộ lớp chính thức {dst_names}")
    idx = {i: dst_names.index(n) for i, n in enumerate(src_names)}
    out = []
    for ln in lines:
        parts = ln.split()
        if not parts:
            continue
        err = check_label_line(parts, len(src_names))
        if err:
            raise ValueError(f"Dòng nhãn lỗi ({err}): {ln.strip()!r}")
        out.append(" ".join([str(idx[int(parts[0])]), *parts[1:]]))
    return out
