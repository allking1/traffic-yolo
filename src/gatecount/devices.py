"""Chọn thiết bị chạy model và gợi ý cấu hình cho từng loại máy.

Thứ tự ưu tiên khi chọn "Tự động":
  1. GPU NVIDIA (PyTorch CUDA)       — máy có card rời NVIDIA; exp06 chỉ vài ms/frame.
  2. GPU Apple (PyTorch MPS)         — MacBook chip M.
  3. GPU Intel (OpenVINO)            — laptop Intel có iGPU Arc/Iris (vd. Core Ultra). Model được export sang
                                       OpenVINO một lần rồi lưu ở work/ov/. Đo trên Core Ultra 5 125H: 32 ms/frame
                                       ở imgsz 960 so với 137 ms của PyTorch CPU (nhanh ~4,3 lần), mAP gần như
                                       không đổi (0,5202 so với 0,5207 trên test D3 góc cao).
  4. CPU (PyTorch)                   — luôn có, chậm nhất.
"""
from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from gatecount.paths import REPO

OV_ROOT = REPO / "work" / "ov"


@dataclass(frozen=True)
class DeviceOption:
    key: str          # cuda | mps | openvino | cpu
    label: str        # hiển thị trên giao diện
    backend: str      # torch | openvino
    device: str       # tham số device của ultralytics
    kind: str         # nvidia | apple | intel | cpu  (để gợi ý cấu hình)


@lru_cache(maxsize=1)
def detect_devices() -> tuple[DeviceOption, ...]:
    """Các thiết bị dùng được trên máy này, theo thứ tự ưu tiên (CPU luôn ở cuối)."""
    out = []
    try:
        import torch
        if torch.cuda.is_available():
            out.append(DeviceOption("cuda", f"GPU NVIDIA · {torch.cuda.get_device_name(0)}", "torch", "0", "nvidia"))
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            out.append(DeviceOption("mps", "GPU Apple (MPS)", "torch", "mps", "apple"))
    except Exception:  # noqa: BLE001
        pass
    try:
        import openvino as ov
        core = ov.Core()
        if "GPU" in core.available_devices:
            name = core.get_property("GPU", "FULL_DEVICE_NAME")
            out.append(DeviceOption("openvino", f"GPU Intel · {name} (OpenVINO)", "openvino", "intel:gpu", "intel"))
    except Exception:  # noqa: BLE001  chưa cài openvino hoặc không có iGPU
        pass
    out.append(DeviceOption("cpu", "CPU (chậm nhất)", "torch", "cpu", "cpu"))
    return tuple(out)


def resolve_device(key: str = "auto") -> DeviceOption:
    """'auto' -> thiết bị tốt nhất; key không có trên máy -> báo lỗi rõ."""
    devs = detect_devices()
    if key in (None, "", "auto"):
        return devs[0]
    for d in devs:
        if d.key == key:
            return d
    raise ValueError(f"Máy này không có thiết bị '{key}'. Có: {[d.key for d in devs]}")


def suggest(kind: str, video_fps: float) -> dict:
    """Cấu hình gợi ý để chạy mượt. Stride chọn sao cho fps hiệu dụng ~15 với GPU (video 30 fps -> 2,
    60 fps -> 4), thưa hơn với CPU. display_fps: số ảnh gửi lên trình duyệt mỗi giây."""
    fps = video_fps or 30.0
    if kind == "nvidia":
        return {"imgsz": 960, "stride": max(1, round(fps / 30)) if fps > 30 else 1, "display_fps": 15,
                "note": "GPU NVIDIA: theo kịp thời gian thực ở imgsz 960."}
    if kind in ("intel", "apple"):
        # đo trên Core Ultra 5 125H (OpenVINO iGPU): ~11 fps xử lý cả pipeline -> stride cho ~10 fps hiệu dụng
        return {"imgsz": 960, "stride": max(1, round(fps / 10)), "display_fps": 10,
                "note": "GPU tích hợp: ~11 fps xử lý ở imgsz 960; stride cho ~10 fps hiệu dụng để theo kịp thời gian thực."}
    return {"imgsz": 640, "stride": max(2, round(fps / 10)), "display_fps": 5,
            "note": "Chỉ CPU: không kịp thời gian thực. Dùng imgsz 640, stride thưa; xem video phát lại khi xong."}


def openvino_weights(weights: str | Path, imgsz: int, tag: str = "") -> str:
    """Export trọng số PyTorch sang OpenVINO (một lần, cache ở work/ov/<tag>_<imgsz>_<hash>/).
    Model OpenVINO có kích thước đầu vào cố định nên mỗi imgsz một bản."""
    from ultralytics import YOLO
    src = Path(weights)
    if src.is_file():
        st = src.stat()
        key = f"{src.resolve()}|{st.st_size}|{int(st.st_mtime)}"
    else:                                   # tên chuẩn (vd. yolov8s.pt): ultralytics tự tải
        key = str(weights)
    h = hashlib.md5(key.encode()).hexdigest()[:8]
    name = "".join(c if c.isalnum() else "_" for c in (tag or src.stem))
    d = OV_ROOT / f"{name}_{imgsz}_{h}"
    ov_dir = d / "model_openvino_model"
    if (ov_dir / "model.xml").is_file():
        return str(ov_dir)
    d.mkdir(parents=True, exist_ok=True)
    pt = d / "model.pt"                     # chép ra chỗ riêng: export ghi thư mục cạnh file .pt
    if not src.is_file():
        src = Path(YOLO(str(weights)).ckpt_path)   # tên chuẩn: để ultralytics tải về trước
    shutil.copy2(src, pt)
    out = YOLO(str(pt)).export(format="openvino", imgsz=imgsz, half=False, verbose=False)
    return str(Path(out))
