"""ROI cổng trường: đọc đa giác từ configs/roi/gate.yaml, tạo mask, tô đen phần ngoài ROI.

Dùng chung cho mọi bước (trích frame gán nhãn, build dataset, suy luận), để vùng tô đen luôn
giống hệt nhau. Nếu lúc train và lúc suy luận tô khác nhau, mô hình sẽ gặp ảnh khác phân phối.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from gatecount.paths import REPO

DEFAULT_CFG = REPO / "configs" / "roi" / "gate.yaml"


@dataclass
class Roi:
    setup: str
    polygon: np.ndarray        # (N, 2) float, tọa độ theo frame_size của config
    frame_size: tuple[int, int]  # (w, h) mà polygon được vẽ trên đó

    def scaled(self, w: int, h: int) -> np.ndarray:
        """Đa giác co giãn về kích thước (w, h), kiểu int32 cho OpenCV."""
        sx, sy = w / self.frame_size[0], h / self.frame_size[1]
        return np.round(self.polygon * [sx, sy]).astype(np.int32)

    def polygon_in_frame(self, w: int, h: int, H: np.ndarray | None = None) -> np.ndarray:
        """Đa giác ROI trên một frame (w, h). H: phép biến đổi frame -> tham chiếu (từ stabilize.py);
        None = frame trùng khung với tham chiếu. Trả về int32 cho OpenCV."""
        if H is None:
            return self.scaled(w, h)
        sx, sy = w / self.frame_size[0], h / self.frame_size[1]
        ref = (self.polygon * [sx, sy]).reshape(-1, 1, 2)
        return np.round(cv2.perspectiveTransform(ref, np.linalg.inv(H)).reshape(-1, 2)).astype(np.int32)

    def mask(self, w: int, h: int, H: np.ndarray | None = None) -> np.ndarray:
        """Mask uint8 (h, w): 255 trong ROI, 0 ngoài ROI. Có H thì ROI được dời theo chuyển động camera."""
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [self.polygon_in_frame(w, h, H)], 255)
        return m

    def apply(self, img: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        """Trả về bản sao của ảnh với phần ngoài ROI tô đen."""
        h, w = img.shape[:2]
        m = self.mask(w, h) if mask is None else mask
        out = img.copy()
        out[m == 0] = 0
        return out

    def area_fraction(self) -> float:
        w, h = self.frame_size
        return float(self.mask(w, h).mean() / 255.0)


def load_cfg(path: str | Path = DEFAULT_CFG) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def roi_for_setup(setup: str, cfg: dict | None = None) -> Roi:
    cfg = cfg or load_cfg()
    if setup not in cfg["setups"]:
        raise KeyError(f"Setup ROI '{setup}' không có trong configs/roi/gate.yaml (mục setups).")
    poly = np.asarray(cfg["setups"][setup]["polygon"], dtype=np.float64)
    if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3:
        raise ValueError(f"Đa giác của setup '{setup}' phải là danh sách ít nhất 3 điểm [x, y].")
    return Roi(setup, poly, tuple(cfg["frame_size"]))


def roi_for_video(video: str | Path, cfg: dict | None = None, registry=None) -> Roi:
    """Tìm ROI theo tên file video (qua configs/videos.yaml). Báo lỗi rõ nếu chưa khai báo."""
    from gatecount.videos import video_entry
    return roi_for_setup(video_entry(video, registry).roi_setup, cfg)


def draw_overlay(img: np.ndarray, roi: Roi, alpha: float = 0.55, H: np.ndarray | None = None) -> np.ndarray:
    """Làm tối phần ngoài ROI (không tô đen hẳn) và vẽ viền ROI. Dùng để duyệt bằng mắt."""
    h, w = img.shape[:2]
    m = roi.mask(w, h, H)
    out = img.copy()
    out[m == 0] = (out[m == 0] * (1 - alpha)).astype(np.uint8)
    cv2.polylines(out, [roi.polygon_in_frame(w, h, H)], True, (0, 255, 255), max(2, w // 640), cv2.LINE_AA)
    return out


def reference_path(setup: str, cfg: dict | None = None):
    """Đường dẫn ảnh tham chiếu của setup (configs/roi/<file>)."""
    cfg = cfg or load_cfg()
    ref = cfg["setups"][setup].get("reference")
    if not ref:
        raise KeyError(f"Setup '{setup}' chưa khai báo reference trong configs/roi/gate.yaml")
    return DEFAULT_CFG.parent / ref["image"]


def make_stabilizer(setup: str, cfg: dict | None = None, margin_px: int = 15):
    """Stabilizer cho một setup: keypoint chỉ lấy ở NGOÀI ROI (nền tĩnh), chừa thêm một dải margin_px."""
    from gatecount.stabilize import Stabilizer
    cfg = cfg or load_cfg()
    p = reference_path(setup, cfg)
    ref = cv2.imread(str(p))
    if ref is None:
        raise FileNotFoundError(f"Không đọc được ảnh tham chiếu: {p}")
    r = roi_for_setup(setup, cfg)
    h, w = ref.shape[:2]
    inside = cv2.dilate(r.mask(w, h), np.ones((2 * margin_px + 1,) * 2, np.uint8))
    return Stabilizer(ref, cv2.bitwise_not(inside))
