"""Bù chuyển động camera bằng đăng ký ảnh (image registration): ORB + homography + RANSAC.

Vì sao cần: camera ở các video cổng trường KHÔNG cố định (trôi dọc tới ~180 px, xem PLAN.md mục 4a).
ROI và vạch đếm được vẽ một lần trên một FRAME THAM CHIẾU của mỗi lần đặt máy (setup). Với mỗi frame khác,
ta tìm phép biến đổi H đưa tọa độ frame đó về tọa độ frame tham chiếu, rồi:
  - đưa ROI từ tham chiếu sang frame:  poly_frame = H^-1 · poly_ref  (để tô đen cho đúng chỗ)
  - đưa điểm neo của box sang tham chiếu: p_ref = H · p_frame        (để xét qua vạch cố định)

Cách tìm H:
  1. ORB: tìm các điểm góc đặc trưng (keypoint) kèm mô tả nhị phân trên cả 2 ảnh.
  2. Ghép cặp theo khoảng cách Hamming, giữ cặp "chắc chắn" theo ratio test của Lowe
     (cặp gần nhất phải tốt hơn hẳn cặp gần nhì).
  3. RANSAC: lặp lại việc chọn ngẫu nhiên 4 cặp, tính H, đếm số cặp khớp (inlier). Giữ H có nhiều inlier nhất.
     Người và xe đang di chuyển tạo ra cặp sai (outlier) nhưng chúng không đồng thuận với nhau, nên RANSAC loại được.
  Trên ảnh tham chiếu chỉ lấy keypoint NGOÀI ROI (nhà, trụ cổng, hàng rào, mái che, cầu thang sắt):
  đó là nền tĩnh. Bên trong ROI toàn người và xe di chuyển.

Vì sao homography (8 bậc tự do): camera xoay quanh chân máy (không dịch chuyển) thì ánh xạ giữa 2 ảnh đúng là
một homography, bất kể độ sâu của cảnh. Một phép tịnh tiến đơn giản sẽ không mô tả được phần méo phối cảnh khi máy ngả.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

WORK_W = 960          # tính ở nửa độ phân giải: đủ chi tiết, nhanh gấp ~4 lần
N_FEATURES = 5000
RATIO = 0.75          # ratio test của Lowe
RANSAC_PX = 3.0       # sai số tối đa (px, ở độ phân giải WORK_W) để một cặp được coi là inlier
MIN_INLIERS = 40      # ít hơn thì coi là khớp thất bại
MAX_SHIFT_FRAC = 0.35  # các góc ảnh dịch quá 35% chiều rộng thì coi là khớp sai


@dataclass
class Registration:
    H: np.ndarray | None   # 3x3, tọa độ frame (độ phân giải gốc) -> tọa độ tham chiếu; None nếu thất bại
    inliers: int
    matches: int
    shift: tuple[float, float]  # tâm ảnh dịch bao nhiêu px (gốc) khi đưa về tham chiếu
    ok: bool


def _gray_small(img: np.ndarray, work_w: int = WORK_W) -> tuple[np.ndarray, float]:
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    s = work_w / g.shape[1]
    return cv2.resize(g, (work_w, int(round(g.shape[0] * s))), interpolation=cv2.INTER_AREA), s


class Stabilizer:
    """Giữ keypoint của frame tham chiếu; `register(frame)` trả về H frame -> tham chiếu."""

    def __init__(self, ref_img: np.ndarray, static_mask: np.ndarray | None = None, work_w: int = WORK_W,
                 n_features: int = N_FEATURES):
        """ref_img: ảnh tham chiếu (BGR hoặc xám, độ phân giải bất kỳ).
        static_mask: uint8 cùng kích thước ref_img, 255 ở vùng nền tĩnh được phép lấy keypoint.
        work_w / n_features: độ phân giải tính ORB và số keypoint (nhỏ hơn = nhanh hơn, kém chính xác hơn)."""
        self.ref_shape = ref_img.shape[:2]
        self.work_w = work_w
        g, self.s_ref = _gray_small(ref_img, work_w)
        m = None
        if static_mask is not None:
            m = cv2.resize(static_mask, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
        self.orb = cv2.ORB_create(n_features)
        self.kp_ref, self.des_ref = self.orb.detectAndCompute(g, m)
        if self.des_ref is None or len(self.kp_ref) < MIN_INLIERS:
            raise ValueError("Ảnh tham chiếu có quá ít keypoint ở vùng nền tĩnh")
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def register(self, frame: np.ndarray) -> Registration:
        g, s = _gray_small(frame, self.work_w)
        kp, des = self.orb.detectAndCompute(g, None)
        fail = Registration(None, 0, 0, (0.0, 0.0), False)
        if des is None or len(kp) < MIN_INLIERS:
            return fail
        pairs = self.matcher.knnMatch(des, self.des_ref, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
        if len(good) < MIN_INLIERS:
            return Registration(None, 0, len(good), (0.0, 0.0), False)
        src = np.float32([kp[m.queryIdx].pt for m in good])
        dst = np.float32([self.kp_ref[m.trainIdx].pt for m in good])
        Hs, inl = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_PX)
        n_in = int(inl.sum()) if inl is not None else 0
        if Hs is None or n_in < MIN_INLIERS:
            return Registration(None, n_in, len(good), (0.0, 0.0), False)
        # đổi từ tọa độ ảnh nhỏ sang tọa độ gốc: H = S_ref^-1 · Hs · S_frame
        H = np.diag([1 / self.s_ref, 1 / self.s_ref, 1.0]) @ Hs @ np.diag([s, s, 1.0])
        h, w = frame.shape[:2]
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        moved = cv2.perspectiveTransform(corners, H).reshape(-1, 2) - corners.reshape(-1, 2)
        c = cv2.perspectiveTransform(np.float32([[[w / 2, h / 2]]]), H)[0, 0] - [w / 2, h / 2]
        ok = bool(np.abs(moved).max() < MAX_SHIFT_FRAC * w)
        return Registration(H if ok else None, n_in, len(good), (float(c[0]), float(c[1])), ok)


def transform_points(pts: np.ndarray, H: np.ndarray) -> np.ndarray:
    """pts (N, 2) -> (N, 2) qua phép biến đổi H."""
    return cv2.perspectiveTransform(np.asarray(pts, np.float64).reshape(-1, 1, 2), H).reshape(-1, 2)
