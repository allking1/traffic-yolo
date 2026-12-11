"""Đếm lượt qua vạch: lõi thuần (chỉ numpy), không phụ thuộc model hay giao diện.

Đầu vào mỗi frame: danh sách quan sát của các track đang thấy (ID, lớp, conf, box) do tracker trả về.
Đầu ra: các lượt qua vạch (VÀO / RA) đã được đếm.

KHÁI NIỆM
- Vạch: ĐOẠN THẲNG P1-P2 (không phải đường thẳng vô hạn) -> vật đi vòng qua đầu mút không bị đếm.
- Điểm neo A: tâm cạnh đáy box = điểm chân chạm đất. Vạch vẽ trên mặt đường nên so điểm chân với vạch
  mới đúng hình học (tâm box của người đứng ở góc cao lệch xa khỏi chân).
- Khoảng cách có dấu d = (P2-P1) x (A-P1) / |P2-P1| (px). d > 0: phía VÀO (mũi tên chỉ về phía này).
- Dải trễ ±m: |d| <= m nghĩa là "đang ở trên vạch, chưa rõ phía" (s = 0). Muốn được đếm, điểm neo phải đi
  hết qua cả dải -> dải trễ đóng vai một "vạch kép ảo" rộng 2m, chống đếm lặp khi box rung trên vạch.

MÁY TRẠNG THÁI (mỗi track, mỗi frame) — xem docs/demo_guide.md cho bảng 17 tình huống
  s = 0               -> không làm gì (giữ cand_n)
  side chưa có        -> side = s (PHÍA KHI SINH, không bao giờ được tính là một lượt)
  s == side           -> vẫn ở phía cũ: last_pt = A, cand_n = 0 (thò sang rồi rút lại = không qua)
  s != side           -> cand_n += 1; khi cand_n == c (số frame xác nhận):
                           đoạn last_pt -> điểm đầu tiên ở phía mới CẮT đoạn vạch -> tạo 1 lượt (side -> s)
                           không cắt (đi vòng qua đầu mút)                        -> chỉ đổi side, không đếm
                         side = s
  Lượt tạo ra khi track chưa sống đủ k frame -> trạng thái CHỜ; được đếm khi track đủ k frame,
  bị hủy nếu track kết thúc trước. Hai lượt chờ liên tiếp (VÀO rồi RA) triệt tiêu nhau.

Vì side lật sau mỗi lượt, các lượt của một track luôn XEN KẼ VÀO/RA/VÀO... -> box rung không thể sinh ra
hai lượt VÀO liền nhau. Quay đầu = 1 VÀO + 1 RA (ròng 0) và được gắn cờ `uturn`.

NGƯỜI LÁI / NGƯỜI ĐI BỘ (quy ước COCO: người lái là box person riêng)
  Ở mỗi frame, person "trên xe" nếu điểm neo nằm trong box motorbike/bicycle nới rộng `rider_expand`.
  Track person có > `rider_frac` số frame "trên xe" là người trên xe (rider), ngược lại là người đi bộ.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CLASSES = ("person", "bicycle", "motorbike")
VEHICLES = ("bicycle", "motorbike")
GROUPS = ("pedestrian", "rider", "bicycle", "motorbike")
GROUP_VI = {"pedestrian": "Người đi bộ", "rider": "Người trên xe", "bicycle": "Xe đạp", "motorbike": "Xe máy"}
IN, OUT = "in", "out"


def anchor_of(xyxy) -> np.ndarray:
    """Tâm cạnh đáy box (x1, y1, x2, y2) -> (x, y)."""
    x1, _, x2, y2 = (float(v) for v in xyxy)
    return np.array([(x1 + x2) / 2.0, y2])


@dataclass(frozen=True)
class Line:
    """Đoạn vạch P1-P2. Phía VÀO là phía pháp tuyến n = (-vy, vx) / |v| với v = P2 - P1."""
    p1: tuple[float, float]
    p2: tuple[float, float]

    def __post_init__(self):
        if np.hypot(self.p2[0] - self.p1[0], self.p2[1] - self.p1[1]) < 1e-6:
            raise ValueError("Vạch phải có 2 điểm khác nhau")

    @property
    def v(self) -> np.ndarray:
        return np.subtract(self.p2, self.p1).astype(float)

    @property
    def length(self) -> float:
        return float(np.hypot(*self.v))

    @property
    def normal(self) -> np.ndarray:
        """Vector đơn vị chỉ về phía VÀO."""
        vx, vy = self.v
        return np.array([-vy, vx]) / self.length

    def flipped(self) -> "Line":
        """Đảo chiều: đổi phía VÀO và RA."""
        return Line(self.p2, self.p1)

    def signed_dist(self, pt) -> float:
        a = np.asarray(pt, float) - np.asarray(self.p1, float)
        vx, vy = self.v
        return float((vx * a[1] - vy * a[0]) / self.length)

    def side(self, pt, margin: float) -> int:
        d = self.signed_dist(pt)
        return 1 if d > margin else (-1 if d < -margin else 0)

    def crossed_by(self, a, b) -> bool:
        """Đoạn a -> b có cắt ĐOẠN vạch không. Gọi khi a, b đã ở hai phía khác nhau của đường thẳng."""
        da, db = self.signed_dist(a), self.signed_dist(b)
        if da * db > 0 or da == db:
            return False
        u = da / (da - db)                     # vị trí giao điểm trên đoạn a -> b
        x = np.asarray(a, float) + u * (np.asarray(b, float) - np.asarray(a, float))
        t = float(np.dot(x - np.asarray(self.p1, float), self.v) / self.length ** 2)
        return 0.0 <= t <= 1.0                 # giao điểm nằm trong đoạn P1-P2

    def to_dict(self) -> dict:
        return {"p1": [float(v) for v in self.p1], "p2": [float(v) for v in self.p2]}

    @classmethod
    def from_dict(cls, d: dict) -> "Line":
        return cls(tuple(d["p1"]), tuple(d["p2"]))


@dataclass
class Obs:
    """Một quan sát của một track trong một frame (tọa độ frame gốc)."""
    tid: int
    cls: str          # một trong CLASSES
    conf: float
    xyxy: tuple[float, float, float, float]


@dataclass
class CrossEvent:
    tid: int
    direction: str           # IN | OUT
    frame: int               # frame (chỉ số video) của điểm đầu tiên ở phía mới
    t: float                 # giây trong video
    pt: tuple[float, float]  # điểm neo (hệ tọa độ của vạch) lúc qua
    status: str = "pending"  # pending | counted | cancelled
    group: str = ""          # nhóm lúc được đếm
    final_group: str = ""    # nhóm chốt khi track kết thúc
    uturn: bool = False      # track có cả VÀO và RA đã đếm

    def as_row(self) -> dict:
        return {"t_sec": round(self.t, 3), "frame": self.frame, "track_id": self.tid, "direction": self.direction,
                "group": self.group, "final_group": self.final_group or self.group, "uturn": int(self.uturn),
                "status": self.status, "x": round(self.pt[0], 1), "y": round(self.pt[1], 1)}


@dataclass
class TrackState:
    tid: int
    side: int | None = None          # phía đã xác nhận gần nhất
    birth_side: int | None = None
    last_pt: np.ndarray | None = None  # điểm neo cuối cùng ở phía `side`
    cand_n: float = 0                  # số frame (tính cả frame ở trong dải không làm reset) ở phía ngược
    cand_first: tuple | None = None  # (pt, frame, t) của frame đầu tiên ở phía ngược
    n_obs: float = 0                 # số bước đã thấy (có trọng số, xem LineCounter)
    n_person: int = 0
    on_vehicle_n: int = 0
    votes: dict = field(default_factory=lambda: {c: 0.0 for c in CLASSES})
    events: list = field(default_factory=list)
    last_seen: float = 0               # bước xử lý (không phải frame video) lần cuối thấy
    last_anchor: np.ndarray | None = None  # điểm neo gần nhất (hệ tọa độ frame) để vẽ
    finished: bool = False

    @property
    def cls(self) -> str:
        """Lớp bỏ phiếu theo cả track, trọng số = conf."""
        return max(CLASSES, key=lambda c: self.votes[c])

    def group(self, rider_frac: float) -> str:
        c = self.cls
        if c != "person":
            return c
        return "rider" if self.n_person and self.on_vehicle_n / self.n_person > rider_frac else "pedestrian"


def inside_expanded(pt, xyxy, expand: float) -> bool:
    x1, y1, x2, y2 = xyxy
    dx, dy = (x2 - x1) * expand, (y2 - y1) * expand
    return x1 - dx <= pt[0] <= x2 + dx and y1 - dy <= pt[1] <= y2 + dy


def transform_pt(pt, H) -> np.ndarray:
    if H is None:
        return np.asarray(pt, float)
    v = H @ np.array([pt[0], pt[1], 1.0])
    return v[:2] / v[2]


class LineCounter:
    """Đếm lượt qua một vạch. Gọi `update` mỗi frame đã xử lý, `finish` khi hết video.

    k: số frame tối thiểu một track phải sống để lượt của nó được đếm.
    confirm: số frame (c) điểm neo phải ở phía mới thì mới xác nhận qua vạch.
    margin: nửa bề rộng dải trễ (px, trong hệ tọa độ của vạch).
    lost_after: track không được thấy quá số bước xử lý này thì coi là kết thúc.

    Trọng số bước `w` (mặc định 1): k, confirm, lost_after đo bằng số bước xử lý ở stride HIỆN TẠI. Khi một lần
    chạy đổi stride giữa chừng (tạm dừng -> chạy tiếp), frame xử lý ở stride s_i được tính w = s_i / stride hiện
    tại bước, để k, c giữ đúng ý nghĩa thời gian trên cả video (vd. đoạn đầu stride 6, nay stride 2: mỗi frame
    đoạn đầu = 3 bước).
    """
    EPS = 1e-9   # cộng dồn trọng số thực (vd. 1/3) không làm lệch phép so sánh với k, confirm

    def __init__(self, line: Line, margin: float, k: int = 5, confirm: int = 2, lost_after: int = 61,
                 rider_expand: float = 0.15, rider_frac: float = 0.5):
        if k < 1 or confirm < 1:
            raise ValueError("k và confirm phải >= 1")
        self.line, self.margin, self.k, self.confirm = line, float(margin), int(k), int(confirm)
        self.lost_after, self.rider_expand, self.rider_frac = int(lost_after), rider_expand, rider_frac
        self.tracks: dict[int, TrackState] = {}
        self.active: set[int] = set()               # track chưa kết thúc
        self.events: list[CrossEvent] = []          # mọi lượt (kể cả chờ/hủy), theo thứ tự tạo
        self.counts = {g: {IN: 0, OUT: 0} for g in GROUPS}
        self.step = 0.0

    # ------------------------------------------------------------------ cập nhật
    def update(self, frame: int, t: float, obs: list[Obs], H: np.ndarray | None = None,
               w: float = 1.0) -> list[CrossEvent]:
        """Xử lý một frame. H: frame -> hệ tọa độ của vạch (bù rung); None = cùng hệ. w: trọng số bước (xem lớp).
        Trả về các lượt vừa được ĐẾM ở frame này (gồm lượt chờ vừa đủ k frame)."""
        self.step += w
        newly: list[CrossEvent] = []
        vehicles = [o.xyxy for o in obs if o.cls in VEHICLES]
        for o in obs:
            if o.cls not in CLASSES:
                continue
            st = self.tracks.get(o.tid)
            if st is None or st.finished:
                st = self.tracks[o.tid] = TrackState(o.tid)
                self.active.add(o.tid)
            st.n_obs += w
            st.last_seen = self.step
            st.votes[o.cls] += float(o.conf)
            a_frame = anchor_of(o.xyxy)
            st.last_anchor = a_frame
            if o.cls == "person":
                st.n_person += 1
                if any(inside_expanded(a_frame, v, self.rider_expand) for v in vehicles):
                    st.on_vehicle_n += 1
            self._step_track(st, transform_pt(a_frame, H), frame, t, w)
            newly += self._confirm_pending(st)
        self._expire()
        return newly

    def _step_track(self, st: TrackState, a: np.ndarray, frame: int, t: float, w: float = 1.0) -> None:
        s = self.line.side(a, self.margin)
        if s == 0:
            return
        if st.side is None:
            st.side = st.birth_side = s
            st.last_pt = a
            return
        if s == st.side:
            st.last_pt, st.cand_n, st.cand_first = a, 0, None
            return
        st.cand_n += w
        if st.cand_first is None:
            st.cand_first = (a, frame, t)
        if st.cand_n + self.EPS < self.confirm:
            return
        first_pt, f0, t0 = st.cand_first
        if self.line.crossed_by(st.last_pt, first_pt):
            ev = CrossEvent(st.tid, IN if s > 0 else OUT, f0, t0, (float(first_pt[0]), float(first_pt[1])))
            pend = [e for e in st.events if e.status == "pending"]
            if pend:                                  # VÀO rồi RA khi track còn non: nhiễu -> hủy cả hai
                for e in pend:
                    e.status = "cancelled"
                ev.status = "cancelled"
            st.events.append(ev)
            self.events.append(ev)
        st.side, st.last_pt, st.cand_n, st.cand_first = s, a, 0, None

    def _confirm_pending(self, st: TrackState) -> list[CrossEvent]:
        if st.n_obs + self.EPS < self.k:
            return []
        out = []
        for e in st.events:
            if e.status == "pending":
                e.status = "counted"
                e.group = st.group(self.rider_frac)
                self.counts[e.group][e.direction] += 1
                out.append(e)
        if out:
            self._mark_uturn(st)
        return out

    @staticmethod
    def _mark_uturn(st: TrackState) -> None:
        dirs = {e.direction for e in st.events if e.status == "counted"}
        if dirs == {IN, OUT}:
            for e in st.events:
                if e.status == "counted":
                    e.uturn = True

    def _expire(self) -> None:
        for tid in [t for t in self.active if self.step - self.tracks[t].last_seen > self.lost_after + self.EPS]:
            self._finalize(self.tracks[tid])

    def _finalize(self, st: TrackState) -> None:
        st.finished = True
        self.active.discard(st.tid)
        g = st.group(self.rider_frac)
        for e in st.events:
            if e.status == "pending":
                e.status = "cancelled"
            elif e.status == "counted":
                e.final_group = g

    def finish(self) -> None:
        """Hết video: kết thúc mọi track (hủy lượt còn chờ, chốt nhóm cuối)."""
        for tid in list(self.active):
            self._finalize(self.tracks[tid])

    # ------------------------------------------------------------------ truy vấn
    def counted_events(self) -> list[CrossEvent]:
        return [e for e in self.events if e.status == "counted"]

    def table(self) -> list[dict]:
        """Bảng Vào / Ra / Ròng theo nhóm."""
        rows = []
        for g in GROUPS:
            i, o = self.counts[g][IN], self.counts[g][OUT]
            rows.append({"group": g, "name": GROUP_VI[g], "in": i, "out": o, "net": i - o})
        return rows

    def n_uturn_tracks(self) -> int:
        """Số track có cả lượt VÀO và lượt RA đã đếm (quay đầu)."""
        return len({e.tid for e in self.counted_events() if e.uturn})

    def per_minute(self, bin_s: float = 60.0) -> list[dict]:
        """Số lượt đã đếm theo khung thời gian (theo thời điểm qua vạch)."""
        bins: dict[int, dict] = {}
        for e in self.counted_events():
            b = int(e.t // bin_s)
            row = bins.setdefault(b, {"t_start": b * bin_s, **{f"{g}_{d}": 0 for g in GROUPS for d in (IN, OUT)}})
            row[f"{e.group}_{e.direction}"] += 1
        return [bins[b] for b in sorted(bins)]
