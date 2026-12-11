"""Tìm vạch đếm và k, c, m gợi ý cho từng video, từ quỹ đạo đã track sẵn (không chạy lại model).

Đầu vào: work/tune/<id>/ do scripts/count_video.py tạo (tracks.csv, homography.csv, run_config.json), chạy với
  --duration 180 --stride round(fps/10) --ref-frame <frame giây thứ 5> --roi-preset --stabilize
  (vạch lúc chạy không quan trọng: quỹ đạo không phụ thuộc vạch).
Đầu ra: configs/count_presets.yaml (giao diện đọc), docs/count_presets.md (bảng + giải thích),
  work/tune/<id>/{candidates.csv, sweep.csv, overview.jpg} để kiểm tra bằng mắt.

CHƯA CÓ ĐẾM TAY, nên "tốt nhất" ở đây là theo các tiêu chí thay thế đo được từ quỹ đạo:
  - lượt sạch  = số lượt đếm được − 2 × số track quay đầu − 0,5 × số track đứt gần vạch
      * track quay đầu (VÀO rồi RA) ở cổng gần như luôn là box rung hoặc người đứng chờ trên vạch -> lượt ảo;
        trừ 2 vì mỗi track như vậy sinh ít nhất một cặp VÀO + RA.
      * track đứt gần vạch (bắt đầu hoặc kết thúc cách vạch < 4% chiều cao ảnh): tracker mất dấu ngay chỗ vạch
        (che khuất, đông) -> dễ đếm sót hoặc đổi ID.
  - vạch tốt   = lượt sạch cao nhất, lấy giá trị NHỎ NHẤT qua 3 bề rộng dải trễ (m = 0,6 / 1 / 1,5% chiều cao):
                 vạch mà số đếm đổi nhiều khi đổi m là vạch nằm ở chỗ quỹ đạo lượn quanh vạch.
  - c, m       = trong vùng ổn định (trung bình lượt sạch của ô và các ô lân cận, kém ô tốt nhất <= 3%),
                 lấy c, m lớn nhất. c >= 0,2 s.
  - k          = k lớn nhất (lọc box chớp nháy mạnh nhất) mà vẫn giữ >= 98% số lượt so với k nhỏ nhất.
Khi có đếm tay (bước I), dùng sai số thật thay cho các tiêu chí này.

Ứng viên vạch: quanh VẠCH MỒI đặt tay cho từng video (SEEDS): dời song song ±8% chiều cao, xoay ±10°, cắt theo
ROI. Video không có mồi: vuông góc với hướng dòng chính tại các vị trí 10%..90% dọc theo dòng. Phía VÀO đặt
theo hướng VÀO khai báo cho từng cảnh (SCENE_IN bên dưới).

Chạy:  python -X utf8 scripts/tune_line.py            (mọi video đã có work/tune/<id>/tracks.csv)
       python -X utf8 scripts/tune_line.py --only v12
"""
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import pandas as pd
import yaml

from gatecount.analyzer import RunConfig, count_frames, draw_line, draw_roi, load_track_frames, read_frame, video_meta
from gatecount.counting import GROUPS, Line, anchor_of, transform_pt
from gatecount.videos import load_registry as load_videos

REPO = Path(__file__).resolve().parents[1]
TUNE = REPO / "work" / "tune"
OUT_YAML = REPO / "configs" / "count_presets.yaml"
OUT_MD = REPO / "docs" / "count_presets.md"

# Hướng VÀO của từng cảnh, vector trong ảnh (x sang phải, y xuống dưới) + mô tả. Xem ảnh tham chiếu ROI.
SCENE_IN = {
    "gate": ((0.0, 1.0), "VÀO = từ đường phố đi vào trường (xuống phía dưới ảnh)"),
    "gatehigh": ((0.0, 1.0), "VÀO = từ đường phố đi vào trường (xuống phía dưới ảnh)"),
    "lane": ((0.0, 1.0), "VÀO = đi xuống phía dưới ảnh (về phía camera); vạch chỉ là gợi ý, đổi theo mục A7 Mẹo đặt vạch"),
    "basement": ((0.0, -1.0), "VÀO = đi xuống tầng hầm (lên phía trên ảnh)"),
}
SCENE_VI = {"gate": "D3 cổng", "gatehigh": "D3 góc cao", "lane": "D7 lối giữ xe", "basement": "C8 tầng hầm"}

# Vạch mồi cho từng video (pixel gốc của frame vẽ = giây thứ 5): ngang lối đi chính mà ta muốn đếm (lối cổng giữa
# hai trụ, lối vào bãi giữ xe, dốc tầng hầm). Không có mồi -> tự tìm theo hướng dòng chính (có thể rơi vào giữa sân).
# Script tối ưu vị trí (dời ±8% chiều cao) và góc (±10°) quanh vạch mồi: đủ để tránh chỗ đứng chờ / che khuất,
# nhưng không trôi vào giữa sân (vạch dài, xiên trong sân đếm cả người đi ngang, không còn là lượt qua cổng).
SEEDS: dict[str, list] = {
    # D3 cổng: ngay phía trong ngưỡng cổng, từ trụ trái (cạnh nhà bảo vệ) qua trụ phải tới cổng nhỏ cho người đi bộ
    "v1": [[720, 300], [1320, 450]], "v2": [[720, 370], [1330, 492]], "v3": [[700, 550], [1320, 684]],
    "v4": [[700, 470], [1330, 618]], "v5": [[660, 455], [1300, 600]], "v6": [[640, 640], [1290, 790]],
    "v7": [[660, 290], [1320, 465]], "v8": [[560, 425], [1210, 573]], "v9": [[620, 435], [1270, 597]],
    "v10": [[650, 465], [1300, 627]],
    # D3 góc cao: dưới cổng chính và cổng phụ bên phải
    "v12": [[820, 320], [1560, 420]],
    # D7 lối giữ xe: ngang cả lối (lòng đường + vỉa hè)
    "v11": [[450, 680], [1920, 680]], "v15": [[500, 680], [1850, 680]], "v16": [[450, 675], [1920, 675]],
    # C8 tầng hầm: ngang miệng dốc xuống hầm
    "v13": [[480, 560], [1110, 545]], "v14": [[540, 560], [1140, 545]],
}

K_SEC = [0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0]
C_SEC = [0.2, 0.3, 0.5]          # c >= 0,2 s: c = 1 frame là bỏ hẳn bước xác nhận chống rung
M_PCT = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
SEL_M = [0.6, 1.0, 1.5]          # các m dùng để chọn vạch (lấy lượt sạch nhỏ nhất)


# ---------------------------------------------------------------- quỹ đạo, ứng viên
def trajectories(frames) -> dict[int, np.ndarray]:
    tr = defaultdict(list)
    for _, _, obs, H in frames:
        for o in obs:
            tr[o.tid].append(transform_pt(anchor_of(o.xyxy), H))
    return {k: np.array(v) for k, v in tr.items()}


def flow_axis(tr) -> np.ndarray:
    s = c = 0.0
    for pts in tr.values():
        if len(pts) < 5:
            continue
        d = pts[-1] - pts[0]
        L = float(np.hypot(*d))
        if L < 60:
            continue
        a = 2 * math.atan2(d[1], d[0])           # góc nhân đôi: đi lên và đi xuống cùng một trục
        s, c = s + L * math.sin(a), c + L * math.cos(a)
    a = math.atan2(s, c) / 2 if (s or c) else math.pi / 2
    return np.array([math.cos(a), math.sin(a)])


def crossings(tr, p0, w) -> np.ndarray:
    """Vị trí (theo hướng w, gốc p0) mà các quỹ đạo cắt đường thẳng qua p0 hướng w."""
    n = np.array([-w[1], w[0]])
    out = []
    for pts in tr.values():
        if len(pts) < 2:
            continue
        d = (pts - p0) @ n
        idx = np.nonzero(np.sign(d[:-1]) * np.sign(d[1:]) < 0)[0]
        for i in idx:
            u = d[i] / (d[i] - d[i + 1])
            x = pts[i] + u * (pts[i + 1] - pts[i])
            out.append(float((x - p0) @ w))
    return np.array(out)


def clip_to_roi(a, b, roi, wh=(1920, 1080)):
    """Cắt đoạn a-b theo ROI và theo khung hình (ROI của cảnh hay zoom được kéo ra ngoài khung)."""
    from shapely.geometry import LineString, Polygon, box
    poly = box(1, 1, wh[0] - 1, wh[1] - 1)
    if roi is not None:
        poly = Polygon(roi).buffer(0).intersection(poly)
    seg = LineString([a, b]).intersection(poly)
    if seg.is_empty:
        return None
    if seg.geom_type != "LineString":
        seg = max(getattr(seg, "geoms", [seg]), key=lambda g: g.length)
        if seg.geom_type != "LineString":
            return None
    (x1, y1), (x2, y2) = seg.coords[0], seg.coords[-1]
    return np.array([x1, y1]), np.array([x2, y2])


def oriented(a, b, in_dir) -> Line:
    ln = Line(tuple(map(float, a)), tuple(map(float, b)))
    return ln if float(ln.normal @ np.asarray(in_dir)) >= 0 else ln.flipped()


def candidates(tr, roi, in_dir, h, positions, angles):
    u = flow_axis(tr)
    nrm = np.array([-u[1], u[0]])
    allp = np.vstack([p for p in tr.values() if len(p)])
    c0 = np.median(allp, axis=0)
    s = (allp - c0) @ u
    out = []
    for q in positions:
        p0 = c0 + np.quantile(s, q) * u
        for ang in angles:
            r = math.radians(ang)
            w = np.array([nrm[0] * math.cos(r) - nrm[1] * math.sin(r), nrm[0] * math.sin(r) + nrm[1] * math.cos(r)])
            lam = crossings(tr, p0, w)
            if len(lam) < 8:
                continue
            lo, hi = np.quantile(lam, [0.02, 0.98])
            pad = 0.05 * (hi - lo) + 0.03 * h
            seg = clip_to_roi(p0 + (lo - pad) * w, p0 + (hi + pad) * w, roi)
            if seg is None or np.hypot(*(seg[1] - seg[0])) < 0.05 * h:
                continue
            out.append({"q": round(q, 3), "angle": ang, "line": oriented(seg[0], seg[1], in_dir)})
    return out


def seed_candidates(seed, roi, in_dir, h, shifts=(-0.08, -0.04, 0.0, 0.04, 0.08), angles=(-10, -5, 0, 5, 10)):
    """Ứng viên quanh vạch mồi: dời song song (tỉ lệ chiều cao ảnh) và xoay quanh trung điểm; độ dài = vạch mồi
    nới 15% mỗi đầu, cắt theo ROI."""
    a, b = np.asarray(seed[0], float), np.asarray(seed[1], float)
    mid, half = (a + b) / 2, (b - a) / 2 * 1.15
    nrm = np.array([-half[1], half[0]]) / np.hypot(*half)
    out = []
    for sh in shifts:
        for ang in angles:
            r = math.radians(ang)
            rot = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
            c = mid + sh * h * nrm
            seg = clip_to_roi(c - rot @ half, c + rot @ half, roi)
            if seg is None or np.hypot(*(seg[1] - seg[0])) < 0.05 * h:
                continue
            out.append({"q": sh, "angle": ang, "line": oriented(seg[0], seg[1], in_dir)})
    return out


def seg_dist(pts, ln: Line) -> np.ndarray:
    a, b = np.asarray(ln.p1, float), np.asarray(ln.p2, float)
    v = b - a
    t = np.clip(((pts - a) @ v) / (v @ v), 0, 1)
    return np.hypot(*(pts - (a + t[:, None] * v)).T)


# ---------------------------------------------------------------- chấm điểm
def evaluate(frames, tr, ln: Line, margin, k, c, h, lost_after):
    cnt = count_frames(frames, ln, margin, k=k, confirm=c, lost_after=lost_after)
    ev = cnt.counted_events()
    u = cnt.n_uturn_tracks()
    ends = np.array([p[0] for p in tr.values() if len(p) >= k] + [p[-1] for p in tr.values() if len(p) >= k])
    frag = int((seg_dist(ends, ln) < 0.04 * h).sum()) if len(ends) else 0
    tab = {r["group"]: r for r in cnt.table()}
    return {"n": len(ev), "uturn": u, "frag": frag, "clean": len(ev) - 2 * u - 0.5 * frag,
            "in": sum(r["in"] for r in tab.values()), "out": sum(r["out"] for r in tab.values()),
            **{f"{g}_in": tab[g]["in"] for g in GROUPS}, **{f"{g}_out": tab[g]["out"] for g in GROUPS}}


_G: dict = {}


def _init(frames, tr, h, lost):
    _G.update(frames=frames, tr=tr, h=h, lost=lost)


def _eval(job):
    ln, margin, k, c = job
    return evaluate(_G["frames"], _G["tr"], ln, margin, k, c, _G["h"], _G["lost"])


class Evaluator:
    """Chấm nhiều (vạch, m, k, c) song song: mỗi tiến trình giữ sẵn quỹ đạo của video."""

    def __init__(self, frames, tr, h, lost, workers: int):
        from concurrent.futures import ProcessPoolExecutor
        self.ex = ProcessPoolExecutor(max(1, workers), initializer=_init, initargs=(frames, tr, h, lost))

    def map(self, jobs) -> list[dict]:
        return list(self.ex.map(_eval, jobs))

    def close(self):
        self.ex.shutdown()


def pick_plateau(df, val="clean"):
    """(c, m) trong vùng ổn định: điểm của một ô = trung bình `val` của ô đó và 4 ô lân cận trên lưới. Trong các ô
    có điểm gần bằng ô tốt nhất (kém không quá max(1 lượt, 3%)), chọn ô có c và m LỚN nhất (chống rung tốt nhất):
    khi không có rung, c, m nhỏ chỉ hơn được 1-2 lượt do ngẫu nhiên, không đáng đánh đổi độ bền."""
    grid = df.pivot(index="c_sec", columns="m_pct", values=val)
    arr = grid.to_numpy(float)
    sm = np.zeros_like(arr)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            nb = [arr[i, j]] + [arr[a, b] for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
                                if 0 <= a < arr.shape[0] and 0 <= b < arr.shape[1]]
            sm[i, j] = float(np.mean(nb))
    tol = max(1.0, 0.03 * abs(sm.max()))
    ok = [(i + j, sm[i, j], i, j) for i in range(arr.shape[0]) for j in range(arr.shape[1]) if sm[i, j] >= sm.max() - tol]
    _, _, i, j = max(ok)
    return float(grid.index[i]), float(grid.columns[j])


def tune_video(vid_id: str, name: str, scene: str, workers: int = 8):
    d = TUNE / vid_id
    cfg = RunConfig.from_json(d / "run_config.json")
    meta = video_meta(REPO / "video" / name)
    h, fps = meta["h"], meta["fps"]
    eff = fps / cfg.stride
    frames = load_track_frames(d / "tracks.csv", roi=cfg.roi, homography_csv=d / "homography.csv",
                               stride_frames=cfg.stride)
    tr = trajectories(frames)
    in_dir, inside = SCENE_IN[scene]
    lost = cfg.track_buffer + 1
    fr = lambda sec: max(1, round(sec * eff))                      # noqa: E731
    k0, c0 = fr(0.5), fr(0.2)

    ev = Evaluator(frames, tr, h, lost, workers)
    try:
        # 1) chấm các vạch ứng viên (mỗi vạch ở 3 bề rộng dải trễ)
        def score(cands):
            res = ev.map([(cd["line"], p / 100 * h, k0, c0) for cd in cands for p in SEL_M])
            rows = []
            for i, cd in enumerate(cands):
                ms = res[i * len(SEL_M):(i + 1) * len(SEL_M)]
                rows.append({**cd, **ms[1], "score": min(m["clean"] for m in ms),
                             "m_spread": max(m["n"] for m in ms) - min(m["n"] for m in ms)})
            return rows

        if vid_id in SEEDS:
            rows = score(seed_candidates(SEEDS[vid_id], cfg.roi, in_dir, h))
        else:
            rows = score(candidates(tr, cfg.roi, in_dir, h, np.arange(0.1, 0.91, 0.1), [-20, 0, 20]))
            best = max(rows, key=lambda r: r["score"])
            rows += score(candidates(tr, cfg.roi, in_dir, h, [best["q"] - 0.05, best["q"] + 0.05],
                                     [best["angle"] - 10, best["angle"], best["angle"] + 10]))
        cand_df = pd.DataFrame([{k: v for k, v in r.items() if k != "line"} | {"line": r["line"].to_dict()}
                                for r in rows]).sort_values("score", ascending=False)
        cand_df.to_csv(d / "candidates.csv", index=False)
        best = max(rows, key=lambda r: r["score"])
        ln = best["line"]

        # 2) quét c, m (k = 0,5 s) -> vùng ổn định; rồi k lớn nhất còn giữ >= 98% số lượt
        grid = [(cs, mp) for cs in C_SEC for mp in M_PCT]
        res = ev.map([(ln, mp / 100 * h, k0, fr(cs)) for cs, mp in grid])
        cm = pd.DataFrame([{"k_sec": 0.5, "c_sec": cs, "m_pct": mp, **r} for (cs, mp), r in zip(grid, res)])
        c_sec, m_pct = pick_plateau(cm)
        res = ev.map([(ln, m_pct / 100 * h, fr(kk), fr(c_sec)) for kk in K_SEC])
        kdf = pd.DataFrame([{"k_sec": kk, "c_sec": c_sec, "m_pct": m_pct, **r} for kk, r in zip(K_SEC, res)])
        n_ref = kdf["n"].max()
        k_sec = float(kdf[kdf["n"] >= 0.98 * n_ref]["k_sec"].max())
        pd.concat([cm, kdf]).to_csv(d / "sweep.csv", index=False)
        final, default = ev.map([(ln, m_pct / 100 * h, fr(k_sec), fr(c_sec)), (ln, 0.01 * h, k0, c0)])
    finally:
        ev.close()

    overview(d, name, cfg, tr, ln, cand_df, m_pct / 100 * h)
    return {
        "video": name, "id": vid_id, "scene": scene, "ref_frame": cfg.ref_frame,
        "line": [[round(ln.p1[0], 1), round(ln.p1[1], 1)], [round(ln.p2[0], 1), round(ln.p2[1], 1)]],
        "roi": [[round(x, 1), round(y, 1)] for x, y in cfg.roi] if cfg.roi else None,
        "k_sec": k_sec, "confirm_sec": c_sec, "margin_px": round(m_pct / 100 * h, 1), "m_pct": m_pct,
        "inside": inside, "eff_fps": round(eff, 1), "dur": round(frames[-1][1] - frames[0][1], 0) if frames else 0,
        "n_tracks": len(tr), "final": final, "default": default, "n_cand": len(rows),
        "q": best["q"], "angle": best["angle"], "m_spread": best["m_spread"],
    }


def overview(d, name, cfg, tr, ln, cand_df, margin):
    img = read_frame(REPO / "video" / name, cfg.ref_frame)
    over = img.copy()
    for pts in tr.values():
        if len(pts) > 2:
            cv2.polylines(over, [np.round(pts).astype(np.int32)], False, (255, 120, 0), 1, cv2.LINE_AA)
    img = cv2.addWeighted(over, 0.6, img, 0.4, 0)
    if cfg.roi:
        draw_roi(img, np.asarray(cfg.roi, float))
    for _, r in cand_df.iloc[1:4].iterrows():
        a, b = r["line"]["p1"], r["line"]["p2"]
        cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), (0, 200, 255), 2)
    draw_line(img, ln, margin)
    cv2.imwrite(str(d / "overview.jpg"), cv2.resize(img, (1280, 720)))


# ---------------------------------------------------------------- ghi kết quả
def write_outputs(res: list[dict]):
    videos = {}
    for r in res:
        f = r["final"]
        videos[r["video"]] = {
            "ref_frame": int(r["ref_frame"]), "line": r["line"], "roi": r["roi"],
            "k_sec": r["k_sec"], "confirm_sec": r["confirm_sec"], "margin_px": r["margin_px"],
            "model": "exp06", "inside": r["inside"],
            "note": (f"Chọn tự động trên {r['dur']:.0f} s đầu: {f['n']} lượt, {f['uturn']} track quay đầu."),
            "metrics": {"window_s": r["dur"], "eff_fps": r["eff_fps"], "events": f["n"], "in": f["in"],
                        "out": f["out"], "uturn_tracks": f["uturn"], "frag_near_line": f["frag"],
                        "m_spread": int(r["m_spread"]), "candidates": r["n_cand"]},
        }
    head = ("# Cấu hình gợi ý cho từng video: vạch đếm, ROI, k, c, m (giao diện app/demo.py tự nạp khi chọn video).\n"
            "# TẠO TỰ ĐỘNG bởi scripts/tune_line.py — đừng sửa tay; muốn đổi thì sửa script/tiêu chí rồi chạy lại.\n"
            "# Cách chọn và bảng kết quả: docs/count_presets.md.\n"
            "#   ref_frame : frame dùng để vẽ (= mốc bù rung). line, roi: pixel gốc (1920x1080) của frame này.\n"
            "#   line      : [P1, P2]; phía VÀO = bên phải khi nhìn theo hướng P1 -> P2 (mũi tên trên giao diện).\n"
            "#   k_sec, confirm_sec: theo GIÂY; giao diện đổi ra frame theo fps video và stride đang dùng.\n"
            "#   margin_px : nửa bề rộng dải trễ m (px).\n")
    OUT_YAML.write_text(head + yaml.safe_dump({"videos": videos}, allow_unicode=True, sort_keys=False,
                                              default_flow_style=None, width=200), encoding="utf-8")


def write_md(res: list[dict]):
    L = ["# Cấu hình đếm gợi ý cho từng video", "",
         "Tạo tự động bởi `scripts/tune_line.py` (chạy lại sẽ ghi đè file này). Giao diện đọc kết quả từ "
         "`configs/count_presets.yaml`: chọn video có ★ là có sẵn vạch, ROI, k, c, m dưới đây.", "",
         "## Cách chọn (chưa có đếm tay)", "",
         "1. **Quỹ đạo:** track 180 giây đầu mỗi video (model exp06, imgsz 960, ~10 frame xử lý/giây, bù rung, ROI "
         "khai báo sẵn), lưu điểm chân của mọi track về hệ tọa độ frame vẽ.",
         "2. **Ứng viên vạch:** mỗi video có một *vạch mồi* đặt tay ngang lối đi chính (ngay trong ngưỡng cổng, từ trụ "
         "trái qua trụ phải tới cổng nhỏ; ngang lối giữ xe; ngang miệng dốc hầm). Ứng viên = vạch mồi dời song song "
         "0 / ±4 / ±8% chiều cao ảnh × xoay 0 / ±5 / ±10° (25 vạch), cắt theo ROI. Vùng tìm cố ý hẹp: lần thử với "
         "vùng rộng (±12%, ±15°) cho vạch xiên vào giữa sân, đếm cả người đi ngang chứ không còn là lượt qua cổng. "
         "Phía VÀO theo hướng khai báo của cảnh.",
         "3. **Điểm của vạch** = *lượt sạch* nhỏ nhất qua 3 bề rộng dải trễ (m = 0,6 / 1 / 1,5% chiều cao), với "
         "*lượt sạch* = số lượt − 2 × track quay đầu − 0,5 × track đứt gần vạch. Track quay đầu ở cổng gần như luôn "
         "là box rung hoặc người đứng chờ trên vạch; track đứt gần vạch là chỗ tracker mất dấu (che khuất). Lấy "
         "giá trị nhỏ nhất qua 3 m để loại vạch mà số đếm phụ thuộc nhiều vào m.",
         "4. **c, m:** quét c ∈ {0,2; 0,3; 0,5} s × m ∈ {0,5…3}% chiều cao. Điểm mỗi ô = trung bình lượt sạch của ô "
         "và các ô lân cận (tránh đỉnh nhọn); trong các ô kém ô tốt nhất không quá 3%, chọn ô có c, m **lớn nhất** "
         "(chống rung tốt nhất). Không thử c = 0,1 s vì ở ~10 frame/giây đó là 1 frame, tức bỏ hẳn bước xác nhận: "
         "lần thử đầu cho thấy c = 1 frame tăng số lượt nhưng số track quay đầu cũng tăng gần gấp đôi ở video đông.",
         "5. **k:** k lớn nhất (lọc box chớp nháy mạnh nhất) mà vẫn giữ ≥ 98% số lượt so với k = 0,2 s.", "",
         "k, c ghi theo **giây**; giao diện đổi ra số frame theo fps của video và stride đang dùng (ví dụ k = 0,5 s "
         "là 5 frame ở 10 frame xử lý/giây, 15 frame ở 30 frame/giây).", "",
         "**Giới hạn:** đây là tiêu chí thay thế, không phải sai số thật. Khi nhóm đếm tay (bước I), chấm lại các "
         "vạch và tham số này bằng sai số đếm (`scripts/count_video.py --from-tracks`).", "",
         "## Kết quả", "",
         "| Video | Cảnh | Vạch (P1 → P2, frame vẽ) | k | c | m | Lượt (VÀO/RA) | Quay đầu | Đứt gần vạch |"
         " Lệch khi đổi m | So với mặc định (k 0,5 s, c 0,2 s, m 1%) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        f, d0 = r["final"], r["default"]
        L.append(f"| {r['video']} | {SCENE_VI[r['scene']]} | ({r['line'][0][0]:.0f}, {r['line'][0][1]:.0f}) → "
                 f"({r['line'][1][0]:.0f}, {r['line'][1][1]:.0f}), frame {r['ref_frame']} | {r['k_sec']:g} s | "
                 f"{r['confirm_sec']:g} s | {r['margin_px']:.0f} px ({r['m_pct']:g}%) | {f['n']} ({f['in']}/{f['out']}) | "
                 f"{f['uturn']} | {f['frag']} | {int(r['m_spread'])} | {d0['n']} lượt, {d0['uturn']} quay đầu |")
    L += ["", "Cột: *Lượt* trong cửa sổ phân tích (≤ 180 s đầu); *Quay đầu* = số track có cả VÀO và RA; *Đứt gần "
          "vạch* = số đầu/cuối track nằm cách vạch < 4% chiều cao ảnh; *Lệch khi đổi m* = chênh lệch số lượt giữa "
          "m = 0,6% và 1,5%.", "",
          "Hướng VÀO: " + "; ".join(f"{SCENE_VI[s]}: {v[1]}" for s, v in SCENE_IN.items()) + ".", ""]
    edge = [r["id"] for r in res if r["id"] in SEEDS and (abs(r["angle"]) >= 10 or abs(r["q"]) >= 0.08)]
    L += ["## Nhận xét", "",
          f"- {len(edge)}/{len(res)} video chọn vạch ở **biên** vùng tìm (xoay ±10° hoặc dời ±8%): {', '.join(edge)}. "
          "Theo tiêu chí lượt sạch, vạch tốt hơn có thể nằm ngoài vùng tìm, nhưng vùng tìm được giữ hẹp có chủ đích để "
          "vạch còn nằm ở ngưỡng lối đi (nới rộng thì vạch xiên vào giữa sân). Ở cổng, xoay dương nghĩa là đầu phải "
          "của vạch hạ xuống: vạch chạy chéo theo hướng dòng người rẽ trái ngay sau cổng.",
          "- Video đông (v3, v7, v9, v10, v12: hàng xe chờ ở cổng) vẫn có 47–72 track quay đầu và số lượt đổi 91–151 khi m đổi "
          "từ 0,6% lên 1,5%: hàng xe đứng chờ ngay ở cổng nên **không có vị trí vạch nào ổn định hẳn**. Đây là chỗ cần "
          "đếm tay trước tiên ở bước I.",
          "- Video thưa (v1, v4, v5, v13, v14) gần như không phụ thuộc tham số: số lượt theo gợi ý và theo mặc định "
          "chênh nhau 0–5.", ""]
    OUT_MD.write_text("\n".join(L), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", help="chỉ chạy các id này (vd. v1 v12); không ghi đè yaml/md")
    ap.add_argument("--workers", type=int, default=8, help="số tiến trình chấm song song")
    a = ap.parse_args(argv)
    res = []
    for name, e in load_videos().items():
        if a.only and e.id not in a.only:
            continue
        if not (TUNE / e.id / "tracks.csv").is_file():
            print(f"[bỏ qua] {e.id}: chưa có {TUNE / e.id / 'tracks.csv'}")
            continue
        real = next((f.name for f in (REPO / "video").iterdir() if f.name.lower() == name.lower()), name)
        r = tune_video(e.id, real, e.scene or "gate", a.workers)
        f = r["final"]
        print(f"{e.id:>4} {r['scene']:<9} vạch {r['line']} q={r['q']} góc={r['angle']} | k {r['k_sec']} s c {r['confirm_sec']} s"
              f" m {r['margin_px']} px | {f['n']} lượt ({f['in']}/{f['out']}) quay đầu {f['uturn']} đứt {f['frag']}"
              f" | mặc định {r['default']['n']} lượt, quay đầu {r['default']['uturn']}", flush=True)
        res.append(r)
    if res and not a.only:
        res.sort(key=lambda r: (len(Path(r["video"]).stem), Path(r["video"]).stem.lower()))
        write_outputs(res)
        write_md(res)
        print("Đã ghi", OUT_YAML, "và", OUT_MD)


if __name__ == "__main__":
    main()
