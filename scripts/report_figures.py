"""Sinh hình cho báo cáo (Chương 4, 5). Ảnh ra exports/figures/report/ (không commit: có ảnh học sinh).

Mỗi hình một hàm, chạy riêng được:
  python -X utf8 scripts/report_figures.py                  # tất cả
  python -X utf8 scripts/report_figures.py scenes labels    # chỉ vài hình

  scenes   : 4 bối cảnh (cổng, cổng góc cao, lối giữ xe, tầng hầm), ảnh đã tô đen ngoài ROI
  labels   : nhãn quy ước COCO trên vùng cắt cảnh đông (v9) và lối giữ xe (v11)
  compare  : B0 COCO và exp06 trên cùng một ảnh test đông (v9), kèm số box so với nhãn
  traffic  : lượt mỗi phút theo nhóm và mật độ, đếm lại từ work/tune/<id>/tracks.csv bằng vạch gợi ý
  counting : sơ đồ logic đếm qua vạch (điểm neo, dải trễ, xác nhận c frame)
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DS = REPO / "work" / "datasets" / "gate_v2"
OUT = REPO / "exports" / "figures" / "report"
NAMES = ["person", "bicycle", "motorbike"]
COL = {0: (60, 200, 60), 1: (40, 40, 255), 2: (255, 140, 0)}      # BGR: person xanh lá, bicycle đỏ, motorbike xanh dương
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "savefig.dpi": 200, "savefig.bbox": "tight"})


def img_path(name: str) -> Path:
    hits = list((DS / "images").glob(f"*/{name}"))
    if not hits:
        raise SystemExit(f"[LỖI] không thấy ảnh {name} trong {DS}/images")
    return hits[0]


def read_labels(img: Path) -> list[tuple[int, float, float, float, float]]:
    lbl = DS / "labels" / img.parent.name / f"{img.stem}.txt"
    out = []
    for ln in lbl.read_text(encoding="utf-8").splitlines():
        p = ln.split()
        if p:
            out.append((int(p[0]), *map(float, p[1:5])))
    return out


def draw_boxes(im: np.ndarray, boxes, thick: int = 2) -> np.ndarray:
    """boxes: (cls, x1, y1, x2, y2) theo pixel."""
    im = im.copy()
    for c, x1, y1, x2, y2 in boxes:
        cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), COL[int(c)], thick)
    return im


def yolo_to_xyxy(lbls, w: int, h: int):
    return [(c, (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h) for c, x, y, bw, bh in lbls]


def legend(ax):
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=np.array(COL[i][::-1]) / 255, label=n) for i, n in enumerate(NAMES)],
              loc="lower right", fontsize=8, framealpha=0.85)


# ------------------------------------------------------------------ 4.1
def fig_scenes():
    panels = [("v9_f013370_t223.0s.jpg", "D3 cổng trường (v9, chạng vạng, đông)"),
              ("v12_f005370_t179.0s.jpg", "D3 cổng nhìn từ góc cao (v12)"),
              ("v11_f002518_t042.0s.jpg", "D7 lối giữ xe (v11, sáng)"),
              ("v13_f006956_t116.0s.jpg", "C8 lối tầng hầm (v13, camera ngang)")]
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.6))
    for ax, (n, title) in zip(axs.ravel(), panels):
        im = cv2.imread(str(img_path(n)))
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_1_scenes.jpg")
    plt.close(fig)


# ------------------------------------------------------------------ 4.3
def fig_labels():
    rows = [("v9_f013370_t223.0s.jpg", (380, 300, 1240, 760), "Cổng trường v9: người lái có box person riêng, box xe chỉ bao xe"),
            ("v11_f002518_t042.0s.jpg", (300, 250, 1500, 1000), "Lối giữ xe v11: cùng quy ước; xe nhìn dọc nên box cao hơn rộng")]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (n, (x1, y1, x2, y2), title) in zip(axs, rows):
        p = img_path(n)
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        im = draw_boxes(im, yolo_to_xyxy(read_labels(p), w, h), 2)[y1:y2, x1:x2]
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    legend(axs[1])
    fig.tight_layout()
    fig.savefig(OUT / "fig4_3_labels.jpg")
    plt.close(fig)


# ------------------------------------------------------------------ 4.9
def fig_compare():
    from ultralytics import YOLO
    n, crop = "v9_f013370_t223.0s.jpg", (300, 260, 1300, 820)
    p = img_path(n)
    im = cv2.imread(str(p))
    h, w = im.shape[:2]
    gt = yolo_to_xyxy(read_labels(p), w, h)
    # conf chọn theo F1 trên val gate_v2 (docs/exp06_07_results.md mục 2): B0 0.099, exp06 0.467
    runs = [("yolov8s.pt", 0.099, {0: 0, 1: 1, 3: 2}, "B0: YOLOv8s COCO, chưa fine-tune"),
            (str(REPO / "weights" / "exp06.pt"), 0.467, {0: 0, 1: 1, 2: 2}, "exp06: YOLOv8s fine-tune trên gate_v2")]
    panels = []
    for wpath, conf, cmap, title in runs:
        r = YOLO(wpath).predict(str(p), imgsz=960, conf=conf, classes=sorted(cmap), verbose=False, device="cpu")[0]
        boxes = [(cmap[int(c)], *xy) for c, xy in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist())]
        cnt = [sum(1 for b in boxes if b[0] == i) for i in range(3)]
        panels.append((draw_boxes(im, boxes, 2), title, cnt))
    gcnt = [sum(1 for b in gt if b[0] == i) for i in range(3)]
    x1, y1, x2, y2 = crop
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (pim, title, cnt) in zip(axs, panels):
        ax.imshow(cv2.cvtColor(pim[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
        ax.set_title(f"{title}\ncả ảnh: person {cnt[0]}, motorbike {cnt[2]}, bicycle {cnt[1]} "
                     f"(nhãn: {gcnt[0]} / {gcnt[2]} / {gcnt[1]})", fontsize=9)
        ax.axis("off")
    legend(axs[1])
    fig.tight_layout()
    fig.savefig(OUT / "fig4_9_b0_vs_exp06.jpg")
    plt.close(fig)


# ------------------------------------------------------------------ 4.11
GROUP_VI = {"pedestrian": "Người đi bộ", "rider": "Người trên xe", "motorbike": "Xe máy", "bicycle": "Xe đạp"}
SCENE_VI = {"gate": "D3", "gatehigh": "D3 cao", "lane": "D7", "basement": "C8"}


def traffic_rows() -> list[dict]:
    from gatecount.analyzer import RunConfig, count_frames, load_track_frames
    from gatecount.counting import Line
    from gatecount.presets import load_presets
    from gatecount.videos import load_registry

    presets = load_presets()
    vids = load_registry()
    rows = []
    for key, e in vids.items():
        name = e.file
        d = REPO / "work" / "tune" / e.id
        pr = presets.get(key)
        if pr is None or not (d / "tracks.csv").is_file():
            continue
        cfg = RunConfig.from_json(d / "run_config.json")
        cap = cv2.VideoCapture(str(REPO / "video" / name))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        eff = fps / cfg.stride
        frames = load_track_frames(d / "tracks.csv", roi=cfg.roi, homography_csv=d / "homography.csv",
                                   stride_frames=cfg.stride)
        k, c = max(1, round(pr.k_sec * eff)), max(1, round(pr.confirm_sec * eff))
        cnt = count_frames(frames, Line(tuple(pr.line[0]), tuple(pr.line[1])), pr.margin_px, k=k, confirm=c,
                           lost_after=cfg.track_buffer + 1)
        dur = (frames[-1][1] - frames[0][1]) if frames else 0.0
        dens = {cl: np.mean([sum(1 for o in obs if o.cls == cl) for _, _, obs, _ in frames]) for cl in NAMES}
        row = {"id": e.id, "video": name, "scene": e.scene or "gate", "recorded_at": e.recorded_at,
               "window_s": round(dur, 1), "uturn_tracks": cnt.n_uturn_tracks()}
        for t in cnt.table():
            row[f"{t['group']}_in"], row[f"{t['group']}_out"] = t["in"], t["out"]
        for cl in NAMES:
            row[f"dens_{cl}"] = round(float(dens[cl]), 2)
        rows.append(row)
    rows.sort(key=lambda r: str(r["recorded_at"]))
    return rows


def fig_traffic():
    rows = traffic_rows()
    with open(OUT / "traffic_180s.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    labels = [f"{r['id']}\n{SCENE_VI[r['scene']]}\n{str(r['recorded_at'])[5:16].replace('-', '/')}" for r in rows]
    x = np.arange(len(rows))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6.4), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    bottom = np.zeros(len(rows))
    colors = {"pedestrian": "#4c9f38", "rider": "#9bd18b", "motorbike": "#1f6fb2", "bicycle": "#d62728"}
    for g in ("motorbike", "bicycle", "rider", "pedestrian"):
        v = np.array([(r[f"{g}_in"] + r[f"{g}_out"]) / max(r["window_s"], 1) * 60 for r in rows])
        a1.bar(x, v, bottom=bottom, color=colors[g], label=GROUP_VI[g], width=0.7)
        bottom += v
    a1.set_ylabel("Lượt qua vạch / phút")
    a1.legend(ncol=4, fontsize=8, loc="upper left")
    a1.grid(axis="y", alpha=0.3)
    for cl, mk, colr in (("person", "o", "#4c9f38"), ("motorbike", "s", "#1f6fb2"), ("bicycle", "^", "#d62728")):
        a2.plot(x, [r[f"dens_{cl}"] for r in rows], marker=mk, color=colr, label=cl, lw=1.2)
    a2.set_ylabel("Box trung bình / frame\n(trong ROI)")
    a2.legend(ncol=3, fontsize=8, loc="upper left")
    a2.grid(alpha=0.3)
    a2.set_xticks(x, labels, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_11_traffic.png")
    plt.close(fig)


# ------------------------------------------------------------------ 5.2
def fig_counting():
    fig, ax = plt.subplots(figsize=(9, 4.4))
    p1, p2 = np.array([0.0, 0.0]), np.array([10.0, 0.0])
    m = 0.6
    # Nhãn dải trễ ghi thẳng lên dải (không dùng legend: legend góc dưới phải từng đè lên chú thích điểm neo).
    ax.fill_between([0, 10], -m, m, color="#ffe680", alpha=0.7)
    ax.plot(*zip(p1, p2), color="k", lw=2.5)
    ax.text(9.85, 0.32, "dải trễ ±m (chưa rõ phía)", ha="right", va="center", fontsize=10, color="#6b5600")
    ax.text(-0.2, 0, "P1", ha="right", va="center", fontsize=12)
    ax.text(10.2, 0, "P2", ha="left", va="center", fontsize=12)
    ax.annotate("", xy=(5, -2.4), xytext=(5, -0.9), arrowprops=dict(arrowstyle="-|>", color="#c8a000", lw=2))
    ax.text(5.2, -1.8, "phía VÀO (d > m)", color="#8a6d00", fontsize=11)
    ax.text(5.6, 2.45, "phía RA (d < −m)", color="#555", fontsize=11, va="center")
    # quỹ đạo điểm neo của một xe: đi xuống qua vạch (trục y hướng xuống như ảnh)
    ys = [2.4, 1.6, 0.9, 0.3, -0.4, -1.0, -1.7, -2.4]
    xs = [2.0, 2.4, 2.8, 3.2, 3.6, 4.0, 4.4, 4.8]
    st = ["RA", "RA", "RA", "dải", "dải", "VÀO 1/c", "VÀO 2/c → đếm", ""]
    ax.plot(xs, ys, "-", color="#1f6fb2", lw=1.2)
    for x_, y_, s in zip(xs, ys, st):
        ax.plot(x_, y_, "o", color="#1f6fb2", ms=6)
        if s:
            ax.text(x_ - 0.25, y_, s, fontsize=10, ha="right", va="center")
    ax.annotate("điểm cuối ở phía cũ", xy=(2.8, 0.9), xytext=(5.6, 1.6), fontsize=10,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.annotate("điểm đầu ở phía mới\n(đoạn nối phải cắt P1–P2)", xy=(4.0, -1.0), xytext=(6.6, -0.9), fontsize=10,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    # box và điểm neo
    ax.add_patch(plt.Rectangle((10.2, 1.0), 0.9, 1.4, fill=False, ec="#1f6fb2", lw=1.5))
    ax.plot(10.65, 2.4, "o", color="#d62728", ms=7)
    ax.text(11.3, 2.4, "điểm neo = tâm\ncạnh đáy box", fontsize=10, va="center")
    ax.set_xlim(-1, 13.5)
    ax.set_ylim(-2.8, 2.8)
    ax.invert_yaxis()
    ax.axis("off")
    fig.savefig(OUT / "fig5_2_counting_logic.png")
    plt.close(fig)


FIGS = {"scenes": fig_scenes, "labels": fig_labels, "compare": fig_compare, "traffic": fig_traffic,
        "counting": fig_counting}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for k in (sys.argv[1:] or FIGS):
        FIGS[k]()
        print("ok", k)
    print("->", OUT)
