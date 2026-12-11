"""Phân tích sâu kết quả exp02-05 và Baseline 0 trên gate_v1, sau khi train xong.

Vì sao cần thêm bước này ngoài test_metrics.json:
- mAP tổng không nói được model sai ở đâu: cảnh nào (v6 trưa thưa hay v9 chạng vạng đông), vật cỡ nào, nhầm lớp
  hay bỏ sót.
- Chênh lệch 0,01 mAP giữa hai model có thể chỉ là nhiễu, vì test chỉ có 120 ảnh và mỗi model chạy 1 seed.
  Bootstrap theo ảnh cho khoảng tin cậy của chênh lệch.
- Mục tiêu cuối là ĐẾM: cần biết ở một ngưỡng conf cụ thể (chọn trên val, không chọn trên test) mỗi ảnh đếm dư
  hay thiếu bao nhiêu vật.

Script chạy dự đoán một lần (conf 0.001, giống lúc val) cho mỗi model trên val và test, lưu cache .npz, rồi tính:
  1. AP theo lớp, toàn tập và theo từng video. Tự kiểm tra: phải khớp test_metrics.json của Kaggle.
  2. Bootstrap 95% CI cho mAP và cho chênh lệch giữa các cặp model (cùng mẫu ảnh, so sánh cặp).
  3. Ngưỡng conf tối ưu F1 chọn trên VAL; áp lên test: P/R theo lớp, nhầm lớp và bỏ sót, recall theo cỡ vật và theo
     độ đông, sai số đếm theo ảnh (MAE, sai số tương đối, đếm dư hay thiếu).
  4. Hình: AP theo lớp, recall theo cỡ vật, đường cong mAP val theo epoch.

--preset gate_v2 (câu hỏi 2, PLAN.md mục 0.9): B0, exp02, exp06, exp07 trên gate_v2. Ngoài các mục trên, tách tập
test theo cảnh (cột scene của manifest: gate = v6+v9, gatehigh = v12, basement = v13+v14), mỗi cảnh có AP, số ở
ngưỡng conf chọn trên val gate_v2, bootstrap THEO CẶP trong cảnh đó (có AP50-95 từng lớp đủ mẫu), và bảng
<drive>/exports/tables/gate_v2_test.md.

Dùng:
  python -X utf8 scripts/analyze_test.py --runs-root DL-traffic-kaggle-output-exp02-05/runs --out <thư mục>
  python -X utf8 scripts/analyze_test.py --preset gate_v2 --boot 1000 \\
      --runs-root DL-traffic_kaggle_output-exp06-07/DL-traffic/runs DL-traffic-kaggle-output-exp02-05/runs \\
      --out "G:/My Drive/DL-traffic/exports/analysis_gate_v2"
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import yaml

from gatecount.paths import get_paths

MODELS = {  # tên hiển thị -> (run, kiểu)
    "B0 v8s COCO zero-shot": ("yolov8s.pt", "coco80"),
    "B0 26s COCO zero-shot": ("yolo26s.pt", "coco80"),
    "exp02 v8s COCO": ("exp02_y8s_960_gatev1_coco", "run"),
    "exp03 26s COCO": ("exp03_y26s_960_gatev1_coco", "run"),
    "exp04 v8s scratch": ("exp04_y8s_960_gatev1_scratch", "run"),
    "exp05 26s scratch": ("exp05_y26s_960_gatev1_scratch", "run"),
}
COCO_TO_GATE = {0: 0, 1: 1, 3: 2}            # person, bicycle, motorcycle -> person, bicycle, motorbike
IOUV = np.linspace(0.5, 0.95, 10)
SIZE_BINS = [0, 32, 48, 64, 96, 1e9]        # chiều cao box (px) ở thang imgsz 960
DENSITY_BINS = [0, 30, 60, 90, 1e9]          # số vật (GT) trong ảnh
PAIRS = [("exp02 v8s COCO", "exp03 26s COCO"), ("exp04 v8s scratch", "exp05 26s scratch"),
         ("exp02 v8s COCO", "exp04 v8s scratch"), ("exp03 26s COCO", "exp05 26s scratch"),
         ("exp02 v8s COCO", "B0 v8s COCO zero-shot"), ("exp03 26s COCO", "B0 26s COCO zero-shot")]
# Câu hỏi 2 (PLAN.md mục 0.9): thêm dữ liệu lối giữ xe có giúp tổng quát hóa không. Cả 4 đều YOLOv8s.
MODELS_V2 = {
    "B0 v8s zero-shot": ("yolov8s.pt", "coco80"),
    "exp02 (gate_v1, 480)": ("exp02_y8s_960_gatev1_coco", "run"),
    "exp06 (gate_v2, 700)": ("exp06_y8s_960_gatev2_coco", "run"),
    "exp07 (ctrl, 480)": ("exp07_y8s_960_gatev2ctrl480_coco", "run"),
}
PAIRS_V2 = [("exp06 (gate_v2, 700)", "exp02 (gate_v1, 480)"),   # chính: thêm dữ liệu cảnh mới
            ("exp07 (ctrl, 480)", "exp02 (gate_v1, 480)"),      # cùng số ảnh, khác độ đa dạng
            ("exp06 (gate_v2, 700)", "exp07 (ctrl, 480)"),      # cùng độ đa dạng, khác số ảnh
            ("exp02 (gate_v1, 480)", "B0 v8s zero-shot")]       # fine-tune cảnh cổng ở cảnh lạ
PRESETS = {"gate_v1": (MODELS, PAIRS), "gate_v2": (MODELS_V2, PAIRS_V2)}
FEW = 30          # lớp có ít hơn số instance này trong một nhóm ảnh: "không đủ mẫu" để kết luận về AP


def find_run(roots: list[Path], run: str) -> Path:
    """Thư mục run nằm ở root đầu tiên có nó (exp02 ở output Kaggle lần 1, exp06/07 ở lần 2)."""
    for r in roots:
        if (Path(r) / run / "weights" / "best.pt").is_file():
            return Path(r) / run
    raise SystemExit(f"[LỖI] Không thấy {run}/weights/best.pt trong: {', '.join(map(str, roots))}")


def scene_of(root: Path) -> dict[str, str]:
    """file -> scene, từ cột scene của manifest.csv (gate_v2 trở đi; gate_v1 không có -> rỗng)."""
    f = root / "manifest.csv"
    if not f.is_file():
        return {}
    with open(f, encoding="utf-8") as fh:
        return {r["file"]: r["scene"] for r in csv.DictReader(fh) if r.get("scene")}


# ---------------------------------------------------------------- dữ liệu
def load_split(root: Path, split: str, names: list[str]) -> list[dict]:
    """GT của một tập: mỗi ảnh có path, video, boxes (xyxy pixel ảnh gốc), cls."""
    from PIL import Image
    out = []
    scenes = scene_of(root)
    for img in sorted((root / "images" / split).glob("*.jpg")):
        with Image.open(img) as im:
            w, h = im.size
        rows = [ln.split() for ln in (root / "labels" / split / f"{img.stem}.txt").read_text().splitlines() if ln.strip()]
        a = np.array(rows, float).reshape(-1, 5)
        xyxy = np.stack([(a[:, 1] - a[:, 3] / 2) * w, (a[:, 2] - a[:, 4] / 2) * h,
                         (a[:, 1] + a[:, 3] / 2) * w, (a[:, 2] + a[:, 4] / 2) * h], 1) if len(a) else np.zeros((0, 4))
        out.append({"path": img, "name": img.name, "video": img.name.split("_")[0], "w": w, "h": h,
                    "boxes": xyxy, "cls": a[:, 0].astype(int), "scene": scenes.get(img.name, "gate")})
    return out


def predict(weights: str, kind: str, images: list[dict], imgsz: int, device: str, cache: Path) -> list[dict]:
    """Dự đoán (conf 0.001, iou 0.7, max_det 300: giống model.val) và cache ra .npz."""
    if cache.is_file():
        z = np.load(cache, allow_pickle=True)
        return list(z["preds"])
    from ultralytics import YOLO
    model = YOLO(weights)
    kw = dict(imgsz=imgsz, conf=0.001, iou=0.7, max_det=300, device=device, verbose=False, stream=True)
    if kind == "coco80":
        kw["classes"] = list(COCO_TO_GATE)
    preds = []
    for r in model.predict([str(i["path"]) for i in images], **kw):
        b = r.boxes
        cls = b.cls.cpu().numpy().astype(int)
        if kind == "coco80":
            cls = np.array([COCO_TO_GATE[c] for c in cls], int)
        preds.append({"boxes": b.xyxy.cpu().numpy(), "conf": b.conf.cpu().numpy(), "cls": cls})
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, preds=np.array(preds, dtype=object))
    return preds


# ---------------------------------------------------------------- metric
def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), 2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def per_image_tp(gt: dict, pr: dict) -> np.ndarray:
    """Ma trận đúng/sai (N_pred, 10 ngưỡng IoU) theo đúng thuật toán ghép của ultralytics."""
    from ultralytics.engine.validator import _match_iou
    if len(pr["cls"]) == 0:
        return np.zeros((0, len(IOUV)), bool)
    if len(gt["cls"]) == 0:
        return np.zeros((len(pr["cls"]), len(IOUV)), bool)
    order = np.argsort(-pr["conf"])
    iou = box_iou(gt["boxes"], pr["boxes"][order]) * (gt["cls"][:, None] == pr["cls"][order][None])
    tp_sorted = _match_iou(iou, IOUV)
    tp = np.zeros_like(tp_sorted)
    tp[order] = tp_sorted
    return tp


def ap_table(gts, prs, tps, idx, nc) -> dict:
    """AP50, AP50-95 theo lớp trên tập ảnh idx (dùng ap_per_class của ultralytics)."""
    from ultralytics.utils.metrics import ap_per_class
    tp = np.concatenate([tps[i] for i in idx]) if idx else np.zeros((0, 10), bool)
    conf = np.concatenate([prs[i]["conf"] for i in idx]) if idx else np.zeros(0)
    pcls = np.concatenate([prs[i]["cls"] for i in idx]) if idx else np.zeros(0)
    tcls = np.concatenate([gts[i]["cls"] for i in idx]) if idx else np.zeros(0)
    if len(tcls) == 0:
        return {}
    res = ap_per_class(tp, conf, pcls, tcls)
    ap, ucls, f1_curve, x = res[5], res[6], res[9], res[10]
    out = {"per_class": {int(c): {"AP50": float(ap[k, 0]), "AP50-95": float(ap[k].mean())} for k, c in enumerate(ucls)},
           "f1_curve": f1_curve, "x": x, "classes": ucls}
    out["mAP50"] = float(ap[:, 0].mean())
    out["mAP50-95"] = float(ap.mean())
    pm = [k for k, c in enumerate(ucls) if c != 1]          # bỏ bicycle (quá ít mẫu): person + motorbike
    out["mAP50-95_pm"] = float(ap[pm].mean()) if pm else float("nan")
    return out


def greedy_match(gt: dict, pr: dict, thr_iou: float = 0.5):
    """Ghép tham lam theo conf giảm dần, cùng lớp, IoU >= thr. Trả về (gt_matched bool, pred_matched bool)."""
    gm = np.zeros(len(gt["cls"]), bool)
    pm = np.zeros(len(pr["cls"]), bool)
    if len(gt["cls"]) and len(pr["cls"]):
        iou = box_iou(pr["boxes"], gt["boxes"])
        for j in np.argsort(-pr["conf"]):
            cand = np.where((gt["cls"] == pr["cls"][j]) & ~gm & (iou[j] >= thr_iou))[0]
            if len(cand):
                k = cand[np.argmax(iou[j, cand])]
                gm[k] = pm[j] = True
    return gm, pm


def at_conf(pr: dict, thr: float) -> dict:
    keep = pr["conf"] >= thr
    return {k: v[keep] for k, v in pr.items()}


def threshold_analysis(gts, prs, thr, names, imgsz):
    """Ở một ngưỡng conf: P/R theo lớp, loại lỗi, recall theo cỡ vật và độ đông, sai số đếm theo ảnh."""
    nc = len(names)
    tp = np.zeros(nc)
    fp_bg = np.zeros(nc)
    fp_cls = np.zeros(nc)
    fn_miss = np.zeros(nc)
    fn_cls = np.zeros(nc)
    conf_pairs = defaultdict(int)                 # (lớp thật, lớp đoán) khi nhầm lớp
    size_hit = defaultdict(lambda: np.zeros((len(SIZE_BINS) - 1, 2)))     # lớp -> [bin, (đúng, tổng)]
    dens = np.zeros((len(DENSITY_BINS) - 1, 2))
    count_err = defaultdict(list)                 # lớp -> list (đoán - thật) theo ảnh
    for gt, pr0 in zip(gts, prs):
        pr = at_conf(pr0, thr)
        gm, pm = greedy_match(gt, pr)
        iou = box_iou(pr["boxes"], gt["boxes"])
        for j in np.where(~pm)[0]:
            c = pr["cls"][j]
            other = (iou[j] >= 0.5) & (gt["cls"] != c) if len(gt["cls"]) else np.zeros(0, bool)
            if other.any():
                fp_cls[c] += 1
                conf_pairs[(int(gt["cls"][np.argmax(iou[j] * other)]), int(c))] += 1
            else:
                fp_bg[c] += 1
        for k, c in enumerate(gt["cls"]):
            if gm[k]:
                tp[c] += 1
            else:
                other = (iou[:, k] >= 0.5) & (pr["cls"] != c) if len(pr["cls"]) else np.zeros(0, bool)
                (fn_cls if other.any() else fn_miss)[c] += 1
            hpx = (gt["boxes"][k, 3] - gt["boxes"][k, 1]) * imgsz / max(gt["w"], gt["h"])
            b = np.searchsorted(SIZE_BINS, hpx, side="right") - 1
            size_hit[int(c)][b] += [gm[k], 1]
        d = np.searchsorted(DENSITY_BINS, len(gt["cls"]), side="right") - 1
        dens[d] += [gm.sum(), len(gt["cls"])]
        for c in range(nc):
            count_err[c].append(int((pr["cls"] == c).sum()) - int((gt["cls"] == c).sum()))
    res = {"conf": thr, "per_class": {}, "confusions": {f"{names[a]}->{names[b]}": n for (a, b), n in conf_pairs.items()}}
    for c in range(nc):
        n_gt = tp[c] + fn_miss[c] + fn_cls[c]
        n_pr = tp[c] + fp_bg[c] + fp_cls[c]
        e = np.array(count_err[c])
        gt_tot = n_gt
        res["per_class"][names[c]] = {
            "GT": int(n_gt), "TP": int(tp[c]), "FP_nen": int(fp_bg[c]), "FP_nham_lop": int(fp_cls[c]),
            "FN_bo_sot": int(fn_miss[c]), "FN_nham_lop": int(fn_cls[c]),
            "P": round(float(tp[c] / max(1, n_pr)), 4), "R": round(float(tp[c] / max(1, n_gt)), 4),
            "count_MAE_per_img": round(float(np.abs(e).mean()), 2),
            "count_bias_per_img": round(float(e.mean()), 2),            # > 0: đếm dư, < 0: đếm thiếu
            "count_total_rel_err": round(float(e.sum() / max(1, gt_tot)), 4),
            "count_abs_rel_err": round(float(np.abs(e).sum() / max(1, gt_tot)), 4),
            "recall_by_size": [round(float(h / t), 3) if t else None for h, t in size_hit[c]],
            "n_by_size": [int(t) for _, t in size_hit[c]],
        }
    res["recall_by_density"] = [round(float(h / t), 3) if t else None for h, t in dens]
    res["n_by_density"] = [int(t) for _, t in dens]
    return res


def best_f1_conf(table: dict) -> float:
    """Ngưỡng conf có F1 trung bình (các lớp) lớn nhất, giống cách ultralytics chọn điểm P/R báo cáo."""
    f1 = table["f1_curve"].mean(0)
    return float(table["x"][int(np.argmax(f1))])


def bootstrap(gts, prs_by_model, tps_by_model, nc, n_boot, seed=0, idx=None, names=None):
    """Bootstrap theo ảnh, THEO CẶP: mỗi lần lấy mẫu lại cùng một bộ ảnh cho mọi model, nên hiệu giữa hai model
    trên cùng mẫu cho khoảng tin cậy của chênh lệch (hẹp hơn nhiều so với so hai CI riêng).
    idx: chỉ lấy mẫu trong nhóm ảnh này (một cảnh). names: thêm AP50-95 từng lớp (khóa 'AP50-95 <lớp>');
    lần lấy mẫu nào không có lớp đó thì ghi nan (bỏ qua khi tính phân vị)."""
    rng = np.random.default_rng(seed)
    pool = np.arange(len(gts)) if idx is None else np.asarray(idx)
    keys = ["mAP50-95", "mAP50", "mAP50-95_pm"] + [f"AP50-95 {n}" for n in (names or [])]
    samples = {m: {k: [] for k in keys} for m in prs_by_model}
    for _ in range(n_boot):
        draw = list(pool[rng.integers(0, len(pool), len(pool))])
        for m in prs_by_model:
            t = ap_table(gts, prs_by_model[m], tps_by_model[m], draw, nc)
            for k in keys:
                if k.startswith("AP50-95 "):
                    c = names.index(k[8:])
                    samples[m][k].append(t["per_class"][c]["AP50-95"] if c in t["per_class"] else np.nan)
                else:
                    samples[m][k].append(t[k])
    return {m: {k: np.array(v, float) for k, v in d.items()} for m, d in samples.items()}


def pair_stats(bs: dict, pairs: list[tuple[str, str]], keys: list[str]) -> dict:
    """Hiệu a - b trên cùng các mẫu bootstrap: trung bình, CI 95%, P(a > b)."""
    out = {}
    for a, b in pairs:
        d = {}
        for k in keys:
            diff = bs[a][k] - bs[b][k]
            diff = diff[~np.isnan(diff)]
            if len(diff) == 0:
                continue
            d[k] = {"mean_diff": round(float(diff.mean()), 4),
                    "ci95": [round(float(np.percentile(diff, 2.5)), 4), round(float(np.percentile(diff, 97.5)), 4)],
                    "P(a>b)": round(float((diff > 0).mean()), 3)}
        out[f"{a} - {b}"] = d
    return out


# ---------------------------------------------------------------- hình
def plot_all(summary, run_dirs: dict, out: Path, names):
    """run_dirs: model -> thư mục run (None với model COCO zero-shot)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    models = list(summary["test"].keys())
    size_labels = ([f"<{SIZE_BINS[1]}"] + [f"{SIZE_BINS[i]}-{SIZE_BINS[i + 1]}" for i in range(1, len(SIZE_BINS) - 2)]
                   + [f">={SIZE_BINS[-2]}"])
    # 1. AP50-95 theo lớp
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        vals = [summary["test"][m]["per_class"].get(names[c], {}).get("AP50-95", 0) for c in range(len(names))]
        ax.bar(np.arange(len(names)) + i * w - 0.4 + w / 2, vals, w, label=m)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylabel("AP50-95 (test)")
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("AP50-95 theo lớp trên tập test")
    fig.tight_layout()
    fig.savefig(out / "ap_per_class.png", dpi=150)
    plt.close(fig)
    # 2. recall theo cỡ vật (person, motorbike)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, cname in zip(axes, ["person", "motorbike"]):
        for m in models:
            r = summary["threshold"][m]["per_class"][cname]["recall_by_size"]
            ax.plot(size_labels, [np.nan if v is None else v for v in r], marker="o", label=m)
        ax.set_title(f"Recall theo chiều cao box (px @960): {cname}")
        ax.set_ylim(0, 1)
        ax.grid(alpha=.3)
    axes[0].set_ylabel("Recall (ngưỡng conf chọn trên val)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "recall_by_size.png", dpi=150)
    plt.close(fig)
    # 3. mAP50-95 val theo epoch (mỗi run trên val của chính nó: exp02 là val gate_v1, exp06/07 là val gate_v2)
    fig, ax = plt.subplots(figsize=(8, 4))
    for m, d in run_dirs.items():
        f = d / "results.csv" if d else None
        if not f or not f.is_file():
            continue
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(open(f))]
        ax.plot([int(float(r["epoch"])) for r in rows], [float(r["metrics/mAP50-95(B)"]) for r in rows], label=m)
    ax.set_xlabel("epoch")
    ax.set_ylabel("mAP50-95 (val của từng run)")
    ax.grid(alpha=.3)
    ax.legend()
    ax.set_title("Quá trình train: mAP50-95 trên val")
    fig.tight_layout()
    fig.savefig(out / "val_curves.png", dpi=150)
    plt.close(fig)
    scenes = list(summary.get("test_by_scene", {}))
    if not scenes:
        return
    # 4. theo cảnh: AP50-95 person và mAP50-95 (person + motorbike)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, key, title in ((axes[0], "person", "AP50-95 person"), (axes[1], "pm", "mAP50-95 person + motorbike")):
        for i, m in enumerate(models):
            vals = [(summary["test_by_scene"][s][m]["per_class"].get("person", {}).get("AP50-95", np.nan)
                     if key == "person" else summary["test_by_scene"][s][m]["mAP50-95_pm"]) for s in scenes]
            ax.bar(np.arange(len(scenes)) + i * w - 0.4 + w / 2, vals, w, label=m)
        ax.set_xticks(range(len(scenes)), scenes)
        ax.set_title(title)
        ax.grid(alpha=.3, axis="y")
    axes[0].set_ylabel("trên tập test của từng cảnh")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "ap_by_scene.png", dpi=150)
    plt.close(fig)
    # 5. hiệu theo cặp (bootstrap CI 95%) theo cảnh
    pairs = list(next(iter(summary["bootstrap_pairs_by_scene"].values())))
    keys = [("AP50-95 person", "AP50-95 person"), ("mAP50-95_pm", "mAP50-95 person + motorbike")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.9 + 0.45 * len(pairs) * len(scenes)), sharey=True)
    for ax, (k, title) in zip(axes, keys):
        pos, labs, y = [], [], 0.0
        for s in scenes:
            for pr in pairs:
                d = summary["bootstrap_pairs_by_scene"][s][pr].get(k)
                if d:
                    lo, hi = d["ci95"]
                    col = "tab:green" if lo > 0 else "tab:red" if hi < 0 else "tab:gray"
                    ax.errorbar(d["mean_diff"], y, xerr=[[d["mean_diff"] - lo], [hi - d["mean_diff"]]], fmt="o",
                                color=col, capsize=3)
                pos.append(y)
                labs.append(f"{s}: {pr}")
                y += 1
            y += 0.5                      # khoảng trống giữa các cảnh
        ax.axvline(0, color="k", lw=.8)
        ax.set_title(f"Hiệu {title} (CI 95% bootstrap theo cặp)", fontsize=9)
        ax.grid(alpha=.3, axis="x")
        ax.set_yticks(pos, labs, fontsize=7)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / "pair_diffs_by_scene.png", dpi=150)
    plt.close(fig)


def scene_table_md(summary: dict, names: list[str]) -> str:
    """Bảng markdown theo cảnh: AP và các số ở ngưỡng conf chọn trên val."""
    L = []
    for s, by_model in summary["test_by_scene"].items():
        n_img = summary["scene_sizes"][s]["images"]
        n_gt = summary["scene_sizes"][s]["instances"]
        L += [f"### {s} ({n_img} ảnh; " + ", ".join(f"{n} {n_gt[n]}" for n in names) + ")", ""]
        L += ["| Model | mAP50-95 | mAP50-95 (person+motorbike) | " + " | ".join(f"AP50-95 {n}" for n in names)
              + " | conf (val) | Recall person | Recall motorbike | MAE đếm person/ảnh | Lệch đếm person/ảnh |",
              "|---" * (7 + len(names)) + "|"]
        for m, t in by_model.items():
            th = summary["threshold_by_scene"][s][m]["per_class"]
            ap = []
            for n in names:
                v = t["per_class"].get(n, {}).get("AP50-95")
                ap.append("–" if v is None else f"{v:.3f}" + (" *" if n_gt[n] < FEW else ""))
            L.append(f"| {m} | {t['mAP50-95']:.3f} | {t['mAP50-95_pm']:.3f} | " + " | ".join(ap)
                     + f" | {summary['conf_from_val'][m]:.3f} | {th['person']['R']:.3f} | {th['motorbike']['R']:.3f}"
                     + f" | {th['person']['count_MAE_per_img']} | {th['person']['count_bias_per_img']:+} |")
        L += ["", f"\\* dưới {FEW} instance: không đủ mẫu để kết luận.", ""]
        L += ["| Hiệu (bootstrap theo cặp) | mAP50-95 (person+motorbike) | AP50-95 person | AP50-95 motorbike |",
              "|---|---|---|---|"]
        for pr, d in summary["bootstrap_pairs_by_scene"][s].items():
            cells = []
            for k in ("mAP50-95_pm", "AP50-95 person", "AP50-95 motorbike"):
                x = d.get(k)
                cells.append("–" if not x else f"{x['mean_diff']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"
                             f" P={x['P(a>b)']:.2f}")
            L.append(f"| {pr} | " + " | ".join(cells) + " |")
        L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------- main
def main(argv=None):
    p = get_paths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=list(PRESETS), default="gate_v1",
                    help="bộ model + cặp so sánh: gate_v1 (exp02-05) hoặc gate_v2 (B0, exp02, exp06, exp07)")
    ap.add_argument("--runs-root", type=Path, nargs="+", required=True,
                    help="một hoặc nhiều thư mục runs/ (tìm run ở thư mục đầu tiên có nó)")
    ap.add_argument("--data-root", type=Path, default=None, help="mặc định <work>/datasets/<preset>")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--boot", type=int, default=500)
    args = ap.parse_args(argv)
    models, pairs = PRESETS[args.preset]
    data_root = args.data_root or p["work"] / "datasets" / args.preset

    names = yaml.safe_load((data_root / "data.yaml").read_text(encoding="utf-8"))["names"]
    nc = len(names)
    data = {s: load_split(data_root, s, names) for s in ("val", "test")}
    run_dirs = {m: (find_run(args.runs_root, run) if kind == "run" else None) for m, (run, kind) in models.items()}
    preds, tps = defaultdict(dict), defaultdict(dict)
    for m, (run, kind) in models.items():
        w = run if kind == "coco80" else str(run_dirs[m] / "weights" / "best.pt")
        for s in ("val", "test"):
            print(f"[dự đoán] {m} / {s}", flush=True)
            preds[s][m] = predict(w, kind, data[s], args.imgsz, args.device,
                                  args.out / "preds" / f"{run.replace('.pt', '')}_{s}.npz")
            tps[s][m] = [per_image_tp(g, pr) for g, pr in zip(data[s], preds[s][m])]

    def table(t):
        return {"mAP50": round(t["mAP50"], 4), "mAP50-95": round(t["mAP50-95"], 4),
                "mAP50-95_pm": round(t["mAP50-95_pm"], 4),
                "per_class": {names[c]: {k: round(v, 4) for k, v in d.items()} for c, d in t["per_class"].items()}}

    summary = {"preset": args.preset, "models": {m: str(run_dirs[m] or r) for m, (r, _) in models.items()},
               "test": {}, "test_by_video": {}, "val": {}, "val_by_video": {}, "threshold": {}, "sanity": {}}
    for s in ("val", "test"):
        gts = data[s]
        vids = sorted({g["video"] for g in gts}, key=lambda v: int(v[1:]))
        for m in models:
            t = ap_table(gts, preds[s][m], tps[s][m], list(range(len(gts))), nc)
            summary[s][m] = table(t)
            if s == "val":
                summary.setdefault("conf_from_val", {})[m] = round(best_f1_conf(t), 3)
            summary[f"{s}_by_video"][m] = {}
            for v in vids:
                idx = [i for i, g in enumerate(gts) if g["video"] == v]
                tv = ap_table(gts, preds[s][m], tps[s][m], idx, nc)
                summary[f"{s}_by_video"][m][v] = {"n_img": len(idx), "mAP50": round(tv["mAP50"], 4),
                                                   "mAP50-95": round(tv["mAP50-95"], 4),
                                                   **{f"AP50 {names[c]}": round(d["AP50"], 4) for c, d in tv["per_class"].items()},
                                                   **{f"AP50-95 {names[c]}": round(d["AP50-95"], 4) for c, d in tv["per_class"].items()}}
    # tự kiểm tra với số ultralytics tính trên Kaggle (test_metrics.json)
    for m, (run, kind) in models.items():
        f = (run_dirs[m] / "test_metrics.json") if run_dirs[m] else None
        if f and f.is_file():
            k = json.loads(f.read_text(encoding="utf-8"))
            summary["sanity"][m] = {"kaggle_mAP50-95": k["mAP50-95"], "local_mAP50-95": summary["test"][m]["mAP50-95"],
                                    "note": "Kaggle chấm trên test của dataset lúc train"}
    # ngưỡng conf chọn trên val, áp lên test
    for m in models:
        summary["threshold"][m] = threshold_analysis(data["test"], preds["test"][m], summary["conf_from_val"][m],
                                                     names, args.imgsz)
    gts = data["test"]
    print(f"[bootstrap] {args.boot} lần lấy mẫu lại {len(gts)} ảnh test", flush=True)
    bs = bootstrap(gts, preds["test"], tps["test"], nc, args.boot, names=names)
    summary["bootstrap"] = {m: {k: [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]
                                for k, v in d.items()} for m, d in bs.items()}
    summary["bootstrap_pairs"] = pair_stats(bs, pairs, ["mAP50-95", "mAP50-95_pm", "mAP50"])
    # theo cảnh (gate_v2): AP, ngưỡng conf của val, bootstrap theo cặp TRONG từng cảnh
    scenes = sorted({g["scene"] for g in gts}, key=lambda s: ["gate", "gatehigh", "lane", "basement"].index(s))
    if len(scenes) > 1:
        for key in ("test_by_scene", "threshold_by_scene", "bootstrap_by_scene", "bootstrap_pairs_by_scene",
                    "scene_sizes"):
            summary[key] = {}
        for sc in scenes:
            idx = [i for i, g in enumerate(gts) if g["scene"] == sc]
            sub = [gts[i] for i in idx]
            cnt = np.bincount(np.concatenate([g["cls"] for g in sub]), minlength=nc)
            summary["scene_sizes"][sc] = {"images": len(idx), "instances": {names[c]: int(cnt[c]) for c in range(nc)}}
            summary["test_by_scene"][sc] = {m: table(ap_table(gts, preds["test"][m], tps["test"][m], idx, nc))
                                            for m in models}
            summary["threshold_by_scene"][sc] = {
                m: threshold_analysis(sub, [preds["test"][m][i] for i in idx], summary["conf_from_val"][m], names,
                                      args.imgsz) for m in models}
            print(f"[bootstrap] {sc}: {args.boot} lần lấy mẫu lại {len(idx)} ảnh", flush=True)
            bsc = bootstrap(gts, preds["test"], tps["test"], nc, args.boot, idx=idx, names=names)
            summary["bootstrap_by_scene"][sc] = {
                m: {k: [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]
                    for k, v in d.items() if not np.isnan(v).all()} for m, d in bsc.items()}
            summary["bootstrap_pairs_by_scene"][sc] = pair_stats(
                bsc, pairs, ["mAP50-95", "mAP50-95_pm"] + [f"AP50-95 {n}" for n in names if cnt[names.index(n)] >= FEW])
    summary["size_bins_px960"] = SIZE_BINS[:-1]
    summary["density_bins"] = DENSITY_BINS[:-1]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "analysis.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    plot_all(summary, run_dirs, args.out / "figures", names)
    if "test_by_scene" in summary:
        tab = p["drive"] / "exports" / "tables" / f"{data_root.name}_test.md"
        tab.parent.mkdir(parents=True, exist_ok=True)
        tab.write_text(f"# {data_root.name}: test theo cảnh (sinh bởi scripts/analyze_test.py --preset {args.preset})\n\n"
                       + scene_table_md(summary, names), encoding="utf-8")
        print(f"Đã ghi {tab}")
    print(f"Đã ghi {args.out / 'analysis.json'} và {args.out / 'figures'}")


if __name__ == "__main__":
    main()
