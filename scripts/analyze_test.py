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

Dùng:
  python -X utf8 scripts/analyze_test.py --runs-root DL-traffic-kaggle-output/runs --out <thư mục>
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


# ---------------------------------------------------------------- dữ liệu
def load_split(root: Path, split: str, names: list[str]) -> list[dict]:
    """GT của một tập: mỗi ảnh có path, video, boxes (xyxy pixel ảnh gốc), cls."""
    from PIL import Image
    out = []
    for img in sorted((root / "images" / split).glob("*.jpg")):
        with Image.open(img) as im:
            w, h = im.size
        rows = [ln.split() for ln in (root / "labels" / split / f"{img.stem}.txt").read_text().splitlines() if ln.strip()]
        a = np.array(rows, float).reshape(-1, 5)
        xyxy = np.stack([(a[:, 1] - a[:, 3] / 2) * w, (a[:, 2] - a[:, 4] / 2) * h,
                         (a[:, 1] + a[:, 3] / 2) * w, (a[:, 2] + a[:, 4] / 2) * h], 1) if len(a) else np.zeros((0, 4))
        out.append({"path": img, "name": img.name, "video": img.name.split("_")[0], "w": w, "h": h,
                    "boxes": xyxy, "cls": a[:, 0].astype(int)})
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


def bootstrap(gts, prs_by_model, tps_by_model, nc, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    n = len(gts)
    samples = {m: {"mAP50-95": [], "mAP50": [], "mAP50-95_pm": []} for m in prs_by_model}
    for _ in range(n_boot):
        idx = list(rng.integers(0, n, n))
        for m in prs_by_model:
            t = ap_table(gts, prs_by_model[m], tps_by_model[m], idx, nc)
            for k in samples[m]:
                samples[m][k].append(t[k])
    return {m: {k: np.array(v) for k, v in d.items()} for m, d in samples.items()}


# ---------------------------------------------------------------- hình
def plot_all(summary, runs_root: Path, out: Path, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    models = list(summary["test"].keys())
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
    labels = [f"<{SIZE_BINS[1]}"] + [f"{SIZE_BINS[i]}-{SIZE_BINS[i + 1]}" for i in range(1, len(SIZE_BINS) - 2)] + [f">={SIZE_BINS[-2]}"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, cname in zip(axes, ["person", "motorbike"]):
        for m in models:
            r = summary["threshold"][m]["per_class"][cname]["recall_by_size"]
            ax.plot(labels, [np.nan if v is None else v for v in r], marker="o", label=m)
        ax.set_title(f"Recall theo chiều cao box (px @960): {cname}")
        ax.set_ylim(0, 1)
        ax.grid(alpha=.3)
    axes[0].set_ylabel("Recall (ngưỡng conf chọn trên val)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "recall_by_size.png", dpi=150)
    plt.close(fig)
    # 3. mAP50-95 val theo epoch
    fig, ax = plt.subplots(figsize=(8, 4))
    for m, (run, kind) in MODELS.items():
        f = runs_root / run / "results.csv"
        if kind != "run" or not f.is_file():
            continue
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(open(f))]
        ax.plot([int(float(r["epoch"])) for r in rows], [float(r["metrics/mAP50-95(B)"]) for r in rows], label=m)
    ax.set_xlabel("epoch")
    ax.set_ylabel("mAP50-95 (val)")
    ax.grid(alpha=.3)
    ax.legend()
    ax.set_title("Quá trình train: mAP50-95 trên val")
    fig.tight_layout()
    fig.savefig(out / "val_curves.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main(argv=None):
    p = get_paths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=p["work"] / "datasets" / "gate_v1")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--boot", type=int, default=500)
    args = ap.parse_args(argv)

    names = yaml.safe_load((args.data_root / "data.yaml").read_text(encoding="utf-8"))["names"]
    nc = len(names)
    data = {s: load_split(args.data_root, s, names) for s in ("val", "test")}
    preds, tps = defaultdict(dict), defaultdict(dict)
    for m, (run, kind) in MODELS.items():
        w = run if kind == "coco80" else str(args.runs_root / run / "weights" / "best.pt")
        for s in ("val", "test"):
            print(f"[dự đoán] {m} / {s}", flush=True)
            preds[s][m] = predict(w, kind, data[s], args.imgsz, args.device,
                                  args.out / "preds" / f"{run.replace('.pt', '')}_{s}.npz")
            tps[s][m] = [per_image_tp(g, pr) for g, pr in zip(data[s], preds[s][m])]

    summary = {"test": {}, "test_by_video": {}, "val": {}, "val_by_video": {}, "threshold": {}, "sanity": {}}
    for s in ("val", "test"):
        gts = data[s]
        vids = sorted({g["video"] for g in gts}, key=lambda v: int(v[1:]))
        for m in MODELS:
            t = ap_table(gts, preds[s][m], tps[s][m], list(range(len(gts))), nc)
            summary[s][m] = {"mAP50": round(t["mAP50"], 4), "mAP50-95": round(t["mAP50-95"], 4),
                             "mAP50-95_pm": round(t["mAP50-95_pm"], 4),
                             "per_class": {names[c]: {k: round(v, 4) for k, v in d.items()} for c, d in t["per_class"].items()}}
            if s == "val":
                summary.setdefault("conf_from_val", {})[m] = round(best_f1_conf(t), 3)
            summary[f"{s}_by_video"][m] = {}
            for v in vids:
                idx = [i for i, g in enumerate(gts) if g["video"] == v]
                tv = ap_table(gts, preds[s][m], tps[s][m], idx, nc)
                summary[f"{s}_by_video"][m][v] = {"n_img": len(idx), "mAP50": round(tv["mAP50"], 4),
                                                   "mAP50-95": round(tv["mAP50-95"], 4),
                                                   **{f"AP50 {names[c]}": round(d["AP50"], 4) for c, d in tv["per_class"].items()}}
    # tự kiểm tra với số của Kaggle
    for m, (run, kind) in MODELS.items():
        name = run if kind == "run" else f"baseline0_{run.replace('.pt', '')}_{args.imgsz}_test"
        f = args.runs_root / name / "test_metrics.json"
        if f.is_file():
            k = json.loads(f.read_text(encoding="utf-8"))
            summary["sanity"][m] = {"kaggle_mAP50-95": k["mAP50-95"], "local_mAP50-95": summary["test"][m]["mAP50-95"]}
    # ngưỡng conf chọn trên val, áp lên test
    for m in MODELS:
        summary["threshold"][m] = threshold_analysis(data["test"], preds["test"][m], summary["conf_from_val"][m],
                                                     names, args.imgsz)
    # bootstrap
    print(f"[bootstrap] {args.boot} lần lấy mẫu lại 120 ảnh test", flush=True)
    bs = bootstrap(data["test"], preds["test"], tps["test"], nc, args.boot)
    summary["bootstrap"] = {m: {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
                                for k, v in d.items()} for m, d in bs.items()}
    summary["bootstrap_pairs"] = {}
    for a, b in PAIRS:
        d = {}
        for k in ("mAP50-95", "mAP50-95_pm", "mAP50"):
            diff = bs[a][k] - bs[b][k]
            d[k] = {"mean_diff": round(float(diff.mean()), 4),
                    "ci95": [round(float(np.percentile(diff, 2.5)), 4), round(float(np.percentile(diff, 97.5)), 4)],
                    "P(a>b)": round(float((diff > 0).mean()), 3)}
        summary["bootstrap_pairs"][f"{a} - {b}"] = d
    summary["size_bins_px960"] = SIZE_BINS[:-1]
    summary["density_bins"] = DENSITY_BINS[:-1]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "analysis.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    plot_all(summary, args.runs_root, args.out / "figures", names)
    print(f"Đã ghi {args.out / 'analysis.json'} và {args.out / 'figures'}")


if __name__ == "__main__":
    main()
