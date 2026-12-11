"""Câu hỏi 1 (PLAN.md mục 0.9): model hiện tại gặp domain mới thì kết quả ra sao? Chấm ZERO-SHOT theo từng video.

Model (đều đã có, không train gì thêm): exp02 (YOLOv8s fine-tune trên gate_v1, model chính), mốc so sánh exp03
(YOLO26s fine-tune), B0 v8s và B0 26s (COCO chưa fine-tune). Không model nào từng thấy các video mới.

Nhóm ảnh (nhãn gate_v2, đã duyệt 100%). Ảnh lối giữ xe nằm ở train/val của gate_v2 nhưng điều đó không liên quan:
các model này train trên gate_v1, chưa từng thấy chúng.
  gate        v6 + v9   (test_gate, 120 ảnh)  mốc "trong domain"
  lane_day    v11       90 ảnh, lối giữ xe sáng       } frame chọn ưu tiên cảnh đông (--dense-frac 0.7)
  lane_dusk   v15       130 ảnh, lối giữ xe chạng vạng }
  lane_night  v16       70 ảnh, lối giữ xe tối, đông (frame rải đều theo thời gian)
  gatehigh    v12       100 ảnh, cổng góc cao
  basement    v13 + v14 100 ảnh, tầng hầm (chỉ 4 xe đạp: không kết luận về bicycle)

Cho mỗi nhóm: AP theo lớp; mô tả nhóm (vật/ảnh, chiều cao box trung vị, độ sáng); ở ngưỡng conf của chính model
(chọn trên val gate_v1, lấy từ analysis_gate_v1/analysis.json: đúng model "như hiện tại") thì P/R, loại lỗi, recall
theo cỡ vật, sai số đếm theo ảnh; bootstrap THEO KHỐI 30 s: CI của từng model và hiệu theo cặp trong nhóm.
Cuối cùng: confusion matrix ở conf 0.30 cho model fine-tune (B0 ở ngưỡng riêng), ảnh ghép FP/FN của exp02.

Dùng:
  python -X utf8 scripts/eval_newscene.py --runs-root DL-traffic-kaggle-output-exp02-05/runs \\
      --out "G:/My Drive/DL-traffic/exports/analysis_newscene"
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from PIL import Image

import analyze_test as at
import block_bootstrap as bb
from gatecount.paths import get_paths

GROUPS = {  # tên -> (video, mô tả)
    "gate": (("v6", "v9"), "cổng (test gate_v1)"),
    "lane_day": (("v11",), "lối giữ xe, sáng"),
    "lane_dusk": (("v15",), "lối giữ xe, chạng vạng"),
    "lane_night": (("v16",), "lối giữ xe, tối, đông"),
    "gatehigh": (("v12",), "cổng góc cao"),
    "basement": (("v13", "v14"), "tầng hầm"),
}
MODELS = {k: at.MODELS[k] for k in ("B0 v8s COCO zero-shot", "B0 26s COCO zero-shot", "exp02 v8s COCO",
                                    "exp03 26s COCO")}
PAIRS = [("exp02 v8s COCO", "B0 v8s COCO zero-shot"),      # fine-tune trên cổng có làm kém hơn COCO gốc ở cảnh lạ?
         ("exp03 26s COCO", "B0 26s COCO zero-shot"),
         ("exp03 26s COCO", "exp02 v8s COCO")]             # kiến trúc
NAMES = ["person", "bicycle", "motorbike"]


def select_groups(images: list[dict]) -> dict[str, list[int]]:
    """Chỉ số ảnh của từng nhóm (theo mã video)."""
    return {g: [i for i, im in enumerate(images) if im["video"] in vids] for g, (vids, _) in GROUPS.items()}


def describe(images: list[dict], idx: list[int], imgsz: int) -> dict:
    """Mô tả nhóm: số ảnh, vật/ảnh, chiều cao box trung vị (px ở thang imgsz), độ sáng trung bình (0-255,
    chỉ tính phần trong ROI: bỏ điểm đen tuyệt đối do tô đen ngoài ROI)."""
    hs, objs, lum = {n: [] for n in NAMES}, [], []
    for i in idx:
        g = images[i]
        objs.append(len(g["cls"]))
        sc = imgsz / max(g["w"], g["h"])
        for b, c in zip(g["boxes"], g["cls"]):
            hs[NAMES[c]].append((b[3] - b[1]) * sc)
        a = np.asarray(Image.open(g["path"]).convert("L").reduce(4), float)
        lum.append(a[a > 3].mean() if (a > 3).any() else 0.0)
    return {"images": len(idx), "objects_per_image": round(float(np.mean(objs)), 1),
            "instances": {n: len(v) for n, v in hs.items()},
            "box_h_median_px": {n: (round(float(np.median(v)), 1) if v else None) for n, v in hs.items()},
            "luminance_mean": round(float(np.mean(lum)), 1)}


def main(argv=None):
    p = get_paths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", type=Path, nargs="+", required=True)
    ap.add_argument("--data-root", type=Path, default=p["work"] / "datasets" / "gate_v2")
    ap.add_argument("--conf-from", type=Path,
                    default=p["drive"] / "exports" / "analysis_gate_v1" / "analysis.json",
                    help="analysis.json của gate_v1: ngưỡng conf F1 tối đa trên val gate_v1 của từng model")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--block", type=float, default=30.0)
    ap.add_argument("--official", action="store_true",
                    help="chỉ chạy model.val chính thức cho từng nhóm (ghi <out>/official/...), rồi thoát")
    args = ap.parse_args(argv)

    conf = {m: float(v) for m, v in json.loads(args.conf_from.read_text(encoding="utf-8"))["conf_from_val"].items()
            if m in MODELS}
    images = [im for s in ("train", "val", "test") for im in at.load_split(args.data_root, s, NAMES)]
    groups = select_groups(images)
    with open(args.data_root / "manifest.csv", encoding="utf-8") as fh:
        t_of = {r["file"]: float(r["t_sec"]) for r in csv.DictReader(fh)}
    keys_of_img = bb.blocks_of(images, t_of, args.block)
    run_dirs = {m: (at.find_run(args.runs_root, r) if k == "run" else None) for m, (r, k) in MODELS.items()}
    if args.official:
        official_eval(images, groups, run_dirs, args.data_root, args.out, args.imgsz, args.device)
        return

    # dự đoán theo nhóm (cache), ghép lại thành danh sách song song với `images`
    prs, tps = {}, {}
    for m, (run, kind) in MODELS.items():
        w = run if kind == "coco80" else str(run_dirs[m] / "weights" / "best.pt")
        prs[m] = [None] * len(images)
        for g, idx in groups.items():
            print(f"[dự đoán] {m} / {g} ({len(idx)} ảnh)", flush=True)
            got = at.predict(w, kind, [images[i] for i in idx], args.imgsz, args.device,
                             args.out / "preds" / f"{run.replace('.pt', '')}_{g}.npz")
            for i, pr in zip(idx, got):
                prs[m][i] = pr
        tps[m] = [at.per_image_tp(g, pr) if pr is not None else None for g, pr in zip(images, prs[m])]

    summary = {"conf_from_val_gate_v1": conf, "groups": {}, "block_seconds": args.block,
               "size_bins_px960": at.SIZE_BINS[:-1]}
    for g, idx in groups.items():
        print(f"[nhóm] {g}", flush=True)
        d = {"desc": GROUPS[g][1], "videos": list(GROUPS[g][0]), **describe(images, idx, args.imgsz),
             "ap": {}, "threshold": {}}
        for m in MODELS:
            t = at.ap_table(images, prs[m], tps[m], idx, 3)
            d["ap"][m] = {"mAP50": round(t["mAP50"], 4), "mAP50-95": round(t["mAP50-95"], 4),
                          "mAP50-95_pm": round(t["mAP50-95_pm"], 4),
                          "per_class": {NAMES[c]: {k: round(v, 4) for k, v in x.items()}
                                        for c, x in t["per_class"].items()}}
            d["threshold"][m] = at.threshold_analysis([images[i] for i in idx], [prs[m][i] for i in idx],
                                                      conf[m], NAMES, args.imgsz)
        bs, nb = bb.block_bootstrap(images, prs, tps, idx, keys_of_img, 3, NAMES, args.boot)
        few = [n for n in NAMES if d["instances"][n] < at.FEW]
        keys = ["mAP50-95_pm"] + [f"AP50-95 {n}" for n in NAMES if n not in few]
        d["blocks"] = nb
        d["ci95"] = {m: {k: [round(float(np.nanpercentile(bs[m][k], 2.5)), 4),
                             round(float(np.nanpercentile(bs[m][k], 97.5)), 4)] for k in keys} for m in MODELS}
        d["pairs"] = at.pair_stats(bs, PAIRS, keys)
        d["few_classes"] = few
        summary["groups"][g] = d
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "newscene.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")

    # confusion matrix: fine-tune ở conf 0.30 (như docs/exp02_05_results.md mục 10), B0 ở ngưỡng riêng
    from plot_confusion import build_matrix, plot_grid
    for g, idx in groups.items():
        mats, cof = {}, {}
        for m in MODELS:
            c = conf[m] if m.startswith("B0") else 0.30
            cm = build_matrix([images[i] for i in idx], [prs[m][i] for i in idx], NAMES, c)
            mats[m], cof[m] = cm.matrix.copy(), c
        plot_grid(mats, NAMES, cof, args.out / "confusion" / f"grid_{g}.png",
                  f"Confusion matrix: {g} ({GROUPS[g][1]}), IoU > 0.5")
        summary["groups"][g]["confusion"] = {m: {"conf": cof[m], "matrix_pred_x_true": mats[m].astype(int).tolist()}
                                             for m in MODELS}
    (args.out / "newscene.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    plot_figures(summary, args.out / "figures")
    md = table_md(summary)
    (args.out / "newscene.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"Đã ghi {args.out}")


def official_eval(images: list[dict], groups: dict[str, list[int]], run_dirs: dict, data_root: Path, out: Path,
                  imgsz: int, device) -> None:
    """Số CHÍNH THỨC (model.val, cùng cách tính với Kaggle) cho từng nhóm: ghi danh sách ảnh video_<nhóm>.txt
    + data_video_<nhóm>_abs.yaml trong dataset, chạy evaluate_split (B0: đổi id lớp sang COCO như eval_test.py).
    Kết quả: <out>/official/<model>/<nhóm>/test_metrics.json."""
    import yaml
    from eval_test import GATE_TO_COCO, make_coco_id_test
    from gatecount.evaluate import evaluate_split
    from ultralytics import YOLO
    base = yaml.safe_load((data_root / "data.yaml").read_text(encoding="utf-8"))
    root = data_root.resolve()
    for g, idx in groups.items():
        lst = data_root / f"video_{g}.txt"
        lst.write_text("".join(f"./{Path(images[i]['path']).resolve().relative_to(root).as_posix()}\n" for i in idx),
                       encoding="utf-8")
        y = data_root / f"data_video_{g}_abs.yaml"
        y.write_text(yaml.safe_dump({**base, "path": str(root), "test": lst.name}, sort_keys=False,
                                    allow_unicode=True), encoding="utf-8")
        for m, (run, kind) in MODELS.items():
            dst = out / "official" / run.replace(".pt", "") / g
            if kind == "coco80":
                names = YOLO(run).names
                ty = make_coco_id_test(y, names, data_root.parent / f"newscene_{g}_cocoids")
                keep = sorted({k for k, v in names.items() if v in GATE_TO_COCO.values()})
                evaluate_split(run, ty, dst, split="test", imgsz=imgsz, batch=16, device=device, classes=keep,
                               rename={v: k for k, v in GATE_TO_COCO.items()}, extra={"run": m, "group": g})
            else:
                evaluate_split(run_dirs[m] / "weights" / "best.pt", y, dst, split="test", imgsz=imgsz, batch=16,
                               device=device, extra={"run": m, "group": g})


def table_md(s: dict) -> str:
    L = ["| Nhóm | Ảnh | Vật/ảnh | Box h trung vị person/motorbike (px) | Độ sáng | Model | mAP50-95 (person+motorbike) "
         "[CI] | AP50-95 person | AP50-95 motorbike | AP50-95 bicycle | conf | R person | R motorbike | "
         "Lệch đếm person/ảnh | Lệch đếm motorbike/ảnh |", "|---" * 15 + "|"]
    for g, d in s["groups"].items():
        for k, (m, a) in enumerate(d["ap"].items()):
            th = d["threshold"][m]["per_class"]
            ci = d["ci95"][m]["mAP50-95_pm"]
            pc = a["per_class"]
            bic = pc.get("bicycle", {}).get("AP50-95")
            head = (f"| {g} ({d['desc']}) | {d['images']} | {d['objects_per_image']} | "
                    f"{d['box_h_median_px']['person']} / {d['box_h_median_px']['motorbike']} | {d['luminance_mean']} "
                    if k == 0 else "| | | | | ")
            L.append(head + f"| {m} | {a['mAP50-95_pm']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | "
                     f"{pc['person']['AP50-95']:.3f} | {pc['motorbike']['AP50-95']:.3f} | "
                     + ("–" if bic is None else f"{bic:.3f}" + ("*" if "bicycle" in d["few_classes"] else ""))
                     + f" | {d['threshold'][m]['conf']:.3f} | {th['person']['R']:.3f} | {th['motorbike']['R']:.3f} | "
                     f"{th['person']['count_bias_per_img']:+} | {th['motorbike']['count_bias_per_img']:+} |")
    L.append(f"\n\\* dưới {at.FEW} instance trong nhóm: không đủ mẫu.")
    return "\n".join(L) + "\n"


def plot_figures(s: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    groups = list(s["groups"])
    models = list(MODELS)
    # 1. AP50-95 person và motorbike theo nhóm, có CI theo khối
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    w = 0.8 / len(models)
    for ax, cls in zip(axes, ("person", "motorbike")):
        for i, m in enumerate(models):
            v = [s["groups"][g]["ap"][m]["per_class"][cls]["AP50-95"] for g in groups]
            lo = [s["groups"][g]["ci95"][m][f"AP50-95 {cls}"][0] for g in groups]
            hi = [s["groups"][g]["ci95"][m][f"AP50-95 {cls}"][1] for g in groups]
            x = np.arange(len(groups)) + i * w - 0.4 + w / 2
            ax.bar(x, v, w, label=m, yerr=[np.array(v) - lo, np.array(hi) - v], capsize=2)
        ax.set_xticks(range(len(groups)), groups, rotation=15)
        ax.set_title(f"AP50-95 {cls} (zero-shot; CI 95% bootstrap theo khối 30 s)", fontsize=9)
        ax.grid(alpha=.3, axis="y")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "ap_by_group.png", dpi=150)
    plt.close(fig)
    # 2. recall theo cỡ vật của exp02 ở ngưỡng conf của nó, từng nhóm
    labels = ([f"<{at.SIZE_BINS[1]}"] + [f"{at.SIZE_BINS[i]}-{at.SIZE_BINS[i + 1]}" for i in range(1, len(at.SIZE_BINS) - 2)]
              + [f">={at.SIZE_BINS[-2]}"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, cls in zip(axes, ("person", "motorbike")):
        for g in groups:
            th = s["groups"][g]["threshold"]["exp02 v8s COCO"]["per_class"][cls]
            r = [None if (n or 0) < 20 else v for v, n in zip(th["recall_by_size"], th["n_by_size"])]
            ax.plot(labels, [np.nan if v is None else v for v in r], marker="o", label=g)
        ax.set_title(f"exp02: recall {cls} theo chiều cao box (px @960), conf {s['conf_from_val_gate_v1']['exp02 v8s COCO']}",
                     fontsize=9)
        ax.set_ylim(0, 1)
        ax.grid(alpha=.3)
    axes[0].set_ylabel("Recall (bỏ ô có < 20 box)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "exp02_recall_by_size.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
