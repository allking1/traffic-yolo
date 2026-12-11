"""Vẽ lại confusion matrix trên tập test ở một ngưỡng conf có ý nghĩa (mặc định 0.30), từ dự đoán đã cache
bởi scripts/analyze_test.py (không chạy lại model).

Vì sao phải vẽ lại: confusion matrix do `model.val` sinh ra dùng conf = 0.001 (ngưỡng để tính mAP), nên hàng
"background" (FP) phình tới hàng chục nghìn box và không phản ánh lúc dùng thật.

Vì sao conf = 0.30 (quét trên VAL, không nhìn test; xem docs/exp02_05_results.md mục 10):
- cả 4 model fine-tune đạt 98-100% F1 tối đa của chúng trên val ở 0.30 (ngưỡng tối ưu riêng 0.26-0.39);
- độ lệch đếm trên val quanh 0.30 nhỏ nhất (person -6..+3%, motorbike -9..+5%);
- một ngưỡng chung cho mọi model thì các ma trận so sánh trực tiếp được.
Model COCO zero-shot cho conf rất thấp trên ảnh tô đen ngoài ROI, nên vẽ thêm bản phụ ở ngưỡng tối ưu của nó.

Ghép box giống ultralytics `ConfusionMatrix.process_batch`: IoU > 0.5, tham lam theo conf, không phân biệt lớp khi
ghép (để đếm được nhầm lớp). Cột = lớp thật, hàng = lớp dự đoán; bản normalized chia theo cột.

Dùng:
  python -X utf8 scripts/plot_confusion.py --conf 0.30
  python -X utf8 scripts/plot_confusion.py --conf 0.07 --models "B0 v8s COCO zero-shot" "B0 26s COCO zero-shot"
  python -X utf8 scripts/plot_confusion.py --preset gate_v2 --conf val --scene basement \\
      --analysis-dir "G:/My Drive/DL-traffic/exports/analysis_gate_v2"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import torch

import analyze_test as at
from gatecount.paths import get_paths


def build_matrix(gts, preds, names, conf, iou_thres=0.5):
    from ultralytics.utils.metrics import ConfusionMatrix
    cm = ConfusionMatrix(names={i: n for i, n in enumerate(names)})
    for g, p in zip(gts, preds):
        det = {"cls": torch.tensor(p["cls"], dtype=torch.float32), "conf": torch.tensor(p["conf"], dtype=torch.float32),
               "bboxes": torch.tensor(p["boxes"], dtype=torch.float32)}
        batch = {"cls": torch.tensor(g["cls"], dtype=torch.float32), "bboxes": torch.tensor(g["boxes"], dtype=torch.float32)}
        cm.process_batch(det, batch, conf=conf, iou_thres=iou_thres)
    return cm


def plot_grid(mats: dict[str, np.ndarray], names: list[str], conf_of: dict[str, float], out: Path, title: str):
    """Lưới ma trận: ô ghi số box và % theo cột (lớp thật). Cột background: % của tổng FP."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = names + ["background"]
    n = len(mats)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.6 * rows), squeeze=False)
    for ax, (m, mat) in zip(axes.flat, mats.items()):
        colsum = mat.sum(0, keepdims=True)
        norm = mat / np.maximum(colsum, 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if i == mat.shape[0] - 1 and j == mat.shape[1] - 1:
                    continue
                v = int(mat[i, j])
                ax.text(j, i, f"{v}\n{norm[i, j]:.0%}" if v else "", ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xticks(range(len(labels)), labels, rotation=30, fontsize=8)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.set_xlabel("Lớp thật", fontsize=8)
        ax.set_ylabel("Lớp dự đoán", fontsize=8)
        ax.set_title(f"{m} (conf {conf_of[m]:.2f})", fontsize=9)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv=None):
    p = get_paths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conf", default="0.30",
                    help="ngưỡng conf chung (ví dụ 0.30), hoặc 'val' = ngưỡng F1 tối đa trên val của từng model "
                         "(đọc conf_from_val trong analysis.json)")
    ap.add_argument("--preset", choices=list(at.PRESETS), default="gate_v1")
    ap.add_argument("--models", nargs="*", default=None, help="mặc định: mọi model của preset")
    ap.add_argument("--analysis-dir", type=Path, default=None, help="mặc định <work>/analysis_<preset>")
    ap.add_argument("--data-root", type=Path, default=None, help="mặc định <work>/datasets/<preset>")
    ap.add_argument("--split", default="test")
    ap.add_argument("--scene", default="all", help="chỉ lấy ảnh của một cảnh (gate, gatehigh, basement); gate_v2")
    args = ap.parse_args(argv)
    models_all = at.PRESETS[args.preset][0]
    models = args.models or list(models_all)
    adir = args.analysis_dir or p["work"] / f"analysis_{args.preset}"
    data_root = args.data_root or p["work"] / "datasets" / args.preset

    names = ["person", "bicycle", "motorbike"]
    gts = at.load_split(data_root, args.split, names)
    keep = [i for i, g in enumerate(gts) if args.scene == "all" or g["scene"] == args.scene]
    if not keep:
        raise SystemExit(f"[LỖI] Không có ảnh nào của cảnh {args.scene!r} trong {args.split}")
    gts = [gts[i] for i in keep]
    if args.conf == "val":
        cv = json.loads((adir / "analysis.json").read_text(encoding="utf-8"))["conf_from_val"]
        conf_of = {m: float(cv[m]) for m in models}
        ctag = "confval"
    else:
        conf_of = {m: float(args.conf) for m in models}
        ctag = f"conf{float(args.conf):.2f}"
    out_dir = adir / "confusion" / (ctag if args.scene == "all" else f"{ctag}_{args.scene}")
    mats, summary = {}, {}
    for m in models:
        run = models_all[m][0].replace(".pt", "")
        cache = adir / "preds" / f"{run}_{args.split}.npz"
        if not cache.is_file():
            raise SystemExit(f"[LỖI] Chưa có {cache}: chạy scripts/analyze_test.py trước")
        preds = list(np.load(cache, allow_pickle=True)["preds"])
        preds = [preds[i] for i in keep]
        cm = build_matrix(gts, preds, names, conf_of[m])
        d = out_dir / run
        d.mkdir(parents=True, exist_ok=True)
        cm.plot(normalize=True, save_dir=d)
        cm.plot(normalize=False, save_dir=d)
        mats[m] = cm.matrix.copy()
        summary[m] = {"conf": conf_of[m], "scene": args.scene, "n_images": len(gts),
                      "matrix_pred_x_true": cm.matrix.astype(int).tolist(), "order": names + ["background"]}
        print(f"\n== {m} (conf {conf_of[m]:.3f}, {args.scene})  hàng = dự đoán, cột = thật [{', '.join(names)}, background]")
        print(cm.matrix.astype(int))
    tag = "" if len(models) == len(models_all) else "_" + "_".join(models_all[m][0].replace(".pt", "") for m in models)
    title = (f"Confusion matrix trên tập {args.split}" + ("" if args.scene == "all" else f" / cảnh {args.scene}")
             + f" (IoU > 0.5), " + ("conf chọn trên val" if args.conf == "val" else f"conf = {float(args.conf):.2f}"))
    plot_grid(mats, names, conf_of, out_dir / f"grid{tag}.png", title)
    (out_dir / f"matrices{tag}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nĐã ghi {out_dir}")


if __name__ == "__main__":
    main()
