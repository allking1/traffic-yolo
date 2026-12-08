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
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--models", nargs="*", default=list(at.MODELS))
    ap.add_argument("--analysis-dir", type=Path, default=p["work"] / "analysis_gate_v1")
    ap.add_argument("--data-root", type=Path, default=p["work"] / "datasets" / "gate_v1")
    ap.add_argument("--split", default="test")
    args = ap.parse_args(argv)

    names = ["person", "bicycle", "motorbike"]
    gts = at.load_split(args.data_root, args.split, names)
    out_dir = args.analysis_dir / "confusion" / f"conf{args.conf:.2f}"
    mats, summary = {}, {}
    for m in args.models:
        run = at.MODELS[m][0].replace(".pt", "")
        cache = args.analysis_dir / "preds" / f"{run}_{args.split}.npz"
        if not cache.is_file():
            raise SystemExit(f"[LỖI] Chưa có {cache}: chạy scripts/analyze_test.py trước")
        preds = list(np.load(cache, allow_pickle=True)["preds"])
        cm = build_matrix(gts, preds, names, args.conf)
        d = out_dir / run
        d.mkdir(parents=True, exist_ok=True)
        cm.plot(normalize=True, save_dir=d)
        cm.plot(normalize=False, save_dir=d)
        mats[m] = cm.matrix.copy()
        summary[m] = {"conf": args.conf, "matrix_pred_x_true": cm.matrix.astype(int).tolist(),
                      "order": names + ["background"]}
        print(f"\n== {m} (conf {args.conf})  hàng = dự đoán, cột = thật [{', '.join(names)}, background]")
        print(cm.matrix.astype(int))
    tag = "" if len(args.models) == len(at.MODELS) else "_" + "_".join(at.MODELS[m][0].replace(".pt", "") for m in args.models)
    plot_grid(mats, names, {m: args.conf for m in mats}, out_dir / f"grid{tag}.png",
              f"Confusion matrix trên tập {args.split} (IoU > 0.5), conf = {args.conf:.2f}")
    (out_dir / f"matrices{tag}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nĐã ghi {out_dir}")


if __name__ == "__main__":
    main()
