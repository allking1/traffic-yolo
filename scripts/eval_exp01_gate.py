"""E2 (cho slide 'Hướng tiếp cận ban đầu'): exp01 (fine-tune trên dữ liệu công khai) đếm xe trên ảnh cổng ra sao?

exp01 = YOLO11s fine-tune trên Intersection Traffic + SoICT-24 (public_v0), lớp bicycle/motorbike/car/large_vehicle,
KHÔNG có person, hộp xe máy bao cả người lái. Nhãn của nhóm theo quy ước COCO (hộp xe chỉ bao xe, người lái là
person riêng), nên AP của exp01 trên nhãn nhóm không công bằng (IoU thấp vì khác quy ước hộp). Vì vậy so theo
SỐ ĐẾM mỗi khung hình, không phụ thuộc độ khít của hộp:
  - Mỗi ảnh i, lớp c: ŷ_i = số hộp dự đoán lớp c (sau NMS, conf >= ngưỡng), y_i = số hộp nhãn lớp c.
  - Sai số tương đối Σ|ŷ−y| / Σy; độ lệch có dấu Σ(ŷ−y) / Σy (dương = đếm dư); MAE = trung bình |ŷ−y| mỗi ảnh.
So với B0 (yolov8s COCO, conf 0.065, imgsz 960) và exp06 (model cuối, conf 0.467, imgsz 960) trên cùng 120 ảnh
test cổng (gate_v2/test_gate.txt: v6 trưa + v9 cao điểm). exp01: imgsz 640 (như lúc train), conf 0.25 (mặc định).

Lỗi "người đi bộ thành xe máy": người đi bộ = hộp person trong nhãn mà tâm cạnh đáy KHÔNG nằm trong hộp motorbike
hay bicycle nào của nhãn (tức không phải người lái/người đạp xe). Đếm số hộp motorbike dự đoán có IoU >= 0.5 với
một hộp người đi bộ; và trong số đó, bao nhiêu hộp không khớp (IoU >= 0.5) hộp motorbike nào của nhãn (lỗi thuần).

Dùng:
  python scripts/eval_exp01_gate.py --limit 5 --out-md <scratch>/e2.md --fig-dir <scratch>/fig   # chạy thử
  python scripts/eval_exp01_gate.py      # đủ -> docs/exp01_gate_count.md/.json, docs/figures/exp01_gate/
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "work" / "datasets" / "gate_v2"
GT_NAMES = {0: "person", 1: "bicycle", 2: "motorbike"}          # configs/data/gate_classes.yaml
EXP01 = "G:/My Drive/DL-traffic/runs/exp01_y11s_640_public_v0/weights/best.pt"
MODELS = {   # tên: (trọng số, imgsz, conf, ánh xạ tên lớp của model -> tên lớp dự án)
    "exp01": (EXP01, 640, 0.25, {"motorbike": "motorbike", "bicycle": "bicycle"}),
    "B0": (str(REPO / "yolov8s.pt"), 960, 0.065, {"motorcycle": "motorbike", "bicycle": "bicycle"}),
    "exp06": (str(REPO / "weights" / "exp06.pt"), 960, 0.467, {"motorbike": "motorbike", "bicycle": "bicycle"}),
}
CLASSES = ["motorbike", "bicycle"]


def read_gt(img: Path) -> dict[str, np.ndarray]:
    """Hộp nhãn (xyxy, pixel) theo lớp."""
    import cv2
    h, w = cv2.imread(str(img)).shape[:2]
    out = {n: [] for n in GT_NAMES.values()}
    for ln in (DATA / "labels" / "test" / f"{img.stem}.txt").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        c, x, y, bw, bh = ln.split()[:5]
        x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
        out[GT_NAMES[int(c)]].append([x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2])
    return {k: np.array(v, dtype=float).reshape(-1, 4) for k, v in out.items()}


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def pedestrians(gt: dict[str, np.ndarray]) -> np.ndarray:
    """Hộp person mà tâm cạnh đáy không nằm trong hộp motorbike/bicycle nào của nhãn."""
    veh = np.concatenate([gt["motorbike"], gt["bicycle"]])
    p = gt["person"]
    if len(p) == 0 or len(veh) == 0:
        return p
    bx, by = (p[:, 0] + p[:, 2]) / 2, p[:, 3]
    inside = ((bx[:, None] >= veh[None, :, 0]) & (bx[:, None] <= veh[None, :, 2])
              & (by[:, None] >= veh[None, :, 1]) & (by[:, None] <= veh[None, :, 3])).any(1)
    return p[~inside]


def predict(name: str, images: list[Path], device) -> list[dict[str, np.ndarray]]:
    from ultralytics import YOLO
    w, imgsz, conf, cmap = MODELS[name]
    model = YOLO(w)
    keep = [k for k, v in model.names.items() if v in cmap]
    out = []
    for i in range(0, len(images), 8):
        for r in model.predict([str(p) for p in images[i:i + 8]], imgsz=imgsz, conf=conf, classes=keep,
                               device=device, verbose=False):
            xyxy, cls = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
            out.append({c: xyxy[np.array([cmap[model.names[k]] == c for k in cls], dtype=bool)].reshape(-1, 4)
                        for c in CLASSES})
    return out


def count_stats(pred: list[int], gt: list[int]) -> dict:
    p, g = np.array(pred), np.array(gt)
    s = max(int(g.sum()), 1)
    return {"sum_pred": int(p.sum()), "sum_gt": int(g.sum()), "rel_err": round(float(np.abs(p - g).sum() / s), 4),
            "bias": round(float((p - g).sum() / s), 4), "mae": round(float(np.abs(p - g).mean()), 3)}


def draw(img: Path, gt: dict, ped: np.ndarray, pred: dict, bad: np.ndarray, out: Path, title: str) -> None:
    """Vẽ nhãn xe máy, nhãn người đi bộ, hộp xe máy của exp01 (tô đậm hộp trùng người đi bộ). Cắt bỏ vùng mask
    đen của ảnh, chú thích (có dấu) ở dải trên cùng."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.open(img).convert("RGB")
    arr = np.asarray(im)
    ys, xs = np.nonzero(arr.max(2) > 20)
    x0, y0, x1, y1 = max(xs.min() - 10, 0), max(ys.min() - 10, 0), min(xs.max() + 10, im.width), min(ys.max() + 10, im.height)
    im = im.crop((x0, y0, x1, y1))
    d = ImageDraw.Draw(im)
    th = max(3, im.width // 400)

    def box(b, col, t):
        d.rectangle([b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0], outline=col, width=t)

    for b in gt["motorbike"]:
        box(b, (0, 200, 0), th)
    for b in ped:
        box(b, (0, 160, 255), th)
    for k, b in enumerate(pred["motorbike"]):
        box(b, (255, 0, 255) if bad[k] else (255, 0, 0), th + 3 if bad[k] else th)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", max(18, im.width // 60))
    except OSError:
        font = ImageFont.load_default()
    fs = font.size if hasattr(font, "size") else 12
    legend = [("Nhãn xe máy (chỉ bao xe)", (0, 200, 0)), ("Nhãn người đi bộ", (0, 160, 255)),
              ("exp01: xe máy", (255, 0, 0)), ("exp01: xe máy trùng người đi bộ (IoU ≥ 0.5)", (255, 0, 255))]
    band = int(fs * 1.6) * 2 + 10
    canvas = Image.new("RGB", (im.width, im.height + band), (255, 255, 255))
    canvas.paste(im, (0, band))
    dc = ImageDraw.Draw(canvas)
    dc.text((10, 5), title, fill=(0, 0, 0), font=font)
    x = 10
    yl = 5 + int(fs * 1.6)
    for t, c in legend:
        dc.rectangle([x, yl + 2, x + fs, yl + fs + 2], fill=c)
        dc.text((x + fs + 8, yl), t, fill=(0, 0, 0), font=font)
        x += fs + 8 + int(dc.textlength(t, font=font)) + 30
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=90)


def to_md(res: dict) -> str:
    L = ["# E2: exp01 (fine-tune trên dữ liệu công khai) đếm xe trên ảnh test cổng v6 + v9", "",
         "Sinh bởi `scripts/eval_exp01_gate.py`. Không dùng AP: hộp xe máy của exp01 bao cả người lái, nhãn nhóm chỉ "
         "bao xe. So theo số hộp mỗi khung hình (đếm theo ảnh, không tracking). Sai số tương đối = Σ|ŷ−y|/Σy; "
         "độ lệch = Σ(ŷ−y)/Σy (dương = đếm dư); MAE = trung bình |ŷ−y| mỗi ảnh.", ""]
    if res["limit"]:
        L += [f"**CHẠY THỬ trên {res['limit']} ảnh, số không dùng được.**", ""]
    L += [f"Tập: {res['n_images']} ảnh (v6 trưa + v9 cao điểm). Nhãn: motorbike {res['gt_total']['motorbike']}, "
          f"bicycle {res['gt_total']['bicycle']}, person {res['gt_total']['person']} "
          f"(trong đó người đi bộ {res['gt_total']['pedestrian']}).", "",
          "| Model | Dữ liệu train | imgsz | conf | Lớp | Σŷ / Σy | Sai số tương đối | Độ lệch có dấu | MAE/ảnh |",
          "|---|---|---|---|---|---|---|---|---|"]
    train = {"exp01": "IT + SoICT-24 (công khai)", "B0": "COCO, chưa fine-tune", "exp06": "gate_v2 (nhóm tự quay)"}
    for m, d in res["models"].items():
        for c in CLASSES:
            s = d["count"]["all"][c]
            L.append(f"| {m} | {train[m]} | {d['imgsz']} | {d['conf']} | {c} | {s['sum_pred']} / {s['sum_gt']} | "
                     f"{s['rel_err']:.1%} | {s['bias']:+.1%} | {s['mae']} |" if s["sum_gt"] else
                     f"| {m} | {train[m]} | {d['imgsz']} | {d['conf']} | {c} | {s['sum_pred']} / 0 | – | – | {s['mae']} |")
    L += ["", "## Xe máy theo video", "", "| Model | v6: Σŷ / Σy | v6: sai số tương đối | v6: độ lệch | "
          "v9: Σŷ / Σy | v9: sai số tương đối | v9: độ lệch |", "|---|---|---|---|---|---|---|"]
    for m, d in res["models"].items():
        a, b = d["count"]["v6"]["motorbike"], d["count"]["v9"]["motorbike"]
        L.append(f"| {m} | {a['sum_pred']} / {a['sum_gt']} | {a['rel_err']:.1%} | {a['bias']:+.1%} | "
                 f"{b['sum_pred']} / {b['sum_gt']} | {b['rel_err']:.1%} | {b['bias']:+.1%} |")
    L += ["", "## Người đi bộ bị gán thành xe máy", "",
          "Người đi bộ = hộp person của nhãn có tâm cạnh đáy không nằm trong hộp motorbike/bicycle nào của nhãn. "
          "\"Thuần\" = hộp đó không khớp (IoU >= 0.5) hộp xe máy nào của nhãn.", "",
          "| Model | Hộp motorbike dự đoán | Trùng người đi bộ (IoU >= 0.5) | Trong đó thuần | % hộp motorbike dự đoán | "
          "Số người đi bộ bị phủ |", "|---|---|---|---|---|---|"]
    for m, d in res["models"].items():
        q = d["ped_as_moto"]
        L.append(f"| {m} | {q['pred_moto']} | {q['hit']} | {q['hit_pure']} | {q['hit_pure'] / max(q['pred_moto'], 1):.1%} | "
                 f"{q['peds_covered']} / {res['gt_total']['pedestrian']} |")
    if res.get("figure"):
        L += ["", f"Hình minh họa: [`{res['figure']}`]({res['figure'].removeprefix('docs/')}) "
              f"({res['figure_note']})."]
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-md", type=Path, default=REPO / "docs" / "exp01_gate_count.md")
    ap.add_argument("--fig-dir", type=Path, default=REPO / "docs" / "figures" / "exp01_gate")
    args = ap.parse_args(argv)

    images = [DATA / ln.strip().removeprefix("./") for ln in (DATA / "test_gate.txt").read_text(encoding="utf-8")
              .splitlines() if ln.strip()]
    if args.limit:
        images = images[:args.limit]
    vid = [p.name.split("_")[0] for p in images]
    gts = [read_gt(p) for p in images]
    peds = [pedestrians(g) for g in gts]
    res = {"limit": args.limit, "n_images": len(images), "models": {},
           "gt_total": {**{c: int(sum(len(g[c]) for g in gts)) for c in GT_NAMES.values()},
                        "pedestrian": int(sum(len(p) for p in peds))}}
    preds = {}
    t0 = time.time()
    for m in MODELS:
        preds[m] = predict(m, images, args.device)
        w, imgsz, conf, _ = MODELS[m]
        d = {"weights": w, "imgsz": imgsz, "conf": conf, "count": {}}
        for sub in ("all", "v6", "v9"):
            idx = [i for i, v in enumerate(vid) if sub == "all" or v == sub]
            d["count"][sub] = {c: count_stats([len(preds[m][i][c]) for i in idx], [len(gts[i][c]) for i in idx])
                               for c in CLASSES}
        hit = hit_pure = covered = n_moto = 0
        per_img_bad = []
        for i in range(len(images)):
            pm = preds[m][i]["motorbike"]
            n_moto += len(pm)
            ip = iou_matrix(pm, peds[i])
            ig = iou_matrix(pm, gts[i]["motorbike"])
            h = ip.max(1) >= 0.5 if ip.size else np.zeros(len(pm), bool)
            g = ig.max(1) >= 0.5 if ig.size else np.zeros(len(pm), bool)
            hit += int(h.sum())
            hit_pure += int((h & ~g).sum())
            covered += int((ip.max(0) >= 0.5).sum()) if ip.size else 0
            per_img_bad.append(h & ~g)
        d["ped_as_moto"] = {"pred_moto": n_moto, "hit": hit, "hit_pure": hit_pure, "peds_covered": covered}
        d["_bad"] = per_img_bad
        res["models"][m] = d
        print(f"[{m}] moto {d['count']['all']['motorbike']}  ped->moto {d['ped_as_moto']}  ({time.time() - t0:.0f}s)",
              flush=True)

    # hình: ảnh có nhiều hộp "người đi bộ thành xe máy" (thuần) nhất của exp01; hòa thì lấy ảnh đếm lệch nhiều hơn
    bad = res["models"]["exp01"]["_bad"]
    score = [(int(b.sum()), abs(len(preds["exp01"][i]["motorbike"]) - len(gts[i]["motorbike"])), -i)
             for i, b in enumerate(bad)]
    k = -max(score)[2]
    out = args.fig_dir / f"exp01_vs_labels_{images[k].stem}.jpg"
    note = (f"{images[k].name}: exp01 {len(preds['exp01'][k]['motorbike'])} hộp xe máy, nhãn "
            f"{len(gts[k]['motorbike'])} xe máy; {int(bad[k].sum())} hộp exp01 trùng người đi bộ")
    draw(images[k], gts[k], peds[k], preds["exp01"][k], bad[k], out,
         f"exp01 (YOLO11s train trên IT + SoICT-24, conf 0.25) so với nhãn của nhóm, ảnh {images[k].stem}")
    try:
        res["figure"] = out.resolve().relative_to(REPO).as_posix()
    except ValueError:
        res["figure"] = str(out)
    res["figure_note"] = note
    for d in res["models"].values():
        d.pop("_bad")
    res["seconds"] = round(time.time() - t0)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.with_suffix(".json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    args.out_md.write_text(to_md(res), encoding="utf-8")
    print(f"Đã ghi {args.out_md}, .json và {out} ({res['seconds']}s)")


if __name__ == "__main__":
    main()
