"""E1 (cho slide 'Hướng tiếp cận ban đầu'): B0 có hỏng vì NMS không?

B0 = yolov8s.pt COCO chưa fine-tune. Chấm bằng model.val trên test cổng v6 + v9 (bản id lớp COCO
work/datasets/gate_v2_test_gate_cocoids, sinh bởi eval_test.py --scenes), imgsz 960, classes person/bicycle/
motorcycle, giống hệt cách chấm số chính thức (docs/exp06_07_results.md mục 3). Chỉ đổi NMS iou.

Vì sao: ở cảnh cổng đông, xe máy đi sát nhau. Nếu B0 có thấy xe nhưng NMS (iou 0.7) xóa mất hộp thứ hai đè lên
hộp thứ nhất, thì tăng iou (giữ thêm hộp chồng nhau) sẽ cứu được recall. Nếu tăng tới 0.95 mà recall vẫn thấp,
thì lỗi nằm ở chỗ mô hình không nhận ra vật (domain gap), không phải ở NMS.

Số đọc ra:
  - mAP50, mAP50-95 (3 lớp), mAP50-95 person+motorbike: từ model.val (conf 0.001).
  - Recall tối đa của từng lớp: recall ở conf 0.001 (đường recall-conf của ultralytics, khớp IoU 0.5).
  - Recall và precision ở conf vận hành 0.065: đọc trên cùng đường cong (lọc conf sau NMS cho cùng kết quả
    như chạy với conf 0.065, vì NMS chỉ xóa hộp bởi hộp có conf cao hơn).
  - Như trên, tách riêng v6 (trưa, thưa) và v9 (giờ cao điểm, đông).
Kiểm tra tái lập: ở iou 0.7 phải ra đúng số chính thức (mAP50 0.5124, mAP50-95 0.3331); lệch thì dừng.

Dùng:
  python scripts/nms_sweep_b0.py --limit 5 --out-md <scratch>/e1.md     # chạy thử
  python scripts/nms_sweep_b0.py                                         # đủ -> docs/nms_sweep_b0.md/.json
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "work" / "datasets" / "gate_v2_test_gate_cocoids"
IOUS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
CONF_OP = 0.065
OFFICIAL = {"mAP50": 0.5124, "mAP50-95": 0.3331}       # B0 test_gate, gate_v2_test_official.md
COCO2GATE = {"person": "person", "bicycle": "bicycle", "motorcycle": "motorbike"}
SUBSETS = {"all": "", "v6": "v6_", "v9": "v9_"}


def write_subset_yaml(tmp: Path, name: str, images: list[Path], names: list[str]) -> Path:
    lst = tmp / f"{name}.txt"
    lst.write_text("".join(f"{p.resolve()}\n" for p in images), encoding="utf-8")
    y = tmp / f"{name}.yaml"
    y.write_text(yaml.safe_dump({"path": str(DATA.resolve()), "train": str(lst), "val": str(lst), "test": str(lst),
                                 "nc": len(names), "names": names}, sort_keys=False), encoding="utf-8")
    return y


def count_instances(images: list[Path], coco_names: list[str]) -> dict:
    cnt = {g: 0 for g in COCO2GATE.values()}
    for p in images:
        for ln in (DATA / "labels" / "test" / f"{p.stem}.txt").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                cnt[COCO2GATE[coco_names[int(ln.split()[0])]]] += 1
    return {**cnt, "images": len(images)}


def run_val(model, y: Path, iou: float, imgsz: int, keep: list[int], device, tmp: Path, max_det: int = 300) -> dict:
    m = model.val(data=str(y), split="test", imgsz=imgsz, batch=16, conf=0.001, iou=iou, classes=keep, max_det=max_det,
                  plots=False, verbose=False, device=device, project=str(tmp / "runs"), name="v", exist_ok=True)
    b = m.box
    px = np.asarray(b.px)
    i_max = int(np.searchsorted(px, 0.001))
    i_op = int(np.searchsorted(px, CONF_OP))
    per = {}
    for j, c in enumerate(b.ap_class_index):
        name = COCO2GATE[model.names[int(c)]]
        per[name] = {"AP50": round(float(b.ap50[j]), 4), "AP50-95": round(float(b.ap[j]), 4),
                     "R_max": round(float(b.r_curve[j][i_max]), 4),
                     "R_op": round(float(b.r_curve[j][i_op]), 4), "P_op": round(float(b.p_curve[j][i_op]), 4)}
    pm = [per[c]["AP50-95"] for c in ("person", "motorbike") if c in per]
    return {"mAP50": round(float(b.map50), 4), "mAP50-95": round(float(b.map), 4),
            "mAP50-95_person_motorbike": round(sum(pm) / len(pm), 4) if pm else None, "per_class": per}


def to_md(res: dict, limit: int | None) -> str:
    L = ["# E1: quét ngưỡng IoU của NMS cho B0 (yolov8s COCO, chưa fine-tune) trên test cổng v6 + v9", "",
         f"Sinh bởi `scripts/nms_sweep_b0.py`. model.val, imgsz {res['imgsz']}, conf 0.001, classes person/bicycle/"
         "motorcycle (id COCO), cùng cách chấm số chính thức. Chỉ đổi `iou` của NMS. Recall/precision khớp hộp ở "
         f"IoU 0.5. R max = recall ở conf 0.001 (trần recall); R/P @{CONF_OP} = ở conf vận hành của B0.", ""]
    if limit:
        L += [f"**CHẠY THỬ trên {limit} ảnh, số không dùng được.**", ""]
    inst = res["instances"]
    L += [f"Tập: {inst['all']['images']} ảnh (v6 trưa {inst['v6']['images']} ảnh, v9 cao điểm {inst['v9']['images']} ảnh); "
          f"person {inst['all']['person']}, motorbike {inst['all']['motorbike']}, bicycle {inst['all']['bicycle']}. "
          f"Xe máy/ảnh: v6 {inst['v6']['motorbike'] / max(inst['v6']['images'], 1):.1f}, "
          f"v9 {inst['v9']['motorbike'] / max(inst['v9']['images'], 1):.1f}.", ""]
    rc = res["repro_check"]
    L += [f"**Kiểm tra tái lập (iou 0.7):** mAP50 {rc['got']['mAP50']} / mAP50-95 {rc['got']['mAP50-95']} so với số "
          f"chính thức {OFFICIAL['mAP50']} / {OFFICIAL['mAP50-95']} -> **{'KHỚP' if rc['ok'] else 'KHÔNG KHỚP'}**.", ""]
    L += ["## Bảng chính (cả 120 ảnh)", "",
          "| NMS iou | mAP50 | mAP50-95 | mAP50-95 person+motorbike | R max person | R max motorbike | "
          f"R person @{CONF_OP} | P person @{CONF_OP} | R motorbike @{CONF_OP} | P motorbike @{CONF_OP} |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for iou in IOUS:
        r = res["sweep"][str(iou)]["all"]
        pc = r["per_class"]
        L.append(f"| {iou} | {r['mAP50']} | {r['mAP50-95']} | {r['mAP50-95_person_motorbike']} | "
                 f"{pc['person']['R_max']} | {pc['motorbike']['R_max']} | {pc['person']['R_op']} | "
                 f"{pc['person']['P_op']} | {pc['motorbike']['R_op']} | {pc['motorbike']['P_op']} |")
    L += ["", "mAP và R/P @conf vận hành: max_det mặc định 300 (như số chính thức). R max: chạy lại với max_det 3000, "
          "vì giới hạn 300 hộp/ảnh cắt bớt hộp conf thấp khi iou cao và làm trần recall thấp giả "
          "(R max motorbike với max_det 300: " + ", ".join(
              f"iou {i} {res['sweep'][str(i)]['all']['per_class']['motorbike']['R_max_det300']}" for i in IOUS) + ").",
          "", "## Tách theo độ đông: v6 (trưa) và v9 (giờ cao điểm), lớp motorbike", "",
          f"| NMS iou | v6 AP50 | v6 R max | v6 R @{CONF_OP} | v6 P @{CONF_OP} | v9 AP50 | v9 R max | "
          f"v9 R @{CONF_OP} | v9 P @{CONF_OP} |", "|---|---|---|---|---|---|---|---|---|"]
    for iou in IOUS:
        a, b = (res["sweep"][str(iou)][s]["per_class"].get("motorbike", {}) for s in ("v6", "v9"))
        f = lambda d, k: d.get(k, "–")  # noqa: E731
        L.append(f"| {iou} | {f(a, 'AP50')} | {f(a, 'R_max')} | {f(a, 'R_op')} | {f(a, 'P_op')} | "
                 f"{f(b, 'AP50')} | {f(b, 'R_max')} | {f(b, 'R_op')} | {f(b, 'P_op')} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=str(REPO / "yolov8s.pt"))
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=None, help="chỉ lấy N ảnh đầu mỗi video (chạy thử)")
    ap.add_argument("--out-md", type=Path, default=REPO / "docs" / "nms_sweep_b0.md")
    args = ap.parse_args(argv)

    from ultralytics import YOLO
    model = YOLO(args.weights)
    names = [model.names[i] for i in range(len(model.names))]
    keep = sorted(k for k, v in model.names.items() if v in COCO2GATE)
    cfg = yaml.safe_load((DATA / "data_abs.yaml").read_text(encoding="utf-8"))
    assert cfg["names"] == names, "Thứ tự lớp của tập cocoids khác model"

    all_imgs = sorted((DATA / "images" / "test").glob("*.jpg"))
    subsets = {}
    for s, pre in SUBSETS.items():
        imgs = [p for p in all_imgs if p.name.startswith(pre)] if pre else list(all_imgs)
        if args.limit:   # chạy thử: mọi tập con là N ảnh đầu của v6
            imgs = [p for p in all_imgs if p.name.startswith("v6_")][:args.limit]
        subsets[s] = imgs
    res = {"weights": Path(args.weights).name, "imgsz": args.imgsz, "conf_op": CONF_OP, "limit": args.limit,
           "instances": {s: count_instances(v, names) for s, v in subsets.items()}, "sweep": {}}
    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        yamls = {s: write_subset_yaml(tmp, s, v, names) for s, v in subsets.items()}
        for iou in IOUS:
            res["sweep"][str(iou)] = {}
            for s, y in yamls.items():
                if args.limit and s != "all":
                    res["sweep"][str(iou)][s] = res["sweep"][str(iou)]["all"]
                    continue
                r = run_val(model, y, iou, args.imgsz, keep, args.device, tmp)
                # trần recall: chạy lại với max_det 3000, vì max_det mặc định 300 hộp/ảnh cắt bớt hộp conf thấp
                # khi iou cao (NMS giữ rất nhiều hộp trùng) và làm trần recall thấp giả.
                r3 = run_val(model, y, iou, args.imgsz, keep, args.device, tmp, max_det=3000)
                for c, d in r["per_class"].items():
                    d["R_max_det300"] = d["R_max"]
                    d["R_max"] = r3["per_class"][c]["R_max"]
                res["sweep"][str(iou)][s] = r
                print(f"[iou {iou} {s}] mAP50 {r['mAP50']} mAP50-95 {r['mAP50-95']} "
                      f"R_max moto {r['per_class'].get('motorbike', {}).get('R_max')}  ({time.time() - t0:.0f}s)",
                      flush=True)
            if iou == 0.7 and not args.limit:
                got = res["sweep"]["0.7"]["all"]
                ok = all(abs(got[k] - v) < 6e-4 for k, v in OFFICIAL.items())
                res["repro_check"] = {"got": {k: got[k] for k in OFFICIAL}, "official": OFFICIAL, "ok": ok}
                if not ok:
                    args.out_md.with_suffix(".json").write_text(json.dumps(res, indent=2, ensure_ascii=False),
                                                                encoding="utf-8")
                    raise SystemExit(f"[DỪNG] iou 0.7 không tái lập số chính thức: {got} vs {OFFICIAL}")
    res.setdefault("repro_check", {"got": {k: res["sweep"]["0.7"]["all"][k] for k in OFFICIAL},
                                   "official": OFFICIAL, "ok": False, "note": "chạy thử, không kiểm tra"})
    res["seconds"] = round(time.time() - t0)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.with_suffix(".json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    args.out_md.write_text(to_md(res, args.limit), encoding="utf-8")
    print(f"Đã ghi {args.out_md} và .json ({res['seconds']}s)")


if __name__ == "__main__":
    main()
