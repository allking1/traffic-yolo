"""Đánh giá một model trên một tập (mặc định: test cổng trường) và lưu metric ra JSON.

Dùng chung cho scripts/train.py (tự đánh giá test sau khi train) và scripts/eval_test.py (baseline COCO,
bảng tổng hợp). Mọi con số trong báo cáo lấy từ file JSON này, không chép tay từ log.

Vì sao đánh giá test riêng: ultralytics chỉ val trên tập `val` trong lúc train (để chọn best.pt). Tập test
(v6 trưa + v9 cao điểm, video ngày 07/12) không được nhìn thấy khi chọn epoch, nên mới là con số trung thực.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

METRICS_FILE = "test_metrics.json"


def model_complexity(model, imgsz: int) -> dict:
    """Số tham số (triệu) và GFLOPs ở đúng imgsz dùng để train/đánh giá."""
    try:
        from ultralytics.utils.torch_utils import get_flops, get_num_params
        return {"params_M": round(get_num_params(model.model) / 1e6, 2),
                "gflops": round(float(get_flops(model.model, imgsz)), 1)}
    except Exception:  # noqa: BLE001  (chỉ là thông tin phụ, không được làm hỏng bước đánh giá)
        return {}


def summarize(metrics, names: dict[int, str]) -> dict:
    """Rút gọn DetMetrics của ultralytics thành dict thuần (JSON được)."""
    box = metrics.box
    per_class = {}
    for i, c in enumerate(box.ap_class_index):
        c = int(c)
        per_class[names[c]] = {"P": round(float(box.p[i]), 4), "R": round(float(box.r[i]), 4),
                               "AP50": round(float(box.ap50[i]), 4), "AP50-95": round(float(box.ap[i]), 4)}
    return {
        "P": round(float(box.mp), 4), "R": round(float(box.mr), 4),
        "mAP50": round(float(box.map50), 4), "mAP50-95": round(float(box.map), 4),
        "per_class": per_class,
        "speed_ms_per_img": {k: round(float(v), 2) for k, v in metrics.speed.items()},
    }


def evaluate_split(weights: str | Path, data_yaml: str | Path, out_dir: Path, *, split: str = "test",
                   imgsz: int = 960, batch: int = 16, device=None, classes: list[int] | None = None,
                   extra: dict | None = None, rename: dict[str, str] | None = None) -> dict:
    """Chạy model.val trên `split`, ghi plot (PR curve, confusion matrix) vào out_dir/<split>/ và
    out_dir/test_metrics.json. Trả về dict metric."""
    from ultralytics import YOLO

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))
    kw = dict(data=str(data_yaml), split=split, imgsz=imgsz, batch=batch, plots=True,
              project=str(out_dir), name=split, exist_ok=True, verbose=True)
    if device is not None:
        kw["device"] = device
    if classes is not None:
        kw["classes"] = classes
    t0 = time.time()
    metrics = model.val(**kw)
    res = {
        "weights": str(weights).replace("\\", "/"),
        "split": split, "imgsz": imgsz,
        **model_complexity(model, imgsz),
        **summarize(metrics, model.names),
        "eval_seconds": round(time.time() - t0, 1),
        **(extra or {}),
    }
    if rename:  # ví dụ COCO gọi là 'motorcycle', dự án gọi là 'motorbike'
        res["per_class"] = {rename.get(k, k): v for k, v in res["per_class"].items()}
    (out_dir / METRICS_FILE).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[test] {Path(weights).name}: mAP50={res['mAP50']} mAP50-95={res['mAP50-95']} "
          + " ".join(f"{n}={v['AP50']}" for n, v in res["per_class"].items()))
    return res
