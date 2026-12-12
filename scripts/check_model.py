"""Kiểm tra một model trước khi dùng trong giao diện: nạp được không, id lớp ánh xạ đúng chưa, tốc độ bao nhiêu.

    python -X utf8 scripts/check_model.py --model frcnn --video "video/video 4.MOV"
    python -X utf8 scripts/check_model.py --model rfdetr_s --video "video/video 12.mp4" --frames 30 --device cpu

In ra:
  1. lớp của model (`names`) và lớp nào được ánh xạ sang person / bicycle / motorbike;
  2. id lớp model THỰC SỰ trả ra trên các frame mẫu (conf thấp), kèm số box -> phát hiện khai báo `classes`
     sai (lệch 1 vì lớp nền, lớp cha id 0 của dataset Roboflow, ...);
  3. số box mỗi lớp mỗi frame ở conf gợi ý, thời gian suy luận mỗi frame;
  4. ảnh có vẽ box: work/check_model/<key>.jpg (thư mục work/ không commit vì có học sinh).
Mã thoát 1 nếu model không có lớp nào dùng được.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from gatecount.analyzer import CLASS_COLORS, RunConfig, _Job, draw_box, video_meta  # noqa: E402
from gatecount.detectors import supports_openvino  # noqa: E402
from gatecount.devices import resolve_device  # noqa: E402
from gatecount.models import DEFAULT_REGISTRY, load_registry  # noqa: E402


class _Probe(_Job):
    """Chỉ dùng phần nạp model của job (cùng code với giao diện), không chạy vòng lặp."""
    mode = "probe"

    def __init__(self, cfg: RunConfig):          # noqa: D107  (không gọi _Job.__init__: không cần video)
        self.cfg = cfg
        self._resolve_backend(cfg)
        self._load_model()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="key trong configs/models.yaml")
    ap.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=20, help="số frame mẫu, rải đều trong 60 s đầu")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "openvino", "cpu"])
    ap.add_argument("--conf", type=float, default=None, help="mặc định: conf gợi ý của model")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    spec = load_registry(a.registry).get(a.model)
    if not spec.available:
        print(f"[LỖI] Chưa có trọng số: {spec.path}")
        return 1
    dev = resolve_device(a.device)
    backend, device = dev.backend, dev.device
    if backend == "openvino" and not supports_openvino(spec.framework):
        backend, device = "torch", "cpu"
    cfg = RunConfig(**spec.run_fields(), conf=a.conf or spec.conf, imgsz=spec.imgsz, backend=backend, device=device)
    print(f"Model {spec.key} · framework {spec.framework} · {spec.path}")
    print(f"Thiết bị: {dev.label}" + (f"  -> chạy CPU ({spec.framework} không chạy được OpenVINO)" if backend != dev.backend else ""))
    t = time.time()
    probe = _Probe(cfg)
    model, cmap = probe.model, probe.cmap
    print(f"Nạp model: {time.time() - t:.1f} s")

    names = dict(model.names)
    print(f"\n1) Lớp của model ({len(names)}): " + ", ".join(f"{i}={n}" for i, n in list(names.items())[:12])
          + (" ..." if len(names) > 12 else ""))
    print("   Ánh xạ: " + ", ".join(f"{i} ({names[i]}) -> {c}" for i, c in sorted(cmap.to_canon.items())))
    if cmap.missing:
        print(f"   ⚠ Model không có lớp: {cmap.missing} (sẽ không đếm được nhóm này)")

    m = video_meta(a.video)
    span = min(m["frames"], int(60 * m["fps"]))
    idx = np.linspace(0, span - 1, max(1, a.frames)).astype(int)
    cap = cv2.VideoCapture(str(a.video))
    raw, kept, times, sample = Counter(), Counter(), [], None
    for k, fi in enumerate(idx):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, img = cap.read()
        if not ok:
            continue
        with_all = model.predict(img, conf=0.05, iou=cfg.iou, imgsz=cfg.imgsz, classes=None, device=cfg.device,
                                 verbose=False)[0].boxes
        raw.update(with_all.cls.int().tolist())
        t = time.time()
        r = probe._infer(img, cfg.conf)
        times.append(time.time() - t)
        b = r.boxes
        names_kept = [cmap(c) for c in b.cls.int().tolist()]
        kept.update(n for n in names_kept if n)
        if k == len(idx) // 2:
            sample = img.copy()
            for xyxy, n in zip(b.xyxy.tolist(), names_kept):
                if n:
                    draw_box(sample, xyxy, CLASS_COLORS[n], None, 2)
    cap.release()
    n = max(1, len(times))

    print(f"\n2) Id lớp model trả ra trên {n} frame (conf ≥ 0.05, chưa lọc):")
    for cid, cnt in raw.most_common(12):
        tag = f"-> {cmap(cid)}" if cmap(cid) else "   KHÔNG dùng (không ánh xạ)"
        print(f"   id {cid:>3} {names.get(cid, '?'):<14} {cnt:>6} box  {tag}")
    unmapped = sum(c for i, c in raw.items() if cmap(i) is None)
    if raw and unmapped > 0.3 * sum(raw.values()):
        print("   ⚠ Hơn 30% box thuộc id không được ánh xạ: kiểm tra lại `classes` trong models.yaml "
              "(lệch 1 do lớp nền? lớp cha id 0 của dataset Roboflow?)")

    print(f"\n3) Ở conf {cfg.conf}: trung bình mỗi frame "
          + ", ".join(f"{c} {kept[c] / n:.1f}" for c in ("person", "bicycle", "motorbike")))
    if times:
        ms = 1000 * float(np.median(times[1:] or times))
        print(f"   Suy luận: {ms:.0f} ms/frame (trung vị) ≈ {1000 / max(ms, 1e-3):.1f} frame/giây")
    if sample is not None:
        out = REPO / "work" / "check_model" / f"{spec.key}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), sample)
        print(f"\n4) Ảnh mẫu có box: {out.relative_to(REPO)}  (xanh lá = người, cam = xe đạp, tím = xe máy)")
    return 0 if cmap.to_canon else 1


if __name__ == "__main__":
    sys.exit(main())
