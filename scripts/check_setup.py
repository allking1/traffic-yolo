"""Kiểm tra máy đã sẵn sàng chạy giao diện demo chưa (dùng cho các thành viên sau khi clone repo).

Chạy:  python -X utf8 scripts/check_setup.py
In ra từng mục ✓ (ổn) / ! (chạy được nhưng nên sửa) / ✗ (thiếu, phải sửa) kèm cách sửa.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from gatecount.paths import REPO

OK, WARN, BAD = "✓", "!", "✗"
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


def check() -> list[tuple[str, str, str]]:
    """Danh sách (trạng thái, mục, ghi chú)."""
    out = []
    v = sys.version_info
    out.append((OK if (v.major, v.minor) >= (3, 10) else BAD, f"Python {v.major}.{v.minor}",
                "" if (v.major, v.minor) >= (3, 10) else "cần Python ≥ 3.10 (khuyên 3.11: conda env create -f environment.yml)"))

    pinned = next((l.split("==")[1].split()[0] for l in (REPO / "requirements.txt").read_text(encoding="utf-8").splitlines()
                   if l.startswith("ultralytics==")), "?")
    if has("ultralytics"):
        import ultralytics
        same = ultralytics.__version__ == pinned
        out.append((OK if same else WARN, f"ultralytics {ultralytics.__version__}",
                    "" if same else f"repo ghim {pinned}: pip install -r requirements.txt"))
    else:
        out.append((BAD, "ultralytics", "pip install -r requirements.txt"))

    for mod, req in (("gradio", "requirements-app.txt"), ("imageio_ffmpeg", "requirements-app.txt"), ("lap", "requirements.txt")):
        out.append((OK if has(mod) else BAD, mod, "" if has(mod) else f"pip install -r {req}"))

    if has("torch"):
        import torch
        from gatecount.devices import detect_devices
        cuda = torch.cuda.is_available()
        other_gpu = detect_devices()[0].key in ("mps", "openvino")   # GPU Apple / Intel: torch CPU là đúng
        note = f"GPU NVIDIA: {torch.cuda.get_device_name(0)}" if cuda else \
            ("bản CPU (đủ dùng: model chạy trên GPU Apple / Intel)" if other_gpu else
             "PyTorch bản CPU. Máy có card NVIDIA: cài bản CUDA (docs/team_setup.md mục 4)")
        out.append((OK if cuda or other_gpu else WARN, f"torch {torch.__version__}", note))
    else:
        out.append((BAD, "torch", "cài PyTorch theo docs/team_setup.md mục 4"))

    try:
        from gatecount.devices import detect_devices
        devs = detect_devices()
        out.append((OK if devs[0].key != "cpu" else WARN, "Thiết bị sẽ dùng (Tự động)", devs[0].label +
                    ("" if devs[0].key != "cpu" else " — chạy được nhưng chậm; laptop Intel: pip install -r requirements-intel.txt")))
    except Exception as e:  # noqa: BLE001
        out.append((BAD, "Thiết bị", f"lỗi: {e}"))

    from gatecount.models import is_lfs_pointer, load_registry
    reg = load_registry()
    for m in reg.models:
        if m.weights.startswith("weights/"):
            okw = m.available
            st = OK if okw else (BAD if m.default else WARN)
            if okw:
                hint = ""
            elif is_lfs_pointer(m.path):
                hint = "file mới là con trỏ Git LFS: chạy  git lfs install  rồi  git lfs pull  (docs/team_setup.md mục 2)"
            else:
                hint = "thiếu file: chạy  git lfs pull  trong thư mục repo (weights/README.md)"
            out.append((st, f"Trọng số {m.key} ({m.weights})", hint))
            if okw and m.framework == "rfdetr" and not has("rfdetr"):
                out.append((WARN, f"Gói rfdetr cho {m.key}", "chưa cài: pip install -r requirements-models.txt"))

    vids = [p for p in (REPO / "video").glob("*") if p.suffix.lower() in VIDEO_EXT] if (REPO / "video").is_dir() else []
    out.append((OK if vids else WARN, f"Video trong video/: {len(vids)} file",
                "" if vids else "chép video từ Drive DL-traffic/videos/ vào video/ (hoặc kéo thả video trên giao diện)"))

    refs = REPO / "configs" / "roi" / "ref"
    n_ref = len(list(refs.glob("*.jpg"))) if refs.is_dir() else 0
    out.append((OK if n_ref >= 9 else WARN, f"Ảnh tham chiếu ROI: {n_ref}/9",
                "" if n_ref >= 9 else "không bắt buộc: thiếu thì 'Nạp ROI có sẵn' vẫn chạy nhưng không căn theo camera"))
    return out


def main() -> int:
    rows = check()
    for st, item, note in rows:
        print(f" {st}  {item}" + (f"\n      → {note}" if note else ""))
    n_bad = sum(st == BAD for st, _, _ in rows)
    print("\nSẵn sàng chạy giao diện: python -X utf8 app/demo.py" if not n_bad else
          f"\nCòn {n_bad} mục ✗ cần sửa trước khi chạy giao diện.")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
