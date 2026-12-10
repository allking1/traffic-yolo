"""Sinh notebooks/kaggle_train.ipynb: train trên Kaggle (nơi train chính từ 08/12).

Lần 1 (08/12): exp02-05 trên gate_v1. Lần 2 (12/12): exp06, exp07 trên gate_v2 (EXPS ở ô 1).

Notebook chỉ có 3 ô code NGẮN và CHỈ DÙNG KÝ TỰ ASCII (tests/test_notebook.py kiểm tra):
- Lần đầu (08/12), ô code có chú thích tiếng Việt có dấu bị cắt hỏng khi đưa lên Kaggle: ô chỉ còn "(kh",
  gây _IncompleteInputError. File gốc vẫn đúng (đã chạy thử bằng IPython 9 / Python 3.13).
- Toàn bộ logic nằm trong scripts/kaggle_run.py. Nếu import notebook trục trặc, gõ tay 3 ô này cũng dễ
  (nội dung ô có trong docs/kaggle_guide.md).

Hướng dẫn chi tiết từng bước: docs/kaggle_guide.md.

Dùng:  python scripts/make_kaggle_notebook.py
"""
from __future__ import annotations

from pathlib import Path

from make_colab_notebook import REPO_URL, render

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "notebooks" / "kaggle_train.ipynb"
GUIDE_URL = "https://github.com/allking1/traffic-yolo/blob/main/docs/kaggle_guide.md"

CELL_SETTINGS = """
# Experiments to run: configs/experiments/<name>.yaml, comma separated
EXPS = 'exp06,exp07'
# False = full training (use with Save Version > Save & Run All (Commit))
# True  = smoke test only (about 10 min), prints s/epoch and a time estimate
RUN_SMOKE = False
"""

CELL_CODE = f"""
import os
REPO = '/tmp/traffic-yolo'
if not os.path.isdir(REPO):
    !git clone -q {REPO_URL} {{REPO}}
%cd {{REPO}}
!git pull -q --ff-only
!git log -1 --format='Code: %h %s (%cd)' --date=short
!pip install -q -r requirements.txt
"""

CELL_RUN = """
MODE = 'smoke' if RUN_SMOKE else 'train'
print('MODE =', MODE, '| EXPS =', EXPS)
!python -X utf8 scripts/kaggle_run.py --mode {MODE} --exps {EXPS}
"""

CELLS: list[tuple[str, str]] = [
    ("md", f"""
# Kaggle: train YOLO (lan 2: exp06 + exp07 tren gate_v2, imgsz 960)

Hướng dẫn đầy đủ từng bước: **{GUIDE_URL}**

Tóm tắt:
1. Cột phải: *Input* có dataset **gate-v2**; *Session options*: Accelerator **GPU T4 x2**, Internet **On**.
2. Ô 1: `EXPS = 'exp06,exp07'`, `RUN_SMOKE = False`.
3. *Save Version* → **Save & Run All (Commit)**. Hai run chạy song song, mỗi GPU một run, khoảng 1 giờ.
4. Xong: tab *Output* có `DL-traffic_kaggle_output.zip`. Tải về, giải nén vào `G:/My Drive/`.
"""),
    ("md", "## Ô 1. Chọn chế độ chạy"),
    ("code", CELL_SETTINGS),
    ("md", "## Ô 2. Lấy code từ GitHub và cài thư viện\nCode để ở `/tmp` (không lẫn vào Output). Mất khoảng 1–2 phút."),
    ("code", CELL_CODE),
    ("md", "## Ô 3. Chạy\nScript tự kiểm tra GPU, dataset, Internet; thiếu gì thì dừng và nói rõ cách sửa."),
    ("code", CELL_RUN),
]


if __name__ == "__main__":
    OUT.write_text(render(CELLS, kaggle=True), encoding="utf-8", newline="\n")
    print(f"Đã ghi {OUT}")
