"""Sinh notebooks/kaggle_train.ipynb: train exp02-05 trên Kaggle (nơi train chính từ 08/12).

Vì sao Kaggle cho lần train dài này:
- "Save Version → Save & Run All (Commit)" chạy nền tới 12 giờ, đóng trình duyệt vẫn chạy (Colab Free ngắt khi
  tab đóng lâu). Quota 30 giờ GPU/tuần.
- Máy "GPU T4 x2": scripts/run_queues.py chạy 2 hàng đợi song song, mỗi GPU một run single-GPU.

Notebook mỏng giống bản Colab: mọi logic nằm trong scripts/. Mọi ô chạy được ở chế độ Commit (không cần ai bấm);
RUN_SMOKE = True thì chỉ đo thời gian rồi dừng, an toàn khi bấm "Run All".

Dùng:  python scripts/make_kaggle_notebook.py
"""
from __future__ import annotations

from pathlib import Path

from make_colab_notebook import REPO_URL, render

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "notebooks" / "kaggle_train.ipynb"
E = "configs/experiments/"
QUEUES_2GPU = [f"--queue 0:{E}exp02.yaml,{E}exp04.yaml", f"--queue 1:{E}exp03.yaml,{E}exp05.yaml"]
QUEUES_1GPU = [f"--queue 0:{E}exp02.yaml,{E}exp03.yaml,{E}exp04.yaml,{E}exp05.yaml"]
WORKING = "/kaggle/working"

CELLS: list[tuple[str, str]] = [
    ("md", f"""
# Kaggle: train YOLOv8s / YOLO26s, from scratch và từ COCO (exp02–exp05, gate_v1, imgsz 960)

Notebook **mỏng**: mọi logic nằm trong `scripts/` của repo GitHub. Không sửa logic ở đây; muốn đổi gì thì sửa repo.

**Chuẩn bị một lần** (cột phải *Settings* / *Input*):
1. *Add Input* → dataset **gate-v1** (Private, upload từ `gate_v1.zip`; Kaggle tự giải nén).
2. *Accelerator* → **GPU T4 x2**. *Internet* → **On** (tài khoản phải xác minh số điện thoại).

**Lần chạy đầu (tương tác, khoảng 10 phút):** để `RUN_SMOKE = True`, bấm *Run All*. Ô 4 in `~X s/epoch`; báo con số
này để chốt số epoch. Các ô sau tự bỏ qua.

**Chạy thật:** đặt `RUN_SMOKE = False` → *Save Version* → **Save & Run All (Commit)**. Đóng trình duyệt được.
- 2 hàng đợi song song: GPU 0 chạy exp02 → exp04 (YOLOv8s), GPU 1 chạy exp03 → exp05 (YOLO26s).
- Xong: tab *Output* có `DL-traffic_kaggle_output.zip` (runs, bảng kết quả, log). Tải về, giải nén vào `G:/My Drive/`.
- **Bị dừng giữa chừng** (quá 12 giờ, lỗi): *Add Input* → *Notebook Output* của version đó → Save & Run All lại.
  Ô 3 tự copy run cũ, run dở dang được train tiếp, run đã xong được bỏ qua.
"""),
    ("code", """
RUN_SMOKE = True   # True: chỉ smoke test đo thời gian (lần đầu). False: train thật (khi Save & Run All)
"""),
    ("md", "## 1. Kiểm tra GPU, dataset, Internet\nThiếu thứ gì thì ô này dừng và nói rõ phải bật hay thêm gì."),
    ("code", """
import subprocess
import urllib.request
from pathlib import Path

import torch

print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                     capture_output=True, text=True).stdout.strip())
N_GPU = torch.cuda.device_count()
print('Số GPU:', N_GPU)
assert N_GPU >= 1, 'Không có GPU: Settings > Accelerator > GPU T4 x2'
hits = sorted(p.parent for p in Path('/kaggle/input').rglob('data.yaml') if p.parent.name == 'gate_v1')
print('Dataset gate_v1:', [str(h) for h in hits])
assert len(hits) == 1, 'Cần đúng 1 thư mục gate_v1/ (có data.yaml) trong Input: Add Input > dataset gate-v1'
try:
    urllib.request.urlopen('https://github.com', timeout=15)
    print('Internet: OK')
except Exception as e:
    raise SystemExit('Không có Internet: Settings > Internet > On (cần xác minh số điện thoại)') from e
"""),
    ("md", "## 2. Lấy code từ GitHub và cài thư viện\nCode để ở `/tmp` (không lẫn vào Output). ultralytics được ghim đúng version như máy local."),
    ("code", f"""
import os
REPO = '/tmp/traffic-yolo'
if not os.path.isdir(REPO):
    !git clone -q {REPO_URL} {{REPO}}
%cd {{REPO}}
!git pull -q --ff-only
!git log -1 --format='Code: %h %s (%cd)' --date=short
!pip install -q -r requirements.txt
!python -c "import ultralytics; print('ultralytics', ultralytics.__version__)"
"""),
    ("md", f"""
## 3. Nối tiếp từ version trước (tự động)
Nếu Input có Notebook Output của version trước, copy `DL-traffic/runs/*` vào `{WORKING}/DL-traffic/runs/`
(run đã có thì giữ nguyên). Không có thì ô này không làm gì.
"""),
    ("code", """
%cd /tmp/traffic-yolo
!python scripts/run_queues.py --restore-only
"""),
    ("md", """
## 4. Smoke test (chỉ khi RUN_SMOKE = True)
~100 ảnh, 3 epoch cho 2 config đại diện: exp03 (YOLO26, COCO) và exp04 (YOLOv8, from scratch).
`~X s/epoch` là của 100 ảnh; train đầy đủ (480 ảnh) lâu hơn khoảng 4–5 lần.
"""),
    ("code", """
%cd /tmp/traffic-yolo
if RUN_SMOKE:
    !python scripts/train.py configs/experiments/exp03.yaml --smoke --device 0
    !python scripts/train.py configs/experiments/exp04.yaml --smoke --device 0
else:
    print('Bỏ qua smoke test (RUN_SMOKE = False)')
"""),
    ("md", """
## 5. Train: 2 hàng đợi song song (mỗi GPU một run)
Ô này in phần cuối log của từng hàng đợi mỗi 5 phút, tới khi cả hai xong (ước tính vài giờ).
Log đầy đủ: `/kaggle/working/logs/queue*.log`. Nếu máy chỉ có 1 GPU, cả 4 config chạy lần lượt trên GPU 0.
"""),
    ("code", f"""
%cd /tmp/traffic-yolo
QUEUES = {QUEUES_2GPU!r} if N_GPU >= 2 else {QUEUES_1GPU!r}
QARGS = ' '.join(QUEUES)
if RUN_SMOKE:
    print('RUN_SMOKE = True: dừng ở đây. Đặt RUN_SMOKE = False rồi Save & Run All (Commit) để train thật.')
else:
    print(QARGS)
    !python scripts/run_queues.py --restore {{QARGS}}
"""),
    ("md", """
## 6. Baseline 0 (COCO chưa fine-tune) + bảng tổng hợp
yolov8s.pt và yolo26s.pt COCO zero-shot trên cùng tập test, rồi gom mọi `test_metrics.json` thành bảng
`DL-traffic/exports/tables/gate_v1_test.md`.
"""),
    ("code", """
%cd /tmp/traffic-yolo
if not RUN_SMOKE:
    !python scripts/eval_test.py --coco yolov8s.pt yolo26s.pt --summary --device 0
"""),
    ("md", "## 7. Nén kết quả để tải về một lần\nGiải nén `DL-traffic_kaggle_output.zip` vào `G:/My Drive/`: các run sẽ nằm đúng `DL-traffic/runs/`."),
    ("code", f"""
import shutil
from pathlib import Path
W = Path('{WORKING}')
if (W / 'logs').is_dir():
    shutil.copytree(W / 'logs', W / 'DL-traffic' / 'logs_kaggle', dirs_exist_ok=True)
if (W / 'DL-traffic').is_dir():
    z = shutil.make_archive(str(W / 'DL-traffic_kaggle_output'), 'zip', str(W), 'DL-traffic')
    print('Đã nén', z, round(Path(z).stat().st_size / 1e6), 'MB')
else:
    print('Chưa có kết quả trong', W / 'DL-traffic')
"""),
]


if __name__ == "__main__":
    OUT.write_text(render(CELLS, kaggle=True), encoding="utf-8", newline="\n")
    print(f"Đã ghi {OUT}")
