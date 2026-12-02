"""Sinh notebooks/colab_train.ipynb từ nội dung khai báo ở đây.

Vì sao sinh bằng script thay vì sửa notebook bằng tay:
- Nội dung notebook nằm trong file .py -> diff rõ ràng trên git.
- tests/test_notebook.py kiểm tra (1) mọi ô code đúng cú pháp IPython, (2) notebook đã được sinh lại
  sau lần sửa cuối. Lỗi kiểu "chuỗi bị xuống dòng" sẽ bị bắt trước khi push.

Dùng:  python scripts/make_colab_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "notebooks" / "colab_train.ipynb"
REPO_URL = "https://github.com/allking1/traffic-yolo.git"
DRIVE = "/content/drive/MyDrive/DL-traffic"
RUN = "exp01_y11s_640_public_v0"
CFG = "configs/experiments/exp01.yaml"

CELLS: list[tuple[str, str]] = [
    ("md", f"""
# Colab: train và chạy video (traffic-yolo)

Notebook này cố tình **mỏng**: mọi logic nằm trong `scripts/` của repo. Sửa code ở máy local, push lên GitHub, ở đây chỉ `git pull`.
**Không sửa notebook này trên Colab** (sửa sẽ mất khi pull). Muốn đổi gì thì báo để sửa ở repo.

**Trước tiên:** menu *Runtime → Change runtime type → T4 GPU → Save*.

| Bước | Khi nào chạy |
|---|---|
| 1 → 2 → 3 | Mỗi lần mở Colab (phiên mới) |
| 4. Smoke test | Một lần trước train dài (vài phút) |
| 5. Train | Train đầy đủ (~1–2 giờ, để tab mở) |
| 6. Resume | Chỉ khi bước 5 bị ngắt giữa chừng (chạy lại 1 → 3 trước) |
| 7. Video | Sau khi bước 5 xong |
| 8. Gán nhãn sẵn frame cổng | Chạy 1 → 3 rồi chạy thẳng bước 8 (không cần train) |

Mọi kết quả ghi vào Drive `My Drive/DL-traffic/` và tự đồng bộ về máy.
"""),
    ("md", "## 1. Kiểm tra GPU + kết nối Google Drive\nColab sẽ hỏi quyền truy cập Drive: chọn đúng tài khoản chứa thư mục `DL-traffic` và cho phép."),
    ("code", f"""
import subprocess
from pathlib import Path

gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                     capture_output=True, text=True).stdout.strip()
print('GPU:', gpu if gpu else 'KHÔNG CÓ GPU - vào Runtime > Change runtime type > T4 GPU')

from google.colab import drive
drive.mount('/content/drive')

DRIVE = Path('{DRIVE}')
need = [DRIVE / 'datasets' / 'public_v0.zip']
need += [DRIVE / 'videos' / v for v in ['video 1.mp4', 'video 2.mp4', 'video 3.MOV', 'video 4.MOV']]
for f in need:
    print('OK   ' if f.is_file() else 'THIẾU', f)
missing = [f for f in need if not f.is_file()]
assert not missing, 'Thiếu file trên Drive - xem các dòng THIẾU ở trên.'
print('Đủ dữ liệu.')
"""),
    ("md", "## 2. Lấy code mới nhất từ GitHub"),
    ("code", f"""
import os
REPO = '/content/traffic-yolo'
if not os.path.isdir(REPO):
    !git clone -q {REPO_URL} {{REPO}}
%cd {{REPO}}
!git pull -q --ff-only
!git log -1 --format='Code: %h %s (%cd)' --date=short
"""),
    ("md", "## 3. Cài thư viện\nCài đúng version đã ghim trong `requirements.txt` (giống máy local)."),
    ("code", """
%cd /content/traffic-yolo
!pip install -q -r requirements.txt
import ultralytics
ultralytics.checks()
"""),
    ("md", """
## 4. Smoke test (~100 ảnh, 3 epoch, vài phút)
Kiểm tra toàn bộ pipeline chạy thông và **đo thời gian mỗi epoch** trước khi tốn quota cho lần train dài.
Lần đầu mỗi phiên sẽ copy + giải nén dataset từ Drive vào `/content/work` (~1–2 phút).
Dòng cuối in `~X s/epoch`: thời gian này là của 100 ảnh, train đầy đủ (~10.7k ảnh) sẽ lâu hơn nhiều.
"""),
    ("code", f"""
%cd /content/traffic-yolo
!python scripts/train.py {CFG} --smoke
"""),
    ("md", f"""
## 5. Train đầy đủ
Kết quả ghi vào `My Drive/DL-traffic/runs/{RUN}/`. **Để tab Colab mở** đến khi xong (Colab Free ngắt nếu tab đóng lâu).
- Mỗi epoch ~3 phút trên T4; 40 epoch ~2 giờ (có thể dừng sớm nhờ `patience`).
- Nếu bị ngắt (mất GPU, đóng tab): mở lại, chạy bước 1 → 3 rồi **bước 6 (resume)**. Phần đã train không mất.
- Nếu ô này báo `đã tồn tại, đã train X/40 epoch`: nghĩa là run đã bắt đầu trước đó → chạy **bước 6**.
"""),
    ("code", f"""
%cd /content/traffic-yolo
!python scripts/train.py {CFG}
"""),
    ("md", "### 5b. Xem tiến độ / kết quả train\nChạy được bất cứ lúc nào (kể cả khi train chưa xong, hoặc từ một tab khác)."),
    ("code", f"""
import csv
from pathlib import Path
from IPython.display import Image, display
run = Path('{DRIVE}/runs/{RUN}')
res = run / 'results.csv'
if res.is_file():
    rows = list(csv.DictReader(open(res)))
    rows = [{{k.strip(): v.strip() for k, v in r.items()}} for r in rows]
    print('Đã xong', len(rows), 'epoch')
    for r in rows[-5:]:
        print('  epoch', r['epoch'], ' mAP50 =', r['metrics/mAP50(B)'], ' mAP50-95 =', r['metrics/mAP50-95(B)'])
else:
    print('Chưa có', res, '- run chưa bắt đầu.')
for name in ['results.png', 'confusion_matrix_normalized.png', 'run_meta.json']:
    f = run / name
    if not f.is_file():
        print('Chưa có', f.name, '(sinh ra khi train xong)')
    elif f.suffix == '.png':
        display(Image(filename=str(f), width=900))
    else:
        print(f.read_text())
"""),
    ("md", """
## 6. Resume: train tiếp run bị ngắt giữa chừng
Dùng sau khi chạy lại bước 1 → 3. Script tự giải nén lại dataset (phiên mới thì `/content/work` trống) rồi train tiếp từ `last.pt`.
"""),
    ("code", f"""
%cd /content/traffic-yolo
!python scripts/train.py {CFG} --resume
"""),
    ("md", f"""
## 7. Chạy model đã train trên video cổng trường
Output (video có box + ID, file CSV các track) ghi vào `My Drive/DL-traffic/exports/track/{RUN}/`.
Video 3, 4 quay 60 fps nên dùng `--stride 2` (giữ ~30 fps hiệu dụng, chạy nhanh gấp đôi).
"""),
    ("code", f"""
%cd /content/traffic-yolo
from pathlib import Path
RUN = '{RUN}'
W = '{DRIVE}/runs/' + RUN + '/weights/best.pt'
V = '{DRIVE}/videos'
OUT = '{DRIVE}/exports/track/' + RUN
if Path(W).is_file():
    !python scripts/track_video.py --weights "{{W}}" --video "{{V}}/video 1.mp4" --out "{{OUT}}" --device 0
    !python scripts/track_video.py --weights "{{W}}" --video "{{V}}/video 3.MOV" --out "{{OUT}}" --stride 2 --device 0
else:
    print('Chưa có', W, '- chạy bước 5 (train) xong trước.')
"""),
    ("md", """
### 7b. Baseline 0 để so sánh: model COCO chưa fine-tune, cùng video
Lớp COCO giữ lại: 0 person, 1 bicycle, 2 car, 3 motorcycle, 5 bus, 7 truck.
"""),
    ("code", f"""
%cd /content/traffic-yolo
V = '{DRIVE}/videos'
OUT0 = '{DRIVE}/exports/track/coco_y11s'
!python scripts/track_video.py --weights yolo11s.pt --video "{{V}}/video 3.MOV" --out "{{OUT0}}" --stride 2 --classes 0 1 2 3 5 7 --device 0
"""),
    ("md", """
## 8. Gán nhãn sẵn 300 frame cổng trường (bước B, khoảng 5–10 phút)
Gộp 2 model: **exp01** cho `motorbike` (box đã bao người lái) và **yolo11x COCO** cho `person`, `bicycle`, `car`, `large_vehicle`.
Luật gộp xem docstring của `scripts/prelabel.py`. Lần đầu sẽ tự tải `yolo11x.pt` (khoảng 110 MB).

- Đầu vào: `My Drive/DL-traffic/datasets/gate_frames_v1.zip` (đã tô đen ngoài ROI).
- Đầu ra: `My Drive/DL-traffic/datasets/gate_frames_v1_prelabeled.zip`, import thẳng vào Roboflow (dạng YOLO).

Kết quả mong đợi: dòng `[xong] 300 frame, trung bình khoảng 15–30 box/frame`, kèm số box theo lớp và số lần mỗi luật được áp dụng.
"""),
    ("code", f"""
%cd /content/traffic-yolo
from pathlib import Path
import torch
need = [Path('{DRIVE}/datasets/gate_frames_v1.zip'), Path('{DRIVE}/runs/{RUN}/weights/best.pt')]
for f in need:
    print('OK   ' if f.is_file() else 'THIẾU', f)
DEV = '0' if torch.cuda.is_available() else 'cpu'
if DEV == 'cpu':
    print('CẢNH BÁO: runtime KHÔNG có GPU -> chạy trên CPU, chậm (có thể hơn 1 giờ cho 300 frame).')
    print('  Nên thử lại: Runtime > Change runtime type > T4 GPU. Hoặc báo để chạy trên máy local.')
if all(f.is_file() for f in need):
    !python scripts/prelabel.py --device {{DEV}}
"""),
]


def build() -> dict:
    cells = []
    for kind, src in CELLS:
        lines = src.strip("\n").splitlines(keepends=True)
        if kind == "md":
            cells.append({"cell_type": "markdown", "metadata": {}, "source": lines})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                          "source": lines})
    return {
        "cells": cells,
        "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                     "kernelspec": {"display_name": "Python 3", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 0,
    }


def render() -> str:
    return json.dumps(build(), indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    OUT.write_text(render(), encoding="utf-8", newline="\n")
    print(f"Đã ghi {OUT}")
