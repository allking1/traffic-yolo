"""Sinh notebooks/colab_train.ipynb từ nội dung khai báo ở đây.

Vì sao sinh bằng script thay vì sửa notebook bằng tay:
- Nội dung notebook nằm trong file .py -> diff rõ ràng trên git.
- tests/test_notebook.py kiểm tra (1) mọi ô code đúng cú pháp IPython, (2) notebook đã được sinh lại
  sau lần sửa cuối. Lỗi kiểu "chuỗi bị xuống dòng" sẽ bị bắt trước khi push.

Từ 08/12 nơi train chính là Kaggle (scripts/make_kaggle_notebook.py); notebook Colab này là phương án dự phòng.

Dùng:  python scripts/make_colab_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "notebooks" / "colab_train.ipynb"
REPO_URL = "https://github.com/allking1/traffic-yolo.git"
DRIVE = "/content/drive/MyDrive/DL-traffic"
EXPS = ["exp02", "exp03", "exp04", "exp05"]    # thứ tự chạy: 2 run COCO (rẻ, cần ngay) rồi 2 run scratch
CFGS = [f"configs/experiments/{e}.yaml" for e in EXPS]
CFG = CFGS[0]
RUN = "exp02_y8s_960_gatev1_coco"              # model dùng ở bước 7 (đổi sang model tốt nhất sau khi có kết quả)
RUNS = ["exp02_y8s_960_gatev1_coco", "exp03_y26s_960_gatev1_coco",
        "exp04_y8s_960_gatev1_scratch", "exp05_y26s_960_gatev1_scratch"]

CELLS: list[tuple[str, str]] = [
    ("md", """
# Colab: train và chạy video (traffic-yolo), phương án dự phòng

Notebook này cố tình **mỏng**: mọi logic nằm trong `scripts/` của repo. Sửa code ở máy local, push lên GitHub, ở đây chỉ `git pull`.
**Không sửa notebook này trên Colab** (sửa sẽ mất khi pull). Muốn đổi gì thì báo để sửa ở repo.
Nơi train chính là Kaggle (`notebooks/kaggle_train.ipynb`): chạy nền được tới 12 giờ.

**Trước tiên:** menu *Runtime → Change runtime type → T4 GPU → Save*.

| Bước | Khi nào chạy |
|---|---|
| 1 → 2 → 3 | Mỗi lần mở Colab (phiên mới) |
| 4. Smoke test | Một lần trước train dài (vài phút), để đo s/epoch |
| 5. Hàng đợi exp02 → exp05 | Train cả 4 run; **bị ngắt thì chạy lại 1 → 3 rồi ô 5**, script tự train tiếp đúng chỗ |
| 5c. Baseline 0 + bảng | Sau khi ô 5 xong |
| 7. Video | Sau khi có model tốt nhất |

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
need = [DRIVE / 'datasets' / 'gate_v1.zip']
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
Kiểm tra pipeline chạy thông và **đo thời gian mỗi epoch** trước khi tốn quota. Chạy 2 config đại diện:
exp03 (YOLO26, COCO) và exp04 (YOLOv8, from scratch: đi qua nhánh khởi tạo ngẫu nhiên).
Dòng `~X s/epoch` là của 100 ảnh; train đầy đủ (480 ảnh) lâu hơn khoảng 4–5 lần. Báo con số này để chốt số epoch.
"""),
    ("code", f"""
%cd /content/traffic-yolo
!python scripts/train.py {CFGS[1]} --smoke
!python scripts/train.py {CFGS[2]} --smoke
"""),
    ("md", """
## 5. Hàng đợi: train exp02 → exp05 (imgsz 960)
Mỗi config chạy `train.py --auto`: chưa có run thì train mới, dở dang thì **resume**, xong rồi thì chỉ đánh giá test
hoặc bỏ qua. Vì vậy **bị ngắt lúc nào cũng chỉ cần chạy lại 1 → 3 rồi ô này**. **Để tab Colab mở** đến khi xong.
Mỗi run xong sẽ in `best (val)` và `test: mAP50=...`.
"""),
    ("code", f"""
%cd /content/traffic-yolo
CFGS = {CFGS!r}
for cfg in CFGS:
    !python scripts/train.py {{cfg}} --auto
"""),
    ("md", "### 5b. Xem tiến độ / kết quả train\nChạy được bất cứ lúc nào (kể cả khi train chưa xong, hoặc từ một tab khác)."),
    ("code", f"""
import csv
import json
from pathlib import Path
RUNS = {RUNS!r}
for name in RUNS:
    run = Path('{DRIVE}/runs') / name
    res = run / 'results.csv'
    if not res.is_file():
        print(name, ': chưa bắt đầu')
        continue
    rows = [{{k.strip(): v.strip() for k, v in r.items()}} for r in csv.DictReader(open(res))]
    last = rows[-1]
    line = name + ' : ' + str(len(rows)) + ' epoch, mAP50(val)=' + last['metrics/mAP50(B)']
    t = run / 'test_metrics.json'
    if t.is_file():
        m = json.loads(t.read_text())
        line += ', TEST mAP50=' + str(m['mAP50']) + ' mAP50-95=' + str(m['mAP50-95'])
    print(line)
"""),
    ("md", """
### 5c. Baseline 0 (COCO chưa fine-tune) + bảng tổng hợp
Đánh giá yolov8s.pt và yolo26s.pt COCO zero-shot trên cùng tập test (chỉ suy luận, vài phút), rồi gom mọi
`test_metrics.json` thành bảng `My Drive/DL-traffic/exports/tables/gate_v1_test.md`.
"""),
    ("code", """
%cd /content/traffic-yolo
!python scripts/eval_test.py --coco yolov8s.pt yolo26s.pt --summary
"""),
    ("md", """
## 6. Resume
Không cần ô riêng nữa: ô 5 dùng `--auto`, tự train tiếp run dở dang. Muốn resume một config cụ thể thì chạy:
"""),
    ("code", f"""
%cd /content/traffic-yolo
!python scripts/train.py {CFG} --resume
"""),
    ("md", f"""
## 7. Chạy model đã train trên video cổng trường
Output (video có box + ID, file CSV các track) ghi vào `My Drive/DL-traffic/exports/track/<RUN>/`.
Đổi `RUN` sang model tốt nhất theo bảng ở ô 5c. Video 3, 4 quay 60 fps nên dùng `--stride 2`.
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
]


def build(cells: list[tuple[str, str]] | None = None, kaggle: bool = False) -> dict:
    cells_out = []
    for kind, src in (CELLS if cells is None else cells):
        lines = src.strip("\n").splitlines(keepends=True)
        if kind == "md":
            cells_out.append({"cell_type": "markdown", "metadata": {}, "source": lines})
        else:
            cells_out.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                              "source": lines})
    meta = {"kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"},
            "language_info": {"name": "python"}}
    if kaggle:
        meta["kaggle"] = {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}
    else:
        meta.update({"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}})
    return {"cells": cells_out, "metadata": meta, "nbformat": 4, "nbformat_minor": 4 if kaggle else 0}


def render(cells: list[tuple[str, str]] | None = None, kaggle: bool = False) -> str:
    return json.dumps(build(cells, kaggle), indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    OUT.write_text(render(), encoding="utf-8", newline="\n")
    print(f"Đã ghi {OUT}")
