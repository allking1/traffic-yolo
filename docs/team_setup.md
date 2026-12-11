# Cài đặt để chạy giao diện demo trên máy của bạn

Dành cho các thành viên trong nhóm muốn lấy repo về chạy giao diện **đếm người & phương tiện**. Làm lần lượt từ bước 1 đến bước 8, mất khoảng 20–30 phút (phần lớn là thời gian tải).

Máy có **card NVIDIA** sẽ chạy nhanh nhất: theo kịp thời gian thực ở imgsz 960. Laptop **Intel** không có card rời vẫn chạy khá nhanh nhờ OpenVINO (bước 4). Máy **chỉ có CPU** vẫn chạy được, nhưng chậm.

> **Lưu ý trước khi bắt đầu**
> - Repo trên GitHub là **public**. **Không commit / push** video, ảnh, trọng số (`*.pt`) hay thư mục `work/`. Các file này đã nằm trong `.gitignore`, nên đừng dùng `git add -f`.
> - Video có học sinh: chỉ dùng trong nhóm, không chia sẻ ra ngoài. Giao diện chỉ chạy trên máy bạn (`127.0.0.1`), không có link chia sẻ.

## 1. Cài Git và Miniconda

- Git: https://git-scm.com/downloads
- Miniconda (Python): https://docs.anaconda.com/miniconda/ — khi cài trên Windows, có thể giữ mặc định.

Trên Windows, các lệnh bên dưới gõ trong **Anaconda Prompt** (tìm trong menu Start). Nếu đã chạy `conda init` cho Command Prompt thì dùng Command Prompt cũng được.

## 2. Lấy repo về

```
git clone https://github.com/allking1/traffic-yolo.git
cd traffic-yolo
```

## 3. Tạo môi trường Python

```
conda env create -f environment.yml
conda activate traffic-yolo
```

Lệnh này cài Python 3.11, `ultralytics` đúng phiên bản nhóm dùng (8.4.220) và các thư viện khác. **Mỗi lần mở cửa sổ lệnh mới** đều phải chạy lại `conda activate traffic-yolo`.

## 4. Cài PyTorch theo loại máy

**Máy có card NVIDIA (khuyên dùng).** Bước 3 đã cài PyTorch bản CPU; cần thay bằng bản CUDA:
1. Cập nhật driver NVIDIA mới nhất.
2. Vào https://pytorch.org/get-started/locally/, chọn *Stable · Windows (hoặc Linux) · Pip · Python · CUDA* (bản mới nhất có trong danh sách), rồi chạy lệnh trang đó đưa ra. Lệnh có dạng:
   ```
   pip uninstall -y torch torchvision
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   ```
3. Kiểm tra. Lệnh này phải in ra `True` và tên card:
   ```
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```

**Laptop Intel không có card rời** (iGPU Arc / Iris Xe, ví dụ Core Ultra). Cài OpenVINO để chạy trên iGPU, nhanh hơn CPU khoảng 4 lần:
```
pip install -r requirements-intel.txt
opt_in_out --opt_out
```
Lệnh thứ hai tắt việc OpenVINO gửi thống kê sử dụng.

**MacBook chip M:** không cần làm gì thêm, giao diện tự dùng GPU Apple.

## 5. Cài thư viện cho giao diện

```
pip install -r requirements-app.txt
```

Gồm `gradio` (giao diện), `imageio-ffmpeg` (ghi video kết quả mà trình duyệt phát được) và `pillow`.

## 6. Tải trọng số và video từ Google Drive

Bảo chia sẻ thư mục Drive **`DL-traffic`** cho nhóm. Tải về:

| Trên Drive | Đặt vào (trong thư mục repo) | Bắt buộc? |
|---|---|---|
| `DL-traffic/exports/weights/exp06.pt` | `weights/exp06.pt` | **Có**: model chính |
| `DL-traffic/exports/weights/` (các file còn lại) | `weights/` | Không: để so sánh các model |
| `DL-traffic/videos/video 12.mp4` (và video khác nếu muốn) | `video/` (tự tạo thư mục này) | Nên có: cũng có thể kéo thả video vào giao diện |

Video rất nặng (0,1–1,2 GB mỗi file), nên chỉ cần 1–2 video để thử. Gợi ý: `video 12.mp4` (cổng nhìn từ trên cao) và `video 1.mp4` (cổng, buổi sáng). Model COCO gốc (mục "B0" trong giao diện) sẽ tự tải ở lần chạy đầu.

## 7. Kiểm tra máy

```
python -X utf8 scripts/check_setup.py
```

Mỗi dòng có ký hiệu: **✓** là ổn; **!** là chạy được nhưng nên sửa (ví dụ đang dùng CPU); **✗** là thiếu và phải sửa. Dưới mỗi dòng có ghi cách sửa. Khi hết dấu ✗ là chạy được.

## 8. Mở giao diện

- **Windows:** bấm đúp **`run_demo.bat`** trong thư mục repo. Trình duyệt sẽ tự mở.
- **Hoặc gõ lệnh** (mọi hệ điều hành):
  ```
  python -X utf8 app/demo.py
  ```
  rồi mở **http://127.0.0.1:7860**.

Cách dùng giao diện (các bước, ý nghĩa từng ô, VÀO / RA / RÒNG, cơ chế đếm) có trong tab **❓ Hướng dẫn** của giao diện và trong [`docs/demo_guide.md`](demo_guide.md). Ở cột trái, mục ③, bấm **"Áp dụng cấu hình gợi ý"** để có thông số chạy mượt cho máy của bạn.

## (Tùy chọn) Chạy test

```
python -X utf8 -m pytest -q tests
```

Mọi test phải đạt (`passed`). Một vài test có thể báo `skipped` vì thiếu ảnh tham chiếu ROI; ảnh này không được đưa lên GitHub vì có học sinh. Như vậy là bình thường.

## Thêm model bạn đã train (Faster R-CNN, RF-DETR, ...)

Xem [`docs/add_model.md`](add_model.md): cần gửi gì, khai báo trong `configs/models.yaml` thế nào, kiểm tra bằng `scripts/check_model.py`.

## Cập nhật khi nhóm có code mới

```
git pull
pip install -r requirements.txt -r requirements-app.txt
```

## Gặp lỗi

| Hiện tượng | Cách xử lý |
|---|---|
| `conda` không nhận lệnh | Mở **Anaconda Prompt** thay cho Command Prompt; hoặc chạy `conda init cmd.exe` rồi mở lại cửa sổ |
| `run_demo.bat` báo chưa có môi trường | Chưa làm bước 3 (`conda env create -f environment.yml`) |
| Giao diện chỉ thấy "CPU" dù có card NVIDIA | Làm lại bước 4, kiểm tra `torch.cuda.is_available()` in ra `True` |
| Model ghi "chưa có trọng số" | Chưa đặt file vào `weights/` đúng tên (`weights/exp06.pt`), xem bước 6 |
| Báo lỗi cổng 7860 đang bận | Đang có một giao diện khác mở: đóng cửa sổ lệnh đó rồi chạy lại |
| Lần đầu chạy trên GPU Intel đứng lâu | Bình thường: model đang được chuyển sang OpenVINO (10–20 s, chỉ lần đầu cho mỗi model và imgsz) |
| Lỗi khác | Chụp màn hình cửa sổ lệnh và gửi nhóm. Kèm kết quả của `python -X utf8 scripts/check_setup.py` |
