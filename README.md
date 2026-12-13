# traffic-yolo

Phát hiện, theo vết và đếm người và phương tiện qua cổng trường bằng YOLO và ByteTrack. Đây là bài tập lớn môn IT4653 Học sâu và ứng dụng ở Đại học Bách khoa Hà Nội (HUST).

- Bối cảnh và các quyết định kỹ thuật: [CLAUDE.md](CLAUDE.md)
- Kế hoạch: [PLAN.md](PLAN.md)
- Nhật ký thí nghiệm: [EXPERIMENTS.md](EXPERIMENTS.md)

## Chạy giao diện demo (đếm người & phương tiện)

Giao diện local có hai chức năng: **mật độ** (số người, xe máy, xe đạp trong từng frame) và **lưu lượng** (đếm lượt VÀO / RA qua một vạch tự vẽ).

- Cài trên máy mới: [docs/team_setup.md](docs/team_setup.md). Gồm clone (kèm trọng số `weights/` qua Git LFS), conda, PyTorch theo loại máy, tải video từ Drive.
- Mở: bấm đúp `run_demo.bat` (Windows), hoặc `python -X utf8 app/demo.py` rồi vào http://127.0.0.1:7860.
- Cách dùng, ý nghĩa từng ô, cơ chế đếm: [docs/demo_guide.md](docs/demo_guide.md) (cũng có trong tab "❓ Hướng dẫn").
- ByteTrack, k/c/m, cách tính VÀO/RA/quay đầu kèm ví dụ, so sánh tracker (dùng cho báo cáo): [docs/tracking_counting.md](docs/tracking_counting.md).
- Kiểm tra máy: `python -X utf8 scripts/check_setup.py`.
- Thêm model khác YOLO (Faster R-CNN, RF-DETR, ...) bạn trong nhóm đã train: [docs/add_model.md](docs/add_model.md).
- Video có ★ đã có sẵn vạch, ROI, k, c, m gợi ý ([docs/count_presets.md](docs/count_presets.md)); nút 💾 lưu cấu hình riêng của bạn cho từng video.

## Cách làm việc

```
Local (viết code, kiểm tra dữ liệu)  --git push-->  GitHub  --git pull-->  Colab (GPU: train, chạy video)
          ^                                                                       |
          +------------- Google Drive for desktop (G:\My Drive\DL-traffic) <------+
                           datasets/  videos/  runs/  exports/
```

- **Không commit** dataset, video hay `runs/`. Các file này nằm trên máy hoặc trên Drive. Riêng trọng số của nhóm trong `weights/` được commit qua Git LFS (`weights/README.md`).
- Train và chạy video dài **chỉ làm trên Colab**. Máy local chỉ dùng cho việc nhẹ.

## Môi trường local

```powershell
conda env create -f environment.yml
conda activate traffic-yolo
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## Script

| Script | Việc |
|---|---|
| `scripts/inspect_videos.py` | Lấy độ phân giải, fps, thời lượng và một frame mẫu của từng video |
| `scripts/viz_labels.py` | Vẽ box nhãn lên ảnh để kiểm tra bằng mắt |
| `scripts/build_public_dataset.py` | Ghép IT và SoICT-24: khử trùng lặp, ánh xạ lớp, chia tập theo nhóm, xuất zip lên Drive |
| `scripts/train.py` | Train theo `configs/experiments/expNN.yaml` (có các chế độ `--smoke` và `--resume`) |
| `scripts/track_video.py` | Detect và chạy ByteTrack trên video, xuất video đã vẽ box kèm CSV các track |
| `scripts/count_video.py` | Đếm lượt qua vạch / thống kê box theo frame không cần giao diện; `--from-tracks` đếm lại nhanh để tinh chỉnh |
| `scripts/tune_line.py` | Tìm vạch đếm và k, c, m gợi ý cho từng video từ quỹ đạo đã track; ghi `configs/count_presets.yaml` và `docs/count_presets.md` |
| `scripts/check_setup.py` | Kiểm tra máy đã đủ thư viện, thiết bị, trọng số, video để chạy giao diện chưa |
| `scripts/check_model.py` | Kiểm tra một model trong `configs/models.yaml`: nạp được không, id lớp ánh xạ đúng chưa, tốc độ, ảnh mẫu có box |
| `scripts/make_colab_notebook.py` | Sinh `notebooks/colab_train.ipynb`. **Không sửa notebook bằng tay**: sửa script này rồi chạy lại |

Trên Colab: mở `notebooks/colab_train.ipynb` (File → Open notebook → GitHub → `allking1/traffic-yolo`).

## Kiểm tra trước khi push

```powershell
python scripts/make_colab_notebook.py
python -m pytest -q tests
```

`tests/` kiểm tra cú pháp từng ô của notebook (bao gồm lệnh `!` và `%`), kiểm tra config và các hàm tiện ích, và kiểm tra rằng script báo lỗi rõ ràng khi thiếu file. Bộ test chạy trên CPU trong vài giây.
