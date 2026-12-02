# traffic-yolo

Phát hiện, theo vết và đếm người và phương tiện qua cổng trường bằng YOLO và ByteTrack. Đây là bài tập lớn môn Deep Learning ở HCMUS.

- Bối cảnh và các quyết định kỹ thuật: [CLAUDE.md](CLAUDE.md)
- Kế hoạch: [PLAN.md](PLAN.md)
- Nhật ký thí nghiệm: [EXPERIMENTS.md](EXPERIMENTS.md)

## Cách làm việc

```
Local (viết code, kiểm tra dữ liệu)  --git push-->  GitHub  --git pull-->  Colab (GPU: train, chạy video)
          ^                                                                       |
          +------------- Google Drive for desktop (G:\My Drive\DL-traffic) <------+
                           datasets/  videos/  runs/  exports/
```

- **Không commit** dataset, video, `runs/` hay `*.pt`. Các file này nằm trên máy hoặc trên Drive.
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

Trên Colab: mở `notebooks/colab_train.ipynb` (File → Open notebook → GitHub → `allking1/traffic-yolo`).
