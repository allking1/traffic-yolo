# weights/

Trọng số của nhóm cho giao diện demo và `scripts/count_video.py`. Đường dẫn được khai báo trong [`configs/models.yaml`](../configs/models.yaml).

**Các file `.pt` không được commit** (repo public, file nặng). Tải từ Google Drive của nhóm:
**`DL-traffic/exports/weights/`**, rồi đặt vào thư mục này để có:

```
weights/
  exp06.pt   <- khuyên dùng: YOLOv8s, train D3 (cổng) + D7 (nhà giữ xe), 700 ảnh
  exp07.pt   <- YOLOv8s, D3 + D7, 480 ảnh (đối chứng)
  exp02.pt   <- YOLOv8s, chỉ D3, 480 ảnh
  exp03.pt   <- YOLO26s, chỉ D3
  exp04.pt   <- YOLOv8s, chỉ D3, train từ đầu (scratch)
  exp05.pt   <- YOLO26s, chỉ D3, train từ đầu (scratch)
```

- Chỉ cần **`exp06.pt`** là chạy được giao diện. Các file khác dùng để so sánh.
- Model COCO gốc (`yolov8s.pt`, `yolo26s.pt`, mục "B0" trong giao diện) do ultralytics **tự tải** ở lần chạy đầu.
- Kiểm tra máy đã đủ chưa: `python scripts/check_setup.py`.
- Model khác YOLO (Faster R-CNN `.pth`, RF-DETR, ...): cũng đặt ở đây, khai báo theo [`docs/add_model.md`](../docs/add_model.md). Mọi file trong `weights/` trừ README đều không commit.

Nguồn gốc (run trên Kaggle, chọn epoch tốt nhất trên val; số liệu trong `EXPERIMENTS.md`):

| File | Run | md5 |
|---|---|---|
| exp02.pt | exp02_y8s_960_gatev1_coco | 67e0ae89df3240a34c1900a16f88b101 |
| exp03.pt | exp03_y26s_960_gatev1_coco | 142f557e25582d0d87fa8e0bd94ea7bb |
| exp04.pt | exp04_y8s_960_gatev1_scratch | fa452443490e84fb1a84d0970b056ed0 |
| exp05.pt | exp05_y26s_960_gatev1_scratch | 384b7973394b7ac8246c10a2a8462e97 |
| exp06.pt | exp06_y8s_960_gatev2_coco | 1427f927228b51cd1c40495fcca7b89f |
| exp07.pt | exp07_y8s_960_gatev2ctrl480_coco | b6072def4193e0d0e79e3be2e1c9cf9f |
