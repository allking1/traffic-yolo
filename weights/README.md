# weights/

Trọng số của nhóm cho giao diện demo và `scripts/count_video.py`. Đường dẫn được khai báo trong [`configs/models.yaml`](../configs/models.yaml).

**Các trọng số nằm trong repo qua Git LFS** (khai báo ở `.gitattributes`): `git clone` trên máy đã có `git-lfs`
sẽ tự tải về, tổng khoảng 0,8 GB. Git for Windows đã có sẵn `git-lfs`. Nếu clone xong mà mỗi file chỉ khoảng 130 byte
(con trỏ LFS), chạy `git lfs install` rồi `git lfs pull`. Bản dự phòng nằm trên Drive của nhóm:
`DL-traffic/exports/weights/`.

```
weights/
  exp06.pt   <- khuyên dùng: YOLOv8s, train D3 (cổng) + D7 (nhà giữ xe), 700 ảnh
  exp07.pt   <- YOLOv8s, D3 + D7, 480 ảnh (đối chứng)
  exp02.pt   <- YOLOv8s, chỉ D3, 480 ảnh
  exp03.pt   <- YOLO26s, chỉ D3
  exp04.pt   <- YOLOv8s, chỉ D3, train từ đầu (scratch)
  exp05.pt   <- YOLO26s, chỉ D3, train từ đầu (scratch)
  frcnn_vgg16_ft_soict.pt <- Faster R-CNN VGG16 tự cài đặt (nhóm 4), đối chứng hai giai đoạn, 0,51 GB
  rfdetr_large_ds_v2.pth  <- RF-DETR Large 704 (cần pip install -r requirements-models.txt), 0,13 GB
```

- Chỉ cần **`exp06.pt`** là chạy được giao diện. Các file khác dùng để so sánh.
- Chỉ muốn tải một phần: `GIT_LFS_SKIP_SMUDGE=1 git clone ...` rồi `git lfs pull --include "weights/exp06.pt"`.
- Model COCO gốc (`yolov8s.pt`, `yolo26s.pt`, mục "B0" trong giao diện) do ultralytics **tự tải** ở lần chạy đầu.
- Kiểm tra máy đã đủ chưa: `python scripts/check_setup.py`. Đối chiếu file tải về với cột md5 dưới đây nếu nghi bị hỏng.
- Model khác YOLO (Faster R-CNN `.pth`, RF-DETR, ...): cũng đặt ở đây, khai báo theo [`docs/add_model.md`](../docs/add_model.md). File `*.pt` / `*.pth` trong `weights/` tự đi qua Git LFS khi `git add`; file định dạng khác không được commit (`.gitignore`).
- Quota LFS miễn phí của GitHub là 10 GiB băng thông mỗi tháng cho cả repo; mỗi lần clone đủ tốn khoảng 0,8 GB, nên đừng clone lại nhiều lần khi không cần.

Nguồn gốc (run trên Kaggle, chọn epoch tốt nhất trên val; số liệu trong `EXPERIMENTS.md`):

| File | Run | md5 |
|---|---|---|
| exp02.pt | exp02_y8s_960_gatev1_coco | 67e0ae89df3240a34c1900a16f88b101 |
| exp03.pt | exp03_y26s_960_gatev1_coco | 142f557e25582d0d87fa8e0bd94ea7bb |
| exp04.pt | exp04_y8s_960_gatev1_scratch | fa452443490e84fb1a84d0970b056ed0 |
| exp05.pt | exp05_y26s_960_gatev1_scratch | 384b7973394b7ac8246c10a2a8462e97 |
| exp06.pt | exp06_y8s_960_gatev2_coco | 1427f927228b51cd1c40495fcca7b89f |
| exp07.pt | exp07_y8s_960_gatev2ctrl480_coco | b6072def4193e0d0e79e3be2e1c9cf9f |
| frcnn_vgg16_ft_soict.pt | v2_ft_3c_all_veh (nhóm 4, code ở `adapters/frcnn_vgg16/`) | 571f9263aa20d9a484f565bcec055ce8 |
| rfdetr_large_ds_v2.pth | rfdetr_large_704_tight_ds_v2, checkpoint_best_total.pth (epoch 57) | 347a65a100983b9aad747b0af5dc6f71 |
