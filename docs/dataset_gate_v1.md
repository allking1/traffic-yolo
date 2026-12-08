# Dataset gate_v1: frame cổng trường có nhãn (08/12/2026)

- **Nguồn:** export YOLO của Roboflow `le-quang-phuc/hust-traffic-cnt1` version 1 (07/12, nhóm đã duyệt xong). Không có preprocessing hay augmentation.
- **Dựng bằng:** `scripts/build_gate_dataset.py`.
- **Kết quả:** `work/datasets/gate_v1/` và Drive `DL-traffic/datasets/gate_v1.zip` (97 MB, md5 `271b7576613fdf7ca5cac15856889da9`). Trên Kaggle là dataset Private `gate-v1`.

## Lớp và quy ước nhãn

`0 person, 1 bicycle, 2 motorbike`, lấy từ `configs/data/gate_classes.yaml`. Nhãn theo quy ước kiểu COCO (chốt 06/12):
- mọi người đều có box `person`, kể cả người lái và người ngồi sau;
- box xe chỉ bao chiếc xe;
- ô tô lọt vào ROI không được gán nhãn.

Phần ngoài ROI cổng đã được tô đen trên mọi ảnh (ROI bám theo camera bằng homography, xem PLAN mục 4a).

Roboflow export lớp theo thứ tự chữ cái (`bicycle, motorbike, person`). Build script **ánh xạ theo tên lớp** sang thứ tự chính thức, và dừng với lỗi nếu gặp lớp lạ. Đã kiểm tra bằng mắt sau khi ánh xạ: box `person` nằm đúng trên người.

## Cách chia tập: theo video và khối thời gian, không theo frame

| Tập | Video | Lý do |
|---|---|---|
| train | v1, v2 (29/09), v3, v4 (05/10), v5 phút 0–7 (07/12 sáng), v7, v8 (07/12 tối) | Đủ cả ban ngày lẫn buổi tối |
| val | v5 phút 8–10, v10 (07/12, tối, rất đông) | Có cả sáng lẫn tối, dùng để chọn epoch và tinh chỉnh conf/IoU |
| test | v6 (07/12 trưa), v9 (07/12 chạng vạng, đông nhất) | Cảnh khó nhất; nằm xa train nhất theo thời gian (v10 làm vùng đệm giữa v9 và v7) |

- Phút 7–8 của v5 là vùng đệm, không thuộc tập nào.
- Build script tính lại tập của từng ảnh từ `configs/videos.yaml` (`VideoEntry.split_at`) rồi **đối chiếu với thư mục của Roboflow**. Hai nguồn khớp 685/685 ảnh, không có frame nào nằm ở hai tập.
- **Rủi ro chấp nhận, ghi vào báo cáo:** v10 (val) quay liền trước v9 (test), nên conf/IoU chỉnh trên val có thể hợp với test hơn thực tế một chút.

## Thống kê (theo instance, không theo ảnh)

| Tập | Ảnh | person | bicycle | motorbike | Vật/ảnh (TB, max) |
|---|---|---|---|---|---|
| train | 480 | 12 030 | 73 | 5 951 | 37.6, 105 |
| val | 85 | 4 079 | 43 | 1 498 | 66.1, 109 |
| test | 120 | 5 101 | 59 | 1 718 | 57.3, 109 |

| Tập | Video | Ảnh | person | bicycle | motorbike |
|---|---|---|---|---|---|
| train | v1 | 37 | 403 | 0 | 97 |
| train | v2 | 37 | 1 618 | 6 | 520 |
| train | v3 | 109 | 4 928 | 17 | 2 966 |
| train | v4 | 117 | 925 | 0 | 359 |
| train | v5 | 50 | 351 | 6 | 159 |
| train | v7 | 65 | 2 650 | 32 | 1 399 |
| train | v8 | 65 | 1 155 | 12 | 451 |
| val | v5 | 25 | 115 | 4 | 54 |
| val | v10 | 60 | 3 964 | 39 | 1 444 |
| test | v6 | 50 | 1 063 | 8 | 351 |
| test | v9 | 70 | 4 038 | 51 | 1 367 |

Chiều cao box (px) khi ảnh 1920x1080 được resize về imgsz 960:

| Lớp | p10 | Trung vị | p90 | < 16 px | < 32 px | Tổng box |
|---|---|---|---|---|---|---|
| person | 32.0 | 53.5 | 92.0 | 32 | 2 115 | 21 210 |
| bicycle | 26.5 | 43.0 | 61.0 | 2 | 38 | 175 |
| motorbike | 29.0 | 44.0 | 65.5 | 19 | 1 480 | 9 167 |

## Nhận xét cho báo cáo

- **Lệch phân phối lớp nặng:** `person` chiếm 69% số box, `motorbike` 30%, `bicycle` chỉ 0,6% (73 box train, 59 box test). AP của `bicycle` sẽ dao động mạnh giữa các run. Nếu quá kém, hướng xử lý đã định là gộp vào `motorbike` thành "xe hai bánh".
- **Val và test đông hơn train** (57–66 so với 38 vật mỗi ảnh). Đây là chủ ý: đánh giá trên cảnh khó (cao điểm, chạng vạng). Nhưng cũng có nghĩa mAP test sẽ thấp hơn mAP train.
- **Chọn imgsz 960:** ở imgsz 640, 40% số box `person` và 60% số box `motorbike` cao dưới 32 px. Ở 960 các tỉ lệ này giảm còn 10% và 16%.
- Ban ngày chiếm 4/7 video train (v1–v5). Buổi tối có v7 và v8 trong train, v10 trong val và v9 trong test.
