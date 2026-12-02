# Nhật ký thí nghiệm

Mỗi thí nghiệm ghi một dòng và **chỉ thay đổi một yếu tố** so với baseline. Kết quả gốc lưu ở `DL-traffic/runs/<run>/` trên Drive (`results.csv`, `run_meta.json`).

| Run | Ngày | Thay đổi | Data | mAP50 | mAP50-95 | AP từng lớp (bicycle / motorbike / car / large_vehicle) | Thời gian | Nhận xét |
|---|---|---|---|---|---|---|---|---|
| baseline0_coco_y11s | 02/12 | COCO pretrained, chưa fine-tune | (chưa có tập test cổng trường) | – | – | – | – | Chỉ quan sát định tính trên 8 giây của video 3, xem ghi chú bên dưới |
| exp01_y11s_640_public_v0 | 02/12 | Fine-tune YOLO11s, tham số mặc định, 40 epoch | public_v0 (train 10 685 / val 1 326, val không phải cảnh cổng; chưa có test) | 0.871 | 0.644 | 0.726 / 0.931 / 0.928 / 0.899 | 2h02 (184 s/epoch, T4) | Trên video cổng: phát hiện gấp ~2 lần số xe máy so với COCO, nhưng nhận người đi bộ thành motorbike, gần như không phát hiện ô tô, và sót nhiều xe trong cụm đông. Xem [docs/exp01_analysis.md](docs/exp01_analysis.md) |

## Ghi chú

### baseline0: COCO YOLO11s trên video 3, đoạn 60–68 giây, stride 2, chạy trên CPU (02/12)
- Tốc độ khoảng 8 fps khi chạy CPU local ở imgsz 640.
- Trung bình mỗi frame có 8,1 box motorcycle, 11,7 box person và 2,5 box car. Trong khi đó, trên ảnh đếm được hơn 30 xe máy, nên **bỏ sót rất nhiều trong cụm xe đông**. Conf phần lớn chỉ 0,3–0,5.
- Người lái xe máy bị detect thành `person` riêng, khác với quy ước của nhóm là box `motorbike` bao luôn người lái.
- Có 154 track ID trong 8 giây, trong đó 65 track kéo dài dưới 10 frame. Track bị **phân mảnh nặng** do che khuất và do detect chập chờn.
- Detect cả xe ngoài đường ở phía xa, ngoài khu vực cổng, nên sau này cần ROI.

### public_v0 (`docs/public_v0_summary.json`)
- Gồm 10.685 ảnh train và 1.326 ảnh val. Tách tập theo đoạn video (IT) và theo camera (SoICT).
- Instance trong tập train: motorbike 130k, car 43k, large_vehicle 10k, **bicycle chỉ 1,4k**.
- Đã kiểm tra bằng mắt: box xe máy ở cả IT và SoICT đều bao luôn người lái. Ảnh train của IT là mosaic do Roboflow tạo sẵn. SoICT không gán nhãn xe ở xa, và có ảnh đêm bị sót nhãn xe tải lớn.
