# Nhật ký thí nghiệm

Mỗi thí nghiệm ghi một dòng và **chỉ thay đổi một yếu tố** so với baseline. Kết quả gốc lưu ở `DL-traffic/runs/<run>/` trên Drive (`results.csv`, `run_meta.json`).

| Run | Ngày | Thay đổi | Data | mAP50 | mAP50-95 | AP từng lớp (bicycle / motorbike / car / large_vehicle) | Thời gian | Nhận xét |
|---|---|---|---|---|---|---|---|---|
| baseline0_coco_y11s | 02/12 | COCO pretrained, chưa fine-tune | (chưa có tập test cổng trường) | – | – | – | – | Chỉ quan sát định tính trên 8 giây của video 3, xem ghi chú bên dưới |
| exp01_y11s_640_public_v0 | 02/12 | Fine-tune YOLO11s, tham số mặc định, 40 epoch | public_v0 (train 10 685 / val 1 326, val không phải cảnh cổng; chưa có test) | 0.871 | 0.644 | 0.726 / 0.931 / 0.928 / 0.899 | 2h02 (184 s/epoch, T4) | Trên video cổng: phát hiện gấp ~2 lần số xe máy so với COCO, nhưng nhận người đi bộ thành motorbike, gần như không phát hiện ô tô, và sót nhiều xe trong cụm đông. Xem [docs/exp01_analysis.md](docs/exp01_analysis.md) |

### gate_v1 (từ 08/12): 3 lớp, số trên tập **test** cổng (v6 + v9, 120 ảnh), imgsz 960, Kaggle T4

AP từng lớp ghi theo thứ tự person / bicycle / motorbike. Phân tích đầy đủ: [docs/exp02_05_results.md](docs/exp02_05_results.md).

| Run | Ngày | Thay đổi | mAP50 | mAP50-95 | AP50 person / bicycle / motorbike | AP50-95 person / bicycle / motorbike | Thời gian | Nhận xét |
|---|---|---|---|---|---|---|---|---|
| baseline0_yolov8s_960_test | 08/12 | COCO YOLOv8s, không train | 0.512 | 0.333 | 0.666 / 0.394 / 0.478 | 0.439 / 0.276 / 0.285 | – | Khá ở cảnh thưa ban ngày, sụp ở cảnh tối và đông (v10: 0.25 mAP50-95); recall người dưới 32 px là 0.13 |
| baseline0_yolo26s_960_test | 08/12 | COCO YOLO26s, không train | 0.525 | 0.346 | 0.599 / 0.410 / 0.565 | 0.409 / 0.292 / 0.336 | – | Như trên; đếm thiếu person 40% |
| exp02_y8s_960_gatev1_coco | 08/12 | Fine-tune YOLOv8s từ COCO | **0.782** | **0.544** | 0.902 / 0.594 / 0.850 | 0.608 / 0.452 / 0.571 | 32 phút (126 epoch, tốt nhất ep 76, 15.4 s/epoch) | Tốt nhất về mAP và recall vật nhỏ; ở conf chọn trên val (0.257) đếm dư person 9% |
| exp03_y26s_960_gatev1_coco | 08/12 | Như exp02, đổi kiến trúc sang YOLO26s | 0.769 | 0.524 | 0.900 / 0.559 / 0.849 | 0.603 / 0.400 / 0.569 | 34 phút (88 epoch, tốt nhất ep 38, 23.0 s/epoch) | Person + motorbike gần như hòa với exp02 (Δ 0.006); đếm theo ảnh sát nhất (person 8.0%, motorbike 13.2%); suy luận chậm hơn v8s khoảng 20% |
| exp04_y8s_960_gatev1_scratch | 08/12 | Như exp02, khởi tạo ngẫu nhiên | 0.675 | 0.431 | 0.872 / 0.323 / 0.831 | 0.525 / 0.250 / 0.518 | 51 phút (200 epoch, tốt nhất ep 164) | Kém COCO 0.12 mAP50-95; mất nhiều nhất ở bicycle (56% bị nhận thành xe máy) |
| exp05_y26s_960_gatev1_scratch | 08/12 | Như exp03, khởi tạo ngẫu nhiên | 0.688 | 0.417 | 0.863 / 0.382 / 0.820 | 0.504 / 0.258 / 0.488 | 75 phút (200 epoch, tốt nhất ep 172) | Kém COCO 0.10; khi train từ đầu, person + motorbike kém exp04 0.028 |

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
