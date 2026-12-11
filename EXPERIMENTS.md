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

### gate_v2 (từ 11/12): thêm dữ liệu lối giữ xe; số trên test **theo cảnh**, imgsz 960, `model.val`

Câu hỏi 2 (PLAN.md mục 0.9). Có 3 tập test:
- cổng (v6 + v9, 120 ảnh);
- **cổng góc cao** (v12, 100 ảnh, lệch gần);
- **tầng hầm** (v13 + v14, 100 ảnh, lệch xa; chỉ 4 xe đạp nên không dùng AP bicycle và mAP 3 lớp ở đây).

Mỗi ô ghi **mAP50-95 / mAP50 của person + motorbike**, xuống dòng là **AP50-95 / AP50 của person**. Bảng đủ từng lớp (bicycle, motorbike, mAP 3 lớp) và bootstrap CI: [docs/exp06_07_results.md](docs/exp06_07_results.md) mục 3–4.

| Run | Ngày | Thay đổi so với exp02 | Cổng | Cổng góc cao | Tầng hầm | Thời gian | Nhận xét |
|---|---|---|---|---|---|---|---|
| baseline0_yolov8s_960 | 11/12 | COCO, không train | 0.362 / 0.572<br>person 0.439 / 0.665 | 0.471 / 0.749<br>person 0.533 / 0.814 | **0.797 / 0.936**<br>person **0.809 / 0.959** | – | Tốt nhất ở tầng hầm (camera ngang giống COCO); kém xa ở hai cảnh cổng |
| exp02_y8s_960_gatev1_coco | 08/12 | (mốc) 480 ảnh cổng | 0.590 / 0.876<br>person 0.608 / 0.901 | 0.654 / 0.912<br>person 0.661 / 0.911 | 0.707 / 0.891<br>person 0.689 / 0.895 | 32 phút | Ở cảnh lạ báo nhầm nhiều vật tĩnh (lá cọ, chậu cây, thùng rác); đếm dư người +4.7/ảnh ở v12 |
| exp06_y8s_960_gatev2_coco | 11/12 | + 220 ảnh lối giữ xe (train 700) | **0.600 / 0.881**<br>person **0.614 / 0.906** | **0.664 / 0.917**<br>person **0.683 / 0.932** | 0.769 / 0.923<br>person 0.742 / 0.923 | 54 phút (142 epoch, tốt nhất ep 92) | Hơn exp02 ở mọi cảnh; tầng hầm +0.053 AP50-95 person (CI theo khối [+0.033, +0.060]); bicycle v12 +0.084 (47 xe); motorbike v12 đứng yên; FP nền giảm 2–5 lần |
| exp07_y8s_960_gatev2ctrl480_coco | 11/12 | 480 ảnh = 260 ảnh cổng + 220 ảnh lối giữ xe | 0.580 / 0.869<br>person 0.597 / 0.887 | 0.647 / 0.915<br>person 0.672 / 0.933 | 0.734 / 0.916<br>person 0.726 / 0.913 | 32 phút (106 epoch, tốt nhất ep 56) | Đối chứng cùng số ảnh: giúp tầng hầm (+0.037 AP50-95 person), mất khoảng 0.01 ở cảnh cổng; exp06 hơn exp07 ở mọi cảnh |

### Zero-shot trên video mới (câu hỏi 1, 12/12): không train, chấm model có sẵn theo từng video

Mỗi ô ghi **mAP50-95 / mAP50** của person + motorbike (`model.val` chính thức; bỏ bicycle vì tầng hầm chỉ có 4 xe đạp). Bảng đủ từng lớp (AP50 và AP50-95 của person, bicycle, motorbike; mAP 3 lớp): [docs/newscene_zeroshot.md](docs/newscene_zeroshot.md) mục 3.

| Model | Cổng v6+v9 | Cổng góc cao v12 | Lối giữ xe sáng v11 | Lối giữ xe chạng vạng v15 | Lối giữ xe tối v16 | Tầng hầm v13+v14 | Nhận xét |
|---|---|---|---|---|---|---|---|
| B0 v8s COCO | 0.362 / 0.572 | 0.471 / 0.749 | 0.506 / 0.728 | 0.459 / 0.663 | 0.451 / 0.680 | 0.797 / 0.936 | Nhận xe đạp tốt hơn exp02 ở mọi video lối giữ xe (AP50 bicycle 0.43–0.49, so với 0.11–0.36) |
| B0 26s COCO | 0.372 / 0.582 | 0.505 / 0.751 | **0.534 / 0.748** | 0.506 / 0.712 | 0.490 / 0.707 | **0.821 / 0.945** | Tốt nhất ở v11 và tầng hầm |
| exp02 v8s fine-tune | **0.590 / 0.876** | 0.654 / 0.912 | 0.471 / 0.693 | **0.537 / 0.788** | **0.500 / 0.746** | 0.707 / 0.891 | Không rớt khi đổi góc máy; rớt 0.05–0.12 (AP50-95) khi đổi bối cảnh; motorbike AP50 từ 0.85 xuống 0.48–0.65; bicycle AP50 từ 0.59 xuống 0.11–0.36 |
| exp03 26s fine-tune | 0.586 / 0.875 | **0.659 / 0.923** | 0.500 / 0.715 | 0.506 / 0.745 | 0.468 / 0.720 | 0.725 / 0.918 | Hỏng cùng kiểu exp02; chênh ±0.03 tùy video |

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
