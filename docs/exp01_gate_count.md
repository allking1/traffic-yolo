# E2: exp01 (fine-tune trên dữ liệu công khai) đếm xe trên ảnh test cổng v6 + v9

Sinh bởi `scripts/eval_exp01_gate.py`. Không dùng AP: hộp xe máy của exp01 bao cả người lái, nhãn nhóm chỉ bao xe. So theo số hộp mỗi khung hình (đếm theo ảnh, không tracking). Sai số tương đối = Σ|ŷ−y|/Σy; độ lệch = Σ(ŷ−y)/Σy (dương = đếm dư); MAE = trung bình |ŷ−y| mỗi ảnh.

Tập: 120 ảnh (v6 trưa + v9 cao điểm). Nhãn: motorbike 1718, bicycle 59, person 5101 (trong đó người đi bộ 3068).

| Model | Dữ liệu train | imgsz | conf | Lớp | Σŷ / Σy | Sai số tương đối | Độ lệch có dấu | MAE/ảnh |
|---|---|---|---|---|---|---|---|---|
| exp01 | IT + SoICT-24 (công khai) | 640 | 0.25 | motorbike | 1146 / 1718 | 41.1% | -33.3% | 5.883 |
| exp01 | IT + SoICT-24 (công khai) | 640 | 0.25 | bicycle | 6 / 59 | 96.6% | -89.8% | 0.475 |
| B0 | COCO, chưa fine-tune | 960 | 0.065 | motorbike | 1180 / 1718 | 37.6% | -31.3% | 5.383 |
| B0 | COCO, chưa fine-tune | 960 | 0.065 | bicycle | 168 / 59 | 215.2% | +184.8% | 1.058 |
| exp06 | gate_v2 (nhóm tự quay) | 960 | 0.467 | motorbike | 1439 / 1718 | 18.2% | -16.2% | 2.608 |
| exp06 | gate_v2 (nhóm tự quay) | 960 | 0.467 | bicycle | 42 / 59 | 55.9% | -28.8% | 0.275 |

## Xe máy theo video

| Model | v6: Σŷ / Σy | v6: sai số tương đối | v6: độ lệch | v9: Σŷ / Σy | v9: sai số tương đối | v9: độ lệch |
|---|---|---|---|---|---|---|
| exp01 | 292 / 351 | 44.7% | -16.8% | 854 / 1367 | 40.2% | -37.5% |
| B0 | 341 / 351 | 30.2% | -2.9% | 839 / 1367 | 39.5% | -38.6% |
| exp06 | 306 / 351 | 18.5% | -12.8% | 1133 / 1367 | 18.1% | -17.1% |

## Người đi bộ bị gán thành xe máy

Người đi bộ = hộp person của nhãn có tâm cạnh đáy không nằm trong hộp motorbike/bicycle nào của nhãn. "Thuần" = hộp đó không khớp (IoU >= 0.5) hộp xe máy nào của nhãn.

| Model | Hộp motorbike dự đoán | Trùng người đi bộ (IoU >= 0.5) | Trong đó thuần | % hộp motorbike dự đoán | Số người đi bộ bị phủ |
|---|---|---|---|---|---|
| exp01 | 1146 | 413 | 407 | 35.5% | 416 / 3068 |
| B0 | 1180 | 21 | 10 | 0.8% | 20 / 3068 |
| exp06 | 1439 | 16 | 7 | 0.5% | 16 / 3068 |

Hình minh họa: [`docs/figures/exp01_gate/exp01_vs_labels_v9_f005276_t088.0s.jpg`](figures/exp01_gate/exp01_vs_labels_v9_f005276_t088.0s.jpg) (v9_f005276_t088.0s.jpg: exp01 24 hộp xe máy, nhãn 18 xe máy; 13 hộp exp01 trùng người đi bộ).

## Kết luận (viết tay từ bảng trên; chạy lại script sẽ xóa mục này)

- **Fine-tune trên dữ liệu công khai không giúp đếm xe ở cổng trường.** exp01 đếm thiếu 33% xe máy (1 146 hộp so với 1 718 xe trong nhãn), sai số đếm theo khung hình 41%. Con số này không tốt hơn mô hình COCO chưa fine-tune (B0: 38%), và kém xa mô hình train trên dữ liệu nhóm tự quay (exp06: 18%). Xe đạp gần như không được nhận ra (6/59).
- **Con số −33% còn che một lỗi nặng hơn:** 35% số hộp "xe máy" của exp01 (407/1 146) thực ra là **người đi bộ**. Dữ liệu công khai không có lớp person và chủ yếu là xe trên đường, nên mô hình gán người đi bộ vào lớp gần nhất mà nó biết. B0 và exp06 chỉ mắc lỗi này ở dưới 1% số hộp. Nếu bỏ các hộp nhầm này, exp01 chỉ tìm được khoảng 740/1 718 xe máy, chưa tới một nửa.
- **Vì vậy nhóm phải tự thu thập và gán nhãn dữ liệu cổng trường:** cần lớp person, hộp xe chỉ bao xe (để tách người lái khỏi người đi bộ), và đúng góc nhìn từ trên cao.

Ghi chú cách đo: đếm theo từng ảnh, chưa qua tracking, nên đây là sai số phát hiện, không phải sai số đếm lượt qua vạch. exp01 dùng conf mặc định 0.25 và imgsz 640 như lúc train; B0 conf 0.065, exp06 conf 0.467 (ngưỡng chọn trên val gate_v2), cả hai imgsz 960; NMS iou 0.7 cho cả ba. Trọng số B0: `yolov8s.pt` ở gốc repo.
