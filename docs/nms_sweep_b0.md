# E1: quét ngưỡng IoU của NMS cho B0 (yolov8s COCO, chưa fine-tune) trên test cổng v6 + v9

Sinh bởi `scripts/nms_sweep_b0.py`. model.val, imgsz 960, conf 0.001, classes person/bicycle/motorcycle (id COCO), cùng cách chấm số chính thức. Chỉ đổi `iou` của NMS. Recall/precision khớp hộp ở IoU 0.5. R max = recall ở conf 0.001 (trần recall); R/P @0.065 = ở conf vận hành của B0.

Tập: 120 ảnh (v6 trưa 50 ảnh, v9 cao điểm 70 ảnh); person 5101, motorbike 1718, bicycle 59. Xe máy/ảnh: v6 7.0, v9 19.5.

**Kiểm tra tái lập (iou 0.7):** mAP50 0.5124 / mAP50-95 0.3331 so với số chính thức 0.5124 / 0.3331 -> **KHỚP**.

## Bảng chính (cả 120 ảnh)

| NMS iou | mAP50 | mAP50-95 | mAP50-95 person+motorbike | R max person | R max motorbike | R person @0.065 | P person @0.065 | R motorbike @0.065 | P motorbike @0.065 |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.5534 | 0.3413 | 0.373 | 0.9061 | 0.8289 | 0.5852 | 0.8205 | 0.447 | 0.6302 |
| 0.6 | 0.536 | 0.3395 | 0.3714 | 0.9204 | 0.8511 | 0.5897 | 0.7801 | 0.4511 | 0.566 |
| 0.7 | 0.5124 | 0.3331 | 0.3618 | 0.9316 | 0.8609 | 0.5936 | 0.7024 | 0.4581 | 0.4735 |
| 0.8 | 0.4739 | 0.3192 | 0.3422 | 0.9382 | 0.8655 | 0.5979 | 0.5731 | 0.4633 | 0.3539 |
| 0.9 | 0.3909 | 0.2772 | 0.2893 | 0.9412 | 0.8668 | 0.6022 | 0.3554 | 0.4692 | 0.2165 |
| 0.95 | 0.2925 | 0.2165 | 0.2164 | 0.9412 | 0.8668 | 0.604 | 0.2151 | 0.4726 | 0.1453 |

mAP và R/P @conf vận hành: max_det mặc định 300 (như số chính thức). R max: chạy lại với max_det 3000, vì giới hạn 300 hộp/ảnh cắt bớt hộp conf thấp khi iou cao và làm trần recall thấp giả (R max motorbike với max_det 300: iou 0.5 0.7992, iou 0.6 0.7823, iou 0.7 0.7451, iou 0.8 0.6991, iou 0.9 0.6397, iou 0.95 0.5664).

## Tách theo độ đông: v6 (trưa) và v9 (giờ cao điểm), lớp motorbike

| NMS iou | v6 AP50 | v6 R max | v6 R @0.065 | v6 P @0.065 | v9 AP50 | v9 R max | v9 R @0.065 | v9 P @0.065 |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.6826 | 0.8689 | 0.6353 | 0.624 | 0.5005 | 0.8186 | 0.3987 | 0.6324 |
| 0.6 | 0.6734 | 0.886 | 0.641 | 0.5667 | 0.4692 | 0.8422 | 0.4023 | 0.5653 |
| 0.7 | 0.6582 | 0.8974 | 0.6467 | 0.4779 | 0.431 | 0.8515 | 0.4097 | 0.4715 |
| 0.8 | 0.623 | 0.9003 | 0.6524 | 0.349 | 0.3808 | 0.8566 | 0.4148 | 0.3558 |
| 0.9 | 0.5359 | 0.9031 | 0.6667 | 0.2115 | 0.2948 | 0.8575 | 0.4184 | 0.2186 |
| 0.95 | 0.4033 | 0.9031 | 0.6695 | 0.1405 | 0.2084 | 0.8575 | 0.4221 | 0.1473 |

## Kết luận (viết tay từ bảng trên; chạy lại script sẽ xóa mục này)

- **NMS không phải nút thắt.** Nâng ngưỡng IoU của NMS từ 0.7 lên 0.95 (giữ thêm hộp chồng nhau) chỉ tăng recall xe máy ở conf vận hành 0.065 từ 0.458 lên 0.473 (+1.5 điểm; riêng giờ cao điểm v9: 0.410 lên 0.422), trong khi precision xe máy rơi từ 0.47 xuống 0.15 và mAP50 từ 0.512 xuống 0.293.
- **Trần recall xe máy của B0 là 0.87** (iou 0.95, conf 0.001, bỏ giới hạn max_det): khoảng 13% xe máy không có hộp nào, kể cả ở ngưỡng thấp nhất. Phần còn lại B0 có "thấy" nhưng với điểm rất thấp: ở conf 0.065 nó chỉ tìm được 46% xe máy (41% ở giờ cao điểm).
- **Lỗi nằm ở việc mô hình không nhận ra xe máy ở góc nhìn cổng trường** (domain gap: nhìn từ trên cao, xe sát nhau, người lái che xe), không nằm ở bước hậu xử lý. Chỉnh NMS hay conf không sửa được, mà phải fine-tune trên dữ liệu của chính cảnh này.

Ghi chú: trọng số B0 là `yolov8s.pt` ở gốc repo (bản COCO chính thức, cùng file đã chấm số chính thức). Ở iou 0.7, script tái lập đúng số chính thức (mAP50 0.5124, mAP50-95 0.3331).
