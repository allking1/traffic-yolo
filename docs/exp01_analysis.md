# exp01: Fine-tune YOLO11s trên dataset công khai, chạy thử trên video cổng trường

Ghi lại ngày 02/12/2026, làm tư liệu cho báo cáo (phần thí nghiệm và error analysis).
- Run: `DL-traffic/runs/exp01_y11s_640_public_v0/` trên Drive.
- Config: [`configs/experiments/exp01.yaml`](../configs/experiments/exp01.yaml). Code ở commit `7689b95` (ghi trong `run_meta.json`).

## 1. Cách chia dữ liệu của lần chạy này

| Tập | Dữ liệu | Số ảnh | Có nhãn? | Dùng để làm gì |
|---|---|---|---|---|
| **Train** | `public_v0/train`: Intersection Traffic (113 đoạn video) + SoICT-24 (9 camera: cam_01–06, 08–10) | 10 685 (IT 6 572 + SoICT 4 113) | Có | Cập nhật trọng số |
| **Val** | `public_v0/val`: IT (15 đoạn video giữ riêng) + SoICT `cam_07` | 1 326 (IT 826 + SoICT 500) | Có | Chọn `best.pt`, theo dõi overfit. Đây là các con số mAP ở mục 2 |
| **Test** | **Chưa có tập test định lượng.** Chỉ chạy thử trên video cổng trường: video 1 (cả video) và video 3 (cả video, stride 2) | 0 ảnh có nhãn | Không | Đánh giá **định tính** khả năng chạy trên cảnh cổng trường (mục 3) |

**Nguyên tắc chia:**
- Chia **theo nhóm, không theo frame**. Nhóm được suy ra từ tên file: với IT, mỗi nhóm là một đoạn video (tên nút giao, giờ quay, ngày quay); với SoICT, mỗi nhóm là một camera.
- Chọn ngẫu nhiên 12% số nhóm của mỗi nguồn làm val (seed 0). Không có nhóm nào xuất hiện ở cả train lẫn val.
- Chi tiết ở [`dataset_public_v0.md`](dataset_public_v0.md).

**Giới hạn của cách chia này** (cần nói rõ trong báo cáo):
- Val **không phải cảnh cổng trường**. mAP val chỉ cho biết model học tốt trên camera giao thông, không nói được gì về cảnh cổng.
- Val của IT có cùng nút giao với train (chỉ khác ngày hoặc giờ quay). Ảnh mosaic của IT có thể chứa ô lấy từ frame thuộc val. Vì vậy mAP val có phần lạc quan.
- Val không có ảnh đêm.
- Không có tập test có nhãn, nên **chưa có con số mAP trên cảnh cổng trường**.

## 2. Kết quả trên tập val (camera giao thông công khai)

| Chỉ số | Giá trị |
|---|---|
| Thời gian train | 40 epoch, 2 giờ 2 phút trên T4 (~184 s/epoch; bị ngắt sau epoch 1 rồi resume) |
| Epoch tốt nhất | 40 (vẫn tăng nhẹ, chưa dừng sớm) |
| Precision / Recall | 0.842 / 0.815 |
| **mAP50 / mAP50-95** | **0.871 / 0.644** |

| Lớp | AP50 | Instance train | Ghi chú từ confusion matrix (normalized theo cột True) |
|---|---|---|---|
| motorbike | 0.931 | 130 447 | 98% đúng |
| car | 0.928 | 43 151 | 95% đúng |
| large_vehicle | 0.899 | 10 240 | 96% đúng, 3% nhầm thành car |
| bicycle | **0.726** | **1 360** | Chỉ 75% đúng, **25% nhầm thành motorbike** |

Hình: [`exp01_results.png`](figures/exp01_results.png), [`exp01_BoxPR_curve.png`](figures/exp01_BoxPR_curve.png), [`exp01_confusion_matrix_normalized.png`](figures/exp01_confusion_matrix_normalized.png).

**Nhận xét:**
- Đường học tăng nhanh trong khoảng 10 epoch đầu (mAP50 từ 0.69 lên 0.83), rồi gần như đi ngang từ epoch 30 (0.864 → 0.871). Thêm epoch sẽ không cải thiện đáng kể.
- **Bicycle là lớp yếu nhất.** Lớp này có ít dữ liệu nhất (khoảng 1% số instance) và trông giống xe máy. Đây là ví dụ cụ thể cho câu hỏi của cô về phân phối lớp bị lệch.
- **Cột background:** trong các box mà model báo nhưng không khớp nhãn nào (false positive), 73% là motorbike. Giả thuyết là phần lớn trong số đó là xe máy ở xa mà SoICT không gán nhãn, tức lỗi do nhãn thiếu, không hẳn do model. Cần xem ảnh để xác nhận.

## 3. Chạy thử trên video cổng trường (định tính, không có nhãn)

So sánh exp01 với model COCO chưa fine-tune trên **video 3** (3 phút, giờ tan học, rất đông), cùng ByteTrack, conf 0.25, stride 2. Script: [`scripts/compare_tracks.py`](../scripts/compare_tracks.py). Bảng đầy đủ ở [`figures/exp01_vs_coco_v3/summary.md`](figures/exp01_vs_coco_v3/summary.md).

| Lớp | exp01: box/frame | COCO: box/frame | exp01: % track ngắn (<10 frame) | COCO: % track ngắn | exp01: độ dài track trung vị | COCO: độ dài track trung vị |
|---|---|---|---|---|---|---|
| motorbike | **17.97** | 8.76 | **37%** | 52% | **18** | 9 |
| car | **0.01** | 2.12 | – | 48% | – | 11 |
| bicycle | 0.04 | 0.10 | – | – | – | – |
| person | (không có lớp) | 11.22 | – | 40% | – | 14 |

Hình so sánh trên cùng một frame (trên: exp01, dưới: COCO): [`frame_1800`](figures/exp01_vs_coco_v3/frame_1800.jpg), [`frame_5400`](figures/exp01_vs_coco_v3/frame_5400.jpg), [`frame_9600`](figures/exp01_vs_coco_v3/frame_9600.jpg). Video 1: [`frame_900`](figures/exp01_v1/frame_900.jpg).

**exp01 tốt hơn COCO ở các điểm sau:**
- Phát hiện **gấp khoảng 2 lần số xe máy** trong cụm xe đông. Track dài hơn (trung vị 18 so với 9 frame) và ít track vụn hơn.
- Box xe máy **bao luôn người lái**, đúng quy ước của nhóm, nên không bị đếm thành hai đối tượng (người và xe) như COCO.
- Không bắt xe máy đang đỗ bên trái nhà bảo vệ. Với bài toán đếm lượt qua cổng, đây là điểm có lợi.

**exp01 sai, theo nhóm lỗi** (chất liệu cho error analysis):
1. **Người đi bộ bị nhận là motorbike, thậm chí là bicycle.** Thấy rõ ở video 1 frame 898 (một người đi bộ bị gán motorbike, trong khi người đang lái xe gần đó lại bị bỏ sót) và video 3 frame 9600 (các học sinh đi bộ bên trái đều bị gán motorbike). Nguyên nhân là **bộ lớp không có `person`**. Trong dữ liệu train, gần như mọi "hình người" đều đang ngồi trên xe máy, nên model học rằng có hình người tức là có motorbike. Đây là bằng chứng trực tiếp cho câu hỏi "xóa một lớp nhãn thì ảnh hưởng thế nào".
2. **Gần như không phát hiện ô tô** (0.01 box/frame, trong khi COCO là 2.12). Ô tô ở cảnh này nằm ở xa, ngoài đường, góc nhìn ngang. Dữ liệu train là camera giao thông nhìn từ trên cao xuống, nên đây là **domain gap** về góc nhìn và kích thước.
3. **Vẫn bỏ sót nhiều xe trong cụm dày đặc.** Ở frame 1800 có khoảng 25 xe nhưng exp01 chỉ bắt được 10. Các xe bị che khuất nặng, hoặc nằm dưới mái che bên phải, đều bị sót. Đây là nhóm lỗi **che khuất (occlusion)**.
4. Một số box chỉ bao phần thân trên của người lái thay vì cả xe, do bị che khuất và do góc nhìn chéo.

## 4. Kết luận

- Fine-tune trên dữ liệu công khai **có giúp ích cho lớp xe máy** trên cảnh cổng trường. Lớp này chiếm số đông nên đây là điểm quan trọng nhất cho bài toán đếm.
- mAP val 0.87 **không phản ánh** chất lượng trên cảnh cổng trường. Có ba vấn đề hệ thống mà thêm dữ liệu công khai không giải quyết được: không có `person`, mất `car`, sót nhiều xe khi bị che khuất.
- Để có con số mAP thật và để sửa các lỗi trên, cần **frame cổng trường có nhãn**: dùng làm tập test, và một phần đưa vào tập train. Cũng cần **thêm lớp `person`**.

## 5. Ghi chú kỹ thuật

- Video output (`*_track.mp4`) rất nặng: khoảng 800 MB cho 3 phút ở độ rộng 1280. Cần giảm độ rộng hoặc chỉ xuất video cho các đoạn demo, để tránh hết quota Drive 15 GB.
- Không đánh giá được tracking hay counting vì chưa có ground truth (chưa đếm tay).
