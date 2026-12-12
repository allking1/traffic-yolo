# Tư liệu làm slide: Hệ thống nhận diện người và phương tiện di chuyển (Nhóm 4, IT4653)

Thư mục này gom đủ những gì cần để dựng slide thuyết trình: dàn ý từng slide, số liệu đã kiểm tra và hình minh họa. Mọi số liệu lấy từ báo cáo ([`report/BaoCao_Nhom4.pdf`](../report/BaoCao_Nhom4.pdf), nguồn LaTeX ở [`report/`](../report/)); số mục và số bảng ghi trong ngoặc là vị trí tương ứng trong báo cáo.

- `figures/`: 19 hình độ phân giải cao (PNG/JPG). Tên file theo số hình trong báo cáo.
- `data/`: số liệu gốc dạng máy đọc: `traffic_180s.csv` (lưu lượng, mật độ 16 video), `gate_v2_test_full320.json` (kết quả chấm trên 320 ảnh test), `gate_v2_stats.md` (thống kê bộ dữ liệu).

## Danh sách hình

| File | Nội dung | Dùng ở slide |
|---|---|---|
| `fig3_1_yolov8_arch.png` | Sơ đồ kiến trúc YOLOv8 (backbone, neck, head) | 6 |
| `fig4_1_scenes.jpg` | Bốn góc quay (D3, D3 góc cao, D7, C8), đã tô đen ngoài ROI | 3 |
| `fig4_2_camera_drift.jpg` | Camera trôi làm ROI lệch khỏi cổng | 5 |
| `fig4_3_labels.jpg` | Nhãn theo quy ước COCO ở v9 và v11 | 4 |
| `fig4_4_val_curves.png` | mAP50-95 trên val theo epoch, exp02--exp05 | 9 |
| `fig4_5_recall_by_size.png` | Recall theo chiều cao hộp | 13 |
| `fig4_6_ap_by_scene.png` | AP theo bối cảnh của B0, exp02, exp06, exp07 | 12 |
| `fig4_7_confusion.png` | Confusion matrix | 13 |
| `fig4_8_fp_static.jpg` | Báo nhầm vật tĩnh (lá cọ) ở tầng hầm | 13 |
| `fig4_9_b0_vs_exp06.jpg` | B0 và exp06 trên cùng một khung hình đông | 8 |
| `fig4_10_v12_tracks.jpg` | Quỹ đạo track và vạch đếm trên v12 | 15 |
| `fig4_11_traffic.png` | Lưu lượng và mật độ 16 video theo giờ | 17 |
| `fig5_1_system_architecture.png` | Kiến trúc hệ thống phần mềm | 16 |
| `fig5_2_counting_logic.png` | Các điều kiện của một lượt qua vạch | 14 |
| `fig5_3_gui_draw.png`, `gui_tab_ve_vach_raw.png` | Giao diện: tab Vẽ vạch | 16 |
| `fig5_4_gui_flow.png`, `gui_tab_luu_luong_raw.png` | Giao diện: tab Lưu lượng đang chạy | 16 |
| `fig5_5_gui_tables.png` | Bảng số đếm, nhật ký lượt, biểu đồ cộng dồn | 16 |

## Dàn ý slide (19 slide)

### 1. Tiêu đề
- Hệ thống nhận diện người và phương tiện di chuyển qua cổng trường.
- Nhóm 4, IT4653 Học sâu và ứng dụng, GVHD PGS. TS. Nguyễn Thị Kim Anh, Trường CNTT&TT, ĐH Bách khoa Hà Nội.
- Thành viên: Đặng Nguyễn Đức Huy (quản lý dự án), Hồ Sỹ Toàn, Lê Quang Phúc, Nguyễn Nhật Minh.

### 2. Bài toán và mục đích (Mục 1.1--1.3)
- Đếm người, xe máy, xe đạp qua cổng D3 theo hai chiều vào, ra, từ video quay cố định trên cao.
- Mục đích: cổng đông lúc nào, đông đến mức ùn hay vẫn thông, thành phần phương tiện ra sao.
- Pipeline: video → tô đen ngoài ROI + bù rung → YOLOv8s fine-tune → ByteTrack → bộ đếm qua vạch tự viết → thống kê theo phút, giao diện web.
- Khó: nhìn chéo từ trên cao, vật ở xa rất nhỏ, xe máy che nhau giờ cao điểm, phải tách người lái khỏi người đi bộ.

### 3. Dữ liệu tự thu thập (Mục 4.1, Bảng 4.1, 4.4, Hình 4.1)
- 16 video, 3 bối cảnh: D3 cổng trường (triển khai), D7 lối giữ xe, C8 tầng hầm; 29/09 đến 10/12/2026, sáng, trưa, chiều, tối. Mọi video 1920×1080.
- 1.175 ảnh có nhãn: 36.941 person, 14.504 motorbike, 955 bicycle.
- Chia theo video, không theo khung hình: train 700 / val 155 / test 320 ảnh. v10 (quay liền trước v9 test) đặt ở val làm vùng đệm.
- Test có hai bối cảnh chưa từng train: D3 góc cao (v12) và tầng hầm (v13, v14).

### 4. Gán nhãn (Mục 4.1.3, Hình 4.2)
- Roboflow, ba lớp theo quy ước COCO: người lái có hộp person riêng, hộp xe chỉ bao chiếc xe.
- Nhãn khởi đầu do YOLO11x COCO gán sẵn (1280 + 1920 px), sau đó nhóm tự tay chỉnh sửa và kiểm tra toàn bộ 1.175 ảnh.
- Không gán ô tô, xe lớn: 300 khung hình đầu có 0 ô tô và 1 xe lớn trong ROI.
- Lệch lớp nặng: bicycle chỉ 0,6% số hộp ở gate_v1, nên luôn báo thêm mAP person + motorbike (PM).

### 5. Xử lý ảnh đầu vào (Mục 4.1.4, Bảng 4.3, Hình 4.3)
- Tô đen ngoài ROI ở cả gán nhãn, train và suy luận: bỏ xe chạy ngang ngoài đường, xe đỗ.
- Camera trôi tới khoảng 155--185 px trong một video. Bù rung bằng ORB + homography (RANSAC).
- Hiệu quả trên v1--v4: 100% khung hình ghép được; lệch nền giảm khoảng 60% (ví dụ v1 32,9 → 12,3; v4 53,3 → 21,7). Sáu video ngày 07/12: 147/147 khung hình ghép được.
- Chọn khung hình gán nhãn: train lấy 70% theo độ đông; val/test rải đều, cách nhau tối thiểu 4 giây.

### 6. Kiến trúc YOLOv8 (Mục 3.2.1, Hình 3.1)
- Backbone (Conv + C2f + SPPF) → neck FPN + PAN → ba head tách nhánh, anchor-free.
- Ở imgsz 960: 3 lưới 120/60/30 = 18.900 vị trí (ở 640 là 8.400).
- Điểm lớp sigmoid độc lập; mỗi cạnh hộp là phân phối 16 bin (DFL).
- Gán mẫu TAL: t = s^0,5 · u^6, top-10 vị trí mỗi vật. Loss = 7,5·CIoU + 0,5·BCE + 1,5·DFL. Hậu xử lý NMS.
- YOLO26: thêm head một-đối-một nên không cần NMS, bỏ DFL, thêm C2PSA.

### 7. Thiết lập thí nghiệm (Mục 4.2, Bảng 4.6)
- Mỗi thí nghiệm chỉ đổi một yếu tố so với mốc exp02. Khối train ghim chung: 200 epoch, patience 50, AdamW lr0 0,001429, batch 16, imgsz 960, seed 0.
- B0 (COCO, không train), exp01 (dữ liệu công khai), exp02--05 (ma trận kiến trúc × khởi tạo), exp06--07 (thêm/thay dữ liệu D7).
- Train trên Kaggle T4; ngưỡng conf chọn theo F1 trên val, không bao giờ trên test; bootstrap theo cặp để có khoảng tin cậy 95%.

### 8. Domain gap và fine-tune (Mục 4.3.1--4.3.2, Bảng 4.7, 4.8, 4.9, Hình 4.5)
- exp01: mAP50 0,871 trên dữ liệu công khai nhưng nhận người đi bộ thành xe máy ở cổng.
- Test cổng (120 ảnh), mAP50-95: B0 YOLOv8s 0,333 → exp02 0,544 (+0,211, CI [0,182; 0,242]).
- Phần tăng nằm ở cảnh tối, đông: v10 B0 0,246 → exp02 0,446; v5 sáng thưa B0 đã 0,663.
- Ảnh v9 đông: B0 bắt 27/54 người, exp06 bắt 51/54.

### 9. Pretrained hay train từ đầu (Bảng 4.7, Hình 4.4)
- COCO hơn khởi tạo ngẫu nhiên +0,10 đến +0,12 mAP50-95.
- Mất nhiều nhất ở lớp hiếm: AP50 bicycle 0,594 → 0,323 khi bỏ trọng số COCO.
- Hội tụ nhanh hơn khoảng 5 lần (epoch tốt nhất 38--76 so với 164--172).

### 10. YOLOv8s và YOLO26s (Mục 4.3.3, Bảng 4.10)
- Gần như hòa ở person + motorbike: chênh 0,006 mAP50-95.
- YOLO26s ít hơn 20% FLOPs nhưng chậm hơn 17--27% trên T4 (14,7--16,8 so với 12,6--13,2 ms/ảnh); train chậm hơn khoảng 50%.
- Ưu điểm của YOLO26: không cần NMS, hội tụ nhanh gấp đôi. Chọn YOLOv8s vì nhanh hơn.

### 11. So sánh ngoài họ YOLO (Mục 4.3.4, Bảng 4.14, 4.15)
- Toàn bộ test 320 ảnh, mAP50-95: R-CNN 0,042; Fast R-CNN 0,083; Faster R-CNN 0,249--0,273; B0 YOLOv8s 0,381; YOLOv8m zero-shot 0,474; exp02 0,518; **exp06 0,560**; RF-DETR Large 0,599.
- RF-DETR cao nhất nhưng lớn gấp ba (33,9 M tham số), có v10 trong train, công cụ chấm khác, chưa đo tốc độ.
- Trong họ R-CNN, bước nhảy lớn nhất là thay Selective Search bằng RPN; thời gian 3,40 s → 0,069 s mỗi ảnh.

### 12. Tổng quát hóa sang bối cảnh mới (Mục 4.3.5, Bảng 4.18, 4.19, Hình 4.6)
- exp02 chỉ train ở cổng: không rớt khi đổi góc máy (v12 0,654), nhưng mất lợi thế ở lối giữ xe; tầng hầm kém cả COCO gốc.
- exp06 (thêm 220 ảnh D7) so với exp02: tầng hầm +0,061, cổng góc cao +0,010, cổng +0,011 (mAP50-95 PM).
- Cơ chế: giảm báo nhầm trên nền lạ (person ở v12: 800 → 346; tầng hầm: 338 → 73).
- exp07 (thay ảnh cổng bằng D7) mất khoảng 0,01 ở cổng: nên cộng thêm dữ liệu đa dạng, không thay thế.

### 13. Phân tích lỗi (Mục 4.4, Bảng 4.20, 4.22, Hình 4.7--4.9)
- Vật nhỏ: recall người dưới 32 px chỉ 0,64 (exp02), 0,13 (B0) → đặt vạch gần camera, thử imgsz 1280 hoặc SAHI.
- Cảnh đông ≥ 90 vật: recall exp02 0,92 → 0,80 → ByteTrack dùng hộp conf thấp để giữ track.
- Xe đạp nhận thành xe máy: 16/59 → thêm ảnh xe đạp (exp06: AP50 bicycle 0,397 → 0,529).
- Báo nhầm vật tĩnh lạ (lá cọ, chậu cây, cột đèn) → thêm ảnh nền đa dạng làm mẫu nền khó.

### 14. Bộ đếm qua vạch tự viết (Mục 5.3, Hình 5.2, Bảng 5.3)
- Điểm neo là tâm cạnh đáy hộp; khoảng cách có dấu tới đoạn vạch P1P2.
- Bốn điều kiện: qua hết dải trễ ±m; ở phía mới đủ c khung hình; đoạn di chuyển cắt đoạn vạch; track sống ít nhất k khung hình.
- Bỏ phiếu lớp theo tổng conf trên cả track; người có điểm neo nằm trong hộp xe hơn 50% khung hình là "người trên xe".
- Đếm theo lượt (quay đầu = 1 VÀO + 1 RA); bù rung đưa điểm neo về hệ tọa độ của vạch. 17 tình huống có kiểm thử riêng.

### 15. Kết quả đếm (Mục 4.5, Bảng 4.24, 4.25, Hình 4.10)
- Đếm theo khung hình (so với nhãn đã kiểm tra tay): mô hình fine-tune sai 8--11% với người, 13--16% với xe máy; B0 sai 35--49% và 32--35%.
- Vị trí vạch quan trọng hơn tham số: vạch chỗ xe đứng chờ cho xe máy RA từ 18 xuống 8 khi đổi m; vạch chỗ dòng xe đi đều cho 27--28 và chỉ 1 track quay đầu.
- Đối chiếu ObjectCounter của ultralytics: xe máy khớp tuyệt đối (28 RA, 1 VÀO); người lệch khoảng 10%.
- Chưa có ground truth số lượt qua vạch nên chưa có sai số đếm lượt.

### 16. Hệ thống và giao diện (Chương 5, Hình 5.1, 5.3--5.5, Bảng 4.26)
- Giao diện Gradio chạy cục bộ: chọn mô hình, video, vẽ vạch và ROI; tab Mật độ và tab Lưu lượng; tạm dừng, đổi tham số, chạy tiếp; xuất CSV.
- Thay được bộ phát hiện (Faster R-CNN, RF-DETR) mà giữ nguyên tracker và bộ đếm.
- Trên laptop Core Ultra 5 không GPU rời: OpenVINO trên GPU tích hợp giảm thời gian mô hình 137 → 32 ms; cả pipeline khoảng 11 fps (CPU khoảng 4 fps).
- 203 bài kiểm thử tự động.

### 17. Phân tích lưu lượng tại cổng D3 (Mục 4.7, Bảng 4.28, Hình 4.11)
- Sáng (07:57) gần như 100% lượt VÀO; ra về trưa (11:29) 93% RA; chiều 17:26--17:39 82--85% RA.
- Cao điểm 17:26--17:39: 77--99 xe và 187--206 người mỗi phút.
- Ghép lưu lượng với mật độ: v10 mật độ cao nhất (74,6 người/khung hình) mà lưu lượng thấp hơn v9, v7 → ùn; v7 99 xe/phút → đông nhưng thông.
- Xe máy chiếm gần như toàn bộ phương tiện ở cổng; xe đạp đáng kể ở lối giữ xe (khoảng 34 lượt/phút ở v11).

### 18. Trả lời câu hỏi của giảng viên (Mục 4.8, Bảng 4.29)
- Chọn khung hình quan trọng: có, 70% khung hình train theo độ đông; khi chạy dùng stride sao cho còn khoảng 10 khung hình/giây.
- Vật lúc đầu nhỏ, mờ: tracker giữ ID, bỏ phiếu lớp trên cả track, chỉ đếm track đủ k khung hình, imgsz 960.
- Lệch phân phối: thống kê theo instance, báo thêm mAP PM, chia theo video, thêm dữ liệu theo kiểu cộng thêm (exp06 so với exp07).
- Thêm/xóa lớp: thiếu person (exp01) làm người bị nhận thành xe máy; bỏ car vì không có mẫu; bicycle hiếm nên AP dao động.

### 19. Kết luận và hướng phát triển (Chương 6)
- Hệ thống: exp06 (YOLOv8s fine-tune, mAP50 0,775, mAP50-95 0,560 trên 320 ảnh) + ByteTrack + bộ đếm tự viết, khoảng 11 fps trên laptop.
- Hạn chế: chưa có ground truth số lượt; mỗi cấu hình một seed; tầng hầm ít dữ liệu; RF-DETR chưa đo tốc độ.
- Hướng tiếp: đếm tay lượt ở các video đông (v3, v7, v9, v10, v12); so sánh tracker (BoT-SORT, OC-SORT, StrongSORT) trên cùng bộ hộp; imgsz 1280 hoặc SAHI; luồng camera trực tiếp.
