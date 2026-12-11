# Cấu hình đếm gợi ý cho từng video

Tạo tự động bởi `scripts/tune_line.py` (chạy lại sẽ ghi đè file này). Giao diện đọc kết quả từ `configs/count_presets.yaml`: chọn video có ★ là có sẵn vạch, ROI, k, c, m dưới đây.

## Cách chọn (chưa có đếm tay)

1. **Quỹ đạo:** track 180 giây đầu mỗi video (model exp06, imgsz 960, ~10 frame xử lý/giây, bù rung, ROI khai báo sẵn), lưu điểm chân của mọi track về hệ tọa độ frame vẽ.
2. **Ứng viên vạch:** mỗi video có một *vạch mồi* đặt tay ngang lối đi chính (ngay trong ngưỡng cổng, từ trụ trái qua trụ phải tới cổng nhỏ; ngang lối giữ xe; ngang miệng dốc hầm). Ứng viên = vạch mồi dời song song 0 / ±4 / ±8% chiều cao ảnh × xoay 0 / ±5 / ±10° (25 vạch), cắt theo ROI. Vùng tìm cố ý hẹp: lần thử với vùng rộng (±12%, ±15°) cho vạch xiên vào giữa sân, đếm cả người đi ngang chứ không còn là lượt qua cổng. Phía VÀO theo hướng khai báo của cảnh.
3. **Điểm của vạch** = *lượt sạch* nhỏ nhất qua 3 bề rộng dải trễ (m = 0,6 / 1 / 1,5% chiều cao), với *lượt sạch* = số lượt − 2 × track quay đầu − 0,5 × track đứt gần vạch. Track quay đầu ở cổng gần như luôn là box rung hoặc người đứng chờ trên vạch; track đứt gần vạch là chỗ tracker mất dấu (che khuất). Lấy giá trị nhỏ nhất qua 3 m để loại vạch mà số đếm phụ thuộc nhiều vào m.
4. **c, m:** quét c ∈ {0,2; 0,3; 0,5} s × m ∈ {0,5…3}% chiều cao. Điểm mỗi ô = trung bình lượt sạch của ô và các ô lân cận (tránh đỉnh nhọn); trong các ô kém ô tốt nhất không quá 3%, chọn ô có c, m **lớn nhất** (chống rung tốt nhất). Không thử c = 0,1 s vì ở ~10 frame/giây đó là 1 frame, tức bỏ hẳn bước xác nhận: lần thử đầu cho thấy c = 1 frame tăng số lượt nhưng số track quay đầu cũng tăng gần gấp đôi ở video đông.
5. **k:** k lớn nhất (lọc box chớp nháy mạnh nhất) mà vẫn giữ ≥ 98% số lượt so với k = 0,2 s.

k, c ghi theo **giây**; giao diện đổi ra số frame theo fps của video và stride đang dùng (ví dụ k = 0,5 s là 5 frame ở 10 frame xử lý/giây, 15 frame ở 30 frame/giây).

**Giới hạn:** đây là tiêu chí thay thế, không phải sai số thật. Khi nhóm đếm tay (bước I), chấm lại các vạch và tham số này bằng sai số đếm (`scripts/count_video.py --from-tracks`).

## Kết quả

| Video | Cảnh | Vạch (P1 → P2, frame vẽ) | k | c | m | Lượt (VÀO/RA) | Quay đầu | Đứt gần vạch | Lệch khi đổi m | So với mặc định (k 0,5 s, c 0,2 s, m 1%) |
|---|---|---|---|---|---|---|---|---|---|---|
| video 1.mp4 | D3 cổng | (685, 272) → (1323, 557), frame 150 | 1.5 s | 0.3 s | 5 px (0.5%) | 79 (79/0) | 0 | 35 | 7 | 76 lượt, 0 quay đầu |
| video 2.mp4 | D3 cổng | (683, 343) → (1301, 584), frame 150 | 0.8 s | 0.2 s | 5 px (0.5%) | 311 (229/82) | 28 | 237 | 49 | 275 lượt, 21 quay đầu |
| video 3.MOV | D3 cổng | (663, 521) → (1318, 789), frame 300 | 1 s | 0.2 s | 5 px (0.5%) | 635 (271/364) | 59 | 392 | 100 | 563 lượt, 46 quay đầu |
| video 4.MOV | D3 cổng | (652, 470) → (1334, 694), frame 300 | 1.5 s | 0.2 s | 11 px (1%) | 155 (85/70) | 4 | 65 | 9 | 155 lượt, 4 quay đầu |
| video 5.MOV | D3 cổng | (636, 429) → (1290, 704), frame 300 | 0.8 s | 0.2 s | 11 px (1%) | 195 (141/54) | 5 | 130 | 11 | 196 lượt, 5 quay đầu |
| video 6.MOV | D3 cổng | (572, 713) → (1274, 875), frame 300 | 1 s | 0.2 s | 8 px (0.75%) | 474 (33/441) | 22 | 180 | 36 | 469 lượt, 22 quay đầu |
| video 7.MOV | D3 cổng | (612, 296) → (1300, 615), frame 300 | 1 s | 0.2 s | 5 px (0.5%) | 871 (154/717) | 57 | 490 | 130 | 787 lượt, 42 quay đầu |
| video 8.MOV | D3 cổng | (512, 434) → (1199, 724), frame 300 | 1 s | 0.2 s | 8 px (0.75%) | 417 (107/310) | 12 | 188 | 26 | 413 lượt, 12 quay đầu |
| video 9.MOV | D3 cổng | (572, 443) → (1259, 749), frame 300 | 1 s | 0.2 s | 8 px (0.75%) | 880 (128/752) | 72 | 490 | 151 | 840 lượt, 59 quay đầu |
| video 10.MOV | D3 cổng | (590, 504) → (1286, 744), frame 300 | 1 s | 0.2 s | 8 px (0.75%) | 794 (119/675) | 60 | 472 | 105 | 778 lượt, 57 quay đầu |
| video 11.MOV | D7 lối giữ xe | (628, 594) → (1919, 594), frame 300 | 2 s | 0.2 s | 5 px (0.5%) | 560 (180/380) | 41 | 76 | 100 | 504 lượt, 33 quay đầu |
| video 12.mp4 | D3 góc cao | (775, 282) → (1559, 532), frame 150 | 1.5 s | 0.2 s | 8 px (0.75%) | 749 (306/443) | 47 | 356 | 91 | 743 lượt, 45 quay đầu |
| video 13.MOV | C8 tầng hầm | (1155, 512) → (435, 593), frame 300 | 2 s | 0.3 s | 5 px (0.5%) | 65 (41/24) | 5 | 11 | 11 | 66 lượt, 8 quay đầu |
| video 14.MOV | C8 tầng hầm | (1179, 527) → (503, 664), frame 300 | 2 s | 0.5 s | 32 px (3%) | 61 (39/22) | 3 | 4 | 3 | 66 lượt, 5 quay đầu |
| video 15.MOV | D7 lối giữ xe | (538, 481) → (1919, 725), frame 300 | 1.5 s | 0.2 s | 11 px (1%) | 324 (53/271) | 17 | 39 | 30 | 326 lượt, 17 quay đầu |
| video 16.MOV | D7 lối giữ xe | (617, 488) → (1919, 718), frame 300 | 1 s | 0.2 s | 8 px (0.75%) | 472 (70/402) | 28 | 68 | 37 | 468 lượt, 26 quay đầu |

Cột: *Lượt* trong cửa sổ phân tích (≤ 180 s đầu); *Quay đầu* = số track có cả VÀO và RA; *Đứt gần vạch* = số đầu/cuối track nằm cách vạch < 4% chiều cao ảnh; *Lệch khi đổi m* = chênh lệch số lượt giữa m = 0,6% và 1,5%.

Hướng VÀO: D3 cổng: VÀO = từ đường phố đi vào trường (xuống phía dưới ảnh); D3 góc cao: VÀO = từ đường phố đi vào trường (xuống phía dưới ảnh); D7 lối giữ xe: VÀO = đi xuống phía dưới ảnh (về phía camera); vạch chỉ là gợi ý, đổi theo mục A7 Mẹo đặt vạch; C8 tầng hầm: VÀO = đi xuống tầng hầm (lên phía trên ảnh).

## Nhận xét

- 14/16 video chọn vạch ở **biên** vùng tìm (xoay ±10° hoặc dời ±8%): v1, v2, v3, v5, v6, v7, v8, v9, v10, v11, v12, v14, v15, v16. Theo tiêu chí lượt sạch, vạch tốt hơn có thể nằm ngoài vùng tìm, nhưng vùng tìm được giữ hẹp có chủ đích để vạch còn nằm ở ngưỡng lối đi (nới rộng thì vạch xiên vào giữa sân). Ở cổng, xoay dương nghĩa là đầu phải của vạch hạ xuống: vạch chạy chéo theo hướng dòng người rẽ trái ngay sau cổng.
- Video đông (v3, v7, v9, v10, v12: hàng xe chờ ở cổng) vẫn có 47–72 track quay đầu và số lượt đổi 91–151 khi m đổi từ 0,6% lên 1,5%: hàng xe đứng chờ ngay ở cổng nên **không có vị trí vạch nào ổn định hẳn**. Đây là chỗ cần đếm tay trước tiên ở bước I.
- Video thưa (v1, v4, v5, v13, v14) gần như không phụ thuộc tham số: số lượt theo gợi ý và theo mặc định chênh nhau 0–5.
