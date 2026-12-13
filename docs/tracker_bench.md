# Benchmark tracker trên cùng bộ box phát hiện (exp06)

Sinh bởi `scripts/tracker_bench.py`. Mọi tracker nhận đúng cùng box (cache một lần chạy exp06), cùng ngưỡng (track_high = new_track = 0,467; track_low = 0,1; track_buffer = 60; ReID tắt), đếm bằng cùng bộ đếm và cùng vạch. Đếm tay theo `exports/handcount/HUONG_DAN_DEM_TAY.md`.

## v12 (cổng góc cao, đông), 30 giây đầu

450 frame xử lý; detect 36.5 ms/frame.

Đếm tay (VÀO / RA): Toan: xe máy 1/32, đi bộ 5/12, xe đạp 0/0

| Tracker | Xe máy VÀO/RA | Đi bộ VÀO/RA | Xe đạp VÀO/RA | Sai số đếm | Track quay đầu | Số track | Track ngắn | ms/frame |
|---|---|---|---|---|---|---|---|---|
| ByteTrack | 3/28 | 6/15 | 0/0 | 20.0% (10/50) | 3 | 846 | 11% | 16.1 |
| BoT-SORT (GMC) | 3/28 | 5/16 | 0/0 | 20.0% (10/50) | 3 | 806 | 9% | 38.5 |
| OC-SORT | 1/32 | 8/16 | 0/0 | 14.0% (7/50) | 3 | 718 | 13% | 33.1 |
| FastTrack | 2/30 | 8/16 | 0/0 | 20.0% (10/50) | 5 | 815 | 10% | 19.7 |
| TrackTrack | 2/28 | 8/15 | 0/0 | 22.0% (11/50) | 0 | 975 | 13% | 54.5 |
| **Đếm tay** | 1/32 | 5/12 | 0/0 | | | | | |

## v1 (cổng, sáng, thưa), 60 giây đầu

600 frame xử lý; detect 35.0 ms/frame.

Đếm tay (VÀO / RA): Toan: xe máy 33/0, đi bộ 22/1, xe đạp 1/0

| Tracker | Xe máy VÀO/RA | Đi bộ VÀO/RA | Xe đạp VÀO/RA | Sai số đếm | Track quay đầu | Số track | Track ngắn | ms/frame |
|---|---|---|---|---|---|---|---|---|
| ByteTrack | 34/0 | 22/1 | 0/0 | 3.5% (2/57) | 0 | 211 | 36% | 3.6 |
| BoT-SORT (GMC) | 33/0 | 26/2 | 0/0 | 10.5% (6/57) | 0 | 212 | 39% | 18.4 |
| OC-SORT | 31/0 | 29/1 | 0/0 | 17.5% (10/57) | 0 | 182 | 27% | 8.9 |
| FastTrack | 33/0 | 23/1 | 0/0 | 3.5% (2/57) | 1 | 221 | 38% | 5.0 |
| TrackTrack | 32/0 | 21/1 | 0/0 | 5.3% (3/57) | 0 | 206 | 36% | 28.2 |
| **Đếm tay** | 33/0 | 22/1 | 1/0 | | | | | |

Ghi chú:
- Sai số đếm = Σ|máy − tay| / Σ tay trên các ô (xe máy, đi bộ, xe đạp) × (VÀO, RA). Người trên xe không đếm tay riêng nên không tính.
- Track ngắn: track sống ít hơn k bước (không bao giờ được đếm). ms/frame: chỉ phần cập nhật tracker (GMC của BoT-SORT/TrackTrack tính trong đó).
- TrackTrack chạy không có `dets_del` (box bị NMS loại) vì cache chỉ giữ box sau NMS.
- Ground truth v12: một người đếm tay (Toan) trên vạch "trong sân".
- Ground truth v1: đếm tay (Toan) cộng 26 lượt ở đầu P1 (sát tường nhà bảo vệ, 25 xe máy + 1 xe đạp VÀO) được rà bằng cặp ảnh trước/sau qua vạch, ghi riêng ở handcount_v1_Toan_rasoat.csv. Người đếm đã bỏ các xe cắt sát đầu mút vì không chắc trong hay ngoài vạch; vạch benchmark được nối P1 vào chân tường (LINE_OVERRIDE) nên không còn khe đi vòng. Chỉ rà các lượt mà ít nhất một tracker đếm, nên lượt mà mọi tracker cùng bỏ sót ở đoạn này không được tìm: sai số v1 có thể lạc quan. Người đi bộ giữ nguyên số đếm tay (không bổ sung).
- Mẫu nhỏ (50 và 57 lượt): chênh 2–4 lượt giữa các tracker chưa phải khác biệt chắc chắn.
- Tái lập Bảng 4.25 của báo cáo (v12, vạch trong sân, m 11, c 2, ByteTrack): xe máy RA 28 khớp; VÀO 3 (báo cáo: 1) và 3 track quay đầu (báo cáo: 1). Lần chạy gốc không lưu run_config, tọa độ vạch ở đây là (1050, 330)–(1150, 1000) lấy theo docs/demo_guide.md nên có thể lệch vài pixel; bù rung tính lại H mỗi 10 frame xử lý.
