# Hướng dẫn đếm tay số lượt qua vạch

## 1. Đếm để làm gì

Nhóm cần **số lượt đúng** (ground truth) trên hai đoạn video ngắn, để so sánh 5 tracker
(ByteTrack, BoT-SORT, OC-SORT, FastTrack, TrackTrack) bằng **sai số đếm thật**.
Kết quả này lên slide 9 ("Benchmark tracker"). Hiện slide đó còn trống cột sai số.

## 2. Phân công

| Clip | Đoạn video | Số người đếm | Thời gian ước tính |
|---|---|---|---|
| `handcount_v12_0-30s_x0.5.mp4` | v12, 30 giây đầu, **đông** | **2 người, đếm độc lập** (không xem bài nhau) | 25–35 phút mỗi người |
| `handcount_v1_0-60s_x0.5.mp4` | v1, 60 giây đầu, thưa | 1 người | 15–20 phút |

Đếm v12 bằng hai người để đo độ lệch giữa hai người đếm: nếu máy lệch so với tay ít hơn mức hai người lệch nhau,
thì sai số của máy đã ở mức "người cũng chỉ đếm được đến thế".

## 3. Trong thư mục này có gì

| File | Dùng để |
|---|---|
| `dem_tay.html` | **Công cụ đếm (khuyên dùng).** Mở bằng Chrome hoặc Edge. |
| `handcount_v12_0-30s_x0.5.mp4`, `handcount_v1_0-60s_x0.5.mp4` | Hai clip cần đếm. Đã phát chậm sẵn 0,5×. Có vạch vàng, nhãn VÀO/RA, đồng hồ t. Không có hộp hay ID của mô hình, để người đếm không bị ảnh hưởng. |
| `handcount_v12_nguoi1.csv`, `handcount_v12_nguoi2.csv`, `handcount_v1_nguoi1.csv` | File trống, chỉ dùng nếu **ghi tay bằng Excel** (cách B). |
| `handcount_template.csv` | File mẫu trống (dự phòng). |
| `HUONG_DAN_DEM_TAY.md` | File này. |

Giữ **nguyên** các file trong cùng một thư mục; công cụ tự tìm video theo tên file.

## 4. Cách A: dùng công cụ `dem_tay.html` (khuyên dùng)

1. Giải nén cả thư mục, mở `dem_tay.html` bằng **Chrome** hoặc **Edge** (nhấp đúp, hoặc kéo thả vào trình duyệt).
2. Chọn **Clip** (v12 hoặc v1), nhập **Người đếm** (tên không dấu, ví dụ `Toan`).
   - Nếu video không hiện: bấm **Chọn tệp** ở góc trên và chọn đúng file `.mp4` của clip đó.
3. Bấm vào vùng trống của trang (để phím tắt hoạt động), rồi bấm **Space** để phát.
4. Mỗi khi một đối tượng **qua hẳn vạch**, bấm phím tương ứng:

   | | VÀO | RA |
   |---|---|---|
   | Xe máy | `Q` | `W` |
   | Người đi bộ | `A` | `S` |
   | Xe đạp | `Z` | `X` |

   Phím khác: `Space` phát/dừng; `←` / `→` lùi/tiến 2 giây; `Backspace` xóa lượt vừa ghi;
   `U` đánh dấu lượt kế tiếp là "không chắc". Đổi tốc độ 0,25×/0,5× ở ô **Tốc độ** khi cảnh quá đông.
5. Công cụ tự ghi thời điểm (giây của video gốc), lớp và chiều; bảng bên phải cộng dồn VÀO/RA từng lớp.
   Ghi nhầm thì bấm ✕ ở dòng đó. Dữ liệu **tự lưu trong trình duyệt**: lỡ tải lại trang cũng không mất
   (miễn là cùng clip và cùng tên người đếm).
6. Đếm xong bấm **Lưu file CSV**. File `handcount_<clip>_<tên>.csv` sẽ nằm trong thư mục **Tải về**.

## 5. Cách B: ghi tay bằng Excel

Dùng khi không mở được công cụ. Mở file `handcount_<clip>_nguoiN.csv` bằng Excel, mỗi lượt ghi **một dòng**:

| Cột | Giá trị hợp lệ | Ví dụ |
|---|---|---|
| `video` | `v12` hoặc `v1` | `v12` |
| `t_giay` | Giây đọc trên đồng hồ **t** của clip (sai ±0,5 s cũng được) | `3.4` |
| `lop` | `xe_may`, `nguoi_di_bo`, `xe_dap` | `xe_may` |
| `chieu` | `VAO` hoặc `RA` (không dấu) | `RA` |
| `nguoi_dem` | Tên không dấu | `Phuc` |
| `ghi_chu` | Để trống, hoặc `khong chac`, `dat xe` | |

Lưu lại **đúng định dạng CSV** (File → Save As → *CSV UTF-8*), đổi `nguoiN` trong tên file thành tên mình.

## 6. Quy tắc đếm

Các quy tắc này khớp với cách bộ đếm của nhóm hoạt động. Đếm khác quy tắc thì không so sánh được với máy.

1. **Một lượt** được tính khi **điểm chạm đất** đi **hết** sang phía bên kia vạch vàng (qua hẳn dải vàng mờ
   hai bên vạch). Với người đi bộ, điểm chạm đất là bàn chân; với xe, là phần mặt đất giữa hai bánh.
2. Chỉ tính khi đi qua **giữa hai đầu mút** của vạch. Đi vòng ra ngoài đầu mút thì không tính.
3. **Chiều:** đi về phía nhãn **VÀO** là VÀO, đi về phía nhãn **RA** là RA.
   Nhãn nằm ở hai bên vạch ngay trong clip; không suy theo "vào trường" hay "ra trường".
4. **Lớp:**
   - **Xe máy**: mỗi xe một lượt; **không** đếm riêng người lái, người ngồi sau.
   - **Xe đạp**: mỗi xe một lượt; không đếm riêng người đạp.
   - **Người đi bộ**: chỉ người đi bộ.
   - **Dắt xe máy**: ghi Xe máy, ghi chú `dat xe`; không đếm người dắt.
5. **Quay đầu** (qua vạch rồi quay lại): ghi **2 lượt**, một VÀO và một RA.
6. **Chạm vạch rồi lùi lại**, chưa sang hẳn phía bên kia: **không** tính.
7. **Phân vân** (bị che, không rõ là xe máy hay xe đạp...): vẫn ghi, đánh dấu **không chắc**.
8. Đối tượng **đã ở trên vạch** từ giây đầu clip: chỉ tính nếu sau đó nó đi hết sang một phía khác với phía nó bắt đầu.
   Đối tượng còn **đang trên vạch** khi clip hết: không tính.

## 7. Mẹo cho cảnh đông (v12)

- Xem **nhiều lượt, mỗi lượt chỉ đếm một lớp**: lượt 1 xe máy, lượt 2 người đi bộ, lượt 3 xe đạp.
  Trong công cụ, các lượt cộng dồn vào cùng một danh sách.
- Dùng tốc độ 0,5× hoặc 0,25×; dừng (`Space`) và lùi (`←`) khi có cụm xe qua cùng lúc.
- Nhìn vào **chỗ bánh xe chạm đất**, không nhìn đầu người lái (đầu đã qua vạch trong khi bánh xe chưa qua).

## 8. Kiểm tra trước khi gửi

- [ ] Tên file đúng dạng `handcount_v12_<tên>.csv` hoặc `handcount_v1_<tên>.csv`.
- [ ] Cột `video` đúng clip; cột `chieu` chỉ có `VAO`/`RA`; cột `lop` chỉ có `xe_may`/`nguoi_di_bo`/`xe_dap`.
- [ ] Mỗi người chỉ gửi **một** file cho mỗi clip (không vừa dùng công cụ vừa ghi Excel cho cùng clip).
- [ ] Hai người đếm v12 **không xem** kết quả của nhau trước khi gửi.

## 9. Gửi lại

Gửi các file CSV cho Bảo (Zalo/Drive). Bảo chép vào `exports/handcount/` rồi chạy:

```powershell
C:/Users/TOAN/miniconda3/envs/traffic-yolo/python.exe -X utf8 scripts/tracker_bench.py --stage report
```

Lệnh này đọc mọi file `handcount_*.csv`, tính sai số đếm của từng tracker và ghi ra `docs/tracker_bench.md`.
