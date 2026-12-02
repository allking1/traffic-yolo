# Dataset thử `public_v0`: thành phần và cách xây dựng

Ghi lại ngày 02/12/2026, làm tư liệu cho báo cáo. Script tạo dataset là [`scripts/build_public_dataset.py`](../scripts/build_public_dataset.py). Thống kê dạng máy đọc nằm ở [`public_v0_summary.json`](public_v0_summary.json). Danh sách từng ảnh (file gốc, nhóm, split) nằm trong `manifest.csv`, đóng gói trong zip trên Drive: `DL-traffic/datasets/public_v0.zip`, dung lượng 0,64 GB.

## 1. Dùng cả hai dataset, nhưng không dùng hết

| | Intersection Traffic (Roboflow) | SoICT-24 |
|---|---|---|
| Có sẵn | 20 339 file ảnh (train 18 777 + valid 787 + test 775) | Thư mục `train_20241023`: 6 892 ảnh ngày + 4 629 file ảnh đêm |
| Số frame gốc sau khi khử trùng lặp | 7 398 | 6 892 ảnh ngày + 2 322 ảnh đêm = 9 214 |
| **Lấy vào public_v0** | **7 398, tức toàn bộ frame gốc** | **4 613, tức 1/2 số frame** (lấy frame có số thứ tự chẵn) |
| Phần không dùng | Các bản augment trùng lặp (khoảng 13k file) | `train_old_20241016`: trùng hoàn toàn với `train_20241023`. `public test`: không có nhãn. Frame có số thứ tự lẻ. |
| Số box | 153 398 | 56 872 |

**Tổng cộng:** 12 011 ảnh, gồm 10 685 ảnh train và 1 326 ảnh val.

## 2. Các bước xử lý và lý do

1. **Khử trùng lặp.** Roboflow lưu nhiều bản augment của cùng một frame, đặt tên theo dạng `<tên gốc>_jpg.rf.<hash>.jpg`. Mỗi frame gốc chỉ giữ một bản. Với IT, ưu tiên bản lấy từ valid/test vì các bản này không bị augment.
   - Hệ quả: 5 838 trên 7 398 ảnh IT (79%) vẫn là **ảnh mosaic 4 ô** do Roboflow tạo sẵn, vì trong tập train không có bản gốc nào chưa augment.
2. **Lấy mẫu thưa SoICT** (`--soict-step 2`). Các frame liền nhau của camera giao thông gần như giống hệt nhau. Giữ hết chỉ làm tăng thời gian train mà gần như không thêm thông tin, trong khi quota Colab Free có hạn.
3. **Ánh xạ lớp sang 4 lớp phương tiện.** Cấu hình nằm ở [`configs/classmap/vehicles_v0.yaml`](../configs/classmap/vehicles_v0.yaml).
   - IT: bicycle → bicycle, bus → large_vehicle, car → car, motorcycle → motorbike.
   - SoICT: các id 0 đến 3 là ảnh ngày, 4 đến 7 là ảnh đêm. Ánh xạ: motorbike → motorbike, car → car, coach/van 16 chỗ → large_vehicle, truck/container → large_vehicle.
   - Nghĩa của các id SoICT đã được xác minh bằng cách vẽ box lên ảnh (`scripts/viz_labels.py`).
   - **Chưa có lớp `person`**, vì cả hai dataset đều không gán nhãn người.
4. **Kiểm tra nhãn.**
   - Bỏ 8 box suy biến (w hoặc h gần 0).
   - Cắt 2 box tràn ra ngoài ảnh về trong khung.
   - Phát hiện 1 ảnh không có file nhãn và 2 ảnh có file nhãn rỗng.
5. **Chia train/val theo nhóm, không chia theo frame.** Frame liền kề nằm ở cả hai tập sẽ gây rò rỉ dữ liệu và làm mAP cao ảo.
   - IT: mỗi nhóm là một đoạn video (tên nút giao cộng giờ quay). Có 128 nhóm, giữ 15 nhóm làm val.
   - SoICT: mỗi nhóm là một camera. Có 10 camera, giữ `cam_07` làm val.
   - Vì vậy không dùng lại cách chia train/valid/test gốc của Roboflow, vốn chia ngẫu nhiên theo frame và bị rò rỉ.

## 3. Phân bố instance (train / val)

| Lớp | Train | Val |
|---|---|---|
| motorbike | 130 447 | 18 029 |
| car | 43 151 | 5 305 |
| large_vehicle | 10 240 | 1 523 |
| bicycle | **1 360** | 215 |

Phân bố lệch mạnh về xe máy. Lớp `bicycle` rất hiếm, trong khi cổng trường có thể có nhiều xe đạp. Đây là chất liệu cho câu hỏi của cô: "thiết kế tập nhãn khi thực tế bị lệch phân phối".

## 4. Hạn chế đã biết (đưa vào phần error analysis / thảo luận)

- **Domain gap:** cả hai dataset đều là camera giao thông nhìn xa và cao. Video cổng trường gần hơn, nhìn chéo, và đông người đi bộ.
- **Tập val không phải cảnh cổng trường.** Tập val chỉ dùng để theo dõi quá trình train và dừng sớm, không dùng để kết luận về chất lượng trên cảnh cổng.
- **Val không có ảnh đêm**, vì camera được giữ lại (`cam_07`) là camera ban ngày.
- **IT được chia theo đoạn video, không theo nút giao.** Nhóm được suy ra từ tên file bằng cách bỏ số thứ tự frame ở cuối. Ví dụ `Dai-Co-Viet-Giai-Phong_7h30-1-9-22_0017` thuộc nhóm `Dai-Co-Viet-Giai-Phong_7h30-1-9-22`. Hệ quả là cùng một nút giao nhưng quay ở ngày hoặc giờ khác có thể nằm ở cả train lẫn val. Vì vậy val của IT đo khả năng tổng quát qua thời gian, chưa đo được khả năng tổng quát sang địa điểm mới, nên mAP val có phần lạc quan. Một số đoạn video còn không có tên địa điểm (ví dụ `12h_10_9_22`), nên không thể chia theo nút giao cho những đoạn này.
- **Ảnh mosaic của IT có thể chứa ô lấy từ frame thuộc nhóm val**, vì Roboflow ghép các ô một cách ngẫu nhiên. Đây là nguồn rò rỉ còn sót lại mà không loại bỏ được.
- **public_v0 chỉ có train và val, không có test.** Tập test của dự án sẽ là frame cổng trường.
- **SoICT có nhãn thiếu.** Xe ở xa không được gán nhãn. Có ít nhất một ảnh đêm sót nhãn xe tải lớn ở tiền cảnh. Nhãn thiếu biến thành mẫu âm và dạy model bỏ sót.
- **Quy ước người lái:** box xe máy ở cả hai dataset đều bao luôn người lái. Nhóm giữ nguyên quy ước này vì đây là cách đơn giản nhất.
