# Hướng dẫn duyệt và sửa nhãn frame cổng trường

Tài liệu cho cả nhóm (cập nhật 06/12: **3 lớp, quy ước kiểu COCO**; 07/12: thêm frame video 5–10). Ảnh đã có nhãn tự
động trên Roboflow: việc của nhóm là **duyệt và sửa**, không vẽ từ đầu. Nhãn sửa xong là dữ liệu train (300 frame của
4 video cũ) và train/val/test từ video quay ngày 07/12. Mọi con số trong báo cáo dựa trên bộ nhãn này.
**Chính xác quan trọng hơn nhanh**, và với ảnh val/test thì phải duyệt kỹ 100%.

## 1. Ở đâu

| Thứ | Ở đâu |
|---|---|
| Project | Roboflow `hust-traffic-cnt1` (workspace của nhóm), loại Object Detection |
| Ảnh | Đã tô đen phần ngoài vùng cổng (ROI). Chỉ gán những gì còn nhìn thấy; vùng đen bỏ qua |
| Tên ảnh | `v3_f006356_t106-0s.jpg` = video 3, frame 6356, giây 106. Video 10 có tiền tố `v10_` (lọc `v1_` sẽ không lẫn) |
| Tập của ảnh | Tag trên Roboflow: `train-1207`, `val-1207`, `test-1207` (frame video 07/12). 300 frame cũ (`v1_`–`v4_`) đều là train |

**Video 07/12 thuộc tập nào** (để biết ảnh nào phải duyệt 100%):

| Tập | Video |
|---|---|
| train | v5 (phút 0–7), v7, v8 (tối) |
| val | v5 (phút 8–10), v10 (tối, rất đông) |
| test | v6 (trưa), v9 (chạng vạng, đông nhất) |

**Ảnh tối (v7–v10):** đèn xe làm lóa và tạo vệt sáng; vẫn gán theo hình dạng xe/người, không gán vệt đèn hay bóng.
Xe chỉ thấy cụm đèn trong bóng tối mà không nhận ra thân xe thì bỏ (giống quy tắc "chỉ thấy đèn hậu").

## 2. Ba lớp và quy ước (kiểu COCO)

| Lớp | Gán cho | Box bao |
|---|---|---|
| `person` | **Mọi người**: người đi bộ, người đứng yên, **người lái xe, người ngồi sau, người đạp xe** | Từ đỉnh đầu tới điểm thấp nhất nhìn thấy (chân, hoặc phần người bị xe che thì tới chỗ còn thấy). Không tính ô/dù |
| `bicycle` | Xe đạp, kể cả xe đạp điện dáng xe đạp (khung mảnh, bàn đạp) | **Chỉ chiếc xe** (bánh, khung, ghi đông), không bao người |
| `motorbike` | Xe máy, xe tay ga, xe máy điện; kể cả xe đang đỗ | **Chỉ chiếc xe** (hai bánh, thân, gương), không bao người |

**Một người đang lái xe máy = 2 box:** một `person` cho người, một `motorbike` cho xe. Hai box chồng lên nhau là bình thường.
Người ngồi sau cũng có box `person` riêng.

**Không gán:** ô tô, xe buýt, xe tải (đã bỏ khỏi bộ lớp vì gần như không đi qua cổng); người trên poster, bóng phản chiếu.

Vì sao chọn kiểu COCO: model gốc (pretrained COCO) và nhãn tự động của Roboflow đều theo kiểu này, nên ít phải sửa và
model học nhanh hơn với tập train nhỏ. Phân biệt người lái với người đi bộ làm ở bước đếm (theo track), không làm ở nhãn.

## 3. Quy tắc chung

1. **Gán đủ mọi đối tượng thuộc 3 lớp** trong vùng nhìn thấy, kể cả xe đỗ, người đứng yên, vật ở xa.
   Một vật bị sót sẽ dạy model rằng "chỗ này không có gì", tức là dạy model bỏ sót.
2. **Box sát mép vật:** bốn cạnh chạm điểm xa nhất của **phần nhìn thấy**. Không chừa khoảng trống thừa,
   không "đoán" phần bị che (không vẽ box tưởng tượng cả chiếc xe khi chỉ thấy nửa).
3. **Giữ hay bỏ một vật bị che** (bởi người, xe khác, cây, cột): **giữ nếu nhìn vào nhận ra chắc chắn nó thuộc lớp nào
   và thấy khoảng 1/3 vật trở lên**. Bỏ nếu chỉ còn một mẩu không tự nhận ra được lớp. Bảng ở mục 3a.
4. **Vật vắt qua mép vùng đen (ngoài ROI) hoặc mép ảnh:** box chỉ bao phần trong vùng thấy được, **không kéo vào vùng đen**.
   Giữ nếu khoảng **một nửa vật trở lên** nằm trong vùng thấy được; người thì phải thấy **đầu hoặc thân trên**
   (chỉ thấy chân thò xuống từ mép vùng đen thì bỏ).
5. **Vật quá nhỏ:** cao dưới khoảng 15 px (trên ảnh 1920x1080) thì bỏ.
6. **Mỗi vật một box riêng**, kể cả khi chồng nhau. Không gộp hai xe vào một box. Cụm quá dính không tách được từng
   chiếc thì vẽ những chiếc tách được, bỏ phần không tách được (không vẽ một box to bao cả cụm).
7. **Nhất quán giữa các frame liền nhau:** frame cách nhau khoảng 1 giây, cùng một chiếc xe đỗ hay người đứng yên xuất
   hiện ở nhiều frame. Đã gán ở frame này thì gán ở frame kia (và ngược lại). Nhãn lúc có lúc không trên cùng một vật
   là nhiễu nặng nhất.
8. **Không chắc** thì đừng đoán: ghi tên file và mô tả vào bảng chung, thống nhất cả nhóm rồi mới sửa.
   **Quan trọng hơn ngưỡng chính xác là cả nhóm làm giống nhau.**

### 3a. Giữ hay bỏ: các ca hay gặp ở cổng trường

| Thấy gì | Làm gì | Vì sao |
|---|---|---|
| Xe máy bị người lái che gần hết thân, nhưng thấy rõ bánh trước + đầu xe/gương | **Giữ**, box bao phần thấy | Nhận ra được là xe máy; ở cổng hầu hết xe đều bị che như vậy |
| Xe lộ khoảng nửa sau xe khác trong cụm đông | **Giữ** | Model phải học bắt xe bị che, nếu không sẽ sót khi đông |
| **Chỉ thấy một bánh xe**, đuôi xe, đèn hậu, một gương | **Bỏ** | Không tự nhận ra lớp (bánh xe đạp hay xe máy?), dễ gán lúc có lúc không |
| Xe đạp chỉ thấy bánh, không thấy khung/bàn đạp | **Bỏ** | Không phân biệt được với xe máy |
| Người lái chỉ thấy đầu + vai sau lưng người khác | **Giữ** nếu thấy rõ đầu và một phần thân; chỉ thấy cái mũ bảo hiểm thì **bỏ** | |
| Chỉ thấy chân người dưới mép vùng đen | **Bỏ** | Người đó thực tế đứng ngoài ROI |
| Chỉ thấy đầu người ở mép dưới ảnh | **Bỏ** | Dưới 1/3 người |
| Người dắt xe đi bộ | `person` + box xe riêng | |
| Người ngồi trên xe đang đỗ | `person` + `motorbike` | Giống người lái |
| Người che ô/dù | `person` bao người, **không** bao ô | |
| Xe đạp điện | Dáng xe đạp (khung mảnh, bàn đạp) → `bicycle`; dáng tay ga (sàn để chân) → `motorbike` | |
| Xe đẩy, xe lăn, xe ba gác, ô tô | Không gán | Không thuộc 3 lớp |

## 4. Nhãn tự động hay sai ở đâu (kiểm tra kỹ)

| Lỗi | Cách sửa |
|---|---|
| **Sót xe trong cụm đông**, xe bị người lái che gần hết thân, xe sau gốc cây | Vẽ thêm `motorbike`. Đây là lỗi nhiều nhất ở video 3 |
| **Box `motorbike` bao hai xe**, hoặc bao cả người | Tách hoặc thu lại cho đúng một chiếc xe |
| **Box `bicycle` sai**: nằm trên người, trên ba lô, chỉ có một bánh, hoặc thực ra là xe máy | Kiểm tra **mọi** box `bicycle`. Xe đạp rất hiếm (khoảng 1 chiếc mỗi 7 frame) |
| **Mảnh vụn còn sót** (bánh xe lẻ, chân người ở mép vùng đen) | Xóa (mục 3a). Phần lớn đã được lọc tự động, nhưng luật không bắt hết |
| **Thiếu `person` cho người ngồi sau** hoặc người lái bị che | Vẽ thêm |
| **Box lệch hoặc rộng** hơn vật 10–20 px | Kéo lại cho sát |
| Box trùng nhau trên cùng một vật | Xóa bớt |

## 5. Các bước trên Roboflow

1. Cả 300 ảnh train đang nằm trong **Dataset** (293 ảnh ở job `fused-v2-clean-0612`, 7 ảnh nhóm đã sửa tay ở các job
   khác). Mở ảnh trong Dataset để sửa trực tiếp, lọc theo tên file để chia việc (tiền tố `v1_`, `v2_`…).
   Ghi vào bảng chung ai đã duyệt xong file nào.
   Frame video 07/12 (đã có nhãn khởi đầu từ 07/12, xem `work/gate_frames_1207/REPORT.md`):

   | Tập | Ở đâu trên Roboflow | Số ảnh | Cách duyệt |
   |---|---|---|---|
   | test | job **`TEST-1207 duyệt 100% (v6 trưa + v9 cao điểm)`**, split test, tag `test-1207` | 120 | **Duyệt 100%**, sửa xong từng ảnh mới Approve |
   | val | job **`VAL-1207 duyệt 100% (v5 phút 8-10 + v10 tối)`**, split valid, tag `val-1207` | 85 | **Duyệt 100%** |
   | train | **Dataset**, split train, tag `train-1207` (lọc tên `v5_`, `v7_`, `v8_`) | 180 | Duyệt nhanh, sửa lỗi rõ ràng |

   **Thứ tự:** test → val → train `v7_`, `v8_` (cảnh tối) → train `v5_`. Val/test **không** nằm trong Dataset cho tới khi
   được Approve, nên không lọt vào version train sớm. Các job rỗng `test-1207 - Auto Label`, `val-1207 - Auto Label`,
   `test-1207-fused`… là job phụ còn lại sau khi chuyển ảnh, bỏ qua.
2. Sửa theo mục 2–4. **Không thêm lớp mới, không đổi tên lớp.**
3. Với ảnh val/test (video 07/12): làm theo luồng job duyệt bình thường, **Approve từng ảnh sau khi đã kiểm tra hết**.
4. **Xuất kết quả** (một người làm, khi xong hết):
   - Version với **Preprocessing: bỏ hết** và **Augmentation: không có**.
   - **Không dùng cách chia train/valid/test của Roboflow**: nhóm chia theo ngày quay bằng script.
   - Export định dạng **YOLOv8**. Lưu ý Roboflow xếp lớp theo chữ cái (`bicycle, motorbike, person`); script tự ánh xạ theo tên.
   - Upload zip lên Drive `My Drive/DL-traffic/datasets/`.

## 6. Vì sao làm như vậy (để trả lời khi cô hỏi)

- **Nhãn tự động rồi sửa:** nhanh hơn vẽ từ đầu nhiều lần. Nhãn khởi đầu gộp hai nguồn: Auto Label của Roboflow
  (model ngôn ngữ thị giác) và YOLO11x COCO chạy trên ảnh gốc ở hai độ phân giải (box sát vật hơn, bắt thêm xe bị sót).
  Sau đó lọc tự động: thu box về phần trong ROI, bỏ box gần hết nằm ngoài ROI, bỏ mảnh vụn (diện tích quá nhỏ so với
  kích thước bình thường của người/xe ở cùng vị trí trong khung hình), bỏ box trùng. Luật lọc không bắt được hết,
  nên vẫn cần mắt người.
- **Chỉ gán trong ROI:** đỡ công gán xe ngoài đường phố, và vùng tô đen không bị coi là "nền thiếu nhãn".
- **Chọn frame "quan trọng":** 300 frame chọn theo độ đông (70%) và rải đều theo thời gian (30%), loại frame gần trùng
  (`scripts/extract_frames.py`).
- **3 lớp:** trong ROI gần như không có ô tô (0 box trên 300 frame), lớp không có mẫu thì không học và không đo được.
