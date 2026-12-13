# Kịch bản thuyết trình 10 phút (Nhóm 4, IT4653)

- File slide: `Slide_Nhom4.pdf`. Clip demo: `demo_v12.mp4`, đặt **cùng thư mục** với PDF.
- **Người 1** trình bày trang 1–7 (bài toán, dữ liệu, thực nghiệm fine-tune), khoảng 4:50.
- **Người 2** trình bày trang 8–16 (đa dạng dữ liệu, so sánh, đếm, hệ thống, kết quả), khoảng 5:00.
- Lời nói dưới đây là văn nói, viết để tập; không cần đọc nguyên văn. Tốc độ tham chiếu là khoảng 130 từ/phút.
- Số trang ghi theo số in ở góc phải dưới slide.

## Bảng thời lượng

| Trang | Slide | Người | Thời lượng | Cộng dồn |
|---|---|---|---|---|
| 1 | Tiêu đề | 1 | 0:10 | 0:10 |
| 2 | Phân công và đóng góp | 1 | 0:20 | 0:30 |
| 3 | Bài toán và mục đích | 1 | 0:40 | 1:10 |
| 4 | Hướng tiếp cận ban đầu | 1 | 0:55 | 2:05 |
| 5 | Thu thập dữ liệu | 1 | 0:30 | 2:35 |
| 6 | Xử lý ảnh và gán nhãn | 1 | 0:45 | 3:20 |
| 7 | Thực nghiệm 1: fine-tune | 1 | 0:50 | 4:10 |
| 8 | Thực nghiệm 2: đa dạng dữ liệu | 2 | 0:35 | 4:45 |
| 9 | So sánh YOLO, RF-DETR, Faster R-CNN | 2 | 0:40 | 5:25 |
| 10 | Phân tích lỗi và hướng xử lý | 2 | 0:40 | 6:05 |
| 11 | Benchmark tracker | 2 | 0:45 | 6:50 |
| 12 | Logic đếm qua vạch | 2 | 0:40 | 7:30 |
| 13 | Demo giao diện (video 45 s) | 2 | 1:00 | 8:30 |
| 14 | Lưu lượng tại cổng D3 | 2 | 0:40 | 9:10 |
| 15 | Kết luận và hướng phát triển | 2 | 0:30 | 9:40 |
| 16 | Cảm ơn | 2 | 0:05 | 9:45 |

**Nếu tập thử bị quá giờ:** bỏ trang 8 (nói một câu về exp06/exp07 ở trang 9), sau đó rút trang 5 xuống còn khoảng 20 giây.
Khi bấm giờ thực tế, lời nói ở trang 13 trùng lúc video chạy, nên tổng lời nói nên giữ khoảng 9:30.

---

## Người 1

### Trang 1 — Tiêu đề (0:10)
Chúng em là nhóm 4, xin trình bày đề tài hệ thống nhận diện người và phương tiện di chuyển qua cổng trường Đại học Bách khoa Hà Nội.

### Trang 2 — Phân công và đóng góp (0:20)
Đây là phân công của nhóm. Bạn Toàn và bạn Phúc làm phần dữ liệu và huấn luyện, mỗi bạn đóng góp 30%.
Bạn Huy quản lý dự án, bạn Minh thu thập dữ liệu và huấn luyện, mỗi bạn 20%.

### Trang 3 — Bài toán và mục đích (0:35)
Bài toán: từ video quay cố định trên cao ở cổng trường, đếm số lượt người đi bộ, xe máy, xe đạp đi qua cổng, tách theo chiều vào và ra, theo thời gian.
Hệ thống gồm ba tầng: phát hiện bằng YOLO, theo vết để mỗi đối tượng có một ID, rồi đếm khi đối tượng đi qua vạch.
Mục đích là trả lời ba câu hỏi: giờ nào đông nhất, đông mà thông hay đã ùn, và thành phần phương tiện ra sao. Câu trả lời nằm ở gần cuối bài.
*→ Chuyển:* Câu hỏi đầu tiên của nhóm là: có cần tự gán nhãn không?

### Trang 4 — Hướng tiếp cận ban đầu (0:50)
Ban đầu nhóm thử dùng mô hình và dữ liệu có sẵn, theo hai cách.
Thứ nhất, dùng thẳng mô hình COCO: ở cảnh đông recall chỉ còn 0,40. Tăng ngưỡng IoU của NMS để giữ thêm hộp xe đi sát nhau cũng không cứu được: recall gần như không tăng, precision rơi từ 0,47 xuống 0,15.
Thứ hai, fine-tune trên hơn mười nghìn ảnh giao thông công khai: mAP50 đạt 0,87 trên tập công khai, nhưng ở cổng trường thiếu 33% xe máy, và 35% hộp "xe máy" thực ra là người đi bộ, như các hộp tím, vì dữ liệu đó không có lớp người.
Vậy lỗi nằm ở dữ liệu, không ở NMS, nên nhóm tự thu thập dữ liệu cổng.

### Trang 5 — Thu thập dữ liệu (0:35)
Nhóm tự quay 16 video, khoảng 79 phút, ở ba bối cảnh: cổng D3 là nơi triển khai, lối giữ xe D7 và tầng hầm C8.
Biểu đồ bên phải đặt mỗi video theo giờ quay: có sáng, trưa, chiều và tối, có cảnh thưa và cảnh rất đông tới 75 người mỗi khung hình.
Một hạn chế cần nói trước: dữ liệu chưa có cảnh trời mưa.

### Trang 6 — Xử lý ảnh và gán nhãn (0:45)
Về xử lý ảnh đầu vào: nhóm tô đen phần ngoài lối đi (ROI), và bù rung camera vì camera bị trôi tới gần 200 pixel trong lúc quay. Bù rung dùng điểm đặc trưng ORB và RANSAC để ước lượng homography. Biểu đồ cho thấy độ lệch nền giảm khoảng 60%, mọi khung hình đều ghép được.
Về gán nhãn: mô hình COCO gán sẵn, sau đó nhóm sửa và kiểm tra tay toàn bộ 1.175 ảnh, ba lớp. Tập dữ liệu được chia theo video chứ không theo khung hình, để khung hình liền kề không rơi vào cả train lẫn test.

### Trang 7 — Thực nghiệm 1: fine-tune (0:55)
Thực nghiệm đầu tiên là một ma trận hai nhân hai: hai kiến trúc YOLOv8s và YOLO26s, ba cách khởi tạo. Mỗi lần chỉ đổi một yếu tố.
Fine-tune trên dữ liệu cổng tăng mAP50-95 thêm 0,21 so với mô hình COCO gốc. Khoảng tin cậy bootstrap không chứa 0, nên đây là chênh lệch thật.
Trọng số pretrained hơn train từ đầu 0,12. Còn giữa hai kiến trúc, chênh lệch ở người và xe máy chỉ 0,006, gần như hòa.
Bảng bên dưới so hai kiến trúc: YOLO26 bỏ được NMS và DFL, ít FLOPs hơn, nhưng trên GPU T4 lại chậm hơn 17 đến 27%. Vì vậy nhóm chọn YOLOv8s.
*→ Chuyển sang người 2:* Phần tiếp theo bạn ... sẽ trình bày: dữ liệu đa dạng giúp gì, mô hình đứng ở đâu so với các họ khác, và hệ thống đếm thế nào.

---

## Người 2

### Trang 8 — Thực nghiệm 2: đa dạng dữ liệu (0:35)
Thực nghiệm thứ hai hỏi: thêm dữ liệu từ bối cảnh khác có giúp không?
Thêm 220 ảnh lối giữ xe (exp06) tăng ở mọi bối cảnh, nhất là tầng hầm. Nhưng nếu thay ảnh cổng bằng ảnh đó (exp07) thì lại mất ở cổng.
Cơ chế chính là giảm báo nhầm trên nền lạ: báo nhầm người ở tầng hầm giảm từ 338 xuống 73.
Bài học: dữ liệu đa dạng thì cộng thêm, không thay thế.

### Trang 9 — So sánh YOLO, RF-DETR, Faster R-CNN (0:40)
Trên cùng 320 ảnh test, nhóm so YOLO với họ R-CNN và RF-DETR.
Họ R-CNN tái lập đúng lịch sử: R-CNN rồi Fast rồi Faster R-CNN tăng dần, và bước nhảy lớn nhất là thay Selective Search bằng mạng RPN, nhanh hơn khoảng 49 lần.
RF-DETR có mAP cao nhất, nhưng lớn gấp ba, có video v10 trong tập train và chưa đo tốc độ. Vì vậy nhóm chọn exp06: tốt nhất trong các mô hình đã đo đủ cả độ chính xác lẫn tốc độ.

### Trang 10 — Phân tích lỗi và hướng xử lý (0:40)
Lỗi còn lại chia thành bốn nhóm. Lớn nhất là vật nhỏ: người cao dưới 32 pixel chỉ có recall 0,64, nên nhóm đặt vạch đếm ở vùng vật đã đủ lớn.
Cảnh trên 90 vật mỗi ảnh làm recall giảm còn 0,80.
Xe đạp hay bị nhận thành xe máy; thêm ảnh xe đạp đã nâng AP từ 0,40 lên 0,53.
Cuối cùng là báo nhầm vật tĩnh như lá cọ, chậu cây; cách xử lý là thêm ảnh nền đa dạng.

### Trang 11 — Benchmark tracker (0:45)
Để chọn tracker, nhóm cho cùng một bộ hộp phát hiện đi qua năm tracker có sẵn trong ultralytics, dùng cùng ngưỡng, cùng vạch và cùng bộ đếm; chỉ đổi tracker.
Ground truth là số lượt nhóm đếm tay trên hai đoạn: một đoạn đông ở v12 và một đoạn thưa ở v1.
Gộp hơn một trăm lượt, ByteTrack và FastTrack sai khoảng 11%, các tracker còn lại 13 đến 16%. OC-SORT tốt nhất ở cảnh đông nhưng kém nhất ở cảnh thưa. Chênh lệch chỉ vài lượt nên không tracker nào hơn hẳn.
ByteTrack lại nhanh nhất, khoảng 16 ms mỗi khung hình, nên nhóm giữ ByteTrack.

### Trang 12 — Logic đếm qua vạch (0:40)
Bộ đếm do nhóm tự viết. Điểm neo là tâm cạnh đáy hộp, chỗ bánh xe hay bàn chân chạm đất. Nhóm tính khoảng cách có dấu từ điểm neo tới vạch.
Một lượt chỉ được tính khi đủ bốn điều kiện, mỗi điều kiện chặn một loại lỗi: hộp rung trên vạch, hộp nhảy một khung, đi vòng qua đầu mút, và track rác.
Lớp của đối tượng lấy theo tổng conf trên cả track.
Kết quả quan trọng nhất: vị trí vạch ảnh hưởng tới số đếm nhiều hơn mọi tham số.

### Trang 13 — Demo giao diện (1:00)
*(Bấm nút "Mở video demo", hoặc Alt+Tab sang trình phát video nếu trình đọc PDF chặn link.)*
Đây là kết quả chạy trên video v12. Mỗi đối tượng có ID và vết di chuyển; góc trên bên trái là số đếm vào, ra theo từng nhóm, cập nhật mỗi khi có lượt qua vạch.
*(Trong lúc video chạy:)* Giao diện cho chọn mô hình, vẽ vạch bằng chuột, tạm dừng để đổi tham số rồi chạy tiếp. Trên laptop không có GPU rời, hệ thống chạy khoảng 11 khung hình mỗi giây nhờ OpenVINO.

### Trang 14 — Lưu lượng tại cổng D3 (0:40)
Quay lại ba câu hỏi ở đầu bài.
Giờ đông nhất là 17 giờ 26 đến 17 giờ 39, có 77 đến 99 xe và gần 200 người mỗi phút.
Đông nhưng thông hay ùn? Video v10 có mật độ cao nhất mà lưu lượng lại thấp hơn v9 và v7, nên đó là dấu hiệu ùn; v7 thì đông nhưng vẫn thông.
Về chiều đi: buổi sáng gần như chỉ có lượt vào, buổi chiều 80 đến 85% là lượt ra, và xe máy chiếm gần hết phương tiện.

### Trang 15 — Kết luận và hướng phát triển (0:30)
Tóm lại có ba điều. Fine-tune trên dữ liệu của chính nơi triển khai quan trọng hơn việc chọn kiến trúc. mAP cao nhất chưa chắc đếm đúng nhất. Và dữ liệu đa dạng thì nên cộng thêm, không thay thế.
Hướng tiếp theo là đếm tay thêm các video đông, xử lý vật nhỏ bằng ảnh lớn hơn hoặc SAHI, và nhận luồng camera trực tiếp.

### Trang 16 — Cảm ơn (0:05)
Nhóm em xin cảm ơn cô và các bạn đã lắng nghe.

---

## Câu hỏi dự kiến

| # | Câu hỏi | Trả lời ngắn | Mở slide |
|---|---|---|---|
| 1 | Có chọn khung hình "quan trọng" để đưa vào mô hình không? | Có, ở hai chỗ: lúc gán nhãn, 70% khung hình train chọn theo độ đông; lúc chạy, xử lý một khung hình mỗi stride, giữ khoảng 10 khung hình/giây. | Dự phòng E |
| 2 | Vật lúc đầu nhỏ và mờ, vài khung hình sau mới rõ thì sao? | Tracker giữ ID; lớp được bỏ phiếu theo conf trên cả track; chỉ đếm track sống đủ k khung hình; vạch đặt ở vùng vật đã đủ lớn; imgsz 960. | Dự phòng E, trang 12 |
| 3 | Thiết kế tập nhãn ra sao khi thực tế lệch phân phối? | Thống kê theo instance, báo thêm mAP người + xe máy, chia theo video, thêm dữ liệu bối cảnh khác theo kiểu cộng thêm. | Dự phòng E, trang 8 |
| 4 | Thêm hoặc xóa một lớp ảnh hưởng thế nào? | Thiếu lớp người (exp01) thì 35% hộp xe máy là người đi bộ; lớp hiếm xe đạp có AP dao động mạnh. | Dự phòng A, E |
| 5 | Giảm/tăng ngưỡng NMS có bắt thêm được xe không? | Tăng ngưỡng IoU lên 0,95 chỉ thêm 1,5 điểm recall mà precision rơi còn 0,15; 13% xe máy không có hộp nào ở bất kỳ ngưỡng nào. | Dự phòng A |
| 6 | Sao không dùng RF-DETR khi mAP cao hơn? | Lớn gấp ba, có v10 trong train (rò rỉ sang v9 test), công cụ chấm khác, chưa đo tốc độ; mô hình đã tích hợp vào giao diện, bước tiếp là đo trên cùng video. | Trang 9 |
| 7 | Vì sao chọn ByteTrack? Ground truth lấy thế nào? | Benchmark 5 tracker trên cùng bộ hộp, so với đếm tay 107 lượt: ByteTrack thuộc nhóm sai số thấp nhất (11%) và nhanh nhất. Ở v1, đầu vạch sát tường nhà bảo vệ nên 26 xe cắt đúng đầu mút; các lượt này được rà bằng ảnh trước/sau rồi cộng vào số đếm tay. Mẫu nhỏ nên chênh vài lượt chưa phải khác biệt chắc chắn. | Trang 11, Dự phòng B |
| 8 | Vì sao YOLO26 ít FLOPs mà chậm hơn? | Khối attention C2PSA tận dụng GPU kém hơn convolution thuần; trên T4 chậm hơn 17–27%. | Dự phòng C |
| 9 | Sao không dùng R-CNN / Fast R-CNN? | Selective Search chỉ phủ 44% vật ở IoU 0,7, và 0,17–0,29 fps thì không chạy được video. | Dự phòng D |
| 10 | mAP cao nhất mà đếm không tốt nhất? | exp02 có mAP cao nhất nhưng ngưỡng chọn theo F1 thấp nên đếm dư người 9%; phải chỉnh ngưỡng theo sai số đếm. | Dự phòng G |
