# CLAUDE.md: Hệ thống đếm người & phương tiện qua cổng trường bằng YOLO

Tài liệu ngữ cảnh cho Claude Code. Tổng hợp từ các buổi thảo luận trước giữa Bảo và Claude, và từ ghi chép các buổi hỏi đáp với giảng viên.

> **Trạng thái hiện tại và việc tiếp theo: đọc [`PLAN.md`](PLAN.md) ngay sau file này.** Các mục "chưa biết" hay "hãy hỏi Bảo" bên dưới (dataset, video, GitHub, hạn nộp) đã có câu trả lời trong PLAN.md. Hạn nộp là 14/12/2026; dataset đã được khảo sát; hạ tầng đã chạy thật. Câu hỏi cần hỏi Bảo ở đầu phiên nằm ở PLAN.md mục 9.

## 1. Bối cảnh

- **Người làm:** Nguyễn Thành Bảo, sinh viên Trường Công nghệ Thông tin và Truyền thông (SoICT), Đại học Bách khoa Hà Nội (HUST). Đây là bài tập lớn môn IT4653 Học sâu và ứng dụng, làm theo nhóm. **Bảo phụ trách toàn bộ phần YOLO, từ dữ liệu đến demo.**
- **Đề tài:** phát hiện, theo vết (tracking) và đếm người cùng phương tiện đi qua cổng trường trong video do nhóm tự quay. Từ đó **phân tích tình trạng giao thông**: lưu lượng theo khung giờ, thành phần phương tiện, mức ùn tắc.

## 2. Ràng buộc cứng

- **Thời gian:** còn khoảng **1 tuần** (tính từ 30/11/2026). Mọi việc phải xoay quanh danh sách *must-have* ở mục 7.
- **Tài nguyên:** **Google Colab Free**. Thường được cấp GPU T4, phiên có thể bị ngắt và có hạn mức GPU. Ngân sách thực tế cho cả tuần là khoảng **3–4 lần train đầy đủ**.
- **Dataset:** đã có nhãn sẵn, nằm trên máy của Bảo, đang được giải nén, **chưa kiểm tra lần nào**. Format, số ảnh, danh sách lớp và cách chia tập đều **chưa biết**. Hãy hỏi Bảo đường dẫn, rồi khảo sát trước khi làm bất cứ việc gì khác.
- **Dữ liệu gốc chỉ đọc.** Mọi bước làm sạch, chuyển đổi hay chia tập đều ghi ra một thư mục hoặc version mới (`gate_v1`, `gate_v2`…).

## 3. Giảng viên chấm theo gì (tiêu chí bắt buộc)

Rút từ 3 buổi hỏi đáp:

1. Trọng tâm là **phân tích dữ liệu và áp dụng kỹ thuật Học sâu**. Chỉ đưa ảnh vào YOLO thì không đủ khối lượng công việc.
2. **Có kỹ thuật xử lý ảnh trên đầu vào** và chứng minh hiệu quả bằng số liệu.
3. **Lý giải được kiến trúc YOLO**, có so sánh giữa các phiên bản.
4. **Dữ liệu:** góc quay cố định từ trên cao, nhiều đối tượng, ưu tiên cảnh có thách thức (che khuất, đông). Số lượng và thành phần phương tiện trong tập huấn luyện phải phù hợp. **Ghi lại nhãn thời gian.**
5. **Error analysis sau bước train/eval:** tổng hợp các thách thức gặp phải và đưa ra hướng xử lý.
6. Có **mục đích**, không chỉ mục tiêu: phân tích tắc hay thoáng, số lượng bao nhiêu, ở khung giờ nào.
7. Các câu hỏi cô đặt ra và nhóm phải trả lời được:
   - Có chọn khung hình "quan trọng" để đưa vào mô hình không?
   - Vật lúc đầu nhỏ và mờ, vài frame sau mới rõ thì xử lý thế nào?
   - Thiết kế tập nhãn ra sao khi thực tế bị lệch phân phối?
   - Thêm hoặc xóa một lớp nhãn thì ảnh hưởng thế nào?

## 4. Pipeline và các quyết định kỹ thuật đã chốt

```
Video → lấy mẫu frame/tiền xử lý → YOLO detect → ByteTrack (gắn ID) → đếm qua vạch / theo vùng → tổng hợp theo thời gian → biểu đồ / demo
```

- **Thư viện:** `ultralytics`, **ghim cố định phiên bản** để kết quả tái lập được. `supervision` là tùy chọn.
- **Model:** fine-tune từ trọng số pretrained COCO, cỡ `s` (YOLO11s hoặc YOLOv8s), `imgsz=640`. Nếu còn quota, thử thêm một phiên bản khác cùng cỡ (ví dụ YOLO26s) để phục vụ phần so sánh kiến trúc.
- **Tracker:** ByteTrack (`bytetrack.yaml`). Camera cố định nên không cần bù chuyển động camera. Khai báo tracker tường minh thay vì dựa vào mặc định.
- **Logic đếm:** Bảo muốn **tự viết** logic đếm qua vạch để hiểu và giải thích được. `ObjectCounter` có sẵn chỉ dùng để đối chiếu. Logic gồm:
  - Theo dõi điểm neo là tâm cạnh đáy box. Đếm khi điểm đó đổi phía so với vạch, có phân biệt chiều vào và ra.
  - **Bỏ phiếu lớp theo cả track**: lớp của một đối tượng là lớp chiếm đa số, có trọng số theo conf, trên toàn bộ lịch sử track.
  - **Chỉ đếm track đã ổn định**: tồn tại tối thiểu k frame.
- **Tinh chỉnh `conf` và ngưỡng IoU của NMS theo sai số đếm**, không chỉ theo mAP. Cảnh cổng trường đông xe: ngưỡng IoU thấp thì đếm sót xe đi sát nhau, ngưỡng cao thì box trùng sống sót và đếm dư.
- **Tùy chọn, chỉ làm nếu dư thời gian:** SAHI cho vật nhỏ, ROI mask, CLAHE cho cảnh thiếu sáng.

## 5. Quy ước dữ liệu và nhãn

- **Một file `data.yaml` duy nhất** định nghĩa tên và thứ tự lớp cho mọi tập. Mô hình chỉ biết chỉ số lớp, nên lệch thứ tự giữa các tập sẽ làm metric sai hoàn toàn mà không có cảnh báo.
- **Mọi đối tượng thuộc các lớp đã chọn phải có box trên mọi ảnh.** Đối tượng bị sót nhãn sẽ thành mẫu âm và dạy mô hình bỏ sót.
- **Danh sách lớp đề xuất:** `person` (người đi bộ) và `motorbike` (box bao luôn người lái). Cân nhắc thêm `car` và `bicycle`. Chốt theo dataset thực tế và kết quả confusion matrix.
- **Người ngồi trên xe máy:** quy ước đề xuất là không gán `person`. Cần kiểm tra dataset có sẵn đang theo quy ước nào.
- **Chia tập theo đoạn video hoặc khối thời gian, không theo frame.** Frame liền kề rơi vào hai tập khác nhau gây rò rỉ dữ liệu và mAP ảo.
- **Tập val và test chỉ chứa cảnh cổng trường.** Tập train được phép trộn thêm dataset công khai có góc nhìn tương tự (ví dụ VisDrone; nhớ ánh xạ lại lớp `pedestrian`/`people` của nó) và khoảng 0–10% ảnh nền không có nhãn.
- **Thống kê theo số instance của từng lớp**, không theo số ảnh.

## 6. Quy trình làm việc trên Colab

**Vai trò của từng nơi:**
- **Máy local (Claude Code):** viết code, chạy kiểm tra dữ liệu và các thử nghiệm nhỏ trên CPU, đọc kết quả train để phân tích.
- **GitHub:** cầu nối code giữa máy local và Colab.
- **Google Drive:** lưu dataset và kết quả. Drive được đồng bộ về máy bằng Google Drive for desktop, nên Claude Code đọc được `runs/` trực tiếp.
- **Colab:** chỉ dùng GPU để train và chạy video. Runtime Colab không đọc được file trên máy local.

**Vòng làm việc:** Claude Code sửa code → commit/push → Colab `git pull` và chạy → kết quả ghi vào Drive → Drive đồng bộ về máy → Claude Code đọc `results.csv`, confusion matrix và ảnh dự đoán để phân tích.

**Git:** không commit dataset, video, `runs/` hay `*.pt`. Giữ notebook mỏng: logic nằm trong `scripts/`, notebook chỉ gọi script.

- **Drive là nơi lưu trữ, Colab là máy chạy dùng xong bỏ:**
  - `DL-traffic/datasets/`: dataset ở dạng zip, có version.
  - `videos/`: video gốc cổng trường.
  - `runs/`: output của Ultralytics.
  - `exports/`: model đã chọn, video demo, hình cho báo cáo.
- **Đầu mỗi phiên:** kiểm tra GPU, mount Drive, cài `ultralytics` đúng version, copy file zip vào `/content` rồi giải nén. Train đọc dữ liệu từ `/content`, vì đọc hàng nghìn file nhỏ trực tiếp từ Drive rất chậm.
- **Khi train:** `project` trỏ vào `runs/` trên Drive, `name` theo dạng `expNN_<model>_<imgsz>_<dataver>`. Nếu bị ngắt thì chạy lại với `resume=True` từ `last.pt`. Đặt `patience` để dừng sớm.
- **Trước mỗi lần train dài:** chạy smoke test (khoảng 3 epoch, khoảng 100 ảnh) và đo thời gian một epoch.
- **Ghi nhật ký:** mỗi thí nghiệm một dòng trong `EXPERIMENTS.md`, gồm tên run, thay đổi gì, mAP50, mAP50-95, AP từng lớp, thời gian train, nhận xét. **Mỗi thí nghiệm chỉ thay đổi một yếu tố** so với baseline.

## 7. Kế hoạch 7 ngày

Mỗi ngày kết thúc khi đạt đúng tiêu chí "Xong khi".

| Ngày | Việc | Xong khi |
|---|---|---|
| 1 | Khảo sát dataset: format, cấu trúc, chỉ số lớp, tọa độ hợp lệ, ảnh thiếu hoặc rỗng nhãn, vẽ box lên khoảng 50 ảnh, thống kê instance theo lớp và kích thước box, kiểm tra cách chia tập. Chuyển sang format YOLO nếu cần. | Có `data.yaml` đã chốt, file `gate_v1.zip` sạch trên Drive, và bảng thống kê dataset |
| 2 | Smoke test. Baseline 0: model COCO chưa fine-tune, chạy val trên test. Baseline 1: fine-tune với tham số mặc định. | Có `results.csv` của baseline 1 trên Drive và mAP của baseline 0 để so sánh |
| 3 | Đánh giá baseline 1: AP theo lớp, confusion matrix (gồm cột background), xem và phân loại ảnh FP/FN. Chạy 1–2 thí nghiệm, mỗi thí nghiệm một thay đổi (ví dụ `imgsz` 960, hoặc phiên bản YOLO khác). | Có ghi chú error analysis theo nhóm lỗi và các dòng tương ứng trong `EXPERIMENTS.md` |
| 4 | Viết tracking và logic đếm (mục 4), chạy trên video cổng trường. | Có video output hiển thị ID, vạch đếm và số đếm vào/ra theo lớp |
| 5 | Đếm tay 2–3 đoạn ngắn làm ground truth. Tính sai số đếm, rồi tinh chỉnh `conf`, ngưỡng IoU của NMS và vị trí vạch. | Có bảng sai số đếm trước và sau khi tinh chỉnh |
| 6 | Phân tích giao thông: số đếm theo khung thời gian, thành phần phương tiện, mức mật độ. Xuất video demo và biểu đồ. | Các file trong `exports/` đủ để dùng cho báo cáo và slide |
| 7 | Báo cáo và slide: kiến trúc YOLO, phân tích dữ liệu, bảng thí nghiệm, error analysis, trả lời các câu hỏi của cô (mục 3). | Bản báo cáo và slide hoàn chỉnh |

**Must-have:** ngày 1–5, cộng với một bộ demo và báo cáo tối thiểu.
**Nice-to-have:** so sánh nhiều phiên bản YOLO, SAHI, dashboard giao diện, dự báo lưu lượng.

## 8. Đánh giá theo 3 tầng

1. **Detection:** mAP50, mAP50-95, Precision/Recall theo từng lớp, confusion matrix.
2. **Tracking:** số lần đổi ID, quan sát định tính trên video. Chỉ tính IDF1 nếu có thời gian gán nhãn track.
3. **Counting (quan trọng nhất):** sai số đếm (MAE, %) so với đếm tay, theo từng khung thời gian.

## 9. Câu hỏi còn mở (hỏi Bảo khi cần)

- Đường dẫn dataset; format nhãn; nguồn (tự gán nhãn hay dataset công khai); số ảnh; danh sách lớp; đã chia tập chưa và chia theo cách nào.
- Video cổng trường: độ dài, độ phân giải, fps. Đã đếm tay đoạn nào chưa.
- Có dùng GitHub cho code không, và nhóm có cần chạy lại code không.
- Hạn nộp chính xác.

## 10. Cách làm việc với Bảo

- **Trao đổi bằng tiếng Việt**, thuật ngữ kỹ thuật giữ nguyên tiếng Anh.
- **Bảo muốn hiểu bản chất, không chỉ cần code chạy.** Mỗi script hoặc quyết định nên kèm giải thích ngắn: vì sao làm vậy, và tham số chính ảnh hưởng thế nào. Đây cũng là chất liệu để trả lời giảng viên.
- **Kiến thức Bảo đã nắm, giải thích tiếp từ đây:**
  - Detection khác classification thế nào.
  - YOLO one-stage, dự đoán trên 8400 vị trí (3 lưới 80/40/20).
  - Điểm lớp dùng sigmoid độc lập; "nền" là khi mọi điểm lớp đều thấp.
  - Gán nhãn TAL (mẫu dương/âm); loss gồm BCE, CIoU và DFL.
  - IoU, NMS và thế lưỡng nan khi chọn ngưỡng.
  - Tác động của khai báo, thêm, xóa lớp; ảnh nền và hard negatives.
  - Domain gap; chia tập theo video.
- **Ưu tiên phương án đơn giản, chạy được trong 1 tuần trên Colab Free.** Khi thấy rủi ro về thời gian hay quota, báo sớm và đề xuất cắt bớt phần nice-to-have.
