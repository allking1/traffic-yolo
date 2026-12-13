# Giao diện demo: đếm người & phương tiện bằng YOLO

Tài liệu gồm hai phần:
- **Phần A — Hướng dẫn sử dụng.** Phần này cũng hiện trong tab "Hướng dẫn" của giao diện.
- **Phần B — Chi tiết kỹ thuật.** Logic đếm, 17 tình huống, kết quả kiểm chứng, CLI.

Cài đặt trên máy mới (cho các bạn trong nhóm): xem [`docs/team_setup.md`](team_setup.md).

Giải thích ByteTrack, k/c/m và cách tính VÀO/RA/quay đầu kèm ví dụ, viết để dùng cho báo cáo: xem [`docs/tracking_counting.md`](tracking_counting.md).

Thêm model khác YOLO (Faster R-CNN, RF-DETR, ...) vào danh sách model: xem [`docs/add_model.md`](add_model.md).

<!-- APP_HELP_START -->
## Phần A — Hướng dẫn sử dụng

### A1. Mở giao diện

**Windows:** bấm đúp **`run_demo.bat`** trong thư mục repo. Cũng có thể mở Command Prompt và gõ:
```
cd /d D:\traffic-yolo
conda activate traffic-yolo
python -X utf8 app\demo.py
```
(Thay `D:\traffic-yolo` bằng thư mục repo trên máy bạn. `/d` là bắt buộc khi đổi ổ đĩa.)

**macOS / Linux:**
```
cd ~/traffic-yolo && conda activate traffic-yolo && python -X utf8 app/demo.py
```

Khi cửa sổ lệnh hiện `Running on local URL: http://127.0.0.1:7860`, mở trình duyệt vào **http://127.0.0.1:7860**.
- **Giữ cửa sổ lệnh mở** trong lúc dùng; bấm **Ctrl + C** để tắt.
- Giao diện chỉ chạy trên máy của bạn: không có link chia sẻ, video không rời khỏi máy.

### A2. Các bước sử dụng

Giao diện có 5 tab: **Cấu hình**, **Vẽ vạch**, **Mật độ**, **Lưu lượng**, **Hướng dẫn**.

1. **Tab Cấu hình, khung Model:** chọn model (danh sách ghi Model 1, 2, 3…). Mở "Thông tin model" để xem tên đầy đủ và model được train trên dữ liệu nào: **D3** = cổng trường, **D7** = nhà giữ xe, **C8** = tầng hầm. Mục này cũng ghi model chưa từng thấy cảnh nào, và điểm test của từng cảnh. Mặc định là **Model 1 (exp06)**, model tốt nhất. Ngay dưới là conf, đoạn video cần chạy và **Tùy chọn hiển thị**.
2. **Khung Video:** chọn video trong thư mục `video/`, hoặc kéo thả một video vào. Video có dấu **★** đã có **cấu hình gợi ý**: chọn là có ngay vạch đếm, ROI, k, c, m (xem mục A3b và A7). Nếu bạn đã từng bấm **Lưu cấu hình** cho video đó thì giao diện nạp bản bạn đã lưu.
3. **Khung Thiết bị và tốc độ:** để "Tự động". Máy có GPU sẽ tự dùng GPU; mở "Chi tiết thiết bị" để xem tên đầy đủ. Bấm **"Áp dụng gợi ý cho thiết bị"** để có thông số chạy mượt cho máy của bạn.
4. **Các tab còn lại:**
   - **Vẽ vạch:** chọn frame bằng thanh trượt, rồi click **2 điểm** trên ảnh để tạo **vạch đếm**. Mũi tên vàng chỉ phía **VÀO**; bấm "⇄ Đảo chiều" nếu muốn đổi. Có thể vẽ thêm **ROI** (vùng quan tâm, nhiều điểm) hoặc bấm "Nạp ROI có sẵn".
   - **Mật độ:** bấm **▶ Chạy**. Giao diện đếm số người, xe máy, xe đạp **có trong từng frame**.
   - **Lưu lượng:** bấm **▶ Chạy**. Giao diện đếm số **lượt đi qua vạch** theo chiều VÀO và RA.
   
   Có thể bấm **⏸ Tạm dừng** bất cứ lúc nào để xem kỹ, đổi thông số, rồi **▶ Chạy tiếp** từ đúng chỗ đó (mục A3b). Khi chạy hết, hoặc khi bấm **⏹ Kết thúc**, **video kết quả tự phát lại mượt** ở cuối tab, kèm file CSV để tải về.

### A3. Giải thích từng ô điều khiển

| Ô | Ý nghĩa | Nên đặt |
|---|---|---|
| **Model** | Bộ trọng số YOLO dùng để nhận diện | exp06 (tốt nhất). B0 = COCO gốc, chưa fine-tune, chỉ để so sánh |
| **Thiết bị chạy model** | Phần cứng chạy model: GPU NVIDIA, GPU Apple, GPU Intel (OpenVINO) hoặc CPU | "Tự động" chọn thiết bị nhanh nhất có trên máy |
| **imgsz** | Ảnh được thu về cỡ này (px, cạnh dài) trước khi đưa vào model. Lớn thì thấy rõ vật nhỏ nhưng chậm hơn | 960 (đúng cỡ lúc train). Chỉ có CPU thì dùng 640 (nhanh gấp đôi) |
| **stride** | Xử lý 1 frame trong mỗi n frame. Video 30 fps với stride 2 thì model xử lý 15 frame mỗi giây video | Sao cho còn 10–15 frame mỗi giây video. Stride lớn quá thì vật nhảy xa giữa hai frame, tracker dễ đổi ID |
| **Số ảnh hiển thị mỗi giây** | Bao nhiêu ảnh được gửi lên trình duyệt mỗi giây. Chỉ ảnh hưởng **phần xem**, model vẫn xử lý đủ mọi frame | GPU NVIDIA 15 · GPU Intel 10 · CPU 5. Đặt cao quá thì trình duyệt giật |
| **Phát đúng tốc độ video** | Máy nhanh hơn thời gian thực thì chờ cho khớp, để video trông như phát bình thường, không tua nhanh | Bật khi xem demo. Tắt khi muốn xử lý video dài thật nhanh |
| **conf** | Ngưỡng tin cậy: box có điểm thấp hơn ngưỡng bị bỏ | Để giá trị gợi ý của model (exp06: 0,467, chọn theo F1 trên tập val) |
| **Bắt đầu / Độ dài** | Chỉ xử lý một đoạn của video (giây). Độ dài 0 nghĩa là tới hết video | Thử nhanh: 20–30 s |
| **Tô đen ngoài ROI** | Tô đen phần ngoài ROI trước khi đưa ảnh vào model, giống ảnh lúc train | Bật nếu đã vẽ ROI và cảnh có nhiều vật ngoài lối đi |
| **Hiện ID / vết / conf** | Vẽ số ID của track, đường đi gần đây, điểm tin cậy lên ảnh | Tắt bớt nếu ảnh rối |
| **Tạo video phát lại** | Ghi video kết quả (H.264) để xem lại mượt khi xong | Bật |
| **Frame dùng để vẽ** | Frame làm nền để vẽ vạch và ROI. Khi bật bù rung, đây cũng là mốc để căn camera | Chọn frame nhìn rõ lối đi |
| **k** (tab Lưu lượng) | Track phải xuất hiện ít nhất k frame xử lý thì lượt qua vạch mới được tính. Lọc các box chớp nháy | Theo gợi ý của video (★), thường 0,8–1,5 s. Dòng dưới các ô ghi k, c đổi ra **giây** |
| **c** (tab Lưu lượng) | Điểm chân phải ở phía bên kia ít nhất c frame liên tiếp thì mới xác nhận là đã qua | Theo gợi ý, 0,2–0,3 s (2–3 frame ở 10 frame xử lý/giây). Không đặt 1 frame: như vậy là bỏ bước xác nhận |
| **m** (tab Lưu lượng) | Nửa bề rộng **dải trễ** (vùng tô vàng quanh vạch), tính bằng px. Đứng trong dải thì chưa tính là đã qua | Theo gợi ý; 0 = tự động (1% chiều cao ảnh, khoảng 11 px ở video 1080p) |
| **Bù rung camera** (tab Lưu lượng) | Camera cầm tay hoặc chân máy bị trôi thì vạch được dời theo cảnh, nên vẫn nằm đúng chỗ | Bật với video của nhóm (camera có trôi) |

**k và c đếm theo frame xử lý, nên phụ thuộc stride.** k = 5 frame là 0,5 s nếu xử lý 10 frame mỗi giây, nhưng chỉ 0,08 s nếu máy GPU mạnh xử lý 60 frame mỗi giây. Vì vậy khi bạn đổi stride (hoặc bấm "Áp dụng cấu hình gợi ý"), giao diện **tự đổi k, c** để giữ nguyên số giây.

### A3b. Tạm dừng, chạy tiếp, đổi thông số khi đang chạy; nút Lưu / Khôi phục

**Các nút điều khiển** (mỗi tab Mật độ và Lưu lượng có một bộ riêng; hai tab chạy độc lập, không dừng lẫn nhau):

| Nút | Làm gì |
|---|---|
| **▶ Chạy** | Bắt đầu một lần chạy mới từ điểm "Bắt đầu" |
| **⏸ Tạm dừng** | Dừng ở frame kế tiếp nhưng **giữ nguyên mọi thứ**: vị trí trong video, tracker (ID các xe), bộ đếm, video kết quả đang ghi. Các file kết quả tạm (CSV, `run_config.json`) tới lúc dừng được ghi ngay để xem |
| **▶ Chạy tiếp** | Chạy tiếp từ frame kế tiếp. Nếu đã đổi thông số trong lúc tạm dừng, nút ghi **"▶ Chạy tiếp (áp dụng thông số mới)"** và áp dụng chúng theo bảng dưới |
| **⏹ Kết thúc** | Kết thúc lần chạy (khi đang chạy hoặc đang tạm dừng): đóng video kết quả, ghi file cuối. Video phát lại hiện ngay |
| **↻ Chạy lại từ đầu** | Nút ▶ Chạy đổi thành nút này khi có lần chạy đang chạy hoặc tạm dừng. Bấm vào thì lần cũ được kết thúc gọn (file vẫn ghi đủ) và chạy lại **từ đầu** với các thông số đang hiển thị |

**Đổi thông số khi đang chạy.** Ô không có ký hiệu thì áp dụng ngay; ô có ký hiệu áp dụng như sau:

| Ký hiệu | Ô | Áp dụng thế nào |
|---|---|---|
| **(không ký hiệu) áp dụng ngay** | Số ảnh hiển thị mỗi giây, Phát đúng tốc độ video, Hiện ID / vết / conf | Ngay ở frame tiếp theo, không cần dừng. Chỉ đổi **phần xem**, không đổi kết quả |
| **↻ đếm lại** | k, c, m, vạch, ROI (tab Lưu lượng) | Khi bấm Chạy tiếp: **đếm lại từ đầu** bằng quỹ đạo đã lưu trong bộ nhớ, mất vài giây, **không chạy lại model**. Kết quả giống hệt như chạy từ đầu với giá trị mới, vì tracker (gắn ID) không phụ thuộc các thông số này |
| **↻ từ chỗ dừng** | Model, thiết bị, imgsz, stride, conf, độ dài, tô đen ROI, tạo video, bù rung; ROI ở tab Mật độ | Khi bấm Chạy tiếp: áp dụng **từ chỗ dừng trở đi**; phần đã chạy giữ kết quả cũ. Tracker vẫn giữ nguyên nên các xe không bị đổi ID khi đổi model |
| **⟲ chỉ khi chạy lại** | Bắt đầu, frame vẽ (mốc bù rung) | Không áp dụng được khi chạy tiếp, vì đổi chúng thì phần đã chạy mất ý nghĩa. Phải bấm ↻ Chạy lại từ đầu, hoặc trả lại giá trị cũ |

Đổi một ô ↻ hoặc ⟲ khi đang chạy hay tạm dừng thì hiện **khung vàng** liệt kê ô đã đổi (ví dụ "k 15 → 8") và cách mỗi ô sẽ được áp dụng. Đang chạy thì lần chạy **vẫn dùng giá trị cũ** cho tới khi bấm ⏸ Tạm dừng rồi ▶ Chạy tiếp.

**Đổi stride khi tạm dừng.** Giao diện tự quy đổi k, c để giữ nguyên số giây (ví dụ stride 6 → 3 thì k 15 → 30). Khi đếm lại, mỗi frame đã xử lý ở stride cũ được tính theo đúng thời lượng của nó (ở ví dụ này, 1 frame cũ = 2 bước mới). Nhờ vậy k, c giữ đúng ý nghĩa thời gian trên cả video, và số đếm đoạn đã chạy không đổi. Video kết quả cũng bỏ bớt hoặc lặp ảnh cho khớp nhịp, nên vẫn phát đúng tốc độ.

**Lịch sử thay đổi được ghi lại.** `run_config.json` của lần chạy có mục `changes_during_run`: đổi gì, từ frame nào. Lưu ý: thông số "từ chỗ dừng" làm hai đoạn video được xử lý khác nhau. Với số liệu đưa vào báo cáo, nên chạy lại từ đầu với một bộ thông số duy nhất.

**Các nút cấu hình:**

| Nút | Làm gì |
|---|---|
| **Lưu cấu hình** | Lưu mọi ô, vạch, ROI và frame vẽ của video đang chọn vào `work/demo/saved/<tên video>.json`. Lần sau chọn video này, giao diện tự nạp lại đúng như vậy. Mỗi video một bản lưu; lưu lần nữa sẽ ghi đè |
| **↺ Khôi phục gợi ý** | Bỏ qua bản đã lưu, đưa mọi ô về **cấu hình gợi ý** của video (vạch, ROI, k, c, m) và của thiết bị (imgsz, stride, số ảnh hiển thị) |
| **Áp dụng cấu hình gợi ý cho thiết bị này** | Chỉ đặt lại imgsz, stride, số ảnh hiển thị theo thiết bị (k, c tự đổi theo stride). Không đụng tới vạch |

Khung xanh trong khung Video cho biết cấu hình đang dùng lấy từ đâu: **★ gợi ý**, **bạn đã lưu** (kèm thời điểm lưu), hoặc **mặc định** (video chưa có gợi ý, cần tự vẽ vạch).

### A4. Giải thích các số hiển thị

**Tab Lưu lượng**

| Số | Ý nghĩa |
|---|---|
| **VÀO** | Số **lượt** đi qua vạch theo chiều mũi tên vàng |
| **RA** | Số lượt đi qua vạch theo chiều ngược lại |
| **RÒNG** | **RÒNG = VÀO − RA.** Cho biết số đối tượng ở phía VÀO **tăng thêm** bao nhiêu trong đoạn video. Ví dụ 30 xe vào, 12 xe ra thì RÒNG = +18: có thêm 18 xe ở bên trong. RÒNG âm nghĩa là đi ra nhiều hơn đi vào. Một chiếc xe vào rồi quay đầu ra thì VÀO +1, RA +1, RÒNG không đổi |
| **Tổng lượt** | VÀO + RA: tổng số lần vạch bị đi qua. Đây là **lưu lượng** |
| **Người đi bộ / Người trên xe** | Người có điểm chân nằm trong box xe máy hoặc xe đạp phần lớn thời gian thì là **người trên xe** (người lái hoặc người được chở); còn lại là **người đi bộ** |
| **Xe máy / Xe đạp** | Số lượt của xe, mỗi xe tính một lượt, không phụ thuộc trên xe có mấy người |
| **Track quay đầu** | Số đối tượng vừa có lượt VÀO vừa có lượt RA. Con số này lớn thường là dấu hiệu **vạch đặt chưa tốt** (đặt ở chỗ người hoặc xe đứng chờ, hoặc chỗ rẽ) |
| **Nhật ký** | Mỗi lượt qua vạch một dòng: thời điểm (giây trong video), ID track, nhóm, chiều, có quay đầu không |
| **Biểu đồ** | Số lượt cộng dồn theo thời gian của từng nhóm và từng chiều. Đường dốc nghĩa là dòng người hoặc xe đông |

**Tab Mật độ**

| Số | Ý nghĩa |
|---|---|
| **Người / Xe máy / Xe đạp (frame hiện tại)** | Số box của mỗi lớp **có mặt trong frame** đang xem, tức mật độ tại thời điểm đó. Một người đứng yên 10 giây được đếm ở **mọi** frame trong 10 giây đó, nên đây không phải lưu lượng |
| **Trung bình / Trung vị / Max** | Thống kê số box mỗi frame từ đầu đoạn video. Max kèm thời điểm đông nhất |

**Dòng trạng thái**

| Số | Ý nghĩa |
|---|---|
| **fps xử lý** | Số frame máy xử lý được mỗi giây |
| **x… thời gian thực** | 1,0 nghĩa là theo kịp video. 0,3 nghĩa là chậm hơn video khoảng 3 lần; khi đó xem video phát lại sau khi xong |
| **model / bù rung / vẽ … ms** | Mỗi công đoạn mất bao nhiêu mili giây cho một frame. Số lớn nhất chính là **nguyên nhân chậm** (trên CPU thường là "model") |

### A5. Cơ chế hoạt động

```
Video ──► lấy 1 frame mỗi `stride` frame ──► YOLO tìm box (người, xe đạp, xe máy)
     ──► ByteTrack gắn ID cho từng đối tượng qua các frame
     ──► mỗi đối tượng: điểm neo = tâm cạnh đáy box (điểm chân chạm đất)
     ──► điểm neo đi hết qua dải trễ quanh vạch, ở phía mới ≥ c frame,
         và đường đi cắt đúng đoạn vạch  ──►  +1 lượt VÀO hoặc RA
     ──► lớp của đối tượng = lớp được "bỏ phiếu" nhiều nhất (có trọng số theo độ tin cậy) trên cả quá trình
```

- **Vì sao dùng điểm chân mà không dùng tâm box?** Vạch được vẽ trên mặt đất. Ở góc quay cao, tâm box của người lệch khá xa khỏi chân.
- **Vì sao cần dải trễ?** Box rung vài pixel mỗi frame. Nếu vạch chỉ là một đường mảnh, người đứng ngay trên vạch sẽ bị đếm VÀO, RA liên tục. Với dải trễ, phải đi hết qua dải mới tính.
- **Đếm theo lượt.** Vào rồi quay ra được tính 1 VÀO và 1 RA, RÒNG = 0, đúng với thực tế là đối tượng không ở lại bên trong. Các lượt của một đối tượng luôn xen kẽ VÀO, RA, VÀO… nên không bao giờ bị đếm VÀO hai lần liền.
- **Chỉ tính đối tượng đã xuất hiện ít nhất k frame**, để loại các box xuất hiện thoáng qua do nhận nhầm.
- **Bù rung:** tìm phép biến đổi giữa frame hiện tại và frame dùng để vẽ (khớp các điểm đặc trưng trên nền tĩnh), rồi dời vạch theo.

Chi tiết và bảng 17 tình huống ở Phần B, mục B2.

### A6. Vì sao video chậm, và cấu hình nên dùng

Đo trên laptop Core Ultra 5 125H, model exp06, imgsz 960, mỗi frame:

| Công đoạn | Chỉ CPU | GPU Intel (OpenVINO) |
|---|---|---|
| Model + tracker | 175–195 ms | khoảng 53 ms |
| Bù rung | khoảng 10 ms | khoảng 7 ms |
| Vẽ | khoảng 20 ms | khoảng 18 ms |
| **Tốc độ** | **khoảng 4 fps** (x0,3 thời gian thực, stride 2) | **khoảng 11 fps** (x0,7, stride 2; theo kịp với stride 3) |

**Nút thắt là model.** Video 30 fps với stride 2 cần xử lý 15 frame mỗi giây mới theo kịp, nên trên CPU video phát chậm khoảng 3–4 lần và trông giật.

| Máy | Thiết bị | imgsz | stride (video 30 fps) | Ảnh hiển thị/giây |
|---|---|---|---|---|
| Có card NVIDIA | GPU NVIDIA | 960 | 1 | 15 |
| Laptop Intel có Arc/Iris (đã cài `openvino`) | GPU Intel | 960 | 3 | 10 |
| Chỉ có CPU | CPU | 640 | 3 | 5, và xem video phát lại khi xong |

Nút **"Áp dụng cấu hình gợi ý"** tự đặt các giá trị trên. Video 60 fps thì stride gấp đôi.

### A7. Mẹo đặt vạch

Vạch là thứ **bạn được tự chọn**: không có vạch "đúng" duy nhất, chỉ có vạch giúp tracker và bộ đếm làm việc dễ hơn. Các mẹo dưới đây rút ra từ lần quét 25 vị trí × 16 video (`docs/count_presets.md`).

**Chọn chỗ đặt**
- **Cắt ngang dòng đi**, vạch gần vuông góc với hướng người và xe di chuyển. Đi song song với vạch thì điểm chân lượn quanh vạch, dễ sinh lượt ảo.
- **Chắn hết bề rộng lối đi** cần đếm (cả lòng đường lẫn vỉa hè, cả cổng chính lẫn cổng nhỏ). Đi vòng qua đầu mút vạch thì không được đếm.
- **Tránh chỗ đứng chờ**: hàng xe chờ ra cổng, người đứng nói chuyện, chỗ dắt xe. Đứng lâu trên vạch thì box rung qua lại; đây là nguyên nhân chính của "track quay đầu". Ở video đông giờ tan (v3, v7, v9, v10, v12), không vị trí nào tránh được hẳn, nên số đếm ở đó kém tin cậy nhất.
- **Cách mép ROI và mép ảnh một khoảng** (khoảng 5–10% chiều cao ảnh). Track vừa xuất hiện cần vài frame mới ổn định (k), và phía lúc mới sinh không được tính là một lượt. Vạch sát chỗ đối tượng mới xuất hiện sẽ bỏ sót.
- **Chỗ nhìn rõ, ít che khuất**: tránh tán cây, mái che, cột. Bị che thì tracker mất dấu rồi gán ID mới ngay tại vạch ("đứt gần vạch"), dễ sót hoặc đếm hai lần.
- **Chỗ dòng đi đều một hướng**, tránh ngã rẽ và vòng quanh bồn cây. Nếu ngay sau vạch mọi người rẽ, có thể **nghiêng vạch theo hướng rẽ**: ở cổng D3, các vạch tốt nhất đều nghiêng khoảng 5–10° vì người vào cổng rẽ trái ngay.

**Chọn chiều**
- Mũi tên vàng chỉ phía **VÀO**. Chọn chiều nào là VÀO tùy câu hỏi bạn muốn trả lời (vào trường, vào bãi xe, xuống hầm…). Bấm **⇄ Đảo chiều** để đổi; số lượt không đổi, chỉ đổi nhãn VÀO và RA.

**Tự kiểm tra sau khi chạy**
- **Track quay đầu** nhiều (quá vài % số lượt): vạch đang ở chỗ đứng chờ hoặc chỗ rẽ. Dời vạch vài chục pixel về phía dòng đi đều hơn.
- **Đổi m** (ví dụ từ 0,5% lên 1,5% chiều cao) mà số lượt thay đổi mạnh: điểm chân đang lượn quanh vạch. Vị trí tốt thì số lượt gần như không đổi.
- **Có tracks.csv rồi thì đổi vạch không cần chạy lại model**: `scripts/count_video.py --from-tracks` đếm lại trong vài giây (mục B4).

**Vạch gợi ý (★)** của 16 video được chọn bằng `scripts/tune_line.py` theo đúng các tiêu chí trên. Script đặt một vạch mồi ngang lối đi chính, thử 25 vị trí và góc quanh đó trên quỹ đạo thật của 180 giây đầu, rồi giữ vạch có nhiều lượt "sạch" nhất (ít track quay đầu, ít track đứt ngay tại vạch, ít phụ thuộc m). Đây là điểm xuất phát, cứ sửa nếu bạn cần đếm chỗ khác. Bảng kết quả và giới hạn (chưa có đếm tay) ở `docs/count_presets.md`.

### A8. Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| Ô thiết bị chỉ có CPU dù máy có card NVIDIA | Đang dùng PyTorch bản CPU. Cài bản CUDA theo `docs/team_setup.md` mục 4, rồi kiểm tra bằng `python scripts/check_setup.py` |
| Không có lựa chọn "GPU Intel" | Cài `pip install -r requirements-intel.txt` (gói `openvino`). Lần đầu chạy mất 10–20 s để chuẩn bị model |
| Model ghi "chưa có trọng số" | Tải file `.pt` từ Drive `DL-traffic/exports/weights/` vào thư mục `weights/` (xem `weights/README.md`) |
| Không thấy video trong danh sách | Chép video vào thư mục `video/` của repo, hoặc kéo thả video vào ô tải lên |
| Báo lỗi cổng 7860 đang bận | Đang có một giao diện khác chạy. Đóng cửa sổ lệnh đó (hoặc Ctrl + C) rồi mở lại |
| Video kết quả không phát | Thiếu `imageio-ffmpeg`, video được ghi bằng mp4v mà trình duyệt không phát được. Chạy `pip install -r requirements-app.txt`. File vẫn tải về xem bằng VLC được |
| Video chạy chậm, giật | Xem dòng trạng thái: công đoạn nào tốn nhiều ms nhất. Dùng GPU, giảm imgsz, tăng stride, giảm số ảnh hiển thị (mục A6) |
<!-- APP_HELP_END -->

## Phần B — Chi tiết kỹ thuật

Code: [`app/demo.py`](../app/demo.py) (giao diện), [`src/gatecount/analyzer.py`](../src/gatecount/analyzer.py) (chạy model trên video, vẽ, ghi video), [`src/gatecount/counting.py`](../src/gatecount/counting.py) (lõi đếm), [`src/gatecount/devices.py`](../src/gatecount/devices.py) (chọn thiết bị, OpenVINO), [`configs/models.yaml`](../configs/models.yaml) (danh sách model), [`scripts/count_video.py`](../scripts/count_video.py) (CLI dùng chung code với giao diện).

### B1. Hai chức năng đo hai đại lượng khác nhau

| | Mật độ (detect theo frame) | Lưu lượng (đếm qua vạch) |
|---|---|---|
| Đại lượng | Bao nhiêu vật **đang có** trong khung | Bao nhiêu vật **đi qua** trong một khoảng thời gian |
| Tracker | Không cần (`predict`, conf của model) | ByteTrack: một xe xuất hiện ở 50 frame vẫn chỉ là **1** lượt |
| File | `per_frame_counts.csv`, `summary.csv` | `events.csv`, `counts.csv`, `summary_per_minute.csv`, `tracks.csv`, `run_config.json` |

Hai số ghép lại cho biết tình trạng giao thông:
- **đông mà lưu lượng thấp** nghĩa là ùn tắc;
- **đông mà lưu lượng cao** nghĩa là đông nhưng vẫn thông.

### B2. Logic đếm qua vạch

#### B2.1 Khái niệm

- **Vạch** là **đoạn thẳng** P1–P2, không phải đường thẳng vô hạn. Vật đi vòng qua đầu mút thì không bị đếm, nên vẽ vạch chỉ chắn một lối là đủ.
- **Điểm neo** A là **tâm cạnh đáy box**, tức điểm chân chạm đất.
  - Vạch được vẽ trên mặt đường, nên so điểm chân với vạch là đúng hình học.
  - Không dùng tâm box: ở góc quay cao, tâm box của người lệch xa khỏi chân, nên cùng một vị trí đứng nhưng người cao và người thấp sẽ có "tâm" ở hai phía khác nhau của vạch.
- **Khoảng cách có dấu** d = (P2 − P1) × (A − P1) / |P2 − P1|, tính bằng px. d > 0 là phía **VÀO**: bên phải khi nhìn theo hướng P1 → P2 trên màn hình, đúng chiều mũi tên.
- **Dải trễ ±m**, mặc định m = 1% chiều cao frame, khoảng 11 px với video 1080p.
  - Phía của điểm neo được rút gọn thành: s = +1 nếu d > m, s = −1 nếu d < −m, **s = 0 nếu |d| ≤ m** (đang ở trên vạch, chưa rõ phía).
  - Dải trễ là một "**vạch kép ảo**" rộng 2m: muốn được đếm, vật phải đi hết qua cả dải.
  - Trên giao diện, dải này được tô vàng nhạt quanh vạch.

#### B2.2 Máy trạng thái của mỗi track

| Trường | Ý nghĩa |
|---|---|
| `side` | Phía **đã xác nhận** gần nhất (+1 hoặc −1); chưa có khi track mới sinh và còn ở trong dải |
| `last_pt` | Điểm neo cuối cùng còn ở phía `side` |
| `cand_n`, `cand_first` | Số frame liên tiếp ở phía ngược, và điểm đầu tiên ở phía ngược |
| `n_obs` | Số frame track đã được thấy |
| `votes` | Tổng conf theo lớp, dùng để bỏ phiếu lớp |
| `n_person`, `on_vehicle_n` | Số frame track mang lớp person, và số frame trong đó điểm neo nằm trong box xe |

Mỗi frame, với từng track đang thấy:

1. Tính s. Nếu có bù rung, điểm neo được đưa về hệ tọa độ của frame tham chiếu trước khi tính.
2. **s = 0**: không làm gì, `cand_n` giữ nguyên.
3. **Chưa có `side`**: gán `side = s`. Đây là **phía khi sinh**, và phía này **không bao giờ** được tính là một lượt.
4. **s = side**: track vẫn ở phía cũ. Cập nhật `last_pt = A`, reset `cand_n = 0`. Nếu trước đó track chỉ thò sang phía kia một chút rồi rút lại, thì coi như không đi qua.
5. **s ≠ side**: tăng `cand_n`. Khi `cand_n` đạt **c** (mặc định 2), kiểm tra **đoạn `last_pt` → điểm đầu tiên ở phía mới có cắt đoạn vạch P1–P2 không**:
   - Cắt: tạo một lượt. Chiều là −1 → +1 = **VÀO**, +1 → −1 = **RA**. Thời điểm của lượt là frame đầu tiên ở phía mới.
   - Không cắt (đi vòng qua đầu mút): chỉ đổi `side`, không đếm.
   
   Sau đó gán `side = s`.
6. Lượt được **đếm ngay** nếu track đã sống ít nhất **k** frame (mặc định 5). Nếu chưa, lượt ở trạng thái **chờ**:
   - được đếm khi track đủ k frame;
   - **bị hủy** nếu track kết thúc trước đó;
   - nếu có một lượt chờ VÀO rồi một lượt chờ RA, **cả hai bị hủy**.

**Hệ quả:** vì `side` lật sau mỗi lượt, các lượt của một track **luôn xen kẽ** VÀO, RA, VÀO… Box rung không thể tạo ra hai lượt VÀO liền nhau.

Một track **kết thúc** khi không được thấy quá `track_buffer` frame xử lý (mặc định 60, bằng `track_buffer` của ByteTrack). Lúc đó nhóm của track được chốt lần cuối, và các lượt còn chờ bị hủy.

#### B2.3 Qua vạch rồi đi ra lại thì tính thế nào?

**Quy tắc: đếm theo LƯỢT QUA VẠCH, không đếm theo đối tượng.**
- Một vật đi vào rồi quay ra được tính **1 VÀO + 1 RA**, **RÒNG = 0**.
- Bảng kết quả có ba cột **VÀO / RA / RÒNG**. Các lượt của track quay đầu được gắn cờ `uturn` (cột "Quay đầu" trong nhật ký); trạng thái hiện thêm "số track quay đầu".

Vì sao chọn cách này:
- Khớp với cách đếm tay: người đếm ghi mỗi lần thấy vật đi qua vạch.
- Đúng nghĩa lưu lượng: chiếc xe quay đầu thực sự đã chiếm vạch hai lần.
- **Bất biến kiểm thử được.** Với mỗi track (khi không có lượt bị hủy), RÒNG = (phía cuối − phía khi sinh) / 2. Vì vậy số **ròng** luôn bằng con số của cách "đếm theo đối tượng"; cách đếm lượt chỉ thêm thông tin chứ không làm sai số ròng. Test `test_invariant_net_equals_final_minus_birth_side` kiểm tra điều này trên 200 quỹ đạo ngẫu nhiên.

#### B2.4 Bảng 17 tình huống

Mỗi dòng là một test trong `tests/test_counting.py`.

| # | Tình huống | Kết quả | Cơ chế |
|---|---|---|---|
| 1 | Vào qua vạch rồi đi tiếp, ra khỏi khung hình | **+1 VÀO** | Ra khỏi khung không phải qua vạch; lượt đã đếm được giữ khi track kết thúc |
| 2 | Vào rồi quay đầu đi ra | **+1 VÀO, +1 RA**, ròng 0, cờ quay đầu | Mỗi lần đi hết qua dải trễ và đủ c frame là một lượt |
| 3 | Vào, ra, vào (lưỡng lự) | VÀO 2, RA 1, ròng +1 | Các lượt xen kẽ |
| 4 | Thò qua vạch 1 frame rồi rút lại | Không đếm | Chưa đủ c = 2 frame xác nhận |
| 5 | Đứng ngay trên vạch, box rung | Không đếm | Điểm neo nằm trong dải ±m nên s = 0 |
| 6 | Đứng sát vạch, rung qua lại hai biên dải | Chỉ đếm khi ở phía mới ít nhất c frame | Dải trễ cộng frame xác nhận. Frame nằm trong dải không làm reset bộ đếm xác nhận |
| 7 | Đi vòng qua ngoài đầu mút | Không đếm, nhưng cập nhật `side` | Kiểm tra hai đoạn cắt nhau |
| 8 | Track sinh ra khi đã ở bên trong | Không đếm VÀO; nếu sau đó đi ra thì đếm RA | Phía khi sinh không phải là một lượt |
| 9 | Đổi ID **sau** khi qua vạch | Đếm 1 lần, **không đếm đôi** | ID mới sinh ở bên trong (luật 8) |
| 10 | Đổi ID **trong lúc** qua vạch | **Sót** một lượt | Giới hạn đã biết. Giảm bằng `track_buffer` 60 và đặt vạch ở chỗ thoáng |
| 11 | Bị che vài frame, hiện lại ở phía kia, **cùng ID** | Đếm | Đoạn nối `last_pt` (trước khi bị che) với điểm mới cắt vạch |
| 12 | Qua vạch khi track mới sống chưa đủ k frame | Chờ: đủ k thì đếm, chết sớm thì hủy | Lọc box chớp nháy (FP) mà không bỏ sót vật đi nhanh |
| 13 | Lượt chờ VÀO rồi lượt chờ RA | Cả hai bị hủy | Gần như chắc chắn là nhiễu |
| 14 | Stride lớn, vật nhảy qua cả dải trong một bước | Đếm | Chỉ so phía, không cần có frame nằm trong dải |
| 15 | Camera trôi | Đếm đúng | Điểm neo được đưa về hệ tham chiếu; vạch đứng yên trong hệ đó |
| 16 | Lớp đổi giữa chừng (xa bị gọi là xe đạp, gần là xe máy) | Lớp được chốt lúc đếm bằng phiếu có trọng số conf trên lịch sử track; `final_group` ghi lớp chốt cuối đời track | Bỏ phiếu theo track |
| 17 | Người ngồi trên xe máy qua vạch | +1 xe máy, +1 **người trên xe**; người đi bộ không tăng | Mục 3.5 |

#### B2.5 Người lái và người đi bộ

Theo quy ước COCO, người lái là một box `person` riêng.
- Ở mỗi frame, một box person được coi là "**trên xe**" nếu điểm neo của nó nằm trong một box xe máy hoặc xe đạp đã nới thêm 15%.
- Track có hơn 50% số frame person "trên xe" là **người trên xe**, còn lại là **người đi bộ**.
- Giới hạn đã biết: người **dắt** xe đạp cũng có thể bị xếp vào nhóm "trên xe".

#### B2.6 Bù rung camera

- Ảnh tham chiếu là **frame dùng để vẽ vạch**. Keypoint ORB được lấy ở **mọi chỗ trừ các box detect được** trên ảnh đó, vì người và xe đang đi không phải nền tĩnh. Nhờ vậy không cần ROI vẽ sẵn, và cách làm dùng được cho mọi video.
- H (frame → tham chiếu) được tính **mỗi 10 frame xử lý** (`stab_every`), dùng lại cho các frame ở giữa. Camera trôi chậm (vài chục px mỗi phút), còn một lần ORB + RANSAC (ảnh rộng 960 px, 5000 điểm) tốn khoảng 140 ms, ngang với cả model. Đã thử giảm xuống 640 px / 3000 điểm: chỉ khớp được 15/60 frame của v12, so với 60/60 ở 960 / 5000, nên giữ 960 / 5000.
- Khi khớp thất bại, dùng lại H gần nhất. Số lần thất bại hiện trên dòng trạng thái.
- Điểm neo được đưa về hệ tham chiếu để xét qua vạch và xét nằm trong ROI. Vạch và ROI được chiếu ngược ra frame (qua H⁻¹) để vẽ, nên chúng nhìn như bám theo cổng.

#### B2.7 Ngưỡng conf khi tracking

Model detect với `conf = 0.1`, vì ByteTrack cần cả box conf thấp cho tầng ghép thứ hai: nhờ đó giữ được ID khi vật bị che. conf gợi ý của model (chọn theo F1 trên val) được dùng làm `track_high_thresh` và `new_track_thresh`, ghi vào file `bytetrack_run.yaml` của lần chạy (sinh từ `configs/tracker/bytetrack.yaml`).

#### B2.8 Tracker riêng cho mỗi lần chạy

Mỗi lần chạy có **một BYTETracker riêng**: `model.predict` (conf 0,1), rồi `tracker.update`, rồi cắt box theo khung ảnh. Đây đúng là các bước `model.track` của ultralytics làm bên trong. Không gọi thẳng `model.track` vì tracker của nó nằm trong model, mà model lại được dùng chung giữa các lần chạy và giữa hai tab: tab kia chạy là tracker bị tạo lại, và lần chạy đang tạm dừng mất hết ID.

Đã đối chiếu trên 60 frame của video 12 (khoảng 100–130 đối tượng mỗi frame): ID, box và conf trùng khớp 100% với `model.track`, nên số đếm không đổi so với trước. Mỗi lần suy luận giữ một khóa (`INFER_LOCK`), để hai tab chạy cùng lúc không gọi model đồng thời.

### B3. Kiểm chứng trên v12 (cổng góc cao, exp06, 30 s đầu, stride 2)

**Vị trí vạch quan trọng hơn tham số.** Bảng dưới đếm lại cùng một tập track (`--from-tracks`, không chạy lại model) với 3 vị trí vạch.

| Vạch | m (px) | c | Xe máy VÀO / RA | Người trên xe VÀO / RA | Track quay đầu |
|---|---|---|---|---|---|
| Ngay trong cổng, nơi hàng xe đứng chờ | 11 | 2 | 10 / 18 | 13 / 36 | **10** |
| | 25 | 2 | 4 / 12 | 9 / 27 | 4 |
| | 40 | 2 | 1 / 8 | 3 / 21 | 0 |
| **Trong sân, sau gốc cây** (dòng xe đã chạy đều) | 11 | 2 | **1 / 28** | 2 / 32 | 1 |
| | 25 | 4 | 1 / 28 | 2 / 29 | 1 |
| | 40 | 4 | 0 / 27 | 2 / 28 | 1 |
| Giữa sân, chỗ xe vòng quanh bồn cây | 11 | 2 | 19 / 32 | 23 / 33 | 7 |

- **Vạch đặt ở chỗ người và xe đứng chờ:**
  - box bị che từ phía dưới nên cạnh đáy nhảy, và ByteTrack đổi ID giữa các xe đứng sát nhau;
  - kết quả là con số thay đổi mạnh theo m, và có nhiều track "quay đầu" giả.
- **Vạch đặt ở chỗ dòng đi đều:** con số gần như **không đổi** khi thay m và c.
- **Cách chọn vạch, dùng được cho mọi video:**
  - đặt ở chỗ người và xe đi đều một hướng; tránh chỗ đứng chờ và chỗ rẽ;
  - sau khi chạy, đếm lại bằng `--from-tracks` với vài giá trị m. Con số ổn định và ít track quay đầu thì vạch tốt.

**Đối chiếu với `ObjectCounter` của ultralytics** (cùng model, cùng ByteTrack, vạch trong sân). ObjectCounter dùng tâm box, không có ROI và không có ngưỡng k.

| | Bộ đếm của nhóm (RA / VÀO) | ObjectCounter (IN / OUT; quy ước chiều ngược lại) |
|---|---|---|
| Xe máy | 28 / 1 | 28 / 1 |
| Người (đi bộ + trên xe) | 47 / 9 | 41 / 10 |

Xe máy khớp tuyệt đối. Số người lệch khoảng 10%; nguyên nhân là chọn điểm neo khác nhau (tâm box hay chân) và việc lọc theo ROI.

Phần đánh giá chính thức vẫn là **sai số so với đếm tay** (bước I). Nhóm đếm tay phải theo đúng quy ước ở mục B2.3: đếm lượt; vật quay đầu thì tính cả VÀO lẫn RA.

### B4. CLI: chạy lại và tinh chỉnh không cần giao diện

```powershell
# chạy lại y hệt một lần chạy trên giao diện
C:/Users/TOAN/miniconda3/envs/traffic-yolo/python.exe -X utf8 scripts/count_video.py --video "video/video 12.mp4" --config work/demo/<thư mục>/run_config.json --out work/demo/rerun
```

```powershell
# đếm lại từ tracks.csv với vạch hoặc tham số khác (vài giây, không chạy model)
C:/Users/TOAN/miniconda3/envs/traffic-yolo/python.exe -X utf8 scripts/count_video.py --from-tracks work/demo/<thư mục> --line 1050 330 1150 1000 --margin 25 --k 8
```

Cùng một `run_config.json` thì giao diện và CLI cho ra cùng con số, vì cả hai gọi chung `analyzer.CountJob`.
