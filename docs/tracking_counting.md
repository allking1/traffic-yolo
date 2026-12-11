# Theo vết (ByteTrack) và đếm lượt qua vạch

Tài liệu giải thích cơ chế theo vết và đếm mà giao diện demo đang dùng, để đọc lại và dùng cho báo cáo. Nội dung gồm:
- ByteTrack hoạt động thế nào;
- khi nào một đối tượng được tính là "qua vạch";
- tác động của các thông số k, c, m;
- giao diện tính VÀO, RA, RÒNG và quay đầu ra sao (có ví dụ chạy bằng code thật);
- ưu và nhược điểm;
- so sánh với các tracker khác.

Code liên quan:
- [`src/gatecount/counting.py`](../src/gatecount/counting.py): lõi đếm, không phụ thuộc model hay giao diện;
- [`configs/tracker/bytetrack.yaml`](../configs/tracker/bytetrack.yaml): cấu hình tracker;
- [`app/demo.py`](../app/demo.py): các hàm `count_kpis`, `counts_table`, `events_table`.

Bảng 17 tình huống, mỗi tình huống có test riêng, nằm ở [`demo_guide.md` mục B2.4](demo_guide.md#b24-bảng-17-tình-huống).

---

## 1. Hai lớp tách biệt

```
YOLO              → ByteTrack                        → Bộ đếm (LineCounter)
tìm box mỗi frame   nối box qua các frame, gắn ID      quyết định ID nào đã qua vạch, theo chiều nào
                    ("box này vẫn là xe số 17")        thông số: k, c, m
```

**k, c, m không phải thông số của ByteTrack.** Chúng thuộc lớp đếm do nhóm tự viết.
- ByteTrack chỉ trả lời câu hỏi "box ở frame này và box ở frame trước có phải cùng một đối tượng không".
- Bộ đếm nhận chuỗi vị trí của từng ID và quyết định có tính một lượt qua vạch hay không.

Tách hai lớp như vậy có hai lợi ích:
1. **Đổi tracker không phải sửa logic đếm.**
2. **Đếm lại được trong vài giây** từ file `tracks.csv` đã lưu, với vạch, k, c, m khác, mà không phải chạy lại model (`scripts/count_video.py --from-tracks`). Cách chọn vạch, k, c, m gợi ý cho 16 video (`scripts/tune_line.py`) dựa đúng vào điểm này.

---

## 2. ByteTrack

### 2.1 Thuật ngữ

| Thuật ngữ | Nghĩa |
|---|---|
| **Track** | Một đối tượng đang được theo dõi, có ID cố định qua các frame |
| **Kalman filter** | Bộ lọc giả định vật đi với vận tốc gần như không đổi. Mỗi frame nó **dự đoán** vị trí box kế tiếp, rồi **sửa** dự đoán theo box thật mà YOLO tìm được. Nhờ vậy box mượt hơn, và vẫn đoán được vị trí khi vật bị che vài frame |
| **IoU** | Diện tích phần giao chia cho diện tích phần hợp của hai box. 1 là trùng khít, 0 là không chạm nhau. Dùng để đo box mới có khớp với vị trí dự đoán của track không |
| **Hungarian** | Thuật toán ghép cặp tối ưu: ghép N box với M track sao cho tổng chi phí (1 − IoU) nhỏ nhất, mỗi box chỉ thuộc một track |
| **ID switch** | Hai đối tượng bị tráo ID cho nhau, thường khi đi sát hoặc che nhau |
| **Fragmentation (đứt track)** | Một đối tượng bị chia thành nhiều track (nhiều ID) vì tracker mất dấu rồi mở track mới |

### 2.2 Một frame của ByteTrack

1. **Dự đoán:** Kalman đoán box mới cho mọi track đang có.
2. **Ghép tầng 1:** box có conf ≥ `track_high_thresh` được ghép với vị trí dự đoán theo IoU (dùng Hungarian).
3. **Ghép tầng 2:** box có conf thấp (từ `track_low_thresh` = 0,1 tới ngưỡng cao) được dùng để **cứu** các track chưa ghép được ở tầng 1.
   - Đây là ý tưởng chính của ByteTrack. Một xe bị che một nửa thường chỉ được YOLO cho conf khoảng 0,15. Các tracker cũ bỏ box này nên track bị đứt; ByteTrack vẫn giữ được ID.
4. **Mở track mới:** box chưa ghép được với track nào mà có conf ≥ `new_track_thresh` thì được cấp ID mới.
5. **Giữ track mất dấu:** track không ghép được vẫn được giữ trong `track_buffer` = 60 bước xử lý rồi mới xóa. Với video 30 fps và stride 3, đó là 6 giây. Nếu vật hiện lại trong khoảng này, nó giữ ID cũ.

Cấu hình thực tế:
- Model detect với `conf = 0.1`, vì tầng 2 cần cả box yếu. Mỗi lần chạy có một BYTETracker riêng, cho kết quả trùng khớp với `model.track` (xem [`demo_guide.md` mục B2.8](demo_guide.md#b28-tracker-riêng-cho-mỗi-lần-chạy)). Nhờ vậy lần chạy tạm dừng được rồi chạy tiếp mà không mất ID.
- `track_high_thresh` và `new_track_thresh` lấy theo conf gợi ý của model (chọn theo F1 trên tập val).
- Mỗi lần chạy, thông số được ghi vào file `bytetrack_run.yaml`.

---

## 3. Khi nào một đối tượng được tính là "qua vạch"

### 3.1 Điểm neo, khoảng cách có dấu, dải trễ

- **Điểm neo:** tâm cạnh đáy box, tức chỗ bánh xe hoặc bàn chân chạm đất.
  - Vạch được vẽ trên mặt đường, nên phải so điểm chạm đất với vạch.
  - Ở góc quay cao, tâm box của một người đứng lệch xa khỏi chân của người đó.
- **Vạch là đoạn thẳng P1 → P2,** không phải đường thẳng vô hạn.
- **Khoảng cách có dấu d** (đơn vị pixel) từ điểm neo tới vạch:
  - **d > 0** là phía **VÀO**: bên phải khi nhìn theo hướng P1 → P2. Trên giao diện, mũi tên vàng chỉ về phía này.
  - **d < 0** là phía **RA**.
  - Vạch vẽ ngang từ trái sang phải thì VÀO là đi xuống.
- **Dải trễ ±m:** khi |d| ≤ m, điểm neo được coi là "đang trên vạch, chưa rõ ở phía nào". Muốn được đếm, điểm neo phải đi **hết** qua dải này.
- **Bù rung:** điểm neo được đưa về hệ tọa độ của ảnh dùng để vẽ vạch (qua phép biến đổi H) rồi mới so với vạch. Vì vậy camera rung hay trôi không làm sai phía.

### 3.2 Bốn điều kiện để có một lượt

| # | Điều kiện | Chống lỗi gì |
|---|---|---|
| 1 | Điểm neo **đi hết qua dải trễ**: từ \|d\| > m ở một phía sang \|d\| > m ở phía kia | Box rung qua lại ngay trên vạch |
| 2 | Điểm neo ở phía mới đủ **c frame**. Frame nằm trong dải không làm mất số đếm; quay về phía cũ thì đếm lại từ 0 | Box nhảy một frame do bị che hoặc dính vào box khác |
| 3 | Đoạn nối điểm cuối ở phía cũ với điểm đầu ở phía mới **cắt đoạn vạch P1–P2** | Vật đi vòng qua đầu mút vạch |
| 4 | Track đã được thấy tổng cộng **≥ k frame**. Chưa đủ thì lượt ở trạng thái **chờ**: được đếm khi track đủ k frame, bị hủy nếu track biến mất trước | Track rác: box nhận nhầm chớp vài frame rồi tắt |

Ba quy tắc phụ:
- **Phía lúc track mới xuất hiện không bao giờ là một lượt.** Xe hiện ra ở bên trong (ví dụ bị đổi ID) không bị đếm VÀO.
- **Các lượt của một track luôn xen kẽ** VÀO, RA, VÀO… vì sau mỗi lượt, "phía hiện tại" của track lật lại. Một xe không thể bị đếm VÀO hai lần liền.
- **Một lượt chờ VÀO rồi một lượt chờ RA** (track còn non mà đã đi qua rồi đi lại) thì cả hai bị hủy, vì gần như chắc chắn đó là nhiễu.

### 3.3 Ví dụ từng bước

Thiết lập: video 30 fps, stride 3, tức 10 bước xử lý mỗi giây. Vạch ngang ở y = 500, vẽ từ trái sang phải, nên VÀO là đi xuống. m = 10 px, c = 2, k = 5.

| Bước | y điểm neo | d | Phía | Bộ đếm làm gì |
|---|---|---|---|---|
| 1 | 470 | −30 | RA | Ghi phía lúc xuất hiện là RA (không phải lượt) |
| 2 | 485 | −15 | RA | Vẫn phía cũ, nhớ điểm này làm "điểm cuối ở phía cũ" |
| 3 | 497 | −3 | trong dải | Bỏ qua |
| 4 | 508 | +8 | trong dải | Bỏ qua |
| 5 | 523 | +23 | VÀO | Ứng viên 1/2, nhớ điểm này làm "điểm đầu ở phía mới" |
| 6 | 538 | +38 | VÀO | Ứng viên 2/2 = c. Đoạn (y 485 → 523) cắt đoạn vạch, nên tạo lượt **VÀO**. Track đã được thấy 6 ≥ k = 5 lần, nên **đếm ngay** |

**Nếu box chỉ rung trên vạch,** với d lần lượt là −4, +6, −3, +7:
- m = 10: cả bốn giá trị đều nằm trong dải, không đếm gì. Đúng.
- m = 0 và c = 1: đếm VÀO, RA, VÀO, RA, tức 4 lượt ảo.

---

## 4. Tác động của k, c, m

| | Ý nghĩa | Quá nhỏ | Quá lớn |
|---|---|---|---|
| **m** (px) | Nửa bề rộng dải trễ | Box rung gần vạch sinh ra cặp VÀO + RA ảo, số track quay đầu tăng | Xe dừng hoặc quay đầu ngay trong dải không được đếm. Track bắt đầu hoặc kết thúc sát vạch bị sót |
| **c** (frame) | Số frame phải ở phía mới để xác nhận | Một frame box nhảy là đủ tạo lượt. Khi chọn thông số, thử c = 0,1 s (1 frame) thì số track quay đầu **tăng gần gấp đôi** | Xe nhanh vừa qua vạch đã ra khỏi khung hoặc bị che, không kịp xác nhận nên bị sót. Số đếm cũng hiện trễ c frame |
| **k** (frame) | Số frame tối thiểu một track phải được thấy | Track rác (box nhận nhầm chớp nháy) cũng được đếm | Xe thật có track ngắn (đi nhanh, bị che, bị đổi ID) bị sót |

**k và c phụ thuộc stride.** Hai thông số này tính theo số frame đã xử lý: số giây = số frame × stride / fps.
- Nếu đổi stride giữa chừng (tạm dừng rồi chạy tiếp), mỗi frame đã xử lý được tính theo **trọng số** = stride của frame đó / stride hiện tại, để k, c giữ đúng số giây trên cả video.
- Ví dụ: c = 2 ở stride 3 là 0,2 s; cũng c = 2 đó ở stride 1 chỉ còn 0,067 s.
- Vì vậy cấu hình gợi ý lưu k và c theo **giây** (`configs/count_presets.yaml`), và giao diện tự quy đổi ra frame khi đổi stride.
- Giới hạn của thanh trượt cũng giãn theo fps và stride: k tối đa 5 s, c tối đa 2 s.

**Cách chọn giá trị gợi ý** (`scripts/tune_line.py`; kết quả ở [`count_presets.md`](count_presets.md)):
- Quét c ∈ {0,2; 0,3; 0,5} s và m ∈ {0,5–3}% chiều cao ảnh.
- Chọn vùng mà số lượt **ít thay đổi nhất** khi xê dịch thông số (gọi là vùng ổn định), rồi lấy c, m lớn nhất trong vùng đó.
- k là giá trị lớn nhất mà vẫn giữ ≥ 98% số lượt.
- Đây là **tiêu chí thay thế** khi chưa có số đếm tay. Khi có số đếm tay, sẽ chấm lại bằng sai số đếm.

---

## 5. Giao diện tính VÀO, RA, RÒNG, quay đầu như thế nào

### 5.1 Đếm theo lượt, không theo đối tượng

Mỗi lần một track qua vạch theo đúng 4 điều kiện ở mục 3.2 là **một lượt**.
- Một xe đi vào rồi quay ra tạo **2 lượt**: 1 VÀO và 1 RA.
- Cách này khớp với cách đếm tay (thấy xe qua vạch lần nào thì ghi lần đó) và với nghĩa của lưu lượng (xe quay đầu thật sự đã đi qua vạch hai lần).
- **Số ròng vẫn đúng như khi đếm theo đối tượng.** Với mọi track, RÒNG = (phía cuối − phía lúc xuất hiện) / 2. Test `test_invariant_net_equals_final_minus_birth_side` kiểm tra điều này trên 200 quỹ đạo ngẫu nhiên.

### 5.2 Mỗi lượt được xếp vào nhóm nào

Lớp của track được **bỏ phiếu theo cả quá trình**: cộng conf của từng lớp qua mọi frame, lớp có tổng lớn nhất thắng. Một xe ở xa bị gọi là xe đạp vài frame, đến gần được gọi là xe máy, vẫn được tính là xe máy.

Có 4 nhóm:

| Nhóm | Quy tắc |
|---|---|
| **Xe máy**, **Xe đạp** | Track có lớp thắng là motorbike / bicycle |
| **Người trên xe** | Track person có hơn 50% số frame với điểm chân nằm trong box xe máy hoặc xe đạp (box được nới thêm 15%) |
| **Người đi bộ** | Các track person còn lại |

Theo quy ước COCO, người lái là một box person riêng. Vì vậy **một xe máy chở 2 người qua vạch** cho ra 1 lượt xe máy và 2 lượt người trên xe.

### 5.3 Các số trên giao diện (tab ③ Lưu lượng)

| Số trên giao diện | Công thức |
|---|---|
| **Phương tiện VÀO / RA** | Tổng lượt VÀO / RA của xe máy và xe đạp |
| **Phương tiện RÒNG** | Phương tiện VÀO − Phương tiện RA: số xe ở phía bên trong tăng thêm bao nhiêu |
| **Người VÀO / RA / RÒNG** | Tương tự, cộng người đi bộ và người trên xe |
| **Tổng lượt qua vạch** | VÀO + RA của **cả bốn nhóm**. Một xe máy có người lái được tính 2 lượt ở đây (1 xe, 1 người) |
| **Track quay đầu** | Số **track** (không phải số lượt) có cả lượt VÀO lẫn lượt RA đã được đếm |
| **Bảng theo nhóm** | VÀO, RA, RÒNG, Tổng lượt của từng nhóm |
| **Nhật ký** | 40 lượt gần nhất, mỗi dòng gồm: Lúc (s), ID, Nhóm, Chiều, Quay đầu. **Lúc (s)** là thời điểm của frame đầu tiên ở phía mới, tức lúc thật sự qua vạch, chứ không phải lúc được xác nhận (trễ c frame) |
| **Trên ảnh** | Box của track vừa được đếm có viền sáng trong 4 bước xử lý; vạch chuyển xanh lá ở đúng frame có lượt mới; góc ảnh có bảng "VÀO x · RA y" cho từng nhóm |

Lượt **chờ** và lượt **bị hủy** không hiện trên giao diện. Chúng chỉ được ghi trong `events.csv` (cột `status`: `counted` / `pending` / `cancelled`) để phân tích lỗi.

### 5.4 Ví dụ cụ thể: 5 đối tượng trong 1,4 giây

Ví dụ được chạy bằng đúng `LineCounter` của dự án. Thông số: vạch ngang y = 500 (VÀO là đi xuống), m = 10, c = 2, k = 5, stride 3 ở 30 fps.

| ID | Đối tượng | Đường đi của điểm neo (y qua các bước) |
|---|---|---|
| 7 | Xe máy | 440 → 635, mỗi bước xuống 15 px |
| 8 | Người lái xe số 7 | Chân nằm trong box xe 7, đi cùng xe |
| 12 | Người đi bộ | 470 → 520, đứng lại, rồi quay lên 455 |
| 30 | Box "xe đạp" nhận nhầm, conf 0,3 | Chỉ sống 4 bước: 480 → 512 → 525 → 530 rồi biến mất |
| 40 | Người đứng ngay trên vạch | 494–507, rung quanh y = 500 |

**Diễn biến trên giao diện:**

| Lúc | Sự kiện | Giao diện thay đổi |
|---|---|---|
| bước 5 (0,5 s) | ID 30 đã ở phía VÀO đủ 2 frame, nhưng mới sống 3 frame (< k = 5) | Không đổi gì: lượt này đang **chờ** |
| bước 6 (0,6 s) | ID 12 qua vạch đi xuống, đủ c, đã sống 6 frame | Người VÀO 1. Nhật ký thêm dòng: `0,5 s · ID 12 · Người đi bộ · VÀO` |
| bước 7 (0,7 s) | ID 7 (xe máy) qua vạch | Phương tiện VÀO 1 |
| bước 8 (0,8 s) | ID 8 (người lái) qua vạch, trễ hơn xe một bước vì chân người lái nằm cao hơn bánh xe 10 px | Người VÀO 2 |
| bước 12 (1,2 s) | ID 12 quay đầu, đi lên qua vạch | Người RA 1, Track quay đầu 1. Nhật ký thêm `1,1 s · ID 12 · RA · có`; dòng VÀO cũ của ID 12 cũng đổi thành "có" |
| hết đoạn | ID 30 biến mất khi chưa đủ k frame | Lượt chờ của nó bị **hủy**, giao diện không đổi |
| suốt đoạn | ID 40 rung với \|d\| ≤ 10 | Không bao giờ ra khỏi dải trễ, không đếm |

**Kết quả cuối cùng:**

| Nhóm | VÀO | RA | RÒNG | Tổng lượt |
|---|---|---|---|---|
| Người đi bộ | 1 | 1 | 0 | 2 |
| Người trên xe | 1 | 0 | +1 | 1 |
| Xe đạp | 0 | 0 | 0 | 0 |
| Xe máy | 1 | 0 | +1 | 1 |

Các thẻ KPI tương ứng:
- **Phương tiện:** VÀO 1, RA 0, RÒNG +1.
- **Người:** VÀO 2, RA 1, RÒNG +1.
- **Tổng lượt qua vạch:** 4, trong đó track quay đầu là 1.

`events.csv` có 5 dòng: 4 dòng `counted`, cộng 1 dòng `cancelled` của ID 30.

### 5.5 Đọc số "track quay đầu" thế nào

Quay đầu thật có xảy ra, ví dụ người ra cổng đón bạn rồi quay vào. Nhưng nếu số này **lớn so với tổng lượt**, thường là do vạch được đặt ở chỗ người hoặc xe đứng chờ hay rẽ, khiến box cứ qua lại vạch.
- Khi chọn thông số, các video đông (v3, v7, v9, v10, v12) có 47–72 track quay đầu. Đây là những video nên đếm tay để kiểm tra trước.
- Cách tự kiểm tra: đổi m lên gấp đôi. Nếu số lượt và số track quay đầu giảm mạnh, vạch đang nằm ở chỗ nhiễu và nên dời đi.

---

## 6. Ưu và nhược điểm

### 6.1 ByteTrack

**Ưu:**
- **Nhanh:** chỉ dùng hình học của box, không cần mạng CNN thứ hai. Cả pipeline đạt khoảng 11–12 fps trên iGPU Intel.
- **Giữ ID tốt khi xe bị che một phần** nhờ tầng 2 dùng box conf thấp. Điều này hợp với cảnh cổng trường đông xe.
- Ít thông số, có sẵn trong ultralytics, dễ giải thích.

**Nhược:**
- **Chỉ dựa vào chuyển động:** hai xe đi sát nhau rồi tách ra có thể bị tráo ID.
- **Kalman giả định đi thẳng và đều:** xe rẽ gấp hoặc quay đầu thì dự đoán lệch, dễ đứt track.
- **Stride lớn hoặc vật nhanh:** box ở hai bước xử lý liên tiếp chồng lên nhau ít (IoU thấp), nên track dễ đứt thành nhiều ID.

### 6.2 Bộ đếm

**Ưu:**
- Chống được box rung (nhờ m và c) và track rác (nhờ k).
- Không đếm VÀO hai lần liền cho một xe.
- Không đếm vật đi vòng qua đầu vạch.
- **Bị che ngay lúc qua vạch vẫn đếm được,** miễn là track giữ được ID (trong 60 bước): bộ đếm nối điểm cuối trước khi mất dấu với điểm đầu khi thấy lại.
- Stride lớn đến mức vật nhảy qua cả dải trong một bước vẫn đếm được, vì bộ đếm chỉ so phía.

**Nhược:**
- **Đổi ID đúng lúc qua vạch thì sót một lượt.** Track mới sinh ra ở phía bên kia, mà phía lúc xuất hiện không bao giờ được tính. Đây là lỗi nguy hiểm nhất. Cách giảm: `track_buffer` 60, và đặt vạch ở chỗ thoáng, ít che.
- **Tổng lượt cộng cả người lẫn xe,** nên khi báo cáo lưu lượng phải tách nhóm.
- Người **dắt** xe đạp có thể bị xếp vào nhóm "người trên xe".
- Thông số hiện được chọn bằng tiêu chí thay thế. Chưa đo được sai số so với đếm tay.

---

## 7. Dùng tracker khác có tốt hơn không?

| Tracker | Khác ByteTrack ở đâu | Với đề tài này |
|---|---|---|
| **SORT** | Chỉ dùng box conf cao, không có tầng 2 | Kém hơn khi bị che. Không nên dùng |
| **BoT-SORT** (có sẵn trong ultralytics, `botsort.yaml`) | ByteTrack cộng **GMC** (bù chuyển động camera bằng optical flow) và **ReID** tùy chọn (so khớp ngoại hình) | Ứng viên đáng thử nhất: chỉ cần đổi một file cấu hình. Tuy vậy, GMC trùng việc với bộ bù rung đã có, và tốn thêm thời gian mỗi frame |
| **DeepSORT / StrongSORT** | Thêm một CNN ReID chạy cho **từng box**, để nhận lại đối tượng sau khi bị che lâu | Ít lợi: học sinh mặc đồng phục, đội mũ bảo hiểm giống nhau, nên ngoại hình khó phân biệt. Mỗi frame có vài chục box thì sẽ chậm rõ trên iGPU. Cần thêm thư viện `boxmot` |
| **OC-SORT** | Sửa lỗi tích lũy của Kalman khi mất dấu lâu và khi vật đổi hướng | Có thể giúp khi xe quay đầu hoặc khi stride lớn. Không có sẵn trong ultralytics |

**Kết luận: giữ ByteTrack.** Có ba lý do:
1. Sai số đếm chủ yếu đến từ **detection**: xe nhỏ hoặc bị che bị bỏ sót, nên tracker nào cũng không có box để theo. Tracker chỉ cải thiện được phần đứt ID ngay tại vạch.
2. **Hạ stride** (tăng số frame xử lý mỗi giây) làm IoU giữa các bước cao hơn. Cách này thường giúp ByteTrack nhiều hơn đổi tracker, và không phải viết thêm code.
3. Chưa có số đếm tay, nên đổi tracker lúc này chỉ so được bằng tiêu chí thay thế (số track quay đầu, số track bị đứt), chưa chứng minh được tracker mới tốt hơn.

**Nếu cần phần so sánh cho báo cáo:**
- chạy BoT-SORT trên cùng 180 giây đầu của các video đông (v3, v9, v12), giữ nguyên vạch, k, c, m;
- so số lượt, số track quay đầu, số track bị đứt và tốc độ;
- khi có số đếm tay, so thêm sai số đếm (MAE).
