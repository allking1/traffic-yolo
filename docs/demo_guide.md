# Giao diện demo: detect theo frame và đếm lượt qua vạch

Code: [`app/demo.py`](../app/demo.py) (giao diện), [`src/gatecount/analyzer.py`](../src/gatecount/analyzer.py) (chạy model trên video), [`src/gatecount/counting.py`](../src/gatecount/counting.py) (lõi đếm), [`configs/models.yaml`](../configs/models.yaml) (danh sách model), [`scripts/count_video.py`](../scripts/count_video.py) (CLI dùng chung code với giao diện).

## 1. Cài và chạy

```powershell
C:/Users/TOAN/miniconda3/envs/traffic-yolo/python.exe -m pip install -r requirements-app.txt
```

```powershell
C:/Users/TOAN/miniconda3/envs/traffic-yolo/python.exe -X utf8 app/demo.py
```

Sau đó mở `http://127.0.0.1:7860`.
- Giao diện chỉ lắng nghe trên máy (`127.0.0.1`), không tạo link chia sẻ và đã tắt analytics của Gradio. Video có học sinh không rời khỏi máy.
- Kết quả mỗi lần chạy nằm trong `work/demo/<chế độ>_<video>_<thời điểm>/`. Thư mục `work/` không được commit.

**Các bước trên giao diện**
1. **Chọn model.** Thẻ mô tả cho biết model train trên dữ liệu nào: **D3** = cổng, **D7** = nhà giữ xe, **C8** = tầng hầm. Thẻ cũng ghi số test và conf gợi ý; ô conf tự nhận giá trị gợi ý này. Muốn dùng model ngoài danh sách thì chọn "Tự chọn file .pt…".
2. **Chọn video.** Chọn từ thư mục `video/`, hoặc tải lên.
3. **Chọn frame tham chiếu** bằng thanh trượt. Ở chế độ *Vạch đếm*, click **2 điểm** để tạo vạch. Ở chế độ *ROI*, click nhiều điểm (không bắt buộc), hoặc bấm **Nạp ROI có sẵn** nếu video đã đăng ký trong `configs/videos.yaml`. Mũi tên chỉ phía **VÀO**; bấm **Đảo chiều** để đổi.
4. Chạy một trong hai tab:
   - **Detect theo frame** cho biết **mật độ**: số box mỗi lớp trong từng frame.
   - **Đếm qua vạch** cho biết **lưu lượng**: số lượt VÀO / RA theo nhóm.
   
   Bấm **Dừng** thì vẫn lưu kết quả tới frame hiện tại.

**Tốc độ.** Máy chỉ có CPU (Core Ultra 5 125H).
- exp06 ở imgsz 960 mất khoảng 145 ms mỗi frame.
- Khi đếm có bật bù rung, tốc độ cả hệ thống khoảng **3 fps xử lý**. Với video 30 fps và stride 2, như vậy bằng khoảng 0,2 lần thời gian thực.
- Muốn nhanh hơn: tăng stride, hoặc dùng imgsz 640 (nhanh gấp đôi nhưng kém với vật nhỏ).

## 2. Hai chức năng đo hai đại lượng khác nhau

| | Detect theo frame | Đếm qua vạch |
|---|---|---|
| Đại lượng | **Mật độ**: bao nhiêu vật đang có trong khung | **Lưu lượng**: bao nhiêu vật đi qua trong một khoảng thời gian |
| Tracker | Không cần (`predict`, conf của model) | ByteTrack: một xe xuất hiện ở 50 frame vẫn chỉ tính **1** lượt |
| File | `per_frame_counts.csv`, `summary.csv` | `events.csv`, `counts.csv`, `summary_per_minute.csv`, `tracks.csv`, `run_config.json` |

Hai số ghép lại cho biết tình trạng giao thông:
- **đông mà lưu lượng thấp** nghĩa là ùn tắc;
- **đông mà lưu lượng cao** nghĩa là đông nhưng vẫn thông.

## 3. Logic đếm qua vạch

### 3.1 Khái niệm

- **Vạch** là **đoạn thẳng** P1–P2, không phải đường thẳng vô hạn. Vật đi vòng qua đầu mút thì không bị đếm, nên vẽ vạch chỉ chắn một lối là đủ.
- **Điểm neo** A là **tâm cạnh đáy box**, tức điểm chân chạm đất.
  - Vạch được vẽ trên mặt đường, nên so điểm chân với vạch là đúng hình học.
  - Không dùng tâm box: ở góc quay cao, tâm box của người lệch xa khỏi chân, nên cùng một vị trí đứng nhưng người cao và người thấp sẽ có "tâm" ở hai phía khác nhau của vạch.
- **Khoảng cách có dấu** d = (P2 − P1) × (A − P1) / |P2 − P1|, tính bằng px. d > 0 là phía **VÀO**: bên phải khi nhìn theo hướng P1 → P2 trên màn hình, đúng chiều mũi tên.
- **Dải trễ ±m**, mặc định m = 1% chiều cao frame, khoảng 11 px với video 1080p.
  - Phía của điểm neo được rút gọn thành: s = +1 nếu d > m, s = −1 nếu d < −m, **s = 0 nếu |d| ≤ m** (đang ở trên vạch, chưa rõ phía).
  - Dải trễ là một "**vạch kép ảo**" rộng 2m: muốn được đếm, vật phải đi hết qua cả dải.
  - Trên giao diện, dải này được tô vàng nhạt quanh vạch.

### 3.2 Máy trạng thái của mỗi track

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

### 3.3 Qua vạch rồi đi ra lại thì tính thế nào?

**Quy tắc: đếm theo LƯỢT QUA VẠCH, không đếm theo đối tượng.**
- Một vật đi vào rồi quay ra được tính **1 VÀO + 1 RA**, **RÒNG = 0**.
- Bảng kết quả có ba cột **VÀO / RA / RÒNG**. Các lượt của track quay đầu được gắn cờ `uturn` (cột "Quay đầu" trong nhật ký); trạng thái hiện thêm "số track quay đầu".

Vì sao chọn cách này:
- Khớp với cách đếm tay: người đếm ghi mỗi lần thấy vật đi qua vạch.
- Đúng nghĩa lưu lượng: chiếc xe quay đầu thực sự đã chiếm vạch hai lần.
- **Bất biến kiểm thử được.** Với mỗi track (khi không có lượt bị hủy), RÒNG = (phía cuối − phía khi sinh) / 2. Vì vậy số **ròng** luôn bằng con số của cách "đếm theo đối tượng"; cách đếm lượt chỉ thêm thông tin chứ không làm sai số ròng. Test `test_invariant_net_equals_final_minus_birth_side` kiểm tra điều này trên 200 quỹ đạo ngẫu nhiên.

### 3.4 Bảng 17 tình huống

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

### 3.5 Người lái và người đi bộ

Theo quy ước COCO, người lái là một box `person` riêng.
- Ở mỗi frame, một box person được coi là "**trên xe**" nếu điểm neo của nó nằm trong một box xe máy hoặc xe đạp đã nới thêm 15%.
- Track có hơn 50% số frame person "trên xe" là **người trên xe**, còn lại là **người đi bộ**.
- Giới hạn đã biết: người **dắt** xe đạp cũng có thể bị xếp vào nhóm "trên xe".

### 3.6 Bù rung camera

- Ảnh tham chiếu là **frame dùng để vẽ vạch**. Keypoint ORB được lấy ở **mọi chỗ trừ các box detect được** trên ảnh đó, vì người và xe đang đi không phải nền tĩnh. Nhờ vậy không cần ROI vẽ sẵn, và cách làm dùng được cho mọi video.
- H (frame → tham chiếu) được tính **mỗi 5 frame xử lý** (`stab_every`). Camera trôi chậm, còn ORB + RANSAC tốn khoảng 150 ms một lần, ngang với cả model.
- Khi khớp thất bại, dùng lại H gần nhất. Số lần thất bại hiện trên dòng trạng thái.
- Điểm neo được đưa về hệ tham chiếu để xét qua vạch và xét nằm trong ROI. Vạch và ROI được chiếu ngược ra frame (qua H⁻¹) để vẽ, nên chúng nhìn như bám theo cổng.

### 3.7 Ngưỡng conf khi tracking

`model.track` được gọi với `conf = 0.1`, vì ByteTrack cần cả box conf thấp cho tầng ghép thứ hai: nhờ đó giữ được ID khi vật bị che. conf gợi ý của model (chọn theo F1 trên val) được dùng làm `track_high_thresh` và `new_track_thresh`, ghi vào file `bytetrack_run.yaml` của lần chạy (sinh từ `configs/tracker/bytetrack.yaml`).

## 4. Kiểm chứng trên v12 (cổng góc cao, exp06, 30 s đầu, stride 2)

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

Phần đánh giá chính thức vẫn là **sai số so với đếm tay** (bước I). Nhóm đếm tay phải theo đúng quy ước ở mục 3.3: đếm lượt; vật quay đầu thì tính cả VÀO lẫn RA.

## 5. CLI: chạy lại và tinh chỉnh không cần giao diện

```powershell
# chạy lại y hệt một lần chạy trên giao diện
C:/Users/TOAN/miniconda3/envs/traffic-yolo/python.exe -X utf8 scripts/count_video.py --video "video/video 12.mp4" --config work/demo/<thư mục>/run_config.json --out work/demo/rerun
```

```powershell
# đếm lại từ tracks.csv với vạch hoặc tham số khác (vài giây, không chạy model)
C:/Users/TOAN/miniconda3/envs/traffic-yolo/python.exe -X utf8 scripts/count_video.py --from-tracks work/demo/<thư mục> --line 1050 330 1150 1000 --margin 25 --k 8
```

Cùng một `run_config.json` thì giao diện và CLI cho ra cùng con số, vì cả hai gọi chung `analyzer.CountJob`.
