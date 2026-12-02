# Kế hoạch dự án: đếm người & phương tiện qua cổng trường (YOLO)

Lập ngày 02/12/2026. **Hạn nộp 14/12/2026**, còn 13 ngày tính cả hôm nay.
Tài liệu này bổ sung cho `CLAUDE.md`. Chỗ nào hai file khác nhau thì theo file này, vì nó dựa trên kết quả khảo sát dữ liệu thật.

---

## 0. Khảo sát nhanh ngày 02/12 cho thấy gì

### Dataset có sẵn (`data/`, chỉ đọc)

| Dataset | Nguồn | Ảnh | Lớp gốc | Instance (train) | Ghi chú |
|---|---|---|---|---|---|
| **Intersection Traffic** | Roboflow v8, CC BY 4.0, camera ngã tư Hà Nội (Cửa Nam, Điện Biên Phủ…) | train 18 777 / valid 787 / test 775 | 0 bicycle, 1 bus, 2 car, 3 motorcycle | motorcycle 300k, car 104k, bus 7k, bicycle 4.2k | Mỗi frame train bị Roboflow augment thành **3 bản** (`.rf.<hash>`), nên chỉ có khoảng 6 300 frame gốc. Tách tập theo frame ngẫu nhiên nên valid/test **bị rò rỉ**, không dùng để đánh giá. |
| **SoICT-24** | SoICT Hackathon 2024 | `train_20241023`: 6 892 ảnh ngày + 4 629 ảnh đêm. `public test` 2 060 ảnh **không có nhãn** | 8 id: 0–3 (ngày), 4–7 (đêm). **Giả định** 0/4 motorbike, 1/5 car, 2/6 coach, 3/7 container, cần xác minh bằng mắt. | motorbike 81k, car 26k, coach 6.5k, container 14.7k | `train_old_20241016/daytime` và `/train` trùng nhau, đồng thời chứa toàn bộ `train_20241023`, nên **bỏ cả thư mục `train_old`**. Ảnh đêm cũng bị augment x2. |

**Ba vấn đề lớn:**
1. **Không có lớp `person`** ở cả hai dataset.
2. **Không có cảnh cổng trường.** Theo tiêu chí của cô, val/test phải là cảnh cổng, nên **bắt buộc tự gán nhãn frame cổng trường**.
3. Ở cả hai dataset, người đi bộ có trong ảnh nhưng **không được gán nhãn**. Nếu thêm lớp `person` mà dùng nguyên dataset như vậy, model sẽ học rằng người là nền. Mục 2 trình bày cách xử lý.

### Video cổng trường (`video/`): cùng góc quay, cùng cổng

| File | Bắt đầu quay | Dài | Dung lượng |
|---|---|---|---|
| video 1.mp4 | 29/09 07:57 | 1:00 | 131 MB |
| video 2.mp4 | 29/09 12:18 | 1:00 | 132 MB |
| video 3.MOV | 05/10 14:08 | 3:01 | 272 MB |
| video 4.MOV | 05/10 14:30 | 3:13 | 290 MB |

Tổng cộng chỉ khoảng 8 phút. **Đã thống nhất là nhóm quay thêm vào giờ cao điểm** (mục 4). Độ phân giải và fps sẽ đo ở bước 1.2, vì dung lượng khoảng 130 MB/phút gợi ý video 4K hoặc 60 fps.

---

## 1. Các quyết định đã chốt

| Vấn đề | Quyết định |
|---|---|
| Lớp nhãn | `0 person`, `1 bicycle`, `2 motorbike`, `3 car`, `4 large_vehicle` (gộp bus/coach/truck/container, vì xe lớn hiếm ở cổng trường và gộp lại giúp tránh lớp quá ít mẫu). Có thể tách hoặc gộp lại sau khi xem confusion matrix. |
| Người trên xe máy | **Chọn cách đơn giản nhất.** Giữ quy ước có sẵn của IT và SoICT (đã kiểm tra ngày 02/12): box `motorbike` bao luôn người lái, người lái không gán `person`. Không viết logic tách hoặc gộp riêng, trừ khi nó gây lỗi đếm rõ ràng. |
| Val / test | Chỉ dùng frame cổng trường do nhóm tự gán, tách theo video hoặc khối thời gian. |
| Train | Frame cổng trường (phần train) cộng với IT và SoICT đã ánh xạ lại lớp và **bổ sung nhãn person bằng pseudo-label**. |
| Hạ tầng | Local (Claude Code) ↔ GitHub ↔ Colab, với Drive làm kho chứa (mục 5). |
| Model | YOLO11s pretrained COCO, `imgsz=640`. So sánh phiên bản: YOLOv8s / YOLO11s / YOLO26s. |

---

## 2. Trả lời câu hỏi: "Thêm một dataset chỉ có nhãn người, nền không phải cổng trường, có được không?"

**Được, nhưng chỉ đưa vào tập train, và chỉ khi xử lý vấn đề *nhãn thiếu*.** Không thay được việc gán nhãn frame cổng trường.

- **Rủi ro:** dataset chỉ gán nhãn người thì xe máy và ô tô trong ảnh không có box. YOLO coi mọi vùng không có box là nền, nên những ảnh đó dạy model **bỏ sót xe**. Ở chiều ngược lại, IT/SoICT có người đi bộ không được gán nhãn, nên dạy model **bỏ sót người**. Đây là bài toán *partially annotated datasets*. Điều này khớp với ý đã ghi trong CLAUDE.md: "Đối tượng bị sót nhãn sẽ thành mẫu âm".
- **Cách xử lý (label completion bằng pseudo-label):** dùng model COCO lớn (`yolo11x.pt`, ngưỡng conf cao khoảng 0.5) để gán bổ sung các lớp còn thiếu:
  - với IT/SoICT: bổ sung `person`, bỏ những person đè lên xe máy (người lái);
  - với dataset người: bổ sung các lớp xe.
  Box giả có thể sai, nhưng **ít hại hơn nhiều so với để trống**.
- **Vì sao vẫn phải gán nhãn cổng trường:** (a) val/test phải phản ánh đúng cảnh thật, nếu không thì mAP không có ý nghĩa với đề tài; (b) frame cổng trường trong tập train mà thiếu box người cũng dạy model bỏ sót người.
- **Cách giảm công gán nhãn cổng trường:** COCO đã có sẵn đủ 5 lớp của mình (person, bicycle, motorcycle, car, bus/truck). Vì vậy ta **pre-label** frame cổng bằng `yolo11x` và gộp tự động người lái vào box xe máy. Nhóm chỉ cần **sửa** box chứ không phải vẽ từ đầu, ước tính 30–60 giây mỗi frame.
- **Đề xuất:** chưa thêm dataset người ngay. Baseline 1 dùng IT + SoICT (đã pseudo-label person) cộng frame cổng. Nếu AP của `person` trên test cổng thấp thì **thêm dataset người, ví dụ CrowdHuman hoặc lớp pedestrian của VisDrone, như một thí nghiệm riêng** (exp03). Như vậy ta có luôn số liệu để trả lời câu hỏi của cô: *"thêm dữ liệu hoặc lớp ảnh hưởng thế nào"*.

---

## 3. Lịch làm việc 02/12 → 14/12

✅ = điều kiện để coi là xong. 🎓 = phục vụ trực tiếp một tiêu chí chấm của cô (mục 3 trong CLAUDE.md).

### Giai đoạn A: Hạ tầng và dữ liệu (02–06/12)

**02/12 (T4): Hạ tầng và khảo sát**
- 1.1 Dựng repo và môi trường (chi tiết ở mục 5): `git init`, cấu trúc thư mục, conda env local, `requirements.txt` ghim version, `.gitignore`.
- 1.2 Script `scripts/inspect_videos.py`: đo độ phân giải, fps, số frame, và lưu 1 frame mẫu mỗi video.
- 1.3 Script `scripts/audit_dataset.py`, chạy cho cả IT và SoICT:
  - kiểm tra tọa độ box hợp lệ, file nhãn rỗng, ảnh thiếu nhãn;
  - thống kê instance theo lớp và theo kích thước box (nhỏ / vừa / lớn theo chuẩn COCO);
  - vẽ box lên khoảng 50 ảnh mỗi dataset, để **xác minh nghĩa của id lớp SoICT** và **quy ước box người lái**.
- ✅ Có `docs/dataset_stats.md` cùng ảnh minh họa. Repo đã push lên GitHub.

**03/12 (T5): Tạo frame cổng trường để gán nhãn**
- `scripts/extract_frames.py`: lấy mẫu frame từ 4 video, khoảng 1 frame mỗi 2 giây. Ưu tiên frame "quan trọng" theo **mật độ xe** (số box mà COCO detect được) và **độ khác biệt so với frame trước**, để không chọn các frame gần như trùng nhau. Mục tiêu khoảng 300 frame. 🎓 Đây là câu trả lời cho câu hỏi "có chọn khung hình quan trọng không".
- `scripts/prelabel_coco.py`: dùng `yolo11x` dự đoán, ánh xạ lớp COCO sang 5 lớp của mình, gộp person-trên-xe-máy vào box motorbike, rồi xuất nhãn YOLO.
- Upload lên Roboflow (bản free) kèm pre-label, chia việc sửa nhãn cho các thành viên theo từng video.
- **Song song (nhóm):** quay video mới (mục 4).
- ✅ Frame và pre-label đã có trên Roboflow, đã phân công người sửa.

**04/12 (T6): Dựng phần train từ dữ liệu công khai**
- `scripts/build_public_subset.py`:
  - bỏ bản augment trùng của IT (chỉ giữ 1 bản cho mỗi frame gốc);
  - ánh xạ lớp của IT và SoICT (ngày và đêm) sang 5 lớp;
  - pseudo-label `person` bằng `yolo11x`;
  - lấy mẫu con để tập train khoảng 12–15k ảnh (vừa ngân sách T4);
  - giữ khoảng 5% ảnh nền.
- 🎓 **Baseline 0:** chạy `yolo11s`, `yolov8s` và `yolo26s` COCO, **chưa fine-tune**, trên phần frame cổng đã sửa xong. Chạy được ngay vì COCO có đủ các lớp tương ứng, và **không tốn quota train**. Kết quả này cũng là phần đầu của mục so sánh kiến trúc.
- ✅ Có `public_v1` (thư mục và zip) cùng bảng thống kê, và có mAP của baseline 0.

**05–06/12 (T7–CN): Chốt `gate_v1`**
- Nhóm sửa nhãn xong, rồi export từ Roboflow sang YOLO.
- `scripts/build_gate_dataset.py`:
  - tách frame cổng theo video hoặc khối thời gian, khoảng 40% train / 25% val / 35% test, có khoảng đệm 10 giây giữa các khối;
  - ghép với `public_v1`; frame cổng train được **lặp lại x5** vì chỉ chiếm phần rất nhỏ so với dữ liệu công khai;
  - sinh `configs/data/gate_v1.yaml` duy nhất, rồi zip và đưa lên Drive.
- Smoke test trên Colab (3 epoch, 100 ảnh) và đo thời gian một epoch.
- ✅ Có `gate_v1.zip` trên Drive, smoke test chạy thông, có ước lượng thời gian train.

### Giai đoạn B: Train và đánh giá (07–09/12)

**07/12 (T2): Baseline 1**
- Colab: chạy `exp01_y11s_640_gatev1` với tham số mặc định và `patience=15`.
- Local, chạy song song: viết **tracking và logic đếm** (`scripts/count.py`, đặc tả ở mục 4 của CLAUDE.md). Có thể chạy thử bằng model COCO trước khi có model fine-tune.
- ✅ Có `results.csv` của exp01 trên Drive. `count.py` chạy được trên một đoạn video ngắn.

**08/12 (T3): Error analysis và thí nghiệm 2**
- 🎓 `scripts/analyze_errors.py`:
  - AP theo lớp và confusion matrix (gồm cột background);
  - trích các ca FP/FN, phân nhóm theo nguyên nhân: vật nhỏ ở xa, che khuất, đông, nhầm lớp, người lái, ánh sáng.
- Exp02: chỉ đổi **một** yếu tố, chọn theo nhóm lỗi lớn nhất. Ví dụ `imgsz=960` nếu lỗi chủ yếu là vật nhỏ, hoặc bổ sung dataset người nếu AP của person thấp.
- ✅ Có `docs/error_analysis.md` và các dòng exp01, exp02 trong `EXPERIMENTS.md`.

**09/12 (T4): Chạy đếm trên video và kỹ thuật tiền xử lý**
- Chạy `count.py` bằng model tốt nhất trên toàn bộ video, cả cũ và mới. Xuất video có ID, vạch đếm và số đếm vào/ra theo lớp.
- 🎓 **Kỹ thuật xử lý ảnh đầu vào, có số liệu chứng minh** (tiêu chí số 2 của cô, nên **nâng lên must-have**). Chọn 1–2 kỹ thuật theo đặc điểm video:
  - **ROI mask** để bỏ vùng ngoài cổng, giảm FP;
  - **CLAHE** nếu có video chiều tối hoặc ngược sáng;
  - **lấy mẫu frame** (stride) để đánh đổi giữa tốc độ và sai số đếm.
  So sánh mAP và sai số đếm khi bật và tắt từng kỹ thuật.
- ✅ Có video output và bảng so sánh tiền xử lý.

### Giai đoạn C: Đếm, tinh chỉnh và phân tích (10–11/12)

**10/12 (T5): Ground truth và tinh chỉnh đếm**
- Đếm tay 3 đoạn khoảng 1–2 phút mỗi đoạn, lấy từ **video thuộc tập test**, theo lớp và chiều. Nên có 2 người đếm cùng một đoạn để kiểm chéo.
- `scripts/tune_counting.py`: quét lưới `conf` × `iou` (NMS) × `min_track_len` × vị trí vạch, chọn theo **MAE đếm**, không chọn theo mAP.
- (Tùy quota) Exp03: so sánh YOLOv8s hoặc YOLO26s fine-tune với cùng cấu hình.
- ✅ Có bảng sai số đếm trước và sau khi tinh chỉnh.

**11/12 (T6): Phân tích giao thông và demo**
- `scripts/traffic_report.py`:
  - số đếm theo khung 1 phút / 5 phút và theo phiên (sáng, trưa, chiều, cao điểm);
  - thành phần phương tiện;
  - mức mật độ, tức số đối tượng trung bình trong ROI, phân ngưỡng "thoáng / đông / ùn".
- Xuất biểu đồ và video demo vào `exports/`.
- ✅ Thư mục `exports/` đủ hình cho báo cáo.

### Giai đoạn D: Báo cáo (12–14/12)

- **12–13/12:** báo cáo và slide.
  - 🎓 Kiến trúc YOLO, so sánh v8, 11 và 26: backbone/neck/head, anchor-free, NMS-free ở bản 26, cùng số liệu baseline 0 và exp03.
  - Phân tích dữ liệu, bảng thí nghiệm, error analysis.
  - Trả lời 4 câu hỏi của cô (mục 6 dưới đây).
- **14/12:** dự phòng, rà soát, nộp.

**Ngân sách GPU:** exp01, exp02, exp03 và 1 lần dự phòng, tức 4 lần train đầy đủ. Baseline 0 và toàn bộ việc tinh chỉnh đếm chạy ở chế độ inference, gần như không tốn quota.

**Nếu bị trễ, cắt theo thứ tự:** exp03 → CLAHE → dashboard. Không cắt baseline 0, error analysis, tiền xử lý (ROI), sai số đếm.

---

## 4. Hướng dẫn quay video bổ sung (nhóm, làm xong trước 06/12)

- **Đặt máy đúng vị trí và góc như 4 video cũ.** Cố định bằng chân máy, không zoom, không cầm tay.
- Quay các khung giờ khoảng **6:30–7:15**, **11:15–11:45**, **16:30–17:15**, thêm một khung giờ thấp điểm để so sánh. Mỗi đoạn **10–15 phút**.
- Dùng **1080p, 30 fps** là đủ. 4K chỉ làm nặng file và chậm xử lý.
- **Ghi lại giờ bắt đầu chính xác**, ngày và thời tiết vào `videos/recording_log.csv`. Đây là nhãn thời gian mà cô yêu cầu.
- Đặt tên file theo dạng `gate_YYYYMMDD_HHMM.mp4`.

---

## 5. Thiết kế hạ tầng Local ↔ GitHub ↔ Colab ↔ Drive

```
 Local D:\traffic-yolo (Claude Code)        GitHub (private repo)        Colab (GPU T4)
 ├─ viết code, kiểm tra dữ liệu (CPU)  ──push──►  code + configs  ──git pull──►  chạy scripts/
 ├─ data/, video/ (gốc, KHÔNG commit)                                      │
 └─ đọc runs/ qua Drive for desktop  ◄──────── sync ──── Google Drive ◄────┘ ghi runs/, exports/
                                                     DL-traffic/{datasets,videos,runs,exports}
```

### Cấu trúc repo

```
traffic-yolo/
├─ CLAUDE.md, PLAN.md, EXPERIMENTS.md, README.md
├─ requirements.txt          # ghim version: ultralytics==<x.y.z>, opencv-python, pandas, matplotlib
├─ environment.yml           # conda env local (Python 3.11, torch CPU)
├─ configs/
│  ├─ paths.yaml             # đường dẫn local vs Colab (tự nhận môi trường)
│  ├─ data/gate_v1.yaml      # data.yaml DUY NHẤT: tên và thứ tự lớp
│  ├─ classmap/              # it.yaml, soict.yaml, coco.yaml → 5 lớp
│  ├─ experiments/exp01.yaml # mọi tham số của một lần train
│  ├─ tracker/bytetrack.yaml
│  └─ counting/gate.yaml     # tọa độ vạch đếm, ROI, conf, iou, min_track_len
├─ scripts/                  # toàn bộ logic, chạy được bằng CLI
├─ src/gatecount/            # code dùng chung: classmap, geometry, voting, io
├─ notebooks/colab_train.ipynb   # mỏng: setup + gọi script
├─ docs/                     # dataset_stats.md, error_analysis.md, hình
└─ tests/                    # test nhỏ cho logic đếm qua vạch (chạy trên CPU)
```

`.gitignore` gồm `data/`, `video/`, `runs/`, `exports/`, `*.pt`, `*.zip`, `*.mp4`, `*.MOV`, `.ipynb_checkpoints/`.

### Vì sao thiết kế như vậy
- **Một file config cho mỗi thí nghiệm** (`configs/experiments/expNN.yaml`). Để train lại chỉ cần chạy `python scripts/train.py configs/experiments/exp01.yaml`. Script tự ghi **git commit hash** và bản sao config vào thư mục run, nhờ đó mỗi con số trong báo cáo đều truy ngược được về đúng code đã sinh ra nó.
- **`configs/paths.yaml` tự nhận môi trường** (kiểm tra có `/content` hay không). Cùng một script chạy được cả ở local lẫn trên Colab, không phải sửa đường dẫn bằng tay.
- **Notebook mỏng.** Notebook khó diff và dễ xung đột trên git, nên logic nằm trong `scripts/` để Claude Code sửa và kiểm tra được ở local.
- **Dataset zip có version trên Drive và giải nén vào `/content`.** Đọc hàng chục nghìn file nhỏ trực tiếp từ Drive chậm gấp 10 lần trở lên.

### Notebook Colab: 5 ô
1. `!nvidia-smi` và mount Drive.
2. `git clone` lần đầu, các lần sau `git pull`. Nếu repo private thì dùng token GitHub lưu trong **Colab Secrets** (`GH_TOKEN`), bạn tự tạo token.
3. `pip install -r requirements.txt` (đúng version đã ghim).
4. Copy `DL-traffic/datasets/gate_v1.zip` vào `/content` rồi unzip.
5. `!python scripts/train.py configs/experiments/exp01.yaml`, với `project` trỏ vào `DL-traffic/runs` trên Drive. Bị ngắt thì chạy lại với `--resume`.

### Bạn cần làm một lần
- Cài **Google Drive for desktop**, tạo thư mục `My Drive/DL-traffic/` gồm `datasets/`, `videos/`, `runs/`, `exports/`, rồi báo mình đường dẫn trên máy (ví dụ `G:\My Drive\DL-traffic`).
- Tạo repo **private** trên GitHub, báo mình URL. Mình sẽ `git init`, commit và push.
- Tạo tài khoản Roboflow (free) cho nhóm.

---

## 6. Câu hỏi của cô: hướng trả lời và nguồn số liệu

| Câu hỏi | Trả lời bằng | Số liệu lấy từ |
|---|---|---|
| Có chọn khung hình "quan trọng" không? | Có, ở hai chỗ. (1) Lúc gán nhãn: chọn frame theo mật độ xe và độ khác biệt giữa các frame. (2) Lúc suy luận: thử các mức frame stride. | Bước 03/12, bảng stride ở 09/12 |
| Vật lúc đầu nhỏ và mờ, vài frame sau mới rõ? | Tracking giữ ID qua các frame. Bỏ phiếu lớp có trọng số theo conf trên cả track. Chỉ đếm track đủ k frame. Đặt vạch đếm ở vùng vật đã đủ lớn. Thử `imgsz` 960 nếu cần. | Error analysis nhóm "vật nhỏ", tinh chỉnh ở 10/12 |
| Thiết kế tập nhãn khi phân phối lệch? | Thống kê instance theo lớp. Gộp các lớp hiếm vào `large_vehicle`. Lặp lại frame cổng trường trong tập train. Pseudo-label để bổ sung nhãn thiếu. Val/test chỉ dùng cảnh cổng. | `dataset_stats.md`, confusion matrix |
| Thêm hoặc xóa một lớp ảnh hưởng thế nào? | Thí nghiệm thêm `person` (và dataset người), so với gộp hoặc tách xe lớn. Lớp thiếu nhãn biến thành mẫu âm. | exp02/exp03, so sánh baseline 0 với exp01 |

---

## 7. Rủi ro cần theo dõi

| Rủi ro | Dấu hiệu | Cách xử lý |
|---|---|---|
| Sửa nhãn cổng trường bị trễ | Đến tối 05/12 chưa xong 70% | Giảm còn khoảng 200 frame, ưu tiên phần val/test |
| Pseudo-label person bị sai nhiều | AP của person trên test cổng thấp hơn baseline 0 | Tăng ngưỡng conf của pseudo-label, hoặc bỏ dữ liệu công khai cho lớp person |
| Không quay được video mới | Đến 06/12 chưa có file | Phân tích theo phút trên 4 video cũ, nói rõ giới hạn này trong báo cáo |
| Hết quota Colab | Bị chặn GPU | Train ở `imgsz=640`, giảm epoch, bỏ exp03 |
| Id lớp SoICT không như giả định | Ảnh vẽ box ở 1.3 không khớp | Sửa `configs/classmap/soict.yaml` trước 04/12 |
