# PLAN: trạng thái dự án và việc tiếp theo

> **Phiên mới đọc theo thứ tự:** `CLAUDE.md` (bối cảnh, tiêu chí chấm của cô) → **file này** (trạng thái thật, quyết định đã chốt, việc tiếp theo) → `docs/exp01_analysis.md` (kết quả gần nhất).
> Chỗ nào file này khác `CLAUDE.md` thì theo file này, vì file này dựa trên dữ liệu và kết quả thật.
> Cập nhật lần cuối: **02/12/2026, khoảng 15:30**. **Hạn nộp: 14/12/2026.**

---

## 1. Trạng thái hiện tại (tóm tắt)

| Hạng mục | Trạng thái |
|---|---|
| Hạ tầng local, GitHub, Colab, Drive | ✅ Đã xong và chạy thật (mục 3) |
| Khảo sát 2 dataset công khai | ✅ `docs/dataset_public_v0.md` |
| Dataset thử `public_v0` (4 lớp phương tiện) | ✅ Zip trên Drive |
| Baseline 0: COCO YOLO11s chưa fine-tune | ✅ Chỉ định tính trên video 3 |
| **exp01:** fine-tune YOLO11s trên public_v0 | ✅ mAP50 0.871 trên val công khai. Đã chạy trên video 1 và 3, đã phân tích (`docs/exp01_analysis.md`) |
| Frame cổng trường có nhãn (tập test thật) | ❌ **Chưa có.** Đây là việc ưu tiên số 1 (mục 6, bước A–C) |
| Bước A: trích frame | ✅ 300 frame, ROI bám theo camera. Bảo đã duyệt ROI (02/12). Zip nằm ở Drive `datasets/gate_frames_v1.zip` (102 MB, đã kiểm tra md5) |
| Bước B: gán nhãn sẵn | ✅ Đã chạy trên CPU local (02/12). Drive `datasets/gate_frames_v1_prelabeled.zip`: 300 ảnh, 300 file nhãn, trung bình 23.3 box/frame. Preview ở `exports/prelabel_previews/`. Tiếp theo là bước C (hướng dẫn gán nhãn, upload Roboflow) |
| **Camera bị trôi** (phát hiện 02/12) | ✅ Đã xử lý bằng ORB + homography (`src/gatecount/stabilize.py`): 498/498 ứng viên khớp được, độ lệch nền giảm khoảng 60% (mục 4a) |
| Lớp `person` | ❌ Chưa có trong model fine-tune |
| Logic đếm qua vạch | ❌ Chưa viết |
| Đếm tay ground truth | ❌ Chưa làm |
| Video quay thêm giờ cao điểm | ❓ Nhóm đã đồng ý quay thêm, chưa rõ đã quay chưa |

**Kết luận từ exp01** (chi tiết ở `docs/exp01_analysis.md`):
- Fine-tune trên dữ liệu công khai giúp phát hiện **gấp khoảng 2 lần số xe máy** so với COCO trên video cổng, track dài gấp đôi, và box đã bao luôn người lái.
- Nhưng còn 3 lỗi hệ thống:
  1. **Người đi bộ bị nhận thành motorbike**, vì bộ lớp không có `person`.
  2. **Gần như không phát hiện ô tô**: domain gap, vì dữ liệu train nhìn từ trên cao còn cảnh cổng nhìn chéo và ô tô ở xa.
  3. **Sót nhiều xe khi bị che khuất hoặc trong cụm đông.**
- mAP val 0.87 **không đại diện cho cảnh cổng**. Vì vậy cần frame cổng có nhãn và cần thêm lớp `person`.

---

## 2. Quyết định đã chốt

| Vấn đề | Quyết định | Nguồn |
|---|---|---|
| Hạn nộp | 14/12/2026 | Bảo, 02/12 |
| Lớp nhãn chính thức | `0 person, 1 bicycle, 2 motorbike, 3 car, 4 large_vehicle`. `large_vehicle` gộp bus, coach/van 16 chỗ, truck và container. Có thể gộp hoặc tách lại theo confusion matrix. | 02/12 |
| Có đếm người đi bộ | **Có** (lớp `person`) | Bảo, 02/12 |
| Người lái xe máy | **Chọn cách đơn giản nhất:** box `motorbike` bao luôn người lái, người lái không gán `person` (giống IT và SoICT). Không viết logic tách hoặc gộp riêng, trừ khi gây lỗi đếm rõ ràng. | Bảo, 02/12 |
| Nơi chạy việc nặng | **Train, chạy video dài và gán nhãn tự động bằng model lớn đều chạy trên Colab.** Máy local chỉ viết code, kiểm tra dữ liệu, chạy thử rất nhỏ. | Bảo, 02/12 |
| Video quay thêm | Nhóm quay thêm giờ cao điểm, cùng góc máy (hướng dẫn ở mục 8) | Bảo, 02/12 |
| Gán nhãn frame cổng trường | **Đồng ý:** khoảng 300 frame, gán nhãn sẵn tự động rồi nhóm sửa trên **Roboflow** (bản free). Chưa rõ ai sửa nhãn. | Bảo, 02/12 |
| Vùng gán nhãn | **Chỉ trong ROI cổng.** Phần ngoài ROI tô đen ở cả lúc train lẫn suy luận. ROI cũng là kỹ thuật tiền xử lý phải chứng minh bằng số liệu (bước H). | Bảo, 02/12 |
| Video quay thêm (trạng thái) | **Sắp quay**, chưa có file. Làm trước trên 4 video cũ, chừa chỗ thêm video mới. | Bảo, 02/12 |
| Dataset người riêng (CrowdHuman, VisDrone…) | Không làm ngay. Chỉ thêm như một thí nghiệm riêng nếu AP của `person` thấp. Nếu thêm thì phải gán nhãn tự động các lớp còn thiếu, nếu không chúng thành mẫu âm. | 02/12 |

---

## 3. Hạ tầng và quy trình (đã chạy thật)

```
Local D:\traffic-yolo (Claude Code, conda env traffic-yolo)
   │ git push                         GitHub: https://github.com/allking1/traffic-yolo (public, nhánh main)
   ▼                                        │ git pull
Colab (T4) ── notebooks/colab_train.ipynb ◄─┘
   │ ghi runs/, exports/
   ▼
Google Drive "My Drive/DL-traffic"  ⇄  máy local G:\My Drive\DL-traffic (Drive for desktop, ổ G:)
   datasets/public_v0.zip   videos/video 1..4   runs/<run>/   exports/track/<run>/
```

**Môi trường local:**
- Python: `C:\Users\TOAN\miniconda3\envs\traffic-yolo\python.exe` (Python 3.11, torch 2.15 bản CPU, **ultralytics 8.4.220 đã ghim**, OpenCV 5.1).
- Chạy script luôn thêm `-X utf8` (console Windows không in được tiếng Việt nếu thiếu).
- Máy: Intel Core Ultra 5 125H, 32 GB RAM, không có GPU NVIDIA.

**Đường dẫn** (`configs/paths.yaml`, tự nhận Colab bằng sự tồn tại của `/content`; ghi đè được bằng biến môi trường `GATECOUNT_<KEY>`):

| Key | Local | Colab |
|---|---|---|
| raw_data | `D:/traffic-yolo/data` (chỉ đọc) | – |
| raw_videos | `D:/traffic-yolo/video` (chỉ đọc) | `/content/drive/MyDrive/DL-traffic/videos` |
| work | `D:/traffic-yolo/work` (gitignore) | `/content/work` |
| drive | `G:/My Drive/DL-traffic` | `/content/drive/MyDrive/DL-traffic` |

**Cấu trúc repo:**

| Đường dẫn | Vai trò |
|---|---|
| `configs/classmap/vehicles_v0.yaml` | Ánh xạ lớp IT, SoICT, COCO sang 4 lớp thử |
| `configs/experiments/exp01.yaml` | Mỗi thí nghiệm một file config |
| `configs/tracker/bytetrack.yaml` | ByteTrack khai báo tường minh (`track_buffer: 60`) |
| `scripts/build_public_dataset.py` | Ghép IT và SoICT: khử trùng lặp, ánh xạ lớp, chia tập theo nhóm, ghi thẳng ra zip trên Drive |
| `scripts/train.py` | Train theo config. Có `--smoke` (~100 ảnh, 3 epoch) và `--resume` (tự giải nén lại dataset ở phiên mới; chặn resume run đã xong; chặn train đè run đã có) |
| `scripts/track_video.py` | Detect + ByteTrack, xuất video kèm CSV (frame, t_sec, track_id, cls, conf, xyxy) |
| `scripts/compare_tracks.py` | So sánh CSV tracking giữa các model, vẽ box lên cùng một frame |
| `scripts/viz_labels.py`, `scripts/inspect_videos.py` | Kiểm tra nhãn bằng mắt; lấy thông tin video |
| `scripts/make_colab_notebook.py` | **Sinh** `notebooks/colab_train.ipynb`. Không sửa notebook bằng tay |
| `src/gatecount/` | Code dùng chung (`paths.py`, `videoio.py`) |
| `tests/` | 17 test (cú pháp từng ô notebook, config, hàm tiện ích, thông báo lỗi). Chạy vài giây trên CPU |
| `docs/` | `dataset_public_v0.md`, `exp01_analysis.md`, `figures/` |
| `EXPERIMENTS.md` | Mỗi run một dòng |

**Notebook Colab:**
- Ô 1: GPU và mount Drive, kiểm tra đủ file; dừng hẳn nếu thiếu.
- Ô 2: `git pull`.
- Ô 3: `pip install -r requirements.txt`.
- Ô 4: smoke test.
- Ô 5: train.
- Ô 5b: xem tiến độ và kết quả.
- Ô 6: resume.
- Ô 7: chạy video bằng model đã train. Ô 7b: chạy video bằng COCO.

Sau mỗi lần mất GPU: chạy lại 1 → 3 rồi ô 6.

**Quy tắc bắt buộc trước khi bảo Bảo chạy gì trên Colab:**
1. `python -X utf8 scripts/make_colab_notebook.py`
2. `python -X utf8 -m pytest -q tests`. **Chỉ commit khi test đạt** (dùng `if pytest ...; then git commit ...; fi`).
3. Với thay đổi lớn ở `train.py` hoặc `track_video.py`: chạy thử end-to-end trên CPU với mini dataset (khoảng 24 ảnh, imgsz 320), trỏ `GATECOUNT_DRIVE` và `GATECOUNT_WORK` vào thư mục tạm.
4. Hướng dẫn Bảo từng bước, kèm kết quả mong đợi của từng ô.

**Các bẫy đã gặp (đừng lặp lại):**
- **Không viết code có dấu `\` qua heredoc của bash.** Ký tự `\n` bị biến thành xuống dòng thật, từng gây SyntaxError trong notebook. Dùng công cụ Write.
- Drive phải nằm trong **My Drive** (ổ `G:`) thì Colab mới thấy. Thư mục `D:\Drive\DL-traffic` là thư mục sao lưu sai chỗ (mục 9).
- Gọi `ultralytics ... train(resume=True)` trên run **đã xong** sẽ lặng lẽ train coco8 100 epoch. `train.py` đã chặn trường hợp này.
- Video output dạng mp4v rất nặng (khoảng 800 MB cho 3 phút ở độ rộng 1280). Cần giảm (mục 6, bước G).
- `pandas.to_markdown` cần `tabulate` (đã có trong requirements).
- `.idea/` (PyCharm của Bảo) và `datasets/` (thư mục ultralytics tự tạo) đã được thêm vào `.gitignore`.

---

## 4. Dữ liệu

**Dataset gốc** (`D:\traffic-yolo\data`, chỉ đọc). Chi tiết ở `docs/dataset_public_v0.md`.
- **Intersection Traffic** (Roboflow, camera ngã tư Hà Nội): 4 lớp (bicycle, bus, car, motorcycle). Có 20 339 file nhưng chỉ 7 398 frame gốc; 79% ảnh train là mosaic do Roboflow tạo sẵn.
- **SoICT-24** (`train_20241023`): 6 892 ảnh ngày và 2 322 ảnh đêm (sau khi khử trùng lặp), 10 camera. Lớp 0–3 là ngày, 4–7 là đêm: motorbike, car, coach/van, truck/container (đã xác minh bằng mắt). Thư mục `train_old` trùng hoàn toàn; `public test` không có nhãn.
- Box xe máy ở cả hai dataset **đều bao luôn người lái**. **Không có `person`.** SoICT không gán nhãn xe ở xa.

**public_v0** (`G:\My Drive\DL-traffic\datasets\public_v0.zip`, 0.64 GB): 4 lớp `bicycle, motorbike, car, large_vehicle`.

| Tập | Thành phần | Số ảnh |
|---|---|---|
| train | IT 113 đoạn video + SoICT 9 camera | 10 685 |
| val | IT 15 đoạn video + SoICT cam_07 (chỉ ảnh ngày) | 1 326 |
| test | không có | – |

Instance train: motorbike 130k, car 43k, large_vehicle 10k, bicycle 1.4k.

**Video cổng trường** (`D:\traffic-yolo\video`, đã copy lên Drive `videos/`). Cùng một góc quay và cùng một cổng.

| File | Quay lúc | Dài | Định dạng |
|---|---|---|---|
| video 1.mp4 | 29/09 07:57 | 60 s | 1920x1080, 30 fps, h264 |
| video 2.mp4 | 29/09 12:18 | 61 s | 1920x1080, 30 fps, h264 |
| video 3.MOV | 05/10 14:08 | 181 s | 1920x1080, 59.96 fps, hevc. **Rất đông** |
| video 4.MOV | 05/10 14:30 | 194 s | 1920x1080, 59.96 fps, hevc |

Giờ quay trong bảng lấy từ metadata (atom `mvhd`, UTC, đã cộng 7 giờ) và được khai báo ở `configs/videos.yaml`. Đây là registry duy nhất cho video: id, giờ quay, setup ROI.

Đặc điểm cảnh: nhìn chéo từ trên cao; cụm xe máy dày đặc, che khuất nhiều (cây, mái che bên phải, xe đè nhau); nhiều học sinh đi bộ; phía xa có đường phố với xe chạy ngang (sau này cần ROI); có xe máy đỗ cạnh nhà bảo vệ.

### 4a. Camera không cố định (phát hiện 02/12, quan trọng)

**Mỗi buổi quay đặt máy một kiểu.** v1, v2 và v3/v4 lệch khung nhau, nên `configs/roi/gate.yaml` có 3 setup (hình `docs/figures/roi_v*.jpg`).

**Trong cùng một video, khung hình cũng trôi.** Đo bằng ORB + homography so với frame đầu, mỗi 5 giây, theo pixel của khung 1920x1080:

| Video | Độ trôi dọc | Ghi chú |
|---|---|---|
| v1 | rung ±20–75 px | |
| v2 | trôi tới khoảng 37 px | |
| v3 | 0 → 75 px trong 80 s đầu, **nhảy lên khoảng 155 px ở giây 80–90**, sau đó khoảng 145–180 px | |
| v4 | 0 → 130 px trong 30 s đầu, sau đó 130–185 px | |

Độ trôi ngang nhỏ (dưới 30 px). Máy giống như bị ngả dần (chân máy lỏng hoặc cầm tay). Hình minh họa: `docs/figures/camera_drift_v3_v4.jpg`.

**Hệ quả:**
- ROI và vạch đếm cố định theo pixel bị lệch tới khoảng 17% chiều cao khung hình.
- Giả định "camera cố định nên không cần bù chuyển động" trong CLAUDE.md mục 4 **sai** với dữ liệu thật.
- Tracking ít bị ảnh hưởng, vì trôi chậm (vài px mỗi giây).
- Phát hiện nhờ thước đo độ đông của `extract_frames.py`: activity đầu v4 cao bất thường.

**Đã làm (02/12): đăng ký ảnh (image registration)**, theo đúng hướng dưới đây.
- Code: `src/gatecount/stabilize.py`, `roi.py` (`polygon_in_frame`, `make_stabilizer`).
- Frame tham chiếu: `configs/roi/ref/*.jpg`.
- Script kiểm tra: `scripts/check_roi.py`, cho ra ảnh lưới và bảng số liệu ở `docs/figures/roi_stabilization/`.

Kết quả kiểm tra (mỗi 8 giây một frame; lệch nền là sai khác trung bình trên vùng nền tĩnh so với frame tham chiếu, thang 0–255):

| Video | Frame khớp được | Inlier min / median | Dịch dọc (px) | Lệch nền trước → sau bù |
|---|---|---|---|---|
| v1 | 8/8 | 486 / 773 | −8 .. +34 | 32.9 → 12.3 |
| v2 | 8/8 | 618 / 776 | −6 .. +21 | 42.9 → 16.7 |
| v3 | 23/23 | 197 / 356 | −161 .. +21 | 46.6 → 16.5 |
| v4 | 25/25 | 336 / 447 | −92 .. +95 | 53.3 → 21.7 |

Phần lệch nền còn lại sau bù đến từ người, xe, lá cây và ánh sáng, không phải do khớp sai: kiểm tra bằng mắt thấy ROI bám đúng nhà bảo vệ, trụ cổng và cầu thang ở mọi frame. **Việc còn lại:** dùng lại `Stabilizer` trong logic đếm (bước F) để quy đổi điểm neo của box về tọa độ tham chiếu.

Quỹ đạo track của exp01 (v1, v3) cho thấy xe đi từ lối cổng sang trái và xuống góc dưới bên trái; gần như không có xe rẽ vào làn dưới mái che. Vì vậy giữ ROI loại khu mái che. Vạch đếm sẽ đặt **trong** ROI, lùi vào sân khoảng 100–150 px so với ngưỡng cổng, không trùng biên ROI.

**Mô tả hướng xử lý (gốc):**
- Với mỗi setup, chọn một frame tham chiếu: chính frame đã dùng để vẽ ROI.
- Với mỗi frame: tìm ORB keypoint trên phần nền tĩnh (nhà, cổng, hàng rào), khớp với frame tham chiếu, ước lượng homography bằng RANSAC.
- Biến đổi đa giác ROI sang frame hiện tại để tô đen cho đúng; quy đổi điểm neo của box về tọa độ tham chiếu trước khi xét qua vạch.
- Đây là một **kỹ thuật xử lý ảnh trên đầu vào có thể đo bằng số liệu** (tiêu chí 2 của cô): so sai số đếm khi bật và tắt bù chuyển động.

**Output đã có trên Drive:**
- `runs/exp01_y11s_640_public_v0/` (`best.pt`, `results.csv`, `run_meta.json`, các biểu đồ).
- `exports/track/exp01_y11s_640_public_v0/` (video 1 và 3: mp4 và CSV).
- `exports/track/coco_y11s/` (video 3).

---

## 5. Kết quả thí nghiệm đến nay

| Run | Data | mAP50 / mAP50-95 (val công khai) | AP50: bicycle / motorbike / car / large | Trên video cổng |
|---|---|---|---|---|
| baseline0 COCO YOLO11s | – | – | – | Video 3: motorbike 8.8 box/frame, 52% track ngắn; người lái bị tách thành `person` riêng |
| exp01 YOLO11s 640, 40 epoch, 2h02 trên T4 | public_v0 | 0.871 / 0.644 | 0.726 / 0.931 / 0.928 / 0.899 | Motorbike 18.0 box/frame, 37% track ngắn; người đi bộ bị nhận thành motorbike; car chỉ 0.01 box/frame |

---

## 6. Việc tiếp theo (theo thứ tự)

Ký hiệu: 🖥 local (nhẹ), ☁ Colab, 👥 nhóm làm tay, 🎓 phục vụ trực tiếp tiêu chí chấm.

### A. Trích frame cổng trường để gán nhãn (🖥, ngày 03/12). 🟡 Đã chạy, chờ sửa ROI theo mục 4a
**Đã làm (02/12):**
- `scripts/extract_frames.py`: ứng viên 1 frame/giây; độ đông ước lượng bằng nền median trượt ±30 s; chọn 70% theo độ đông có loại frame gần trùng, 30% rải đều; quota tỉ lệ theo độ dài video (v1 37, v2 37, v3 109, v4 117).
- Output gồm `images/` (đã tô ngoài ROI), `images_raw/`, `previews/`, `manifest.csv` (có giờ thực tế) và zip.
- `src/gatecount/roi.py`, `src/gatecount/videos.py`, `configs/roi/gate.yaml`, `configs/videos.yaml`, cùng 12 test.
- ✅ ROI đã được dời theo homography của từng frame (mục 4a). Manifest có thêm các cột `inliers`, `shift_x`, `shift_y`, `reg_status`; H của từng frame lưu ở `homographies.json`.
- ✅ Bảo đã duyệt ROI (02/12); zip đã ở Drive `datasets/gate_frames_v1.zip`. **Đừng chạy lại với `--overwrite` sau khi nhóm đã bắt đầu gán nhãn**, vì tên và nội dung frame có thể thay đổi.

**Mô tả gốc:**
- Viết `scripts/extract_frames.py`:
  - Lấy mẫu khoảng 1 frame mỗi 1–2 giây từ cả 4 video (cộng video mới nếu có).
  - Chọn frame **đa dạng**: ưu tiên frame đông (dùng số box từ CSV tracking đã có) và **loại frame gần trùng** (so độ khác biệt với frame đã chọn).
  - 🎓 Đây là câu trả lời cho câu hỏi "có chọn khung hình quan trọng không".
- Tên file chứa nhãn thời gian, ví dụ `v3_f005400_t090.0s.jpg`. Kèm `manifest.csv` (video, frame, giây, giờ quay thực tế).
- Mục tiêu khoảng 300 frame, dồn nhiều hơn vào video 3 và 4 vì là cảnh đông.
- Xong khi: có `work/gate_frames/` và zip để upload lên công cụ gán nhãn.

### B. Gán nhãn sẵn tự động. ✅ Xong 02/12 (chạy trên CPU local, 8 phút)
**Kết quả:** 6 990 box: person 3 277, motorbike 3 684, bicycle 28, large_vehicle 1, **car 0**.

| Video | box/frame | person | motorbike |
|---|---|---|---|
| v1 | 12.1 | 9.3 | 2.8 |
| v2 | 36.3 | 25.2 | 10.9 |
| v3 | 38.5 | 12.6 | 25.7 |
| v4 | 8.6 | 5.3 | 3.3 |

**Phát hiện cho báo cáo:**
- **Trong ROI cổng gần như không có ô tô hay xe lớn**: ô tô chỉ chạy ngoài đường phố, vùng đã bị loại khỏi ROI. Tập test cổng vì vậy sẽ **không đo được AP của `car` và `large_vehicle`**.
- Đây là chất liệu trực tiếp cho câu hỏi của cô về thiết kế tập nhãn khi phân phối bị lệch. Có hai hướng, chốt ở bước D:
  - giữ 2 lớp này, chỉ học từ dữ liệu công khai, và nói rõ giới hạn trong báo cáo;
  - hoặc gộp thành một lớp `vehicle_other`.
- Lỗi điển hình của nhãn tự động, nhóm cần sửa:
  - box `motorbike` nằm trên người đi bộ, khi IoU với box `person` dưới 0.7 nên luật không bắt được;
  - người lái còn sót box `person`, chủ yếu ở cụm xe sau gốc cây;
  - box xe máy chồng lấn nhau hoặc chỉ bao một phần xe.
**Đã làm (02/12):**
- `scripts/prelabel.py`, `configs/data/gate_classes.yaml` (5 lớp chính thức, kèm quy ước box), ô 8 trong notebook, 9 test.
- Đã chạy thử trên CPU với exp01 + `yolo11s` (8 frame) và chạy e2e mini theo cấu trúc Drive.
- **Quy ước `bicycle`:** box bao luôn người đạp, đã kiểm tra bằng mắt trên IT. Vì vậy box `bicycle` của COCO (chỉ có chiếc xe) được gộp với box người đạp.
- Thêm 2 luật so với kế hoạch gốc:
  - bỏ `motorbike` của exp01 khi thực chất là người đi bộ (trùng box person của COCO mà không có bánh xe bên trong);
  - thêm `motorbike` mà exp01 bỏ sót, lấy từ `motorcycle` của COCO gộp với người lái.
- Output: `datasets/gate_frames_v1_prelabeled.zip` (images, labels, data.yaml, manifest, thống kê). Preview nằm riêng ở `exports/prelabel_previews/`, để Roboflow không import nhầm.
- Kết quả thử với `yolo11s`: khoảng 18–20 box/frame. Lỗi còn lại cần nhóm sửa: box xe máy chỉ bao một phần xe; sót xe khuất sau gốc cây; còn sót `person` là người lái khi xe của người đó không được phát hiện.
- **Chạy trên máy local bằng CPU (02/12, Bảo đồng ý),** vì Colab không cấp được T4, kể cả với tài khoản mới. `yolo11x.pt` nằm ở `work/weights/`. Tốc độ khoảng 2.2 s/frame, 300 frame mất khoảng 11 phút. Ô 8 trên Colab giờ tự chọn GPU hoặc CPU.
- **Phát hiện khi tinh chỉnh (số liệu cho báo cáo, mục "ROI ảnh hưởng tới model thế nào"):**
  - Ảnh đã tô đen làm **COCO giảm conf ở sát mép ROI**: người đi bộ được 0.42 → 0.34 và 0.32 → 0.23. Lý do: COCO chưa từng thấy vùng đen khi train.
  - Ngược lại, **exp01 tìm được nhiều xe máy hơn trên ảnh đã tô**: 22 so với 14 ở v3 t=0, imgsz 960.
  - Vì vậy prelabel chạy exp01 trên ảnh đã tô, COCO trên ảnh gốc (`--raw-dir work/gate_frames/images_raw`); box vẫn lọc theo phần nhìn thấy trong ROI. Ô 8 trên Colab không có ảnh gốc nên kém hơn một chút ở lớp `person`.
  - `--conf-person 0.25` (các lớp khác 0.35): người đi bộ trong đám đông chỉ được chấm 0.2–0.35.
  - Luật "motorbike thực chất là người đi bộ" dùng ngưỡng **IoU ≥ 0.7**. Trên 14 ca đã xem bằng mắt: người đi bộ có IoU 0.71–0.85, người lái che mất bánh xe có IoU 0.54–0.69. Ngưỡng 0.5 ban đầu bỏ nhầm cả 8 xe máy thật.

**Mô tả gốc:**
- Viết `scripts/prelabel.py`, ra 5 lớp chính thức:
  - **motorbike** lấy từ `exp01/best.pt` (box đã bao người lái);
  - **person, bicycle, car, large_vehicle (bus/truck)** lấy từ `yolo11x.pt` COCO, conf khoảng 0.35;
  - **bỏ box person nằm phần lớn trong một box motorbike** (đó là người lái), dùng tỉ lệ diện tích giao trên diện tích box person (IoA) ≥ 0.6;
  - NMS giữa các nguồn để bỏ box trùng.
- Thêm ô Colab vào `make_colab_notebook.py`. Output: nhãn YOLO dạng txt, zip cùng ảnh lên Drive.
- Xong khi: có `gate_frames_prelabeled.zip` trên Drive.

### C. Hướng dẫn gán nhãn cho nhóm (🖥 viết, 👥 sửa nhãn, ngày 03–05/12)
- Viết `docs/labeling_guide.md`:
  - Định nghĩa 5 lớp, quy ước người lái, xe đỗ vẫn gán nhãn.
  - Kích thước tối thiểu (ví dụ ≥ 12 px).
  - Vật bị che hơn 70% thì bỏ qua.
  - **Quyết định vùng gán nhãn** (chưa chốt, mục 9): gán toàn khung, hay chỉ trong ROI cổng rồi tô đen phần ngoài ROI ở cả lúc train lẫn suy luận.
- Công cụ đề xuất: Roboflow (bản free, import kèm nhãn YOLO, chia việc cho nhiều người) hoặc CVAT.
- Mỗi người sửa một video. Thời gian ước tính 30–60 giây mỗi frame.
- Xong khi: export YOLO về Drive.

### D. Dựng `gate_v1` (🖥 + ☁, ngày 05–06/12)
- Tạo `configs/classmap/gate_v1.yaml` với 5 lớp (thêm `person` vào đầu; ánh xạ lại IT, SoICT, COCO).
- Viết `scripts/pseudo_label_person.py` (☁): chạy `yolo11x` COCO trên ảnh public_v0 để **bổ sung box person** (bỏ người lái theo quy tắc IoA ở bước B). Lý do: nếu không bổ sung, người đi bộ trong ảnh công khai sẽ thành mẫu âm cho lớp person.
- Viết `scripts/build_gate_dataset.py`:
  - **Chia frame cổng theo video hoặc khối thời gian, không theo frame** (đề xuất, chốt sau khi biết có video mới không):
    - train: video 1 + video 3 (+ phần lớn video mới);
    - val: video 2 + 60 giây đầu của video 4;
    - test: phần còn lại của video 4, cách đoạn val ít nhất 10 giây (+ một đoạn video mới).
    - Val và test **chỉ chứa cảnh cổng**.
  - Train = public_v0 (đã thêm person) + frame cổng của tập train **lặp lại 5 lần** (vì frame cổng chỉ chiếm phần rất nhỏ). Thêm khoảng 5% ảnh nền.
  - Ghi `docs/dataset_gate_v1.md`: thành phần, cách chia, thống kê instance theo lớp.
- Xong khi: có `gate_v1.zip` trên Drive và tài liệu thống kê.

### E. exp02 và đánh giá trên tập test cổng (☁, ngày 06–07/12)
- Tạo `configs/experiments/exp02.yaml`: YOLO11s 640 trên gate_v1, tham số giống exp01, `name: exp02_y11s_640_gatev1`.
- Viết `scripts/eval_gate.py`: chạy val trên **tập test cổng** cho 3 model:
  - COCO zero-shot (ánh xạ lớp COCO);
  - exp01 (chỉ tính 4 lớp chung, ghi rõ lớp person không có);
  - exp02.
  Xuất bảng AP theo lớp và confusion matrix.
- 🎓 Đây là bảng định lượng chính cho báo cáo. Nó trả lời: domain gap, tác dụng của fine-tune, ảnh hưởng của việc thêm lớp `person`.
- Error analysis: trích các ca FP/FN trên tập test, phân theo nhóm lỗi (vật nhỏ ở xa, che khuất, cụm đông, nhầm lớp, người lái, ánh sáng). Ghi vào `docs/error_analysis.md`.

### F. Logic đếm qua vạch (🖥, làm song song từ 03/12, không cần GPU)
- Viết `src/gatecount/counting.py`:
  - Điểm neo là **tâm cạnh đáy box**. Đếm khi điểm đó **đổi phía** so với vạch, có phân biệt chiều vào và ra.
  - **Bỏ phiếu lớp theo cả track**, có trọng số theo conf.
  - **Chỉ đếm track đã tồn tại ít nhất k frame.**
  - Mỗi track chỉ đếm một lần cho mỗi chiều.
- Viết `scripts/count.py`: đọc CSV từ `track_video.py` (không cần chạy lại model) cùng `configs/counting/gate.yaml` (tọa độ vạch theo pixel 1920x1080, ROI dạng đa giác, k, conf tối thiểu). Xuất số đếm vào/ra theo lớp và theo khung thời gian.
- Thêm tùy chọn vẽ vạch và số đếm lên video. Có thể tích hợp vào `track_video.py` hoặc tách script riêng.
- Viết unit test cho các trường hợp: đi qua vạch, đứng trên vạch, đi qua rồi quay lại, track ngắn.
- Chạy thử ngay trên CSV của exp01 và COCO đã có trên Drive.
- 🎓 Đối chiếu với `ObjectCounter` của ultralytics để kiểm tra chéo.

### G. Giảm dung lượng video output (🖥, nhỏ)
- `track_video.py`: đổi mặc định `--out-width` thành 960, thêm cờ `--no-video` (chỉ xuất CSV) để dùng khi tinh chỉnh.
- Chỉ xuất video đầy đủ cho demo.

### H. Tiền xử lý ảnh có số liệu chứng minh (🎓 must-have, ngày 08/12)
- **ROI mask** để bỏ vùng đường phố phía xa. Có thể thêm **CLAHE** nếu video mới có cảnh thiếu sáng.
- So sánh khi bật và tắt bằng **sai số đếm** và mAP trên tập test.
- Thêm thí nghiệm frame stride (1, 2, 4) để đánh đổi tốc độ và sai số đếm.

### I. Đếm tay ground truth và tinh chỉnh (👥 + 🖥, ngày 09/12)
- 👥 Đếm tay 2–3 đoạn, mỗi đoạn 1–2 phút, lấy từ phần test (video 4, video mới). Đếm theo lớp và theo chiều. Nên có 2 người đếm cùng một đoạn để kiểm chéo.
- Viết `scripts/tune_counting.py`: quét lưới conf × IoU (NMS) × k × vị trí vạch, chọn theo **MAE đếm**, không chọn theo mAP.
- Xong khi: có bảng sai số đếm trước và sau khi tinh chỉnh.

### J. exp03: so sánh phiên bản YOLO (☁, ngày 08–10/12, nếu còn quota)
- Chỉ đổi một yếu tố so với exp02: YOLO26s hoặc YOLOv8s (cùng cỡ s), hoặc `imgsz` 960 nếu lỗi chủ yếu là vật nhỏ.
- Phương án rẻ hơn cho phần so sánh kiến trúc: chạy zero-shot v8s, 11s và 26s COCO trên tập test cổng (không tốn quota train).

### K. Phân tích giao thông và demo (ngày 10–11/12)
- Viết `scripts/traffic_report.py`:
  - số đếm theo khung 1 phút và 5 phút, theo phiên (sáng 7:57, trưa 12:18, chiều 14:08 và 14:30, cùng các video mới);
  - thành phần phương tiện;
  - mật độ (số đối tượng trung bình trong ROI), phân mức "thoáng / đông / ùn".
- Xuất biểu đồ và video demo vào `exports/`.

### L. Báo cáo và slide (ngày 12–13/12), nộp ngày 14/12
- Kiến trúc YOLO và so sánh các phiên bản; phân tích dữ liệu (`docs/dataset_*.md`); bảng thí nghiệm (`EXPERIMENTS.md`); error analysis; trả lời 4 câu hỏi của cô (mục 7).

**Ngân sách GPU còn lại:** khoảng 2–3 lần train đầy đủ (exp02, exp03, 1 lần dự phòng), mỗi lần khoảng 2 giờ.
- Nếu hết quota Colab: chuyển sang **Kaggle Notebooks** (30 giờ GPU mỗi tuần; dữ liệu upload thành Kaggle Dataset private). Cần thêm khối `kaggle` vào `paths.yaml` và một notebook riêng. Bảo đã từng hết quota một lần.
- **Nếu bị trễ, cắt theo thứ tự:** exp03 → CLAHE → dashboard. **Không cắt:** tập test cổng, error analysis, ROI, sai số đếm.

---

## 7. Câu hỏi của cô: hướng trả lời và nguồn số liệu

| Câu hỏi | Trả lời | Số liệu |
|---|---|---|
| Có chọn khung hình "quan trọng" không? | Có. Lúc gán nhãn: chọn frame theo mật độ và độ khác biệt (bước A). Lúc suy luận: thử frame stride (bước H). | Manifest frame đã chọn, bảng stride |
| Vật lúc đầu nhỏ và mờ, vài frame sau mới rõ? | Tracking giữ ID qua các frame; bỏ phiếu lớp có trọng số theo cả track; chỉ đếm track đủ k frame; đặt vạch ở vùng vật đã đủ lớn; thử `imgsz` 960. | Error analysis nhóm "vật nhỏ", bước I |
| Thiết kế tập nhãn khi phân phối lệch? | Thống kê instance theo lớp (bicycle chỉ chiếm khoảng 1%, AP thấp nhất, 25% nhầm thành xe máy). Gộp xe lớn. Lặp lại frame cổng trong tập train. Gán nhãn tự động để bổ sung nhãn thiếu. Val/test chỉ dùng cảnh cổng. | `docs/dataset_public_v0.md`, `docs/exp01_analysis.md` |
| Thêm hoặc xóa một lớp ảnh hưởng thế nào? | **Đã có bằng chứng:** exp01 không có `person` nên nhận người đi bộ thành motorbike. exp02 có `person` sẽ cho số liệu so sánh. Lớp thiếu nhãn biến thành mẫu âm. | Hình `docs/figures/exp01_*`, bảng ở bước E |

---

## 8. Hướng dẫn quay video bổ sung (cho nhóm)

- **Đúng vị trí và góc như 4 video cũ**, dùng chân máy, không zoom, không cầm tay.
- **Siết chặt chân máy và không chạm vào máy trong lúc quay.** v3 và v4 bị trôi khung tới khoảng 180 px (mục 4a). Quay xong, xem nhanh: nhà bảo vệ ở đầu và cuối video phải nằm cùng một chỗ.
- Quay các khung giờ khoảng 6:30–7:15, 11:15–11:45, 16:30–17:15, thêm một khung thấp điểm. Mỗi đoạn 10–15 phút.
- **1080p, 30 fps** là đủ.
- Ghi giờ bắt đầu chính xác, ngày và thời tiết vào `videos/recording_log.csv`. Đặt tên file `gate_YYYYMMDD_HHMM.mp4`.
- Upload lên Drive `My Drive/DL-traffic/videos/`.

---

## 9. Việc còn treo và câu hỏi cần hỏi Bảo ở đầu phiên mới

1. ~~Gán nhãn 300 frame?~~ **Đã chốt 02/12:** đồng ý, dùng Roboflow. *Còn hỏi:* ai sửa nhãn?
2. ~~Vùng gán nhãn?~~ **Đã chốt 02/12:** chỉ trong ROI, tô đen phần ngoài.
3. ~~Đã quay thêm video chưa?~~ **02/12: sắp quay.** Hỏi lại khi có file.
6. ~~Bù chuyển động camera?~~ **Đã làm 02/12** bằng ORB + homography (Bảo đồng ý làm ROI cho cả 4 video).
7. ~~Duyệt ROI?~~ **Bảo đã duyệt 02/12.**
4. **Thư mục `D:\Drive\DL-traffic`:** Bảo đã đồng ý xóa nhưng chưa xóa được vì Drive for desktop đang sao lưu nó. Bảo cần bỏ sao lưu trong *Drive for desktop → Preferences → My Computer*, sau đó Claude chuyển thư mục vào Recycle Bin. Cũng nên xóa bản sao lưu ở drive.google.com → Computers cho đỡ tốn quota (hiện chiếm khoảng 1,4 GB thừa).
5. Đã từng hết GPU Colab một lần. Nếu lại hết, hỏi Bảo có muốn chuyển sang Kaggle không.

---

## 10. Rủi ro

| Rủi ro | Dấu hiệu | Cách xử lý |
|---|---|---|
| Sửa nhãn cổng bị trễ | Tối 05/12 chưa xong 70% | Giảm còn khoảng 200 frame, ưu tiên val/test |
| Gán nhãn tự động `person` sai nhiều | AP person trên test cổng thấp hơn COCO zero-shot | Tăng conf của nhãn tự động, hoặc chỉ học person từ frame cổng |
| Không có video mới | Đến 06/12 chưa có file | Phân tích theo phút trên 4 video cũ, nói rõ giới hạn trong báo cáo |
| Hết quota Colab | Không được cấp GPU | Chuyển sang Kaggle; giảm epoch (từ epoch 30 trở đi exp01 gần như không tăng); bỏ exp03 |
| Hết dung lượng Drive (15 GB) | Video output khoảng 800 MB mỗi file | Bước G; xóa video track không dùng nữa |
