# PLAN: trạng thái dự án và việc tiếp theo

> **Phiên mới đọc theo thứ tự:** `CLAUDE.md` (bối cảnh, tiêu chí chấm của cô) → **file này** (trạng thái thật, quyết định đã chốt, việc tiếp theo) → `docs/exp01_analysis.md` (kết quả gần nhất).
> Chỗ nào file này khác `CLAUDE.md` thì theo file này, vì file này dựa trên dữ liệu và kết quả thật.
> Cập nhật lần cuối: **11/12/2026** (mục 0.9). **Hạn nộp: 14/12/2026.**

---

## 0. ĐỔI HƯỚNG NGÀY 06/12 (đọc trước, mục này thắng mọi chỗ khác trong file)

Bảo chốt ngày 06/12, sau khi thảo luận ưu nhược điểm:

1. **Train, val và test đều chỉ dùng cảnh cổng trường.** Bỏ hẳn `public_v0` khỏi exp02.
   - **exp01 giữ nguyên làm baseline cho báo cáo**: "train trên dữ liệu công khai" (mAP50 0.87 trên val công khai) so với "train trên cảnh cổng". Đây là bằng chứng về domain gap.
   - Hệ quả: bỏ việc gán `person` tự động cho 12k ảnh công khai và việc lặp frame cổng 5 lần (bước D cũ). Dataset nhỏ nên train nhanh.
2. **Chỉ còn 3 lớp: `0 person, 1 bicycle, 2 motorbike`.** Bỏ `car` và `large_vehicle` vì trong ROI gần như không có (nhãn sẵn trên 300 frame: car 0, large_vehicle 1).
   - Ô tô lọt vào ROI thì **không gán nhãn** (thành nền). Giới hạn này phải ghi trong báo cáo: hệ thống không đếm ô tô.
   - `bicycle` rất hiếm (khoảng 30–40 box trong 300 frame, sau khi bỏ box chỉ thấy bánh). AP sẽ không ổn định. Sau khi đánh giá, nếu quá kém thì cân nhắc gộp vào `motorbike` thành "xe hai bánh".
3. **Chia tập theo ngày quay:**
   - **train:** cả 4 video cũ (v1, v2 ngày 29/09; v3, v4 ngày 05/10), dùng đúng 300 frame đã trích (không trích lại, không lấy dày hơn).
   - **val và test:** **chỉ** từ video quay ngày **07/12**. Ví dụ: buổi sáng → val (khoảng 80–100 frame), buổi trưa và chiều → test (khoảng 120–150 frame).
   - Video ngày 07/12 **không được đưa vào train**: xe đỗ trong sân cùng ngày sẽ xuất hiện ở cả train và test (rò rỉ).
   - Chốt video nào vào val, video nào vào test **trước khi train**, không đổi sau khi thấy kết quả.
   - Nếu sau này quay thêm một ngày khác, video ngày đó mới được đưa vào train (thí nghiệm exp03).
   - ⚠ **Cập nhật 06/12 tối:** Bảo muốn video quay 07/12 dùng cho **cả train, val và test**. Khi đó phải chia theo **buổi quay** (không chia frame trong cùng một video) và cân nhắc rủi ro xe đỗ cùng ngày lọt vào cả train lẫn test.
   - ✅ **Đã chốt 07/12, xem mục 0.7** (thay cho các gạch đầu dòng về val/test ở trên).
4. **Gán nhãn:** Roboflow gói Core, project của nhóm `le-quang-phuc/hust-traffic-cnt1` (để public, Bảo chấp nhận). **Không dùng `gate_frames_v1_prelabeled.zip`** (vẫn giữ trên Drive). Ảnh trên Roboflow là ảnh đã tô đen ngoài ROI (`gate_frames_v1`), tên file đổi `.0s` thành `-0s`.
   - ⚠ **Roboflow xếp lớp theo thứ tự chữ cái khi export** (`bicycle, motorbike, person`). Script dựng dataset phải **ánh xạ theo tên lớp**, không theo chỉ số.
4b. **Quy ước người lái đổi sang kiểu COCO (Bảo chốt 06/12):** mọi người, kể cả người lái, người ngồi sau, người đạp xe, đều có box `person`; box `motorbike`/`bicycle` **chỉ bao chiếc xe**.
   - Lý do: đã bỏ dataset công khai nên không cần khớp quy ước IT/SoICT nữa; Auto Label của Roboflow, nhãn nhóm đã duyệt và model COCO pretrained đều theo kiểu này, nên ít công sửa và hợp với tập train nhỏ.
   - Hệ quả cho bước đếm (F): người lái và người đi bộ phân biệt **ở cấp track**: track `person` đi cùng một track xe trong phần lớn đời sống của nó là người lái, không đếm là người đi bộ. Có thêm số liệu "tổng số người qua cổng".
   - `scripts/prelabel.py` (luật gộp người lái vào box xe) đã lỗi thời. `docs/labeling_guide.md` đã viết lại theo kiểu COCO, 3 lớp (06/12).
4c. **Nhãn khởi đầu cho 300 frame train (06/12): gộp Auto Label của Roboflow với YOLO11x COCO.**
   - Auto Label (model ngôn ngữ thị giác, nhóm chạy): 7 803 person, 3 428 motorbike, 58 bicycle. Đúng kiểu COCO, nhưng box rộng/lệch 10–20 px và sót khoảng 1/4 xe máy ở cụm đông (v3). Preview so sánh trên `v3_t106`: Auto Label 23 xe máy; GPT-6.2 Sol có 3 ảnh mẫu 32; Gemini 4 Argon 11.
   - YOLO11x COCO chạy local trên ảnh gốc (imgsz 1280, CPU, 574 s cho 300 frame), giữ box có ≥ 1/3 diện tích trong ROI.
   - Gộp theo từng lớp (xe đạp/xe máy khớp chung), khớp tham lam IoU ≥ 0.4: box khớp được **lấy hình học của YOLO** (IoU trung bình 0.81 giữa hai nguồn); box chỉ có ở Auto Label thì giữ; box chỉ có ở YOLO thì thêm nếu conf ≥ 0.30 (motorbike), 0.40 (person), 0.50 (bicycle). Xe YOLO bắt với conf 0.3–0.5 kiểm bằng mắt phần lớn là xe thật bị che.
   - Kết quả: khoảng 3 900 motorbike (+13%), 8 000 person, 55 bicycle. 6 ảnh nhóm đã sửa tay được giữ nguyên.
   - Đã ghi đè lên Roboflow bằng upload zip. **Hệ quả phụ:** upload qua API đưa 294 ảnh thẳng vào Dataset (job `fused-autolabel-yolo11x-0612`), không còn ở job duyệt; nhóm sửa trực tiếp trong Dataset. Bản sao nhãn Auto Label gốc và kết quả YOLO: `work/roboflow_backup/`. (Script tạm ở đó đã được đưa vào repo ngày 07/12, xem mục 0.7.)
   - **Bản v2 (06/12 tối, đang dùng):** Bảo thấy box trên xe chỉ lộ nửa hoặc đuôi xe; siết lại toàn bộ (`run2.py` + `fuse2.py`):
     - thêm lượt YOLO11x imgsz 1920 (conf ≥ 0.05) gộp với lượt 1280 → khớp được nhiều box của Auto Label hơn, box sát vật hơn;
     - **thu mọi box về phần nằm trong ROI** (ROI dời theo homography từng frame); bỏ box có < 60% (person) / < 50% (xe) diện tích trong ROI — loại "chỉ thấy chân" dưới mép vùng đen;
     - **mô hình kích thước kỳ vọng**: log(diện tích) tuyến tính theo y đáy box, fit riêng từng setup camera và lớp trên box tin cậy. Bỏ box có diện tích < 0.2 kỳ vọng; < 0.22 (xe) / 0.25 (người) nếu conf < 0.75; < 0.33 nếu bị mép ROI/mép ảnh cắt; box xe chỉ YOLO thấy mà > 2 lần kỳ vọng và conf < 0.5 (thường gộp nhiều xe). Ngưỡng chọn bằng cách xem ảnh ghép các box ở từng khoảng tỉ lệ. Xe đạp không áp luật này (dáng mảnh), nhóm kiểm tay;
     - khử trùng: NMS cùng lớp IoU 0.6, box nhỏ nằm gần trọn trong box lớn cùng lớp (IoA ≥ 0.85, người 0.9) thì bỏ; box cao < 15 px hoặc rộng < 8 px thì bỏ.
     - Kết quả: 3 938 motorbike, 7 874 person, 39 bicycle trên 300 frame (v3: 27 xe máy, 45 người mỗi frame). Đã bỏ 361 mảnh vụn, 676 box gần hết nằm ngoài ROI, 452 box trùng. 7 ảnh nhóm sửa tay được giữ nguyên.
   - **Video 07/12 (val/test):** dùng cùng cách (Auto Label GPT-6.2 Sol có 8–10 ảnh mẫu lấy từ frame train đã duyệt, gộp với YOLO11x), nhưng **nhóm phải duyệt 100% từng ảnh**. Không dùng model của chính mình (exp02) để gán sẵn tập test, vì nhãn test sẽ nghiêng theo model cần đánh giá.
4d. **Quy tắc gán nhãn đã rà lại cho cảnh cổng (06/12 tối)**, ghi ở `docs/labeling_guide.md` mục 3 và bảng 3a:
   - giữ vật bị che nếu **nhận ra chắc chắn lớp và thấy khoảng 1/3 trở lên**; chỉ thấy một bánh, đuôi xe, đèn hậu, một gương, cái mũ thì bỏ (Bảo đã bỏ các box xe đạp chỉ thấy bánh — đúng quy tắc này);
   - vật vắt qua mép vùng đen/mép ảnh: box chỉ bao phần thấy được; giữ nếu khoảng một nửa trở lên trong vùng thấy được, người phải thấy đầu hoặc thân trên (khớp với luật lọc tự động 60%/50%);
   - **nhất quán giữa frame liền nhau** (frame cách nhau khoảng 1 s, xe đỗ lặp lại nhiều frame);
   - cụm dính không tách được thì không vẽ một box to bao cả cụm.
5. **Còn treo:**
   - Trang artifact hướng dẫn cho nhóm (https://claude.ai/artifact/CYwopcMXAMD6ydpAbUYXGQ) vẫn là bản cũ 5 lớp; bản đúng là `docs/labeling_guide.md`.
   - ~~`configs/data/gate_classes.yaml` vẫn theo 5 lớp~~ → đã chuyển sang 3 lớp ngày 08/12 (mục 0.8). `scripts/prelabel.py` (lỗi thời) dùng `gate_classes_legacy5.yaml`.
   - **08/12:** đã commit code, config và tài liệu dạng chữ (gồm PLAN này và code ngày 07/12), vì Kaggle/Colab cần `git pull`. **Vẫn chưa commit** mọi ảnh (`configs/roi/ref/*_1207_*.jpg`, `docs/figures/labeling/`) và `docs/labeling_guide.md`: chờ Bảo quyết cách xử lý ảnh có mặt học sinh trên repo GitHub đang public (mục 9). Ảnh minh họa cũ đã chuyển ra `work/old_labeling_figures/`.
6. **Việc ngày 07/12:** đã làm phần lớn, trạng thái và việc tiếp theo ở mục 0.7.
7. **Video quay ngày 07/12: chia tập và chuẩn bị gán nhãn (Bảo chốt 07/12).**
   - **6 video** (đã có ở `D:/traffic-yolo/video/`, ⚠ **chưa có trên Drive** `DL-traffic/videos/`, Colab cần để chạy tracking). Đều 1920x1080 @ 59.94 fps. Giờ quay lấy từ metadata:

     | Video | Giờ quay | Dài | Cảnh | Tập |
     |---|---|---|---|---|
     | v5 | 09:43–09:53 | 10.0 phút | sáng, nắng gắt, bóng cây mạnh, thưa | **train** phút 0–7, **val** phút 8–10 (phút 7–8 bỏ làm vùng đệm) |
     | v6 | 11:29–11:39 | 10.2 phút | trưa, giờ ra về, thưa đến vừa | **test** |
     | v9 | 17:26–17:31 | 5.3 phút | chạng vạng, **đông nhất** | **test** |
     | v10 | 17:32–17:37 | 5.0 phút | tối, rất đông | **val** |
     | v7 | 17:39–17:44 | 5.0 phút | tối, đông vừa rồi thưa dần | **train** |
     | v8 | 17:44–17:49 | 5.0 phút | tối hẳn, thưa | **train** |

     Cộng thêm train cũ: v1–v4 (300 frame, toàn ban ngày).
   - **Số thứ tự file không theo thời gian:** buổi tối quay gần như liền 17:26 → 17:49 theo thứ tự v9 → v10 → v7 → v8 (IMG_6982–6985), mỗi file cách nhau khoảng 1 phút.
   - **Vì sao chia như vậy** (để trả lời cô):
     - test cách train xa nhất: v9 cách v7 (train gần nhất) 7 phút, v10 (val) nằm giữa làm vùng đệm; v6 cách v5 khoảng 1,5 giờ. Nếu v10 vào test thì chỉ cách train 1 phút, cùng một đám đông, mAP đẹp giả;
     - test là cảnh khó nhất (cao điểm tan trường lúc chạng vạng) cộng cảnh trưa, đúng mục đích phân tích;
     - val có cả sáng và tối để chọn epoch và chỉnh conf/IoU;
     - train cũ toàn ban ngày nên phải thêm cảnh tối (v7, v8) vào train. **Thí nghiệm cho báo cáo:** exp02a (chỉ train cũ) so với exp02b (train cũ + frame mới), chỉ đổi đúng yếu tố dữ liệu, trả lời câu "lệch phân phối" của cô;
     - xe đỗ: ROI loại bãi xe dưới mái tôn và góc dưới phải (giống setup C), nên xe đỗ suốt buổi tối không lọt vào cả train lẫn test;
     - **rủi ro chấp nhận, ghi vào báo cáo:** v10 (val) liền v9 (test), nên conf/IoU chỉnh trên val có thể hợp test hơn thực tế một chút; v5 chia theo khối thời gian (có vùng đệm, cảnh thưa nên rò rỉ ít).
   - **Số frame chốt khoảng 390** (val/test duyệt 100%, cao điểm có 80–120 vật/ảnh):
     - train v7+v8 khoảng 130 và v5 phút 0–7 khoảng 50 (`--dense-frac 0.7`);
     - val v10 khoảng 60 và v5 phút 8–10 khoảng 25; test v9 khoảng 70 và v6 khoảng 50. Val và test **rải đều theo thời gian** (`--dense-frac 0 --min-gap 4`) để mAP phản ánh đúng phân phối thật.
     - Thứ tự gán: val/test trước (có test là đo được baseline COCO và exp01 ngay), rồi train v7/v8 (cảnh tối), cuối cùng v5.
     - Đếm tay ground truth: test v9 2 phút + v6 3 phút; val v10 2 phút để tinh chỉnh.
   - **Đã làm 07/12 (chưa commit):**
     - `configs/videos.yaml`: thêm v5–v10, thêm trường `split` cho mọi video (chuỗi = cả video; `[[tập, giây_đầu, giây_cuối], ...]` = chia theo khối thời gian). `src/gatecount/videos.py` đọc và kiểm tra (`Segment`, `split_at`, báo lỗi khi khối chồng nhau).
     - **ROI:** Bảo kiểm tra thấy khung hình các video lệch nhau ít, sáng và trưa không khác, nên chỉ có **2 setup**: `D_1207_day` (v5, v6) và `E_1207_evening` (v9, v10, v7, v8). Frame tham chiếu chọn theo minimax: frame có độ lệch lớn nhất tới mọi frame mẫu trong nhóm là nhỏ nhất (v5 @ 540 s, v9 @ 300 s). Camera trôi tới khoảng ±160 px theo chiều dọc (v6), có lúc đổi zoom (v8). `check_roi.py --every 15` trên cả 6 video: **147/147 frame khớp được**, inlier thấp nhất 46 (v6, ngưỡng 40), lệch nền giảm từ 40–60 xuống 15–32. Ảnh phủ: `work/roi_check_1207/<id>_roi.jpg`. ✅ Đã dùng để trích frame (07/12).
     - `scripts/extract_frames.py`: thêm `--split` (chỉ đọc video và khối thời gian của tập đó; vùng đệm không đọc), `--quota v9=70 v6=50`, và cột `split` trong manifest.
     - **Pipeline gộp nhãn đã vào repo:** `src/gatecount/labelfuse.py` (hàm thuần), `scripts/coco_detect.py`, `scripts/fuse_labels.py`, `scripts/build_roboflow_zip.py`. Đã sửa lỗi lấy id bằng `name[:2]` (`v10` bị hiểu thành `v1`); setup lấy từ cột `roi_setup` của manifest; tên Roboflow đổi mọi dấu `.` trong tên thành `-`. **Kiểm tra hồi quy:** chạy lại trên 300 frame cũ ra giống hệt bản v2 đã upload (293/293 ảnh). Thêm `tests/test_labelfuse.py`; toàn bộ pytest đạt.
   - ✅ **Đã xong 07/12 (qua `/goal`, đặc tả `work/goal_1207.md`, báo cáo chi tiết `work/gate_frames_1207/REPORT.md`):**
     - Bảo duyệt ROI bằng cách giao goal ("kế hoạch đã ổn").
     - Trích frame đúng quota: train 180 (v5 50, v7 65, v8 65), val 85 (v10 60, v5 25), test 120 (v9 70, v6 50). Đăng ký ảnh gần như 100% ok; v5 không có frame nào trong vùng đệm 420–480 s.
     - Nhãn khởi đầu: Auto Label GPT-6.2 Sol với 9 ảnh mẫu (7 ảnh nhóm sửa tay + 2 ảnh có xe đạp), gộp với YOLO11x 1280 + 1920 bằng `fuse_labels.py`, thêm luật `--frag-bicycle 0.2` (xe đạp chỉ còn một bánh). Luật này mặc định tắt, kiểm tra hồi quy trên 300 frame cũ vẫn giống hệt.
     - **Trên Roboflow:**
       - **train** 180 ảnh trong Dataset (motorbike 2 009, person 4 156, bicycle 50);
       - **val** 85 ảnh trong job `VAL-1207 duyệt 100% (v5 phút 8-10 + v10 tối)` (1 498 / 4 079 / 43);
       - **test** 120 ảnh trong job `TEST-1207 duyệt 100% (v6 trưa + v9 cao điểm)` (1 718 / 5 101 / 59).
       
       Val/test không thuộc Dataset cho tới khi được Approve. Đúng split, đúng tag (`<tập>-1207`, `video-1207`). Đã tải lại để đối chiếu: số box từng ảnh khớp file local. 300 ảnh cũ không đổi (3 942 / 7 874 / 23).
     - Độ đông trung bình mỗi frame: v9 19,5 xe máy và 57,7 người; v10 24,1 và 66,1; v7 21,5 và 40,8; v6 7,0 và 21,3; v8 6,9 và 17,8; v5 khoảng 3 và 6.
   - **Việc tiếp theo:**
     1. **Nhóm duyệt:** test 100% → val 100% → train (`v7_`, `v8_` rồi `v5_`). Kiểm kỹ mọi box `bicycle` (tỉ lệ 0.2–0.3 hay là một bánh) và mảnh xe đỗ ở mép ROI. Xem `docs/labeling_guide.md` mục 5.
     2. Sau khi duyệt: export YOLOv8 (không preprocessing, không augmentation), viết `scripts/build_gate_dataset.py` (bước D), train exp02a (chỉ train cũ) và exp02b (train cũ + 1207).
     3. Video 07/12 chưa lên Drive (Drive còn 5,7 GB, video khoảng 5 GB): Bảo quyết đưa cả 6 video, chỉ v6/v9/v10 (khoảng 2,5 GB), hay nén 720p.
     4. Trên Roboflow còn vài job rỗng hoặc phụ (`*-1207 - Auto Label`, `test-1207-fused`, `test-1207 - duyệt 100%`): xóa trên web nếu muốn, mình không tự xóa.
     5. Bước F: camera trôi nhiều, nên **vạch đếm phải dời theo H từng frame** giống ROI.
8. **gate_v1 và exp02–05 (08/12).** Nhóm đã duyệt xong nhãn và export Roboflow version 1 vào `dataset_roboflow/` (bản zip cũng có trên Drive). Bảo chốt: train **YOLOv8s và YOLO26s, mỗi model cả from scratch lẫn từ COCO**, ở **imgsz 960**, **Kaggle là nơi train chính**, Colab dự phòng.
   - ✅ **gate_v1** (`scripts/build_gate_dataset.py`, `docs/dataset_gate_v1.md`): train 480 / val 85 / test 120 ảnh. Instance: person 12 030 / 4 079 / 5 101, motorbike 5 951 / 1 498 / 1 718, bicycle 73 / 43 / 59. Tập của từng ảnh được tính lại từ `videos.yaml` và khớp 685/685 với cách chia của Roboflow. Lớp được ánh xạ theo tên về `0 person, 1 bicycle, 2 motorbike` (`configs/data/gate_classes.yaml` giờ là 3 lớp; bộ 5 lớp cũ chuyển sang `gate_classes_legacy5.yaml`, chỉ `prelabel.py` còn dùng). Zip ở Drive `datasets/gate_v1.zip`, md5 `271b7576…89da9`.
   - ✅ **Đánh số lại thí nghiệm** (thay cho exp02a/b và exp03 cũ): exp02 v8s COCO, exp03 26s COCO, exp04 v8s scratch, exp05 26s scratch. Khối `train` của 4 config giống hệt nhau (200 epoch, patience 50, AdamW lr0 0.001429, batch 16, imgsz 960). Thiết kế và lý do: `docs/exp02_05_design.md`.
   - ✅ **Code:**
     - `train.py`: thêm `--auto` (train / resume / chỉ đánh giá test / bỏ qua) và `--device`; kiểm tra init scratch/coco; tự đánh giá test sau khi train (`test_metrics.json`); đọc dataset đã giải nén dưới `/kaggle/input`.
     - `scripts/run_queues.py`: 2 hàng đợi song song, mỗi GPU một hàng; nối tiếp run từ output của version Kaggle trước.
     - `scripts/eval_test.py`: Baseline 0 COCO zero-shot và bảng tổng hợp `exports/tables/gate_v1_test.md`.
     - `paths.yaml` thêm khối `kaggle`.
     - `notebooks/kaggle_train.ipynb` (sinh bởi `make_kaggle_notebook.py`); notebook Colab chuyển sang gate_v1.
   - ✅ **Đã kiểm tra trên CPU local** (mini dataset, imgsz 320): cả 4 config chạy thông; resume sau khi bị ngắt; giả lập một version Kaggle mới nối tiếp run dở; hai hàng đợi song song (giả lập bắt được lỗi hai tiến trình cùng chuẩn bị dataset, đã sửa); Baseline 0; bảng tổng hợp. Pytest 90/90.
   - **Việc tiếp theo:**
     1. 👥 Bảo làm trên Kaggle theo **`docs/kaggle_guide.md`**: tạo dataset Private `gate-v1` từ `gate_v1.zip`; import notebook; chọn GPU T4 x2 và bật Internet; chạy `RUN_SMOKE = True` để đo s/epoch, **báo lại khối `KET QUA SMOKE`**; sau đó `RUN_SMOKE = False` rồi Save & Run All (Commit).
        - ⚠ **Lần chạy đầu (08/12) lỗi ngay ô 1:** `(kh` → `_IncompleteInputError`. Ô trên Kaggle chỉ còn mảnh `(kh` của dòng chú thích tiếng Việt có dấu, trong khi file gốc vẫn chạy đúng trên IPython 9.19 / Python 3.13. **Đã sửa:** notebook Kaggle chỉ còn 3 ô code ASCII (có test chặn ký tự có dấu); logic chuyển vào `scripts/kaggle_run.py` (kiểm tra môi trường, nối tiếp run cũ, smoke kèm ước tính giờ, 2 hàng đợi, Baseline 0, nén output). Đã chạy thử cả hai mode trên CPU với giả lập Kaggle.
     2. Nếu smoke cho thấy hơn khoảng 30 s/epoch ở 480 ảnh: giảm `epochs` cho **cả 4 config** (ví dụ 150).
     3. ~~Bảo tải output, Claude phân tích.~~ ✅ **Xong 08/12**:
        - Output ở `DL-traffic-kaggle-output-exp02-05/` (local) và `G:/My Drive/DL-traffic/DL-traffic-kaggle-output/`.
        - Phân tích ở **`docs/exp02_05_results.md`** (`scripts/analyze_test.py`, dữ liệu ở Drive `exports/analysis_gate_v1/`). EXPERIMENTS.md đã điền.
        - Test mAP50-95: B0 0.33/0.35, **exp02 v8s COCO 0.544**, exp03 26s COCO 0.524, exp04 v8s scratch 0.431, exp05 26s scratch 0.417.
        - Kết luận chính: fine-tune +0.17–0.21 (dồn vào cảnh tối và đông); COCO hơn scratch +0.10–0.12 (bicycle mất nhiều nhất); v8s và 26s hòa ở person/motorbike; 26s chậm hơn trên T4; ở conf chọn trên val, exp03 đếm theo ảnh sát nhất.
     4. **Tiếp theo:**
        - bước F/I (đếm qua vạch) với hai ứng viên exp02 và exp03, chọn bằng sai số đếm;
        - thí nghiệm rẻ: gộp bicycle vào motorbike ("xe hai bánh", 1 run COCO khoảng 30 phút);
        - nếu còn quota: exp02 ở imgsz 1280 cho người nhỏ.
9. **6 video mới (v11–v16): domain shift và train thêm dữ liệu (Bảo chốt 10/12).** Chi tiết: `work/gate_frames_1210/REPORT.md`.
   - **Video** (đổi tên theo thứ tự thời gian; tên gốc ghi trong `configs/videos.yaml`, có trường mới `scene`):
     - lối "Điểm trông giữ xe": v11 (08/12, sáng), v15 (10/12, chạng vạng), v16 (10/12, tối), rất nhiều xe đạp;
     - v12: cổng trường quay từ góc cao, điện thoại khác, 30 fps (lệch gần);
     - v13, v14: lối tầng hầm, máy quay ngang, cảnh thưa (lệch xa).
   - **Hai câu hỏi:**
     1. *Model hiện tại gặp domain mới ra sao?* Chấm zero-shot exp02 trên lối giữ xe (v11, v15, v16) và cổng góc cao (v12); tầng hầm chấm luôn làm mốc "trước".
     2. *Thêm dữ liệu có làm model tổng quát hóa tốt hơn không?* Lối giữ xe đưa vào train/val; **chỉ test trên v12 (lệch gần) và tầng hầm (lệch xa)**, cả hai chưa từng vào train.
   - **Chia tập:**
     - train: v11 90 + v15 giây 0–408 130 (60 s cuối v15 bỏ làm vùng đệm trước v16);
     - val: v16 70;
     - test: v12 100 + v13 30 + v14 70.
     
     Chia theo buổi quay; bảng rò rỉ ở kế hoạch.
   - **Thí nghiệm** (khối `train` giống hệt exp02):
     - **exp06** v8s COCO trên gate_v2 (khoảng 700 ảnh train);
     - **exp07** đối chứng: 480 ảnh = 260 ảnh cổng (ngẫu nhiên, chia đều theo video, seed 0) + 220 ảnh lối giữ xe. So với exp02 thì tách được tác dụng của "đa dạng" khỏi "số lượng".
     
     Không train lại 26s. Config exp06/07 phải chốt và commit **trước** khi xem kết quả zero-shot trên v12 và tầng hầm; epoch và conf chỉ chọn trên val.
   - **Số chính trong báo cáo:**
     - câu 1: exp02 trên từng video mới, đặt cạnh test_gate;
     - câu 2: exp06 so với exp02 trên v12 và tầng hầm, kèm bootstrap CI theo cặp.
     
     Tầng hầm ít xe nên số chính ở đó là person. exp07 và test_gate là số phụ.
   - ✅ **Đã làm 10–11/12:**
     - ROI 4 setup (Bảo duyệt). Cạnh chạm mép được kéo ra ngoài khung vì camera có lúc zoom ra.
     - Trích 490 frame.
     - YOLO11x 1280 + 1920.
     - Auto Label với 10 ảnh mẫu đã kiểm (loại 10 ứng viên sót nhãn: gate_v1 còn sót nhãn ở v10/v7/v8/v5).
     - Gộp với luật mới **`--keep-head-cut`** (giữ đầu + vai người ngay dưới camera; mặc định tắt, hồi quy 07/12 giống hệt 385/385).
     - Ghi đè nhãn lên Roboflow. **Cả 490 ảnh vào 4 job duyệt 100%**: A lối giữ xe v11 + v16 (làm trước), B v15, C test v12, D test tầng hầm.
     - Đối chiếu: mẫu 25 ảnh khớp 100%; Dataset vẫn 685 ảnh cũ.
   - ✅ **Đã làm 11/12:**
     - Nhóm duyệt xong 4 job, Approve vào Dataset (1 175 ảnh); export Roboflow **version 2** → `dataset_roboflow_v2/`.
     - **gate_v2** (`work/datasets/gate_v2`, Drive `datasets/gate_v2.zip`, md5 `8bf73345…a7c1`): train 700 / val 155 / test 320. Nhãn 685 ảnh cũ giống hệt gate_v1. Manifest có cột `scene`. Kèm danh sách `train_ctrl480.txt` (260 ảnh cổng, seed 0, chia theo tỉ lệ từng video, cộng 220 ảnh lối giữ xe) và `test_{gate,gatehigh,basement}.txt` cùng các `data_*.yaml`.
     - Code: `configs/experiments/exp06.yaml`, `exp07.yaml` (khóa mới `data_yaml`); `kaggle_run.py --exps`; notebook Kaggle có `EXPS`. Hướng dẫn chạy: `docs/kaggle_guide.md` (Save & Run All (Commit)).
     - Config exp06/07 commit **trước** khi xem bất kỳ kết quả nào trên v12 hay tầng hầm.
   - ✅ **Câu hỏi 2 xong (12/12):** [`docs/exp06_07_results.md`](docs/exp06_07_results.md).
     - Kaggle: exp06 142 epoch / 54 phút, exp07 106 epoch / 32 phút. Output ở `DL-traffic_kaggle_output-exp06-07/`.
     - Số chính thức theo cảnh (`eval_test.py --scenes`, tái lập đúng số Kaggle của exp02 và B0 trên test cổng). Bootstrap theo cặp, theo ảnh và theo khối 30 s (`analyze_test.py --preset gate_v2`, `block_bootstrap.py`). Conf chọn trên val gate_v2.
     - **Kết quả:** exp06 hơn exp02 ở mọi cảnh. AP50-95 person: tầng hầm +0.053 (CI theo khối [+0.033, +0.060]), cổng góc cao +0.023, cổng +0.007 (không quên). Cơ chế: FP nền trên vật tĩnh lạ giảm 2–5 lần; đếm người ở v12 lệch từ +4.7 còn +0.25 mỗi ảnh.
     - exp07: đa dạng giúp tầng hầm nhưng mất khoảng 0.01 ở cảnh cổng; exp06 hơn exp07 ở mọi cảnh.
     - **B0 COCO vẫn tốt nhất ở tầng hầm** (person 0.809): fine-tune trên cảnh cổng làm model chuyên hóa.
     - Nghi sót nhãn xe máy đỗ ở tập test tầng hầm.
   - ✅ **Câu hỏi 1 xong (12/12):** [`docs/newscene_zeroshot.md`](docs/newscene_zeroshot.md) (`scripts/eval_newscene.py`).
     - exp02 zero-shot (`model.val`), mAP50-95 person + motorbike: cổng 0.590 → v12 0.654 (đổi góc máy: **không rớt**) → lối giữ xe 0.47–0.54 (**rớt 0.05–0.12**; mAP50 rớt 0.09–0.18; lợi thế so với COCO co từ +0.23 về −0.04 đến +0.08) → tầng hầm: COCO tốt hơn (−0.09).
     - Người không rớt ở AP50 (0.89–0.92); v11 thua B0 ở AP50-95 vì box kém khít. FP tăng, nên đếm dư 27–33%. Xe máy: AP50 từ 0.85 xuống 0.48–0.65, AP50-95 từ 0.57 xuống 0.28–0.39.
     - **Xe đạp sụp: AP50 từ 0.59 xuống 0.11–0.36, AP50-95 từ 0.45 xuống 0.09–0.22, kém cả B0.** Xe đạp nhìn ngang bị gọi là xe máy: quên kiến thức ở lớp hiếm (73 mẫu train).
     - Ánh sáng không phải nguyên nhân chính; nguyên nhân là góc nhìn và thành phần vật thể.
   - **Việc tiếp theo:**
     1. ~~Câu hỏi 1~~ (xong).
     2. ~~Bước đếm F + giao diện demo~~ (xong 11/12, mục F). **Còn lại: bước I** (nhóm đếm tay 2–3 đoạn theo quy ước "đếm lượt" ở `docs/demo_guide.md` mục 3.3, rồi quét tham số bằng `scripts/count_video.py --from-tracks`).
     3. Tùy chọn: sửa nhãn tầng hầm (version 3) và chấm lại cả 4 model; `docs/dataset_gate_v2.md`; `audit_labels`.

---

## 1. Trạng thái hiện tại (tóm tắt)

| Hạng mục | Trạng thái |
|---|---|
| Hạ tầng local, GitHub, Colab, Drive | ✅ Đã xong và chạy thật (mục 3) |
| Khảo sát 2 dataset công khai | ✅ `docs/dataset_public_v0.md` |
| Dataset thử `public_v0` (4 lớp phương tiện) | ✅ Zip trên Drive |
| Baseline 0: COCO YOLO11s chưa fine-tune | ✅ Chỉ định tính trên video 3 |
| **exp01:** fine-tune YOLO11s trên public_v0 | ✅ mAP50 0.871 trên val công khai. Đã chạy trên video 1 và 3, đã phân tích (`docs/exp01_analysis.md`) |
| Frame cổng trường có nhãn | 🟡 **Tập train:** 300 frame (`gate_frames_v1.zip`), nhóm đang gán trên Roboflow (06/12). **Tập val/test:** chờ video quay 07/12 |
| Bước A: trích frame | ✅ 300 frame, ROI bám theo camera. Bảo đã duyệt ROI (02/12). Zip nằm ở Drive `datasets/gate_frames_v1.zip` (102 MB, đã kiểm tra md5). Theo mục 0, cả 300 frame là **tập train** |
| Bước C: hướng dẫn gán nhãn | 🟡 `docs/labeling_guide.md` và trang cho nhóm https://claude.ai/artifact/CYwopcMXAMD6ydpAbUYXGQ (06/12). **Đã lỗi thời** sau mục 0 (vẫn ghi 5 lớp, 4 gói, v4 là test); phần quy ước box vẫn đúng |
| Bước B: gán nhãn sẵn | ✅ Đã chạy trên CPU local (02/12), nhưng **không dùng nữa**: Bảo dùng pre-label của Roboflow (mục 0). Zip vẫn ở Drive `datasets/gate_frames_v1_prelabeled.zip`; số thống kê vẫn dùng được cho báo cáo |
| **Camera bị trôi** (phát hiện 02/12) | ✅ Đã xử lý bằng ORB + homography (`src/gatecount/stabilize.py`): 498/498 ứng viên khớp được, độ lệch nền giảm khoảng 60% (mục 4a) |
| Lớp `person` | ❌ Chưa có trong model fine-tune |
| Logic đếm qua vạch | ✅ `src/gatecount/counting.py` + giao diện `app/demo.py` (11/12); chờ đếm tay để đo sai số (bước I) |
| Nhãn box (1 175 ảnh gate_v1/v2) | ✅ Nhóm đã kiểm tra tay toàn bộ (xác nhận 12/12). Dùng làm ground truth cho mAP và sai số đếm theo khung hình |
| Đếm tay ground truth **số lượt qua vạch** | ❌ Chưa làm (cần đếm trên video liên tục, nhãn box rời ~1 frame/s không thay được) |
| Video quay thêm giờ cao điểm | 🟡 **Quay ngày 07/12**, dùng làm val và test (mục 0, mục 8) |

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
| Lớp nhãn chính thức | **`0 person, 1 bicycle, 2 motorbike`** (đổi ngày 06/12, trước đó là 5 lớp có `car`, `large_vehicle`). Ô tô trong ROI không gán nhãn. Có thể gộp `bicycle` vào `motorbike` nếu AP quá thấp. | Bảo, 06/12 |
| Dữ liệu train | **Chỉ cảnh cổng trường**, bỏ `public_v0`. exp01 giữ làm baseline cho báo cáo. | Bảo, 06/12 |
| Chia tập | train = 4 video cũ (300 frame); val và test = video quay 07/12, chia theo buổi. Video 07/12 không vào train. | Bảo, 06/12 |
| Công cụ gán nhãn | Roboflow **Core** (dự án private), dùng pre-label của Roboflow, nhóm kiểm tra lại. Không dùng nhãn sẵn của `prelabel.py`. | Bảo, 06/12 |
| Có đếm người đi bộ | **Có** (lớp `person`) | Bảo, 02/12 |
| Người lái xe máy | **Chọn cách đơn giản nhất:** box `motorbike` bao luôn người lái, người lái không gán `person` (giống IT và SoICT). Không viết logic tách hoặc gộp riêng, trừ khi gây lỗi đếm rõ ràng. | Bảo, 02/12 |
| Nơi chạy việc nặng | **Train, chạy video dài và gán nhãn tự động bằng model lớn đều chạy trên Colab.** Máy local chỉ viết code, kiểm tra dữ liệu, chạy thử rất nhỏ. | Bảo, 02/12 |
| Video quay thêm | Nhóm quay thêm giờ cao điểm, cùng góc máy (hướng dẫn ở mục 8) | Bảo, 02/12 |
| Gán nhãn frame cổng trường | ~~Khoảng 300 frame, nhãn sẵn của `prelabel.py`, Roboflow bản free~~ → thay bằng dòng "Công cụ gán nhãn" ở trên. | Bảo, 02/12 |
| Vùng gán nhãn | **Chỉ trong ROI cổng.** Phần ngoài ROI tô đen ở cả lúc train lẫn suy luận. ROI cũng là kỹ thuật tiền xử lý phải chứng minh bằng số liệu (bước H). | Bảo, 02/12 |
| Video quay thêm (trạng thái) | **Quay ngày 07/12.** Toàn bộ dùng cho val và test. | Bảo, 06/12 |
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
   datasets/public_v0.zip, gate_v1.zip   videos/video 1..4   runs/<run>/   exports/track/<run>/

Kaggle (T4 x2, nơi train chính từ 08/12) ── notebooks/kaggle_train.ipynb (git clone repo public)
   input: dataset Private gate-v1 (+ Notebook Output của version trước để nối tiếp)
   output: /kaggle/working/DL-traffic/{runs,exports} + DL-traffic_kaggle_output.zip
   → Bảo tải zip về, giải nén vào G:\My Drive\ → Claude đọc runs/ như với Colab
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
- Đây là chất liệu trực tiếp cho câu hỏi của cô về thiết kế tập nhãn khi phân phối bị lệch. **Đã chốt 06/12: bỏ 2 lớp này** (mục 0). Hai hướng đã cân nhắc nhưng không chọn: giữ 2 lớp và học từ dữ liệu công khai; gộp thành `vehicle_other`.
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

### C. Hướng dẫn gán nhãn cho nhóm. 🟡 Viết xong 06/12, nhưng phần lớp, chia gói và tập val/test đã lỗi thời theo mục 0
**Đã làm (06/12):**
- `docs/labeling_guide.md` (bản gốc trong repo) và ảnh ví dụ ở `docs/figures/labeling/`.
- Trang cho nhóm: https://claude.ai/artifact/CYwopcMXAMD6ydpAbUYXGQ. Mã nguồn trang ở `work/labeling_page/`, không commit.
- **Quy ước đã chốt trong hướng dẫn:**
  - người trên xe máy hoặc xe đạp không có box `person`;
  - người dắt xe gán `person` cộng một box xe riêng;
  - xe điện phân lớp theo hình dáng;
  - box bao phần nhìn thấy; bỏ vật bị che hơn khoảng 70%, phần thấy trong ROI dưới 1/3, hoặc cạnh dưới 15 px.
- **Chia việc thành 4 gói cân khối lượng:**
  - gói 1: v4 (117 frame, 1 006 box);
  - gói 2: v2 + v1 (74 frame, 1 791 box);
  - gói 3: v3 trước giây 99 (56 frame, 2 094 box);
  - gói 4: v3 từ giây 99 (53 frame, 2 099 box).
  - Gói 1 và 2 làm trước vì là tập val và test.
- **Export Roboflow:** không preprocessing, không augmentation, định dạng YOLOv8, lưu thành Drive `datasets/gate_frames_v1_labeled.zip`. Không dùng cách chia ngẫu nhiên của Roboflow.
- ⚠ **Riêng tư:** bản free của Roboflow có thể bắt buộc dự án public, mà ảnh có mặt học sinh. Hướng dẫn bảo nhóm kiểm tra trước khi upload; nếu bắt buộc public thì cân nhắc dùng CVAT.

**Mô tả gốc:**
- Viết `docs/labeling_guide.md`:
  - Định nghĩa 5 lớp, quy ước người lái, xe đỗ vẫn gán nhãn.
  - Kích thước tối thiểu (ví dụ ≥ 12 px).
  - Vật bị che hơn 70% thì bỏ qua.
  - **Quyết định vùng gán nhãn** (chưa chốt, mục 9): gán toàn khung, hay chỉ trong ROI cổng rồi tô đen phần ngoài ROI ở cả lúc train lẫn suy luận.
- Công cụ đề xuất: Roboflow (bản free, import kèm nhãn YOLO, chia việc cho nhiều người) hoặc CVAT.
- Mỗi người sửa một video. Thời gian ước tính 30–60 giây mỗi frame.
- Xong khi: export YOLO về Drive.

### D0. Video 07/12: trích frame train, val, test. ✅ Xong 07/12, đã lên Roboflow với nhãn khởi đầu; chờ nhóm duyệt
- Chi tiết và lệnh chạy: mục 0.7.

### D. Dựng `gate_v1` (🖥, sau khi có nhãn)
- Input: export YOLOv8 từ Roboflow (một hoặc hai zip trên Drive `datasets/`).
- Viết `scripts/build_gate_dataset.py`:
  - **Ánh xạ lớp theo tên** về `0 person, 1 bicycle, 2 motorbike` (Roboflow export theo thứ tự chữ cái). Báo lỗi nếu gặp lớp lạ.
  - Bỏ đuôi `.rf.xxxx` trong tên file, ghép lại với `manifest.csv` để biết video và giây của từng frame.
  - **Chia theo `configs/videos.yaml`** (trường `split`, dùng `VideoEntry.split_at(t_sec)` với giây lấy từ manifest; v5 chia theo khối thời gian). Không dùng cách chia của Roboflow.
  - Kiểm tra: mọi ảnh đều có file nhãn (ảnh không có vật thì file rỗng), tọa độ hợp lệ, không có ảnh trùng giữa các tập.
  - Ghi `docs/dataset_gate_v1.md`: thành phần, cách chia, thống kê **instance theo lớp** và theo tập, kích thước box.
- Xong khi: có `gate_v1.zip` trên Drive và tài liệu thống kê.

### E. exp02 và đánh giá trên tập test cổng (☁ hoặc Kaggle, ngày 09–10/12)
- Tạo `configs/experiments/exp02.yaml`: YOLO11s 640, fine-tune từ COCO trên gate_v1, `name: exp02_y11s_640_gatev1`.
  - Tập train chỉ khoảng 300 ảnh: giữ augmentation mặc định, đặt `patience`, theo dõi overfit trên val. Mỗi epoch rất ngắn, nên có thể chạy nhiều epoch hơn exp01.
  - Nếu không có GPU: dataset nhỏ nên **có thể train trên CPU local** (chưa đo; chạy `--smoke` để ước lượng thời gian trước).
- Viết `scripts/eval_gate.py`: chạy val trên **tập test cổng** cho 3 model:
  - COCO zero-shot (ánh xạ person, bicycle, motorcycle). Ghi rõ: box `motorcycle` của COCO không bao người lái, nên AP thấp một phần do lệch quy ước;
  - exp01 (chỉ tính `bicycle`, `motorbike`; không có `person`);
  - exp02.
  Xuất bảng AP theo lớp và confusion matrix.
- 🎓 Đây là bảng định lượng chính cho báo cáo. Nó trả lời: domain gap, tác dụng của fine-tune, ảnh hưởng của việc thêm lớp `person`.
- Error analysis: trích các ca FP/FN trên tập test, phân theo nhóm lỗi (vật nhỏ ở xa, che khuất, cụm đông, nhầm lớp, người lái, ánh sáng). Ghi vào `docs/error_analysis.md`.

### F. Logic đếm qua vạch (🖥, làm song song từ 03/12, không cần GPU). ✅ Xong 11/12

**Đã làm (11/12)** — chi tiết và bảng 17 tình huống: [`docs/demo_guide.md`](docs/demo_guide.md).
- `src/gatecount/counting.py`: vạch là đoạn thẳng; điểm neo tâm cạnh đáy; dải trễ ±m ("vạch kép ảo"); xác nhận c frame; đoạn di chuyển phải cắt đoạn vạch; lượt chờ cho track < k frame. **Đếm theo lượt** (quay đầu = 1 VÀO + 1 RA, RÒNG 0, cờ `uturn`) thay cho "mỗi chiều một lần": các lượt của một track luôn xen kẽ nên rung không đếm lặp, và RÒNG = cách đếm theo đối tượng. Người trên xe / đi bộ theo tỉ lệ frame điểm neo nằm trong box xe.
- `src/gatecount/analyzer.py` (DetectJob, CountJob, bù rung tổng quát: tham chiếu = frame vẽ vạch, keypoint ngoài các box, H mỗi 5 frame), `configs/models.yaml` + `src/gatecount/models.py` (mô tả model theo D3/D7/C8, ánh xạ lớp theo tên nên model COCO dùng được), `scripts/count_video.py` (CLI, `--config`, `--from-tracks`), `app/demo.py` (Gradio local, 2 tab).
- Kiểm chứng v12 (30 s, exp06): vạch đặt chỗ dòng xe đi đều cho số **ổn định theo m, c** (xe máy RA 27–28) và 1 track quay đầu; vạch đặt chỗ hàng xe đứng chờ ở cổng dao động mạnh và 10 track quay đầu → **vị trí vạch quan trọng hơn tham số**. Đối chiếu `ObjectCounter`: xe máy khớp 28/1, người lệch ~10% (tâm box so với chân, ROI). Giao diện và CLI cùng `run_config.json` ra **trùng từng sự kiện**.
- Tốc độ CPU: ~3–4 fps xử lý (x0.2–0.4 thời gian thực với stride 2–3).

**Giao diện bản 2 (11/12):** Bảo thấy bản đầu chậm, giật và khó hiểu.
- **Nguyên nhân chậm:** đo được model PyTorch CPU mất 174 ms/frame (khoảng 4 fps), trong khi video 30 fps với stride 2 cần 15 fps.
- **Tăng tốc:**
  - `src/gatecount/devices.py` tự chọn thiết bị theo thứ tự GPU NVIDIA > Apple > **Intel iGPU qua OpenVINO** > CPU;
  - OpenVINO trên iGPU Arc mất 32 ms/frame so với 137 ms trên CPU, mAP gần như không đổi (0,5202 so với 0,5207 trên test D3 góc cao). Cả pipeline đạt khoảng 11 fps, theo kịp thời gian thực với stride 3;
  - vẽ trên ảnh đã thu nhỏ; bù rung mỗi 10 frame (giữ 960 px / 5000 điểm vì cấu hình 640 / 3000 chỉ khớp 15/60 frame);
  - ghi video H.264 qua imageio-ffmpeg để phát lại mượt;
  - giới hạn số ảnh gửi lên trình duyệt; tùy chọn phát đúng tốc độ video.
- **Giao diện mới:** 4 bước ở cột trái; thẻ KPI VÀO / RA / RÒNG; dòng trạng thái hiện ms từng công đoạn; tab "❓ Hướng dẫn" đọc từ `docs/demo_guide.md`.
- **Cho các thành viên:**
  - `weights/` chuẩn hóa (bản gốc trên Drive `exports/weights/`); video v11–v16 cũng đã chép lên Drive `videos/`;
  - `docs/team_setup.md`, `scripts/check_setup.py`, `run_demo.bat`, `requirements-intel.txt`.

**Giao diện bản 3 (11/12): đổi thông số khi đang chạy, lưu cấu hình, gợi ý cho mọi video.**
- Ô **⚡** (số ảnh hiển thị, phát đúng tốc độ, hiện ID/vết/conf) áp dụng ngay lúc đang chạy. Ô **↻** (mọi ô còn lại, cả vạch/ROI) không áp dụng giữa chừng vì model, tracker, bộ đếm đã khởi tạo theo chúng; đổi thì hiện khung vàng liệt kê ô đã đổi, nút Chạy đổi thành **↻ Chạy lại** (lần cũ dừng, vẫn ghi file).
- **💾 Lưu cấu hình** theo video (`work/demo/saved/`), tự nạp lại khi chọn video; **↺ Khôi phục gợi ý**.
- k, c ghi theo giây trong gợi ý, đổi ra frame theo fps và stride; đổi stride thì k, c tự đổi theo.
- **Gợi ý cho cả 16 video** (`configs/count_presets.yaml`, cách chọn và bảng ở `docs/count_presets.md`): `scripts/tune_line.py` track 180 s đầu mỗi video, đặt vạch mồi ngang lối đi chính, thử 25 vị trí/góc, chọn theo "lượt sạch" (lượt − 2 × quay đầu − 0,5 × đứt gần vạch, lấy nhỏ nhất qua 3 giá trị m), rồi chọn c, m trong vùng ổn định và k lớn nhất giữ ≥ 98% số lượt. **Chưa có đếm tay**: đây là tiêu chí thay thế; bước I phải chấm lại bằng sai số thật.

**Giao diện bản 4 (11/12): tạm dừng / chạy tiếp, rà lại logic.**
- Mỗi tab có 4 nút: ▶ Chạy, ⏸ Tạm dừng (giữ tracker, bộ đếm, vị trí, video đang ghi), ▶ Chạy tiếp, ⏹ Kết thúc. Hai tab chạy độc lập (trước đây chạy tab này làm dừng tab kia).
- Đổi thông số rồi Chạy tiếp: k, c, m, vạch, ROI **đếm lại từ đầu** bằng quỹ đạo lưu trong bộ nhớ (không chạy lại model, kết quả như chạy từ đầu); model, thiết bị, imgsz, stride, conf, độ dài, bù rung… áp dụng **từ chỗ dừng**; bắt đầu và frame vẽ chỉ đổi bằng chạy lại từ đầu. Lịch sử đổi ghi vào `run_config.json` (`changes_during_run`).
- Lỗi logic tìm được khi rà: (1) tracker của `model.track` nằm trong model dùng chung giữa các lần chạy và hai tab, nên tab kia chạy là tracker bị tạo lại. Sửa: mỗi lần chạy một BYTETracker riêng, đối chiếu 60 frame v12 trùng 100% với `model.track`; thêm khóa suy luận. (2) Đổi stride giữa chừng làm k, c (tính theo frame) sai ý nghĩa thời gian. Sửa: bộ đếm nhận trọng số bước = stride của frame / stride hiện tại; video kết quả bỏ hoặc lặp ảnh cho đúng nhịp.

Kế hoạch gốc (giữ để đối chiếu):
- Viết `src/gatecount/counting.py`:
  - Điểm neo là **tâm cạnh đáy box**. Đếm khi điểm đó **đổi phía** so với vạch, có phân biệt chiều vào và ra.
  - **Bỏ phiếu lớp theo cả track**, có trọng số theo conf.
  - **Chỉ đếm track đã tồn tại ít nhất k frame.**
  - Mỗi track chỉ đếm một lần cho mỗi chiều.
  - **Camera trôi** (video 07/12 tới khoảng ±160 px): vạch đếm khai báo trong hệ tọa độ frame tham chiếu của setup, mỗi frame dời theo H (`gatecount.stabilize`) giống ROI, nếu không vạch sẽ trượt khỏi cổng.
  - **Người lái hay người đi bộ (quy ước COCO, mục 0):** với mỗi track `person`, tính tỉ lệ frame mà box người "ngồi trên" box một xe (chân người nằm trong box xe, phần lớn box người chồng lên xe) và luôn là **cùng một track xe**. Tỉ lệ ≥ 0.5 thì là người lái: không cộng vào số người đi bộ, cộng vào "số người trên xe". Đếm xe theo track xe.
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
- 👥 Đếm tay 2–3 đoạn, mỗi đoạn 1–2 phút, lấy từ **video test ngày 07/12**. Đếm theo lớp và theo chiều. Nên có 2 người đếm cùng một đoạn để kiểm chéo.
- Viết `scripts/tune_counting.py`: quét lưới conf × IoU (NMS) × k × vị trí vạch, chọn theo **MAE đếm**, không chọn theo mAP.
- Xong khi: có bảng sai số đếm trước và sau khi tinh chỉnh.

### J. exp03: một thí nghiệm thêm (☁, ngày 10–11/12, nếu còn thời gian)
- Chỉ đổi một yếu tố so với exp02. Các lựa chọn, theo thứ tự ưu tiên:
  - YOLO26s hoặc YOLOv8s (cùng cỡ s), hoặc `imgsz` 960 nếu lỗi chủ yếu là vật nhỏ;
  - train = cổng + `public_v0` (trả lời câu "dữ liệu công khai có giúp không"; cần ánh xạ public_v0 về 3 lớp và bổ sung `person`, tốn công);
  - lấy 2 frame/giây ở đoạn đông trong tập train (trả lời câu "chọn khung hình quan trọng");
  - thêm video của một ngày quay khác vào train.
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
| Thiết kế tập nhãn khi phân phối lệch? | Thống kê instance theo lớp (public_v0: bicycle chỉ khoảng 1%, AP thấp nhất, 25% nhầm thành xe máy). exp01 cho thấy dữ liệu công khai (nhìn từ trên cao, ngã tư) lệch xa cảnh cổng, nên chuyển sang train hoàn toàn bằng cảnh cổng. Chia tập theo ngày quay để tránh rò rỉ (xe đỗ). | `docs/dataset_public_v0.md`, `docs/exp01_analysis.md`, `docs/dataset_gate_v1.md` |
| Thêm hoặc xóa một lớp ảnh hưởng thế nào? | **Thêm:** exp01 không có `person` nên nhận người đi bộ thành motorbike; exp02 có `person` cho số liệu so sánh. **Xóa:** bỏ `car`, `large_vehicle` vì trong ROI gần như không có (0 và 1 box trên 300 frame); lớp không có mẫu thì không học và không đo được. Lớp thiếu nhãn biến thành mẫu âm. | Hình `docs/figures/exp01_*`, bảng ở bước E |

---

## 8. Hướng dẫn quay video bổ sung (cho nhóm)

- **Đúng vị trí và góc như 4 video cũ**, dùng chân máy, không zoom, không cầm tay.
- **Siết chặt chân máy và không chạm vào máy trong lúc quay.** v3 và v4 bị trôi khung tới khoảng 180 px (mục 4a). Quay xong, xem nhanh: nhà bảo vệ ở đầu và cuối video phải nằm cùng một chỗ.
- Quay các khung giờ khoảng 6:30–7:15, 11:15–11:45, 16:30–17:15, thêm một khung thấp điểm. Mỗi đoạn 10–15 phút.
- **Tắt chống rung điện tử** của điện thoại (có thể là một nguyên nhân làm khung hình trôi).
- **1080p, 30 fps** là đủ.
- Ghi giờ bắt đầu chính xác, ngày và thời tiết vào `videos/recording_log.csv`. Đặt tên file `gate_YYYYMMDD_HHMM.mp4`.
- **Ngày 07/12 (val và test):** quay ít nhất 2–3 buổi. Đề xuất buổi sáng làm val, buổi trưa và chiều làm test. Video test cần đủ dài (10–15 phút), vì ngoài frame có nhãn còn dùng để đếm tay ground truth (bước I).
- Upload lên Drive `My Drive/DL-traffic/videos/`.

---

## 9. Việc còn treo và câu hỏi cần hỏi Bảo ở đầu phiên mới

**Giao diện bản 3: xong và đã commit 11/12** (mục 6F). Gợi ý vạch, k, c, m có đủ 16 video (`docs/count_presets.md`); quỹ đạo 180 s đầu mỗi video ở `work/tune/` (không commit), dùng lại được cho bước I. **Chiều VÀO ở lối giữ xe D7 (v11, v15, v16):** Bảo chốt 11/12 đổi thành "đi xuống phía dưới ảnh" (về phía camera), ghi trung tính vì chưa chắc đó là vào nhà giữ xe. Vạch D7 chỉ là gợi ý, đổi theo mục A7 "Mẹo đặt vạch" trong `docs/demo_guide.md`.

0. **Repo GitHub đang public, nhưng ảnh trong `docs/figures/` có học sinh** (ảnh ROI, camera trôi, hình exp01; ảnh cắt cận mặt ở `docs/figures/labeling/` chưa commit). Lần commit ngày 06/12 bị chặn vì lý do này. Hai lựa chọn đã đưa cho Bảo, **chưa có trả lời**:
   - để ảnh có người ngoài repo (trên Drive `exports/figures/`) và gỡ khỏi repo (lịch sử git vẫn còn, trừ khi viết lại lịch sử);
   - hoặc Bảo chuyển repo sang private (Colab cần token để clone, notebook phải sửa thêm).
1. ~~Gán nhãn 300 frame?~~ **Đã chốt 06/12:** Roboflow Core, pre-label của Roboflow, nhóm kiểm tra lại (mục 0).
2. ~~Vùng gán nhãn?~~ **Đã chốt 02/12:** chỉ trong ROI, tô đen phần ngoài.
3. ~~Đã quay thêm video chưa?~~ **06/12: quay ngày 07/12.** Khi có file: hỏi video nào làm val, video nào làm test; máy có đặt đúng chỗ cũ không.
6. ~~Bù chuyển động camera?~~ **Đã làm 02/12** bằng ORB + homography (Bảo đồng ý làm ROI cho cả 4 video).
7. ~~Duyệt ROI?~~ **Bảo đã duyệt 02/12.**
4. **Thư mục `D:\Drive\DL-traffic`:** Bảo đã đồng ý xóa nhưng chưa xóa được vì Drive for desktop đang sao lưu nó. Bảo cần bỏ sao lưu trong *Drive for desktop → Preferences → My Computer*, sau đó Claude chuyển thư mục vào Recycle Bin. Cũng nên xóa bản sao lưu ở drive.google.com → Computers cho đỡ tốn quota (hiện chiếm khoảng 1,4 GB thừa).
5. Đã từng hết GPU Colab một lần. Nếu lại hết, hỏi Bảo có muốn chuyển sang Kaggle không.

---

## 9b. Lịch đã trễ so với mục 6 (ghi ngày 06/12)

Các mốc ngày ở mục 6 được viết ngày 02/12. Đến 06/12, mới xong bước A, B, C và đổi hướng theo mục 0.
Lịch còn lại đề xuất (hạn nộp 14/12, viết lại ngày 06/12 theo mục 0):

| Ngày | Việc |
|---|---|
| 06–08/12 | 👥 Nhóm gán nhãn 300 frame train trên Roboflow. 🖥 Song song: logic đếm qua vạch (F), giảm dung lượng video (G) |
| 07/12 | 👥 Quay video val/test. 🖥 Tối: khai báo video, ROI nếu cần, trích frame val/test (D0) |
| 08–09/12 | 👥 Gán nhãn frame val/test (**ưu tiên hơn phần train còn dở**: thiếu test thì không có số liệu báo cáo) |
| 09/12 | Dựng gate_v1 (D), train exp02 (E). Cần GPU (Colab không cấp T4): chuẩn bị Kaggle, hoặc thử train trên CPU vì dataset nhỏ |
| 10/12 | Đánh giá trên tập test cổng, error analysis (E); ROI và sai số đếm (H) |
| 11/12 | Đếm tay ground truth và tinh chỉnh (I) |
| 12/12 | Phân tích giao thông, demo (K) |
| 13/12 | Báo cáo, slide (L) |

**Cắt trước nếu trễ thêm:** exp03, CLAHE, dashboard (như mục 6). Nếu đến tối 09/12 nhãn train chưa xong hết: train exp02 với phần đã gán xong (ưu tiên v3 vì đông nhất), không chờ.

## 10. Rủi ro

| Rủi ro | Dấu hiệu | Cách xử lý |
|---|---|---|
| Sửa nhãn cổng bị trễ | Tối 09/12 chưa xong | Ưu tiên val/test; train với phần đã gán xong |
| Pre-label của Roboflow sai quy ước người lái | Có box `person` trên người ngồi xe, box xe không bao người | Kiểm tra vài frame đầu tiên trước khi gán hàng loạt; thống nhất cách sửa trong nhóm |
| Tập train nhỏ (khoảng 300 ảnh, 2 ngày quay) | mAP train cao nhưng val thấp; val tụt sau vài epoch | Giữ augmentation, `patience`; exp03 thêm dữ liệu ngày khác hoặc public_v0 |
| `bicycle` quá ít mẫu | AP bicycle rất thấp, nhầm sang motorbike | Ghi rõ trong báo cáo, hoặc gộp thành "xe hai bánh" |
| Không có video mới | Đến 08/12 chưa có file | Quay về phương án chỉ dùng 4 video cũ: lấy v4 làm test, nói rõ rủi ro rò rỉ xe đỗ giữa v3 và v4 |
| Hết quota Colab | Không được cấp GPU | Chuyển sang Kaggle; giảm epoch (từ epoch 30 trở đi exp01 gần như không tăng); bỏ exp03 |
| Hết dung lượng Drive (15 GB) | Video output khoảng 800 MB mỗi file | Bước G; xóa video track không dùng nữa |
