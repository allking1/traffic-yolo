# exp06 và exp07: thêm dữ liệu cảnh mới có giúp tổng quát hóa không? (câu hỏi 2)

- **Ngày:** 11–12/12/2026.
- **Thiết kế:** PLAN.md mục 0.9 (chốt 10/12). Config `configs/experiments/exp06.yaml` và `exp07.yaml` được commit (`3bbb762`) **trước** khi xem bất kỳ kết quả nào trên v12 hay tầng hầm.
- **Nguồn số liệu:**
  - Train trên Kaggle (T4 x2, mỗi run một GPU). Output ở `DL-traffic_kaggle_output-exp06-07/`; exp02 lấy từ `DL-traffic-kaggle-output-exp02-05/`.
  - Số chính thức theo cảnh: `scripts/eval_test.py --data gate_v2 --scenes` (`model.val`, imgsz 960, cùng cách tính với Kaggle). Bảng: `G:/My Drive/DL-traffic/exports/tables/gate_v2_test_official.md`.
  - Bootstrap, phân tích ở ngưỡng conf, sai số đếm: `scripts/analyze_test.py --preset gate_v2 --boot 1000` và `scripts/block_bootstrap.py`. Kết quả: `G:/My Drive/DL-traffic/exports/analysis_gate_v2/`.

## 1. Tóm tắt

**Câu trả lời ngắn: có.** Thêm 220 ảnh lối giữ xe vào train giúp model tổng quát hóa tốt hơn ở cả hai cảnh chưa từng thấy. Mức lợi lớn hay nhỏ tùy cảnh đó lệch xa tới đâu so với dữ liệu train.

**Số của exp02 và exp06** (`model.val` chính thức; mỗi ô ghi exp02 → exp06, hiệu trong ngoặc):

| Tập test | mAP50 (person+motorbike) | mAP50-95 (person+motorbike) | person AP50 | person AP50-95 | motorbike AP50 | motorbike AP50-95 | bicycle AP50-95 | mAP50 / mAP50-95 (3 lớp) |
|---|---|---|---|---|---|---|---|---|
| **v12 cổng góc cao** (lệch gần) | 0.912 → 0.917 (+0.005) | 0.654 → 0.664 (**+0.010**) | 0.911 → 0.932 (+0.021) | 0.661 → 0.683 (**+0.023**) | 0.914 → 0.902 (−0.011) | 0.648 → 0.645 (−0.003) | 0.316 → 0.400 (+0.084; 47 xe) | 0.754 / 0.542 → 0.788 / 0.576 |
| **v13 + v14 tầng hầm** (lệch xa) | 0.891 → 0.923 (+0.032) | 0.707 → 0.769 (**+0.061**) | 0.895 → 0.923 (+0.028) | 0.689 → 0.742 (**+0.053**) | 0.886 → 0.923 (+0.036) | 0.726 → 0.795 (+0.069) | (4 xe, không dùng) | (không dùng: kéo theo bicycle) |
| **v6 + v9 cổng** (không quên) | 0.876 → 0.881 (+0.005) | 0.590 → 0.600 (+0.011) | 0.901 → 0.906 (+0.004) | 0.608 → 0.614 (+0.006) | 0.850 → 0.856 (+0.005) | 0.571 → 0.587 (+0.015) | 0.452 → 0.475 (+0.023; 59 xe) | 0.782 / 0.544 → 0.806 / 0.559 |

**Hiệu có thật không** (CI 95%, bootstrap theo khối 30 s, so sánh cặp; mục 4):

| | Hiệu AP50-95 person | Hiệu mAP50-95 person + motorbike | Đọc thế nào |
|---|---|---|---|
| **v12** | **+0.023** [+0.015, +0.026] | **+0.010** [+0.006, +0.013] | Lợi nhỏ nhưng có thật, nằm ở lớp người. Model bớt báo nhầm người trên nền: đếm người theo ảnh từ dư +4.7 còn +0.3. Xe máy đứng yên |
| **tầng hầm** | **+0.053** [+0.033, +0.060] | **+0.061** [+0.023, +0.083] | Lợi rõ. Model bớt nhận vật tĩnh lạ (tàu lá cọ, chậu cây, cột đèn) thành người hoặc xe |
| **cổng** | +0.006 [+0.000, +0.010] | +0.011 [+0.005, +0.015] | Không quên cảnh cổng, còn nhích lên một chút |

*Số trong CI là trên dự đoán chạy ở máy local, thấp hơn `model.val` khoảng 0.005. Hiệu cùng chiều và cùng cỡ với bảng trên. Bảng đủ 4 model và 3 lớp nằm ở mục 3.*

Ba phát hiện phụ, cũng quan trọng không kém:

1. **Đa dạng hay số lượng (exp07)?**
   - Thay một nửa ảnh cổng bằng ảnh lối giữ xe mà **giữ nguyên 480 ảnh** giúp được ở tầng hầm (person +0.037). Đổi lại, cảnh cổng và cổng góc cao giảm khoảng 0.01, vì bớt ảnh cổng.
   - Cộng lại đủ 480 ảnh cổng (exp06) thì tăng ở **mọi** cảnh (+0.017 đến +0.035 so với exp07).
   - Kết luận: **cần cả hai**. Ảnh cảnh mới mang lại độ bền ở cảnh lạ, còn ảnh cổng giữ chất lượng ở cảnh cổng. exp06 không đánh đổi gì, vì nó *thêm* chứ không *thay*.
2. **Ở tầng hầm, model COCO chưa fine-tune (B0) vẫn tốt nhất:** AP50-95 person 0.809, so với 0.742 của exp06 và 0.689 của exp02.
   - Fine-tune trên cảnh cổng làm model **chuyên hóa**, nên kém hơn model gốc ở bối cảnh khác hẳn (camera ngang, nền nhiều vật lạ).
   - Thêm dữ liệu lối giữ xe lấy lại được khoảng 40% khoảng cách đó (0.053 trên tổng 0.120), nhưng chưa bắt kịp.
   - Ở hai cảnh cổng thì ngược lại: fine-tune hơn B0 rất xa (+0.13 đến +0.23).
3. **Lỗi chính ở cảnh lạ là vật tĩnh bị nhận nhầm**, không phải người bị bỏ sót.
   - Cùng một tàu lá cọ bị nhận là "motorbike" ở hàng chục frame của v14, và một thùng rác sau gốc cây bị nhận là "person" ở v12.
   - Ảnh lối giữ xe đóng vai **mẫu nền khó (hard negative)**: dạy model rằng cây, cột, chậu cảnh là nền.

## 2. Thiết lập (nhắc lại)

| Run | Train | Val (chọn epoch) | Kết quả train |
|---|---|---|---|
| exp02 (có sẵn, 08/12) | 480 ảnh cổng (v1–v4, v5 phút 0–7, v7, v8) | 85 ảnh cổng (v5 phút 8–10, v10) | 126 epoch, tốt nhất ep 76, 32 phút |
| **exp06** | 700 ảnh = 480 ảnh cổng của exp02 + 220 ảnh lối giữ xe (v11 90, v15 giây 0–408 130) | 155 ảnh = val cũ + v16 70 | 142 epoch, tốt nhất ep 92, 54 phút (22.8 s/epoch) |
| **exp07** | 480 ảnh = 260 ảnh cổng (ngẫu nhiên, seed 0, chia theo tỉ lệ từng video: v1 20, v2 20, v3 59, v4 64, v5 27, v7 35, v8 35) + đúng 220 ảnh lối giữ xe đó | như exp06 | 106 epoch, tốt nhất ep 56, 32 phút (18.4 s/epoch) |

- **Giống nhau ở cả 3 run:** YOLOv8s khởi tạo COCO; khối `train` y hệt (200 epoch, patience 50, imgsz 960, batch 16, AdamW lr0 0.001429, seed 0). Test tự động kiểm tra điều này.
- **Tập test**, chung cho mọi model, cùng ảnh và cùng nhãn. Không model nào thấy các ảnh này khi train hay khi chọn epoch:
  - `test_gate`: v6 + v9, 120 ảnh, giữ nguyên từ gate_v1;
  - `test_gatehigh`: v12, 100 ảnh. Cổng trường quay từ góc cao, điện thoại khác, ngày 08/12. Đây là **lệch gần**;
  - `test_basement`: v13 + v14, 100 ảnh. Lối tầng hầm, camera quay ngang, cảnh thưa. Đây là **lệch xa**. Chỉ có 126 xe máy và 4 xe đạp, nên **số chính ở đây là person**.
- **Không chấm exp06/07 trên v11, v15, v16**, vì ba video này đã vào train/val của chúng.
- **Rò rỉ:** v12 và tầng hầm khác ngày và khác địa điểm so với ảnh cổng trong train. So với v11 (cùng buổi sáng 08/12) thì khác địa điểm và góc nhìn, không có ảnh gần trùng. Bảng rò rỉ đầy đủ ở kế hoạch (PLAN.md mục 0.9).
- **Ngưỡng conf cho phần phân tích lỗi** được chọn theo F1 tối đa trên **val gate_v2** (155 ảnh), áp chung một quy tắc cho mọi model: B0 0.099, exp02 0.383, exp06 0.467, exp07 0.443. Không chọn gì trên test.

## 3. Bảng chính: số chính thức theo cảnh (`model.val`), đủ từng lớp

**Tự kiểm tra:** exp02 trên `test_gate` ra 0.5437 và B0 ra 0.3331, khớp đúng số Kaggle của gate_v1 (cùng 120 ảnh, cùng nhãn). Cách chấm trên máy local vì vậy tái lập đúng cách chấm trên Kaggle.

**Cách đọc bảng:**
- **AP50** là AP ở ngưỡng IoU 0.5: model *có tìm ra vật không*.
- **AP50-95** là trung bình AP ở 10 ngưỡng IoU từ 0.5 đến 0.95. Nó vừa cần tìm ra vật, vừa cần *box khít nhãn*.
  - Hiệu AP50-95 lớn hơn nhiều so với hiệu AP50 nghĩa là phần lợi nằm ở độ khít của box.
- **mAP** là trung bình của AP các lớp:
  - "3 lớp": person, bicycle, motorbike;
  - "person + motorbike": bỏ bicycle, vì bicycle quá ít ở v12 và tầng hầm.
- **P, R** do ultralytics báo, ở ngưỡng conf cho F1 lớn nhất *trên chính tập này*. Chúng chỉ dùng để tham khảo; phân tích ở ngưỡng conf chọn trên val nằm ở mục 5.
- **Số in đậm** là tốt nhất trong cột. Các dòng *nghiêng* là hiệu giữa hai model trên cùng ảnh và cùng nhãn. CI của các hiệu chính ở mục 4.
- Bảng sinh bởi `scripts/metrics_tables.py`. Bản đầy đủ: `G:/My Drive/DL-traffic/exports/tables/gate_v2_test_full.md` và `.json`.

#### Cổng góc cao v12 (test_gatehigh, lệch gần; 100 ảnh; person 3 464, bicycle 47, motorbike 1 873)

| Model | mAP50 (3 lớp) | mAP50-95 (3 lớp) | mAP50 (person+motorbike) | mAP50-95 (person+motorbike) | person AP50 | person AP50-95 | bicycle AP50 | bicycle AP50-95 | motorbike AP50 | motorbike AP50-95 | P | R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 0.596 | 0.384 | 0.749 | 0.471 | 0.814 | 0.533 | 0.292 | 0.209 | 0.683 | 0.408 | 0.670 | 0.490 |
| exp02 | 0.754 | 0.542 | 0.912 | 0.654 | 0.911 | 0.661 | 0.438 | 0.316 | **0.914** | **0.648** | 0.857 | 0.678 |
| exp06 | **0.788** | **0.576** | **0.917** | **0.664** | **0.932** | **0.683** | **0.528** | **0.400** | 0.902 | 0.645 | 0.855 | 0.715 |
| exp07 | 0.762 | 0.537 | 0.915 | 0.647 | **0.933** | 0.672 | 0.457 | 0.317 | 0.897 | 0.622 | 0.809 | 0.715 |
| *exp06 − exp02* | +0.033 | +0.034 | +0.005 | +0.010 | +0.021 | +0.023 | +0.090 | +0.084 | −0.011 | −0.003 | −0.002 | +0.037 |
| *exp07 − exp02* | +0.008 | −0.005 | +0.002 | −0.007 | +0.021 | +0.012 | +0.019 | +0.001 | −0.017 | −0.026 | −0.047 | +0.037 |
| *exp06 − exp07* | +0.026 | +0.039 | +0.003 | +0.017 | −0.000 | +0.011 | +0.071 | +0.083 | +0.006 | +0.023 | +0.046 | −0.000 |

#### Tầng hầm v13 + v14 (test_basement, lệch xa; 100 ảnh; person 765, bicycle 4, motorbike 126)

| Model | mAP50 (3 lớp) | mAP50-95 (3 lớp) | mAP50 (person+motorbike) | mAP50-95 (person+motorbike) | person AP50 | person AP50-95 | bicycle AP50 | bicycle AP50-95 | motorbike AP50 | motorbike AP50-95 | P | R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 0.958\* | 0.852\* | **0.936** | **0.797** | **0.959** | **0.809** | 1.000\* | 0.963\* | 0.914 | 0.785 | 0.930 | 0.856 |
| exp02 | 0.594\* | 0.472\* | 0.891 | 0.707 | 0.895 | 0.689 | 0.001\* | 0.001\* | 0.886 | 0.726 | 0.596 | 0.512 |
| exp06 | 0.913\* | 0.750\* | 0.923 | 0.769 | 0.923 | 0.742 | 0.894\* | 0.713\* | **0.923** | **0.795** | 0.883 | 0.744 |
| exp07 | 0.944\* | 0.796\* | 0.916 | 0.734 | 0.913 | 0.726 | 1.000\* | 0.920\* | 0.919 | 0.741 | 0.940 | 0.888 |
| *exp06 − exp02* | (+0.319) | (+0.278) | +0.032 | +0.061 | +0.028 | +0.053 | (+0.893) | (+0.712) | +0.036 | +0.069 | +0.287 | +0.232 |
| *exp07 − exp02* | (+0.349) | (+0.324) | +0.025 | +0.026 | +0.017 | +0.037 | (+0.999) | (+0.918) | +0.033 | +0.015 | +0.344 | +0.376 |
| *exp06 − exp07* | (−0.030) | (−0.046) | +0.007 | +0.035 | +0.011 | +0.016 | (−0.106) | (−0.207) | +0.004 | +0.054 | −0.057 | −0.144 |

\* Tầng hầm chỉ có **4 xe đạp**. AP bicycle ở đây chỉ phản ánh vài box, ví dụ exp02 đoán nhầm 35 box xe đạp trên nền nên AP gần 0. Kéo theo đó, **mAP 3 lớp, P và R ở tầng hầm cũng không dùng được.** Ở tầng hầm, chỉ đọc các cột person, motorbike và person + motorbike.

#### Cổng v6 + v9 (test_gate, kiểm tra không quên; 120 ảnh; person 5 101, bicycle 59, motorbike 1 718)

| Model | mAP50 (3 lớp) | mAP50-95 (3 lớp) | mAP50 (person+motorbike) | mAP50-95 (person+motorbike) | person AP50 | person AP50-95 | bicycle AP50 | bicycle AP50-95 | motorbike AP50 | motorbike AP50-95 | P | R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 0.512 | 0.333 | 0.572 | 0.362 | 0.665 | 0.439 | 0.394 | 0.276 | 0.478 | 0.285 | 0.637 | 0.431 |
| exp02 | 0.782 | 0.544 | 0.876 | 0.590 | 0.901 | 0.608 | 0.594 | 0.452 | 0.850 | 0.571 | 0.810 | 0.721 |
| exp06 | **0.806** | **0.559** | **0.881** | **0.600** | **0.906** | **0.614** | **0.656** | **0.475** | **0.856** | **0.587** | 0.881 | 0.696 |
| exp07 | 0.780 | 0.531 | 0.869 | 0.580 | 0.887 | 0.597 | 0.603 | 0.433 | 0.852 | 0.563 | 0.848 | 0.685 |
| *exp06 − exp02* | +0.024 | +0.015 | +0.005 | +0.011 | +0.004 | +0.006 | +0.063 | +0.023 | +0.005 | +0.015 | +0.071 | −0.025 |
| *exp07 − exp02* | −0.001 | −0.012 | −0.007 | −0.010 | −0.015 | −0.011 | +0.009 | −0.019 | +0.001 | −0.008 | +0.037 | −0.036 |
| *exp06 − exp07* | +0.026 | +0.027 | +0.012 | +0.020 | +0.019 | +0.018 | +0.053 | +0.042 | +0.004 | +0.023 | +0.033 | +0.011 |

**Đọc theo từng lớp (exp06 so với exp02):**

| Lớp | Cổng góc cao v12 | Tầng hầm | Cổng (không quên) | Nhận xét |
|---|---|---|---|---|
| **person** | AP50 +0.021, AP50-95 **+0.023** | AP50 +0.028, AP50-95 **+0.053** | AP50 +0.004, AP50-95 +0.006 | Tăng ở cả AP50 (tìm được nhiều hơn, ít báo nhầm hơn) lẫn AP50-95. Ở tầng hầm, AP50-95 tăng gần gấp đôi AP50, tức là box cũng khít hơn |
| **motorbike** | AP50 −0.011, AP50-95 **−0.003** | AP50 +0.036, AP50-95 +0.069 | AP50 +0.005, AP50-95 +0.015 | Ở v12 **đứng yên**: ảnh lối giữ xe không giúp xe máy nhìn từ góc cao. Ở tầng hầm tăng, nhưng chỉ có 126 xe nên CI rộng ([+0.001, +0.114]) |
| **bicycle** | AP50 +0.090, AP50-95 **+0.084** | (4 xe, không dùng) | AP50 +0.063, AP50-95 +0.023 | Tăng rõ nhất, khớp với việc 220 ảnh lối giữ xe chứa khoảng 615 xe đạp (gấp 8 lần 73 xe đạp của train cổng). Nhưng v12 chỉ có 47 xe đạp và cổng có 59, nên chỉ đọc là **xu hướng** |
| **mAP50-95 (3 lớp)** | **+0.034** | (không dùng) | +0.015 | Phần lớn mức tăng mAP 3 lớp đến từ bicycle |
| **mAP50-95 (person+motorbike)** | +0.010 | **+0.061** | +0.011 | Số chính của câu 2 (mục 4 có CI) |

![AP theo cảnh](figures/exp06_07/ap_by_scene.png)

## 4. Chênh lệch có thật không? (bootstrap theo cặp)

- **Cách làm:** mỗi lần lấy mẫu lại tập test của một cảnh, cả 4 model được chấm trên **cùng một mẫu**, rồi lấy hiệu. Lặp 1 000 lần, lấy khoảng 2.5–97.5%.
- **Hai kiểu lấy mẫu:**
  - **theo ảnh** (`analyze_test.py`);
  - **theo khối 30 s** (`block_bootstrap.py`): lấy nguyên khối frame liền nhau. Vật tĩnh lặp lại qua nhiều frame liên tiếp, nên các frame không độc lập. CI theo khối vì thế trung thực hơn.
  
  Hai kiểu cho kết quả gần như nhau. Bảng dưới là **theo khối**.
- Số ở đây tính trên dự đoán chạy lại ở máy local (CPU, letterbox từng ảnh). Chúng thấp hơn `model.val` khoảng 0.004–0.010, nhưng mọi hiệu đều cùng chiều và cùng cỡ với bảng mục 3.

| Cảnh | Cặp | mAP50-95 person + motorbike | AP50-95 person | AP50-95 motorbike |
|---|---|---|---|---|
| gatehigh (10 khối) | **exp06 − exp02** | **+0.010 [+0.006, +0.013]** | **+0.021 [+0.015, +0.026]** | −0.000 [−0.005, +0.004] |
| | exp07 − exp02 | −0.006 [−0.012, +0.001] | +0.009 [+0.003, +0.016] | −0.021 [−0.030, −0.012] |
| | exp06 − exp07 | +0.016 [+0.011, +0.021] | +0.011 [+0.005, +0.017] | +0.021 [+0.013, +0.027] |
| | exp02 − B0 | +0.180 [+0.152, +0.200] | +0.124 [+0.088, +0.150] | +0.236 [+0.212, +0.253] |
| basement (15 khối) | **exp06 − exp02** | **+0.052 [+0.023, +0.083]** | **+0.047 [+0.033, +0.060]** | +0.056 [+0.001, +0.114] |
| | exp07 − exp02 | +0.016 [−0.018, +0.055] | +0.027 [+0.008, +0.042] | +0.006 [−0.056, +0.073] |
| | exp06 − exp07 | +0.035 [+0.019, +0.052] | +0.021 [+0.007, +0.034] | +0.050 [+0.022, +0.082] |
| | exp02 − B0 | **−0.086 [−0.116, −0.062]** | **−0.121 [−0.135, −0.110]** | −0.052 [−0.109, −0.007] |
| gate (32 khối) | exp06 − exp02 | +0.010 [+0.005, +0.015] | +0.005 [+0.000, +0.010] | +0.015 [+0.007, +0.022] |
| | exp07 − exp02 | −0.009 [−0.015, −0.003] | −0.013 [−0.019, −0.008] | −0.005 [−0.017, +0.005] |
| | exp06 − exp07 | +0.019 [+0.013, +0.025] | +0.018 [+0.014, +0.023] | +0.019 [+0.008, +0.032] |

![Hiệu theo cặp](figures/exp06_07/pair_diffs_by_scene.png)

**Giới hạn của CI:**
- Bootstrap chỉ đo nhiễu do **chọn ảnh test**. Mỗi model mới train **1 lần, seed 0**; dao động giữa các lần train với seed khác **chưa đo**.
- Vì vậy, các hiệu khoảng 0.01 (person + motorbike ở v12 và ở cổng) tuy có CI nằm trên 0, nhưng chỉ nên đọc là "**cải thiện nhỏ**". Chúng có thể cùng cỡ với dao động giữa hai lần train.
- Các hiệu ở tầng hầm (+0.05) và hiệu exp02 so với B0 lớn hơn nhiều so với mức dao động đó.

## 5. Ở ngưỡng conf dùng thật: lỗi kiểu gì, đếm sai bao nhiêu

Ngưỡng conf chọn trên val (mục 2). Lệch đếm là trung bình của (số đoán − số thật) trên mỗi ảnh; dương nghĩa là đếm dư.

| Cảnh | Model | Person: P / R | Person: FP nền | Person: lệch đếm/ảnh (MAE) | Motorbike: P / R | Motorbike: FP nền | Motorbike: lệch đếm/ảnh |
|---|---|---|---|---|---|---|---|
| gatehigh | exp02 | 0.789 / 0.896 | 800 | **+4.73** (4.77) | 0.884 / 0.853 | 159 | −0.66 |
| | exp06 | 0.892 / 0.898 | **346** | **+0.25** (1.65) | 0.915 / 0.791 | 97 | −2.54 |
| | exp07 | 0.929 / 0.871 | 214 | −2.16 (2.64) | 0.886 / 0.803 | 139 | −1.76 |
| basement | B0 | 0.792 / 0.944 | 187 | +1.46 (1.66) | 0.822 / 0.881 | 23 | +0.09 |
| | exp02 | 0.669 / 0.895 | **338** | +2.59 (2.61) | **0.419** / 0.929 | **159** | **+1.53** (đếm dư 121%) |
| | exp06 | 0.899 / 0.852 | **73** | −0.40 (0.94) | 0.770 / 0.905 | 33 | +0.22 |
| | exp07 | 0.894 / 0.817 | 74 | −0.66 (1.16) | 0.835 / 0.921 | 22 | +0.13 |
| gate | exp02 | 0.865 / 0.842 | 643 | −1.13 (3.45) | 0.836 / 0.759 | 206 | −1.32 |
| | exp06 | 0.883 / 0.839 | 541 | −2.16 (3.29) | 0.867 / 0.740 | 163 | −2.09 |

**Điều chính rút ra:**
- **Thêm dữ liệu chủ yếu giảm báo nhầm (FP nền), recall gần như giữ nguyên.**
  - Ở v12: FP person giảm từ 800 xuống 346, recall vẫn khoảng 0.90.
  - Ở tầng hầm: FP person giảm từ 338 xuống 73, FP motorbike từ 159 xuống 33.
- **Với bài toán đếm, đây là cải thiện lớn nhất.** Ở v12, exp02 đếm dư khoảng 4.7 người mỗi ảnh (+14%), exp06 chỉ dư +0.25 (+0.7%).
  - Một phần chênh lệch này đến từ ngưỡng conf: 0.467 của exp06 so với 0.383 của exp02, cả hai đều chọn trên val. Nhưng FP nền giảm cả ở thứ hạng điểm, vì AP person của exp06 cũng tăng (mục 3).
- **Cái giá:** exp06 đếm thiếu xe máy nhiều hơn ở v12 (recall 0.79 so với 0.85, lệch −2.5 xe mỗi ảnh). Một phần là do ngưỡng conf cao hơn, vì AP motorbike của exp06 và exp02 bằng nhau (0.645 so với 0.648).
- **Kiểu lỗi không đổi:** nhầm lớp vẫn hiếm (dưới 2% số box) ở mọi model. Lỗi chủ yếu vẫn là bỏ sót và báo nhầm trên nền.

Confusion matrix ở ngưỡng conf chọn trên val (hàng là lớp đoán, cột là lớp thật):

![Confusion v12](figures/exp06_07/confusion_confval_gatehigh.png)
![Confusion tầng hầm](figures/exp06_07/confusion_confval_basement.png)

## 6. Error analysis: vì sao model fine-tune kém ở cảnh lạ, và vì sao thêm dữ liệu giúp

Đã xem trực tiếp các box sai có conf cao nhất. Ảnh ghép nằm ở `G:/My Drive/DL-traffic/exports/analysis_gate_v2/figures/err_*.jpg`, không commit vì có ảnh học sinh.

**6a. FP nền là vật tĩnh lạ, lặp lại ở nhiều frame.**
- *Tầng hầm, exp02:* gần như toàn bộ 40 FP "motorbike" có conf cao nhất (0.68–0.87) là **cùng một tàu lá cọ** ở v14, xuất hiện ở hàng chục frame. Phần còn lại là bồn hoa, cột đèn đôi.
- *Tầng hầm, FP "person" của exp02:* cùng **một chậu cây** dựa vào tường và một khe tối giữa hai thân cây, lặp lại qua nhiều frame (conf 0.75–0.85).
- *Cổng góc cao (v12), exp02:* thùng rác xanh sau gốc cây, cọc tiêu có biển tròn, và một cây cọc gỗ có treo mũ áo, đều bị nhận là "person" (conf 0.77–0.82).
- *Giải thích:*
  - Ảnh cổng trong train chưa từng có những vật này. Với model, chúng chỉ là "khối dọc cỡ người".
  - Ở cảnh cổng, nền đã quen (tường, cổng, mái tôn), nên model không mắc lỗi kiểu này.
- *Vì sao exp06 đỡ:* ảnh lối giữ xe có nhiều cây cảnh, cột, chậu, rào chắn mà **không được gán nhãn**. Đó là các mẫu âm, và loss phạt model mỗi khi nó đoán người hay xe ở những chỗ này.
  - Đây đúng là cơ chế **hard negative** đã biết: mỗi ô lưới trong 8 400 vị trí mà mọi điểm lớp đều phải thấp.
  - FP nền giảm 4–5 lần ở tầng hầm, dù trong train không có ảnh tầng hầm nào.

**6b. FN ở tầng hầm: người ngồi yên và người trong cửa hầm tối.**
- Mọi model fine-tune đều sót người cỡ 48–64 px ở tầng hầm. Recall cỡ này: B0 0.76, exp02 0.49, exp06 0.23.
- Xem trực tiếp thì phần lớn là **một người ngồi trên bậc cạnh cột đèn** (lặp lại khoảng 25 frame của v13), cùng những người đứng trong **vùng cửa hầm gần như đen**.
- Tư thế ngồi và vùng tối gần như không có trong ảnh cổng hay ảnh lối giữ xe, nhưng có nhiều trong COCO. Đây là một lý do B0 thắng ở tầng hầm.
- Vì đây là một người lặp lại qua nhiều frame, nên 84 instance ở cỡ này không phải 84 mẫu độc lập.

**6c. Vì sao B0 vẫn tốt nhất ở tầng hầm.**
- B0 hơn ở cả hai mặt:
  - phát hiện được nhiều hơn: AP50 person 0.959, so với 0.922 của exp06;
  - box khớp nhãn hơn: tỉ lệ AP50-95/AP50 là 0.85, so với 0.80.
- Có hai cách giải thích, chưa tách được:
  1. **Chuyên hóa do fine-tune (thật).** Tầng hầm quay ngang ở tầm mắt, giống ảnh COCO, còn dữ liệu fine-tune đều nhìn từ trên cao xuống. Fine-tune đẩy model về góc nhìn từ trên cao, nên kém đi ở góc nhìn gốc của COCO.
  2. **Thiên lệch do cách tạo nhãn.**
     - Nhãn khởi đầu của 490 ảnh mới được tạo bằng YOLO11x COCO kết hợp Auto Label, rồi nhóm duyệt lại 100%.
     - Ở chỗ nhóm không sửa, box mang đúng "kiểu" của model COCO, nên có thể ưu ái B0 (cùng họ COCO), nhất là ở AP50-95, vốn nhạy với độ khít của box.
     - Lập luận ngược lại: nhãn cảnh cổng cũng tạo theo cách tương tự, nhưng ở đó B0 có tỉ lệ AP50-95/AP50 *thấp hơn* model fine-tune (0.66 so với 0.68).
- Kết luận thận trọng: **B0 tốt hơn ở tầng hầm là có thật về phát hiện** (AP50 và recall cao hơn). Còn mức chênh ở AP50-95 có thể bị thổi phồng một phần do cách tạo nhãn.

**6d. Nghi sót nhãn ở tập test tầng hầm.**
- Trong các FP "motorbike" có conf cao nhất của exp06 ở tầng hầm, nhiều box là **xe máy thật**, trong đó có một chiếc xe đỗ xuất hiện ở nhiều frame mà không có box nhãn.
- Theo quy ước gán nhãn, xe đỗ trong ROI vẫn phải gán. Lỗi này làm giảm precision motorbike của **mọi** model như nhau, nên ít ảnh hưởng tới phép so sánh, nhưng làm AP motorbike tuyệt đối ở tầng hầm thấp hơn thực tế.
- Đề xuất: sửa trên Roboflow (version 3), rồi chấm lại **cả 4 model** bằng cùng lệnh. Không chỉnh gì khác.

## 7. Đa dạng hay số lượng? (exp07)

exp07 có đúng 480 ảnh như exp02, nhưng 220 ảnh trong đó là ảnh lối giữ xe, thế chỗ 220 ảnh cổng.

| | test_gate | test_gatehigh | test_basement (person) |
|---|---|---|---|
| exp07 − exp02 (*cùng số ảnh, đa dạng hơn, ít ảnh cổng hơn*) | −0.010 (person + motorbike) | −0.007 (person +0.012, motorbike −0.026) | **+0.037** |
| exp06 − exp07 (*cùng mức đa dạng, thêm lại 220 ảnh cổng*) | +0.021 | +0.017 | +0.016 |
| exp06 − exp02 (*thêm 220 ảnh lối giữ xe*) | +0.011 | +0.010 | +0.053 |

*Số chính thức, `model.val`.*

**Cách đọc:**
- Riêng **độ đa dạng** (exp07) đã giúp ở cảnh lạ xa: tầng hầm, person +0.037, CI theo khối [+0.008, +0.042].
- Nhưng ở cảnh cổng và cổng góc cao, mất 220 ảnh cổng làm giảm khoảng 0.01, đặc biệt là xe máy ở v12 (−0.026). Đây là cái giá của việc **thay thế**.
- exp06 **cộng thêm** chứ không thay thế, nên có cả hai lợi ích.
- Hiệu exp06 − exp07 (+0.016 đến +0.021) cho thấy ảnh cổng vẫn còn đem lại thêm điểm. Model chưa bão hòa ở 480 ảnh cổng.
- **Lưu ý khi diễn giải:**
  - "exp06 − exp07" đo tác dụng của **thêm 220 ảnh cổng**, không phải thêm ảnh bất kỳ.
  - Thiết kế không tách được "thêm nhiều ảnh lối giữ xe hơn" có giúp tiếp không, vì chỉ có 220 ảnh lối giữ xe.

## 8. Quá trình train

![mAP val theo epoch](figures/exp06_07/val_curves.png)

- exp06 dừng ở epoch 142 (tốt nhất ep 92); exp07 dừng ở epoch 106 (tốt nhất ep 56). Cả hai dừng sớm nhờ patience 50, giống exp02 (126 epoch, tốt nhất ep 76).
- **Không so sánh mAP val giữa exp02 và exp06/07.** exp02 dùng val cũ (85 ảnh cổng), còn exp06/07 dùng val gate_v2 (155 ảnh, có v16 lối giữ xe tối).
- Trên **cùng** val gate_v2, dùng làm gợi ý cho câu hỏi 1:
  - exp02 chỉ đạt mAP50-95 0.359 trên v16 (lối giữ xe tối, đông), **thấp hơn cả B0** (0.406);
  - exp06/07 đạt khoảng 0.57.
  
  Câu hỏi 1 sẽ phân tích đủ.
- **Chi phí:**
  - exp06 tốn thêm 67% thời gian train so với exp02 (54 phút so với 32 phút), vì nhiều ảnh hơn và chạy nhiều epoch hơn.
  - Suy luận không đổi: cùng kiến trúc, 11.1 M tham số, 64.5 GFLOPs ở 960.

## 9. Kết luận cho báo cáo và bước tiếp theo

1. **Trả lời cô (câu hỏi 2):**
   - Thêm dữ liệu từ một bối cảnh khác (lối giữ xe) giúp model tổng quát hóa tốt hơn sang bối cảnh **chưa từng thấy**: tầng hầm +0.05 AP person, cổng góc cao +0.02.
   - Không làm giảm chất lượng ở cảnh cổng.
   - Cơ chế chính là **giảm báo nhầm trên nền lạ**, nhờ vai trò mẫu âm của ảnh cảnh mới.
2. **Trả lời câu "thiết kế tập nhãn khi thực tế bị lệch phân phối":**
   - Tập train nên có **nền đa dạng**, kể cả cảnh không phải nơi triển khai, *cộng thêm* chứ không thay thế dữ liệu của đúng cảnh triển khai.
   - Với cảnh rất khác (camera ngang), dữ liệu cổng làm model chuyên hóa: model COCO gốc còn tốt hơn.
3. **Chọn model cho bước đếm:**
   - **exp06** thay exp02. Nó tốt hơn hoặc bằng ở mọi cảnh, và ở v12 đếm người sát hơn hẳn: lệch +0.25 so với +4.73 người mỗi ảnh.
   - Ngưỡng conf ban đầu là 0.467 (F1 trên val). Ngưỡng cuối sẽ chỉnh theo sai số đếm ở bước F/I.
   - Cần lưu ý recall xe máy ở góc cao.
4. **Hạn chế cần ghi:**
   - mỗi run 1 seed;
   - tầng hầm chỉ gồm 2 video liên tục, có vật tĩnh lặp lại, ít xe;
   - nghi sót nhãn xe máy ở tầng hầm (6d);
   - nhãn khởi đầu tạo bằng model COCO (6c).
5. **Bước tiếp theo:**
   - Câu hỏi 1: zero-shot exp02 theo từng video, gồm lối giữ xe v11/v15/v16, kèm exp03 và B0 26s.
   - Sửa nhãn tầng hầm (tùy chọn).
