# Câu hỏi 1: model hiện tại gặp domain mới thì kết quả ra sao? (zero-shot theo từng video)

- **Ngày:** 12/12/2026.
- **Thiết kế:** PLAN.md mục 0.9.
- **Model:** dùng nguyên các model đã có, không train thêm gì.
  - **exp02** (YOLOv8s fine-tune từ COCO trên 480 ảnh cổng của gate_v1) là model chính.
  - Mốc so sánh: exp03 (YOLO26s fine-tune), B0 v8s và B0 26s (COCO chưa fine-tune).
  - **Chưa model nào từng thấy các video mới.**
- **Script:** `scripts/eval_newscene.py` (thêm `--official` cho số `model.val`) và `scripts/metrics_tables.py`. Kết quả nằm ở `G:/My Drive/DL-traffic/exports/analysis_newscene/` (`newscene.json`, `newscene.md`, `confusion/`, `figures/`).

## 1. Tóm tắt

**Câu trả lời ngắn:** model fine-tune trên cổng trường **giữ được chất lượng khi chỉ đổi góc máy**, nhưng **mất gần hết lợi thế khi đổi bối cảnh**. Lớp bị ảnh hưởng nặng nhất là **xe đạp và xe máy, không phải người**.

**exp02 trên từng video** (`model.val` chính thức; hiệu so với cảnh cổng ghi trong ngoặc):

| Video | Đổi gì so với cảnh train | mAP50 (person+motorbike) | mAP50-95 (person+motorbike) | person AP50 / AP50-95 | motorbike AP50 / AP50-95 | bicycle AP50 / AP50-95 | mAP50 / mAP50-95 (3 lớp) |
|---|---|---|---|---|---|---|---|
| cổng v6 + v9 (test) | không đổi (mốc) | 0.876 | 0.590 | 0.901 / 0.608 | 0.850 / 0.571 | 0.594 / 0.452 | 0.782 / 0.544 |
| **cổng góc cao v12** | góc máy, độ cao, điện thoại | 0.912 (+0.036) | **0.654 (+0.064)** | 0.911 / 0.661 | 0.914 / 0.648 | 0.438 / 0.316 | 0.754 / 0.542 |
| **lối giữ xe sáng v11** | bối cảnh, nhìn gần thẳng xuống, nhiều xe đạp | 0.693 (−0.183) | **0.471 (−0.119)** | 0.905 / 0.657 | **0.481 / 0.284** | **0.360 / 0.216** | 0.582 / 0.386 |
| **lối giữ xe chạng vạng v15** | như trên, thiếu sáng | 0.788 (−0.088) | **0.537 (−0.053)** | 0.921 / 0.684 | **0.654 / 0.390** | **0.105 / 0.085** | 0.560 / 0.387 |
| **lối giữ xe tối, đông v16** | như trên, tối và đông | 0.746 (−0.130) | **0.500 (−0.090)** | 0.894 / 0.630 | **0.599 / 0.370** | **0.144 / 0.107** | 0.546 / 0.369 |
| tầng hầm v13 + v14 | bối cảnh khác hẳn, camera ngang, thưa | 0.891 | 0.707 | 0.895 / 0.689 | 0.886 / 0.726 | (4 xe) | (không dùng) |

**exp02 so với B0 COCO (cùng YOLOv8s, chỉ khác có fine-tune hay không):**

| Video | Hiệu mAP50-95 (person+motorbike) [CI 95%] | Hiệu person AP50 / AP50-95 | Hiệu motorbike AP50 / AP50-95 | Hiệu bicycle AP50 / AP50-95 |
|---|---|---|---|---|
| cổng | **+0.228** [+0.212, +0.241] | +0.236 / +0.169 | +0.373 / +0.287 | +0.200 / +0.176 |
| cổng góc cao v12 | **+0.184** [+0.152, +0.200] | +0.097 / +0.127 | +0.230 / +0.240 | +0.146 / +0.107 |
| lối giữ xe sáng v11 | **−0.035** [−0.063, +0.001] | −0.010 / **−0.069** | −0.060 / −0.002 | **−0.128 / −0.075** |
| lối giữ xe chạng vạng v15 | **+0.078** [+0.051, +0.089] | +0.088 / +0.035 | +0.162 / +0.121 | **−0.346 / −0.265** |
| lối giữ xe tối v16 | **+0.049** [+0.017, +0.061] | +0.076 / +0.015 | +0.057 / +0.083 | **−0.289 / −0.212** |
| tầng hầm | **−0.090** [−0.116, −0.062] | **−0.064 / −0.120** | −0.027 / −0.060 | (4 xe) |

*Hiệu tính trên số `model.val` chính thức. CI là bootstrap theo khối 30 giây, so sánh cặp trên dự đoán chạy ở máy local; số local thấp hơn chính thức khoảng 0.005, nên đầu mút CI có thể lệch chừng đó so với hiệu chính thức. "Hiệu so với cảnh cổng" ở bảng trên là so giữa hai tập ảnh khác nhau, nên chỉ cho biết mức rớt, không phải phép so sánh theo cặp.*

**Bốn điểm chính:**

1. **Đổi góc máy, cùng bối cảnh (v12): không rớt.**
   - mAP50-95 person + motorbike còn cao hơn test cổng (0.654 so với 0.590), vì v12 quay ban ngày, đủ sáng. Test cổng có v9 chạng vạng, đông, kéo điểm xuống.
   - So với v6 (trưa, cùng điều kiện sáng): mAP50-95 3 lớp là 0.542 so với 0.590. Chênh lệch chủ yếu do xe đạp: AP 0.32 ở v12, mà v12 chỉ có 47 xe đạp.
   - Lợi thế của fine-tune so với COCO vẫn còn gần như nguyên: +0.18 so với +0.23.
2. **Đổi bối cảnh (lối giữ xe): mAP50-95 person + motorbike rớt 0.05–0.12; mAP50 rớt 0.09–0.18.**
   - Lợi thế so với COCO co lại từ +0.23 xuống còn **−0.04 đến +0.08**.
   - Ở v11 (sáng), exp02 **thua** B0. Riêng lớp người: AP50 gần bằng nhau (0.905 so với 0.915), nhưng AP50-95 thua 0.069. Tức là exp02 *vẫn tìm ra người*, chỉ có **box kém khít** so với nhãn ở góc nhìn gần thẳng xuống.
3. **Lớp nào hỏng?**
   - **Người:** AP50 không rớt (0.89–0.92, so với 0.90 ở cổng); AP50-95 0.63–0.68, còn nhích lên vì người ở lối giữ xe to hơn.
   - **Xe máy rớt mạnh:** AP50 từ 0.85 xuống 0.48–0.65, AP50-95 từ 0.57 xuống 0.28–0.39.
   - **Xe đạp gần như mất hẳn:** AP50 từ 0.59 xuống 0.11–0.36, AP50-95 từ 0.45 xuống 0.09–0.22.
     - Ở cả ba video lối giữ xe, B0 COCO nhận xe đạp tốt hơn exp02: AP50 hơn 0.13–0.35, AP50-95 hơn 0.08–0.27.
     - Fine-tune trên cổng đã làm model **quên** cách nhận xe đạp mà COCO vốn biết.
   - Vì thế mAP **3 lớp** của exp02 trên lối giữ xe (0.37–0.39) **thấp hơn cả B0** (0.41–0.43).
4. **Bỏ sót hay nhầm lớp?** Cả hai, tùy lớp:
   - **xe đạp:** nhầm thành xe máy (v11) hoặc bỏ sót (v15, v16);
   - **xe máy:** bỏ sót xe đi thẳng về phía camera trong đám đông, và báo nhầm trên nền;
   - **người:** recall vẫn cao (0.88–0.93), nhưng **FP tăng mạnh**. Ở ngưỡng conf dùng thật, exp02 **đếm dư 27–33% số người** trên lối giữ xe (mục 4).

Ánh sáng **không** phải nguyên nhân chính: v11 sáng nhất (độ sáng trung bình 155, so với 92 ở cổng) nhưng lại rớt nhiều nhất. Nguyên nhân là **góc nhìn và thành phần vật thể**: nhiều xe đạp nhìn ngang, xe dắt bộ, đám đông sát camera.

## 2. Thiết lập

| Nhóm | Video | Ảnh | Vật/ảnh | Chiều cao box trung vị person / motorbike (px @960) | Độ sáng TB | Instance person / bicycle / motorbike |
|---|---|---|---|---|---|---|
| gate | v6 + v9 | 120 | 57.3 | 53 / 43 | 91.6 | 5 101 / 59 / 1 718 |
| gatehigh | v12 | 100 | 53.8 | 46 / 36.5 | 136.2 | 3 464 / 47 / 1 873 |
| lane_day | v11 | 90 | 50.5 | 81 / 55 | 155.2 | 2 952 / **464** / 1 127 |
| lane_dusk | v15 | 130 | 54.8 | 72.5 / 58 | 107.7 | 5 544 / 151 / 1 423 |
| lane_night | v16 | 70 | 55.8 | 71.5 / 61.7 | 94.2 | 3 006 / 114 / 788 |
| basement | v13 + v14 | 100 | 8.9 | 105.5 / 82.8 | 128.2 | 765 / **4** / 126 |

- **Nhãn:** gate_v2, nhóm duyệt 100%.
  - Ảnh v11, v15, v16 thuộc train/val của gate_v2, nhưng điều đó **không liên quan** tới câu 1: exp02, exp03 và B0 chưa từng thấy chúng.
  - Câu 1 được làm trước khi dùng các ảnh này để train (exp06/07).
- **Cách chọn frame ảnh hưởng tới số:**
  - v11 và v15 được chọn **ưu tiên cảnh đông** (`--dense-frac 0.7`), nên số trên hai video này nghiêng về cảnh đông.
  - v16, v12 và tầng hầm thì rải đều theo thời gian.
- **Hai loại số:**
  - **AP, mAP (bảng mục 1 và mục 3)** là `model.val` chính thức (`eval_newscene.py --official`), cùng cách tính với Kaggle. Tự kiểm tra: exp02, exp03, B0 v8s và B0 26s trên cổng ra 0.544, 0.524, 0.333 và 0.345, khớp đúng số Kaggle.
  - **CI, P/R ở ngưỡng conf, sai số đếm, recall theo cỡ vật (mục 1, 4)** tính trên dự đoán chạy lại ở máy local (CPU, letterbox từng ảnh). Số này thấp hơn `model.val` khoảng 0.005–0.010. Mọi model đều chạy cùng một cách, nên so sánh vẫn công bằng.
- **Ngưỡng conf** dùng ngưỡng của chính từng model, chọn theo F1 trên **val gate_v1**, tức là model đúng như đang dùng: exp02 0.257, exp03 0.373, B0 v8s 0.065, B0 26s 0.070. Confusion matrix của model fine-tune vẽ ở conf 0.30.
- **Bootstrap theo khối 30 giây**, so sánh theo cặp trong từng nhóm (như `docs/exp06_07_results.md` mục 4).

## 3. Bảng đầy đủ: 4 model × 6 nhóm video (`model.val` chính thức)

**Cách đọc bảng:**
- **AP50** (IoU ≥ 0.5) cho biết model *có tìm ra vật không*.
- **AP50-95** đòi hỏi thêm *box khít nhãn*.
- **mAP** là trung bình AP của các lớp. Cột "person + motorbike" bỏ bicycle.
- **P, R** do ultralytics báo, ở ngưỡng conf cho F1 lớn nhất trên chính nhóm đó; chỉ để tham khảo.
- **Số in đậm** là tốt nhất trong cột. Các dòng *nghiêng* là hiệu giữa hai model trên cùng ảnh và cùng nhãn.
- Bảng sinh bởi `scripts/metrics_tables.py`. Bản đầy đủ: `G:/My Drive/DL-traffic/exports/tables/newscene_full.md` và `.json`.

#### Cổng v6 + v9 (mốc trong domain; 120 ảnh; person 5 101, bicycle 59, motorbike 1 718)

| Model | mAP50 (3 lớp) | mAP50-95 (3 lớp) | mAP50 (person+motorbike) | mAP50-95 (person+motorbike) | person AP50 | person AP50-95 | bicycle AP50 | bicycle AP50-95 | motorbike AP50 | motorbike AP50-95 | P | R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 v8s | 0.512 | 0.333 | 0.572 | 0.362 | 0.665 | 0.439 | 0.394 | 0.276 | 0.478 | 0.285 | 0.637 | 0.431 |
| B0 26s | 0.525 | 0.345 | 0.582 | 0.372 | 0.599 | 0.409 | 0.410 | 0.292 | 0.565 | 0.336 | 0.603 | 0.480 |
| exp02 | **0.782** | **0.544** | **0.876** | **0.590** | **0.901** | **0.608** | **0.594** | **0.452** | **0.850** | **0.571** | 0.810 | 0.721 |
| exp03 | 0.769 | 0.524 | 0.875 | 0.586 | 0.900 | 0.603 | 0.559 | 0.400 | 0.849 | 0.569 | 0.847 | 0.674 |
| *exp02 − B0 v8s* | +0.269 | +0.211 | +0.304 | +0.228 | +0.236 | +0.169 | +0.200 | +0.176 | +0.373 | +0.287 | +0.173 | +0.291 |
| *exp03 − B0 26s* | +0.245 | +0.179 | +0.293 | +0.214 | +0.301 | +0.194 | +0.149 | +0.109 | +0.284 | +0.234 | +0.244 | +0.194 |
| *exp03 − exp02* | −0.013 | −0.020 | −0.001 | −0.004 | −0.002 | −0.005 | −0.035 | −0.052 | −0.001 | −0.002 | +0.036 | −0.047 |

#### Cổng góc cao v12 (100 ảnh; person 3 464, bicycle 47, motorbike 1 873)

| Model | mAP50 (3 lớp) | mAP50-95 (3 lớp) | mAP50 (person+motorbike) | mAP50-95 (person+motorbike) | person AP50 | person AP50-95 | bicycle AP50 | bicycle AP50-95 | motorbike AP50 | motorbike AP50-95 | P | R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 v8s | 0.596 | 0.384 | 0.749 | 0.471 | 0.814 | 0.533 | 0.292 | 0.209 | 0.683 | 0.408 | 0.670 | 0.490 |
| B0 26s | 0.603 | 0.416 | 0.751 | 0.505 | 0.760 | 0.532 | 0.306 | 0.237 | 0.743 | 0.478 | 0.691 | 0.491 |
| exp02 | 0.754 | 0.542 | 0.912 | 0.654 | 0.911 | 0.661 | 0.438 | 0.316 | **0.914** | **0.648** | 0.857 | 0.678 |
| exp03 | **0.768** | **0.557** | **0.923** | **0.659** | **0.936** | **0.682** | **0.459** | **0.354** | 0.910 | 0.636 | 0.878 | 0.687 |
| *exp02 − B0 v8s* | +0.158 | +0.158 | +0.164 | +0.184 | +0.097 | +0.127 | +0.146 | +0.107 | +0.230 | +0.240 | +0.186 | +0.188 |
| *exp03 − B0 26s* | +0.165 | +0.142 | +0.172 | +0.154 | +0.177 | +0.150 | +0.152 | +0.117 | +0.167 | +0.158 | +0.187 | +0.196 |
| *exp03 − exp02* | +0.014 | +0.016 | +0.011 | +0.005 | +0.025 | +0.021 | +0.021 | +0.038 | −0.004 | −0.012 | +0.021 | +0.009 |

#### Lối giữ xe sáng v11 (90 ảnh; person 2 952, bicycle 464, motorbike 1 127)

| Model | mAP50 (3 lớp) | mAP50-95 (3 lớp) | mAP50 (person+motorbike) | mAP50-95 (person+motorbike) | person AP50 | person AP50-95 | bicycle AP50 | bicycle AP50-95 | motorbike AP50 | motorbike AP50-95 | P | R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 v8s | 0.648 | 0.434 | 0.728 | 0.506 | 0.915 | 0.725 | 0.488 | 0.290 | 0.541 | 0.286 | 0.681 | 0.592 |
| B0 26s | **0.678** | **0.463** | **0.748** | **0.534** | 0.904 | **0.735** | **0.539** | **0.321** | **0.591** | **0.333** | 0.679 | 0.622 |
| exp02 | 0.582 | 0.386 | 0.693 | 0.471 | 0.905 | 0.657 | 0.360 | 0.216 | 0.481 | 0.284 | 0.707 | 0.525 |
| exp03 | 0.589 | 0.400 | 0.715 | 0.500 | **0.942** | 0.708 | 0.336 | 0.202 | 0.487 | 0.291 | 0.734 | 0.533 |
| *exp02 − B0 v8s* | −0.066 | −0.048 | −0.035 | −0.035 | −0.010 | −0.069 | −0.128 | −0.075 | −0.060 | −0.002 | +0.026 | −0.068 |
| *exp03 − B0 26s* | −0.090 | −0.063 | −0.033 | −0.034 | +0.038 | −0.028 | −0.203 | −0.119 | −0.104 | −0.041 | +0.055 | −0.089 |
| *exp03 − exp02* | +0.007 | +0.015 | +0.022 | +0.029 | +0.038 | +0.051 | −0.024 | −0.014 | +0.007 | +0.007 | +0.027 | +0.009 |

#### Lối giữ xe chạng vạng v15 (130 ảnh; person 5 544, bicycle 151, motorbike 1 423)

| Model | mAP50 (3 lớp) | mAP50-95 (3 lớp) | mAP50 (person+motorbike) | mAP50-95 (person+motorbike) | person AP50 | person AP50-95 | bicycle AP50 | bicycle AP50-95 | motorbike AP50 | motorbike AP50-95 | P | R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 v8s | 0.593 | 0.422 | 0.663 | 0.459 | 0.834 | 0.649 | 0.451 | 0.350 | 0.492 | 0.269 | 0.634 | 0.523 |
| B0 26s | **0.667** | **0.473** | 0.712 | 0.506 | 0.850 | 0.678 | **0.576** | **0.408** | 0.574 | 0.334 | 0.742 | 0.546 |
| exp02 | 0.560 | 0.387 | **0.788** | **0.537** | **0.921** | **0.684** | 0.105 | 0.085 | **0.654** | **0.390** | 0.714 | 0.531 |
| exp03 | 0.528 | 0.359 | 0.745 | 0.506 | 0.915 | 0.670 | 0.095 | 0.064 | 0.575 | 0.342 | 0.556 | 0.543 |
| *exp02 − B0 v8s* | −0.032 | −0.036 | +0.125 | +0.078 | +0.088 | +0.035 | −0.346 | −0.265 | +0.162 | +0.121 | +0.079 | +0.008 |
| *exp03 − B0 26s* | −0.139 | −0.115 | +0.033 | +0.000 | +0.065 | −0.008 | −0.481 | −0.344 | +0.000 | +0.009 | −0.186 | −0.002 |
| *exp03 − exp02* | −0.032 | −0.028 | −0.043 | −0.031 | −0.007 | −0.014 | −0.010 | −0.022 | −0.080 | −0.048 | −0.157 | +0.013 |

#### Lối giữ xe tối, đông v16 (70 ảnh; person 3 006, bicycle 114, motorbike 788)

| Model | mAP50 (3 lớp) | mAP50-95 (3 lớp) | mAP50 (person+motorbike) | mAP50-95 (person+motorbike) | person AP50 | person AP50-95 | bicycle AP50 | bicycle AP50-95 | motorbike AP50 | motorbike AP50-95 | P | R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 v8s | 0.598 | 0.407 | 0.680 | 0.451 | 0.819 | 0.615 | 0.433 | 0.319 | 0.541 | 0.288 | 0.625 | 0.528 |
| B0 26s | **0.633** | **0.443** | 0.707 | 0.490 | 0.826 | **0.642** | **0.486** | **0.347** | 0.588 | 0.339 | 0.648 | 0.554 |
| exp02 | 0.546 | 0.369 | **0.746** | **0.500** | **0.894** | 0.630 | 0.144 | 0.107 | **0.599** | **0.370** | 0.749 | 0.506 |
| exp03 | 0.530 | 0.343 | 0.720 | 0.468 | 0.892 | 0.623 | 0.151 | 0.091 | 0.548 | 0.313 | 0.695 | 0.468 |
| *exp02 − B0 v8s* | −0.052 | −0.038 | +0.066 | +0.049 | +0.076 | +0.015 | −0.289 | −0.212 | +0.057 | +0.083 | +0.124 | −0.022 |
| *exp03 − B0 26s* | −0.103 | −0.100 | +0.013 | −0.022 | +0.066 | −0.019 | −0.335 | −0.256 | −0.040 | −0.026 | +0.047 | −0.086 |
| *exp03 − exp02* | −0.015 | −0.027 | −0.027 | −0.032 | −0.003 | −0.007 | +0.007 | −0.015 | −0.051 | −0.057 | −0.054 | −0.038 |

#### Tầng hầm v13 + v14 (100 ảnh; person 765, bicycle 4, motorbike 126)

| Model | mAP50 (3 lớp) | mAP50-95 (3 lớp) | mAP50 (person+motorbike) | mAP50-95 (person+motorbike) | person AP50 | person AP50-95 | bicycle AP50 | bicycle AP50-95 | motorbike AP50 | motorbike AP50-95 | P | R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 v8s | 0.958\* | 0.852\* | 0.936 | 0.797 | 0.959 | 0.809 | 1.000\* | 0.963\* | **0.914** | 0.785 | 0.930 | 0.856 |
| B0 26s | 0.963\* | 0.858\* | **0.945** | **0.821** | **0.976** | **0.848** | 1.000\* | 0.934\* | **0.913** | **0.793** | 0.930 | 0.908 |
| exp02 | 0.594\* | 0.472\* | 0.891 | 0.707 | 0.895 | 0.689 | 0.001\* | 0.001\* | 0.886 | 0.726 | 0.596 | 0.512 |
| exp03 | 0.625\* | 0.490\* | 0.918 | 0.725 | 0.923 | 0.724 | 0.038\* | 0.021\* | 0.913 | 0.726 | 0.607 | 0.562 |
| *exp02 − B0 v8s* | (−0.363) | (−0.380) | −0.046 | −0.090 | −0.064 | −0.120 | (−0.999) | (−0.962) | −0.027 | −0.060 | (−0.335) | (−0.344) |
| *exp03 − B0 26s* | (−0.338) | (−0.368) | −0.027 | −0.096 | −0.053 | −0.124 | (−0.962) | (−0.913) | −0.000 | −0.068 | (−0.324) | (−0.346) |
| *exp03 − exp02* | (+0.030) | (+0.018) | +0.027 | +0.017 | +0.028 | +0.035 | (+0.037) | (+0.020) | +0.027 | +0.000 | (+0.011) | (+0.050) |

\* Tầng hầm chỉ có **4 xe đạp**: AP bicycle, và kéo theo đó là mAP 3 lớp, P, R, không dùng được. Ở tầng hầm, chỉ đọc cột person, motorbike và person + motorbike.

![AP theo nhóm](figures/newscene/ap_by_group.png)

*Hình trên vẽ từ dự đoán local, kèm CI theo khối; chiều cao cột thấp hơn bảng chính thức khoảng 0.005.*

**exp03 so với exp02** (số phụ): mAP50-95 person + motorbike chênh trong khoảng ±0.03, đổi chiều tùy video.
- exp03 hơn ở v11 (+0.029), tầng hầm (+0.017) và v12 (+0.005).
- exp03 thua ở v15 (−0.031) và v16 (−0.032).

Không có khác biệt kiến trúc nhất quán khi đổi domain, khớp với kết luận "v8s và 26s hòa" ở cảnh cổng. Hai model fine-tune hỏng theo cùng một kiểu. B0 26s nhỉnh hơn B0 v8s ở mọi video mới (+0.02 đến +0.05 mAP50-95 person + motorbike).

## 4. Ở ngưỡng conf dùng thật: lỗi kiểu gì

exp02 ở conf 0.257 (dự đoán local). Cột "nhầm lớp" là box ghép được với vật thật thuộc lớp khác, IoU ≥ 0.5.

| Nhóm | Person: P / R | Person: FP nền | Bicycle: R | Bicycle: FN do nhầm lớp / bỏ sót | Motorbike: P / R | Motorbike: FP nền / FP nhầm lớp | Nhầm lớp chính |
|---|---|---|---|---|---|---|---|
| gate | 0.803 / 0.877 | 1 052 | 0.51 | 16 / 13 | 0.767 / 0.805 | 341 / 79 | person ↔ motorbike, khoảng 50 mỗi chiều |
| lane_day | 0.707 / 0.910 | 994 | **0.25** | **156** / 194 | **0.530 / 0.499** | 256 / **242** | **bicycle → motorbike 186**; motorbike → person 104 |
| lane_dusk | 0.699 / 0.930 | **2 123** | **0.09** | 73 / 64 | 0.528 / 0.711 | 659 / 246 | person → motorbike 179; motorbike → person 96 |
| lane_night | 0.693 / 0.879 | 1 089 | **0.15** | 37 / 60 | 0.480 / 0.621 | 363 / 167 | person → motorbike 142 |
| gatehigh | 0.724 / 0.914 | 1 146 | 0.36 | 22 / 8 | 0.820 / 0.880 | 279 / 84 | person ↔ motorbike, khoảng 60 mỗi chiều |

Confusion matrix ở conf 0.30. Cột là lớp thật, hàng là lớp đoán:

![Confusion cổng](figures/newscene/confusion_gate.png)
![Confusion lối giữ xe sáng](figures/newscene/confusion_lane_day.png)

![Recall theo cỡ vật](figures/newscene/exp02_recall_by_size.png)

**Đọc theo cỡ vật:**
- Trên lối giữ xe, người to hơn hẳn so với ở cổng (trung vị 72–81 px so với 53 px), và recall person vẫn cao ở mọi cỡ.
- Ngược lại, recall motorbike cỡ 32–64 px chỉ còn 0.22–0.72 trên lối giữ xe (thấp nhất ở v11: 0.22–0.39), so với 0.75–0.92 ở cổng.
- Với cùng một cỡ box, xe máy ở lối giữ xe vẫn khó hơn. Nguyên nhân là **hình dạng** (xem mục 5), không phải kích thước.

## 5. Error analysis: xem trực tiếp

Ảnh ghép nằm ở `G:/My Drive/DL-traffic/exports/analysis_newscene/figures/err_lane_*.jpg`, không commit vì có ảnh học sinh. FN được chọn ngẫu nhiên (seed 0); FP và nhầm lớp được xếp theo conf giảm dần.

**5a. Xe đạp bị gọi là xe máy (v11, 186 box, conf 0.75–0.87).**
- Gần như toàn bộ là **xe đạp nhìn ngang, đang được học sinh dắt**, thấy rõ hai bánh và khung.
- Lý do exp02 nhầm:
  - Trong train, exp02 chỉ có **73 xe đạp**, và đều nhìn từ trên cao ở cổng.
  - Với model, đặc trưng "hai bánh, có người bên cạnh" gần như chỉ xuất hiện ở xe máy (5 951 box train).
- B0 COCO nhận đúng nhiều hơn, vì COCO có hàng nghìn xe đạp nhìn ngang.
- **Đây là "quên kiến thức" (catastrophic forgetting) ở lớp hiếm:** fine-tune với rất ít mẫu xe đạp kéo đặc trưng xe đạp về phía xe máy.

**5b. Xe máy bị sót (v11).**
- Phần lớn là **xe máy đi thẳng về phía camera**, nhìn từ trên xuống gần như thẳng đứng. Box hẹp và cao, người lái che gần hết thân xe, xe xếp sát nhau trong đám đông.
- Ở cổng, xe máy chủ yếu được nhìn chéo từ xa.
- Một phần là xe bị mép khung hoặc vùng tô đen ngoài ROI cắt mất.

**5c. FP người (nguyên nhân chính khiến exp02 đếm dư 27–33% người trên lối giữ xe).** Có ba loại:
1. **Người bị mép ROI cắt mất một nửa.** Theo luật gán nhãn (`fuse_labels` bỏ box bị mép ROI cắt, trừ trường hợp còn đầu và vai), những người này **không có box**, nên mọi model đều bị tính là FP.
   - Đây là **hệ quả của quy ước nhãn**, không phải lỗi domain.
   - ROI của lối giữ xe có cạnh chéo dài, nên trường hợp này nhiều hơn hẳn ở cổng.
2. **Vật tĩnh:** thân cây có dán giấy, cột, ghế đá, túi đồ ở mép khung. Chúng lặp lại qua nhiều frame (như ở câu 2).
3. **Người lái xe** có box nhãn nhưng box của model lệch, IoU < 0.5, trong cảnh đông.

**5d. Vì sao exp02 vẫn hơn B0 ở v15 và v16 (thiếu sáng).**
- B0 bỏ sót nhiều người nhỏ trong tối: recall person cỡ dưới 48 px chỉ 0.17–0.44, so với 0.67–0.86 của exp02.
- Train của exp02 có cảnh tối ở cổng (v7, v8) và cảnh đông, nên phần "tối và đông" được giữ lại. Cái hỏng là phần "góc nhìn và vật thể lạ".

## 6. Kết luận cho báo cáo

1. **Mức độ lệch domain quyết định mức rớt:**
   - cùng cảnh, khác góc máy (v12): **không rớt**;
   - khác cảnh nhưng vẫn nhìn từ trên cao (lối giữ xe): mAP50-95 person + motorbike **rớt 0.05–0.12** (mAP50 rớt 0.09–0.18); lợi thế fine-tune so với COCO co từ +0.23 về −0.04 đến +0.08;
   - khác hẳn (tầng hầm, camera ngang): **COCO gốc tốt hơn fine-tune** (−0.090 mAP50-95 person + motorbike; person −0.064 AP50, −0.120 AP50-95).
2. **Fine-tune trên dữ liệu hẹp đánh đổi độ tổng quát lấy độ chuyên.**
   - Model hơn COCO 0.23 ở cổng, nhưng thua COCO ở cảnh khác hẳn.
   - Nó mất khả năng nhận xe đạp ở mọi cảnh mới: AP50 bicycle 0.11–0.36, so với 0.43–0.49 của B0 v8s.
   - Ở lớp người, chênh lệch nằm nhiều ở độ khít box (AP50-95) hơn là ở khả năng tìm ra người (AP50).
3. **Lớp hiếm chịu thiệt nhất khi lệch phân phối.** Đây là câu trả lời trực tiếp cho câu hỏi "thiết kế tập nhãn khi thực tế bị lệch phân phối":
   - xe đạp chỉ có 73 mẫu train ở cổng, nên khi gặp cảnh nhiều xe đạp (464 trong 90 ảnh v11) thì model sụp;
   - cần bổ sung mẫu lớp hiếm từ nhiều góc nhìn, hoặc cân nhắc gộp xe đạp vào "xe hai bánh" nếu mục đích chỉ là đếm.
4. **Với bài toán đếm:** đưa exp02 sang lối giữ xe mà không train lại thì sẽ đếm dư 27–33% số người, đếm thiếu 66–77% số xe đạp, và đếm sai xe máy (từ −6% đến +35%).
5. **Liên hệ câu hỏi 2** (`docs/exp06_07_results.md`): sau khi thêm 220 ảnh lối giữ xe (exp06), tầng hầm và v12 đều tăng. Các nguyên nhân thấy ở đây (vật tĩnh lạ, góc nhìn mới) đúng là thứ dữ liệu mới bổ sung.
6. **Hạn chế:**
   - Mỗi model mới train 1 lần.
   - v11 và v15 chọn frame ưu tiên cảnh đông.
   - Một phần FP person do quy ước bỏ box bị mép ROI cắt. Vì vậy số "đếm dư" ở đây là cận trên; trong bài toán đếm thật, vạch đếm nằm trong ROI nên ảnh hưởng ít hơn.
   - So sánh "mức rớt so với cổng" là trên hai tập ảnh khác nhau.
