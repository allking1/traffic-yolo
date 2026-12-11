# Câu hỏi 1: model hiện tại gặp domain mới thì kết quả ra sao? (zero-shot theo từng video)

- **Ngày:** 12/12/2026.
- **Thiết kế:** PLAN.md mục 0.9.
- **Model:** dùng nguyên các model đã có, không train thêm gì.
  - **exp02** (YOLOv8s fine-tune từ COCO trên 480 ảnh cổng của gate_v1) là model chính.
  - Mốc so sánh: exp03 (YOLO26s fine-tune), B0 v8s và B0 26s (COCO chưa fine-tune).
  - **Chưa model nào từng thấy các video mới.**
- **Script:** `scripts/eval_newscene.py`. Kết quả nằm ở `G:/My Drive/DL-traffic/exports/analysis_newscene/` (`newscene.json`, `newscene.md`, `confusion/`, `figures/`).

## 1. Tóm tắt

**Câu trả lời ngắn:** model fine-tune trên cổng trường **giữ được chất lượng khi chỉ đổi góc máy**, nhưng **mất gần hết lợi thế khi đổi bối cảnh**. Lớp bị ảnh hưởng nặng nhất là **xe đạp và xe máy, không phải người**.

| Video | Đổi gì so với cảnh train | exp02: mAP50-95 person + motorbike | So với cổng (0.590) | exp02 hơn B0 COCO bao nhiêu |
|---|---|---|---|---|
| cổng v6 + v9 (test) | không đổi | 0.590 [0.573, 0.618] | – | **+0.228** |
| **cổng góc cao v12** | góc máy, độ cao, điện thoại | **0.650** [0.634, 0.678] | **không rớt** | **+0.180** |
| **lối giữ xe sáng v11** | bối cảnh, góc nhìn gần thẳng xuống, nhiều xe đạp | **0.472** [0.435, 0.505] | **−0.12** | −0.026 (hòa, CI [−0.063, +0.001]) |
| **lối giữ xe chạng vạng v15** | như trên, thiếu sáng | **0.529** [0.513, 0.551] | **−0.06** | +0.073 |
| **lối giữ xe tối, đông v16** | như trên, tối và đông | **0.487** [0.466, 0.505] | **−0.10** | +0.040 |
| tầng hầm v13 + v14 | bối cảnh khác hẳn, camera ngang, thưa | 0.711 [0.666, 0.751] | (cảnh dễ hơn) | **−0.087** (B0 tốt hơn) |

*CI 95% là bootstrap theo khối 30 giây. "So với cổng" là so trên hai tập ảnh khác nhau, nên chỉ để tham khảo mức rớt, không phải phép so sánh theo cặp.*

**Bốn điểm chính:**

1. **Đổi góc máy, cùng bối cảnh (v12): không rớt.**
   - Điểm còn cao hơn test cổng (0.650 so với 0.590), vì v12 quay ban ngày, đủ sáng. Test cổng có v9 chạng vạng, đông, kéo điểm xuống.
   - So với v6 (trưa, cùng điều kiện sáng): mAP50-95 3 lớp 0.533 so với 0.590. Chênh chủ yếu do xe đạp (AP 0.30 ở v12, chỉ 47 xe đạp).
   - Lợi thế của fine-tune so với COCO vẫn còn gần như nguyên vẹn (+0.18 so với +0.23).
2. **Đổi bối cảnh (lối giữ xe): rớt 0.06–0.12.** Lợi thế so với COCO **co lại từ +0.23 xuống còn −0.03 đến +0.07**.
   - Ở v11 (sáng), exp02 chỉ hòa B0. Riêng lớp người, exp02 thua B0: AP person 0.659 so với 0.723, CI của hiệu [−0.112, −0.040].
3. **Lớp nào hỏng?**
   - **Người gần như không rớt:** AP50-95 0.62–0.68 trên lối giữ xe, so với 0.61 ở cổng.
   - **Xe máy rớt mạnh:** từ 0.57 xuống 0.29–0.38.
   - **Xe đạp gần như mất hẳn:** từ 0.43 xuống 0.10–0.19. Ở cả 3 video lối giữ xe, B0 COCO nhận xe đạp tốt hơn exp02 khoảng 0.07–0.25 (CI nằm hẳn dưới 0). Fine-tune trên cổng đã làm model **quên** cách nhận xe đạp mà COCO vốn biết.
4. **Bỏ sót hay nhầm lớp?** Cả hai, tùy lớp:
   - **xe đạp:** nhầm thành xe máy (v11) hoặc bỏ sót (v15, v16);
   - **xe máy:** bỏ sót xe đi thẳng về phía camera trong đám đông, và báo nhầm trên nền;
   - **người:** recall vẫn cao (0.88–0.93), nhưng **FP tăng mạnh**. Ở ngưỡng conf dùng thật, exp02 **đếm dư 27–33% số người** trên lối giữ xe.

Ánh sáng **không** phải nguyên nhân chính: v11 sáng nhất (độ sáng trung bình 155, so với 92 ở cổng) nhưng lại rớt nhiều nhất. Nguyên nhân là **góc nhìn và thành phần vật thể**: nhiều xe đạp nhìn ngang, xe dắt bộ, đám đông sát camera.

## 2. Thiết lập

| Nhóm | Video | Ảnh | Vật/ảnh | Chiều cao box trung vị person / motorbike (px @960) | Độ sáng TB | Instance person / bicycle / motorbike |
|---|---|---|---|---|---|---|
| gate | v6 + v9 | 120 | 57.3 | 53 / 43 | 91.6 | 5 101 / 59 / 1 718 |
| lane_day | v11 | 90 | 50.5 | 81 / 55 | 155.2 | 2 952 / **464** / 1 127 |
| lane_dusk | v15 | 130 | 54.8 | 72.5 / 58 | 107.7 | 5 544 / 151 / 1 423 |
| lane_night | v16 | 70 | 55.8 | 71.5 / 61.7 | 94.2 | 3 006 / 114 / 788 |
| gatehigh | v12 | 100 | 53.8 | 46 / 36.5 | 136.2 | 3 464 / 47 / 1 873 |
| basement | v13 + v14 | 100 | 8.9 | 105.5 / 82.8 | 128.2 | 765 / **4** / 126 |

- **Nhãn:** gate_v2, nhóm duyệt 100%.
  - Ảnh v11, v15, v16 thuộc train/val của gate_v2, nhưng điều đó **không liên quan** tới câu 1: exp02, exp03 và B0 chưa từng thấy chúng.
  - Câu 1 được làm trước khi dùng các ảnh này để train (exp06/07).
- **Cách chọn frame ảnh hưởng tới số:**
  - v11 và v15 được chọn **ưu tiên cảnh đông** (`--dense-frac 0.7`), nên số trên hai video này nghiêng về cảnh đông.
  - v16, v12 và tầng hầm thì rải đều theo thời gian.
- **Ngưỡng conf** là ngưỡng của chính từng model, chọn theo F1 trên **val gate_v1**, tức là model đúng như đang dùng: exp02 0.257, exp03 0.373, B0 v8s 0.065, B0 26s 0.070.
  - Confusion matrix của model fine-tune vẽ ở conf 0.30, như ở `docs/exp02_05_results.md` mục 10.
- **Số liệu là dự đoán chạy lại trên máy local** (CPU, letterbox từng ảnh).
  - Số này thấp hơn `model.val` khoảng 0.004–0.010. Ví dụ, exp02 trên cổng ra 0.535 ở máy, còn chính thức là 0.544.
  - Mọi so sánh đều chạy cùng một cách cho mọi model, nên phép so sánh vẫn công bằng.
- **Bootstrap theo khối 30 giây**, so sánh theo cặp trong từng nhóm (như `docs/exp06_07_results.md` mục 4).

## 3. Bảng đầy đủ (AP50-95, dự đoán local)

| Nhóm | Model | person + motorbike | person | motorbike | bicycle | R person | R motorbike | Lệch đếm person/ảnh | Lệch đếm motorbike/ảnh |
|---|---|---|---|---|---|---|---|---|---|
| gate | B0 v8s | 0.360 | 0.440 | 0.281 | 0.251 | 0.587 | 0.463 | −7.28 | −0.82 |
| | B0 26s | 0.363 | 0.400 | 0.327 | 0.282 | 0.457 | 0.576 | −16.97 | +2.88 |
| | **exp02** | **0.590** | **0.610** | 0.570 | **0.425** | 0.877 | 0.805 | +3.92 | +0.71 |
| | exp03 | 0.585 | 0.599 | 0.571 | 0.343 | 0.822 | 0.775 | −2.14 | −0.46 |
| lane_day | B0 v8s | 0.495 | 0.723 | 0.267 | 0.252 | 0.907 | 0.562 | +8.08 | +3.02 |
| | B0 26s | **0.532** | **0.736** | **0.328** | **0.338** | 0.863 | 0.604 | +3.19 | +1.38 |
| | **exp02** | 0.472 | 0.659 | 0.285 | 0.186 | 0.910 | 0.499 | **+9.44** | −0.74 |
| | exp03 | 0.498 | 0.706 | 0.289 | 0.140 | 0.911 | 0.408 | +2.46 | −4.31 |
| lane_dusk | B0 v8s | 0.455 | 0.651 | 0.258 | 0.352 | 0.786 | 0.538 | +3.12 | +1.88 |
| | B0 26s | 0.504 | 0.678 | 0.330 | **0.419** | 0.741 | 0.580 | −4.62 | +1.04 |
| | **exp02** | **0.529** | **0.682** | **0.376** | 0.095 | 0.930 | 0.711 | **+14.12** | +3.80 |
| | exp03 | 0.509 | 0.675 | 0.343 | 0.061 | 0.877 | 0.564 | +1.86 | −0.62 |
| lane_night | B0 v8s | 0.446 | 0.617 | 0.276 | 0.325 | 0.779 | 0.542 | +4.63 | +0.70 |
| | B0 26s | 0.476 | **0.632** | 0.320 | **0.329** | 0.676 | 0.585 | −7.83 | +0.71 |
| | **exp02** | **0.487** | 0.621 | **0.352** | 0.104 | 0.879 | 0.621 | **+11.56** | +3.30 |
| | exp03 | 0.476 | 0.627 | 0.324 | 0.069 | 0.844 | 0.473 | +1.37 | −2.63 |
| gatehigh | B0 v8s | 0.468 | 0.533 | 0.403 | 0.201 | 0.801 | 0.707 | +9.09 | +9.54 |
| | B0 26s | 0.502 | 0.529 | 0.475 | 0.242 | 0.695 | 0.749 | −0.20 | +7.00 |
| | **exp02** | 0.650 | 0.660 | **0.640** | 0.298 | 0.914 | 0.880 | +9.12 | +1.38 |
| | exp03 | **0.657** | **0.679** | 0.635 | **0.363** | 0.889 | 0.828 | +0.45 | −0.70 |
| basement | B0 v8s | 0.799 | 0.815 | **0.784** | (4 xe) | 0.962 | 0.913 | +2.39 | +0.26 |
| | B0 26s | **0.814** | **0.849** | 0.779 | (4 xe) | 0.978 | 0.905 | +1.89 | +0.23 |
| | **exp02** | 0.711 | 0.693 | 0.729 | (4 xe) | 0.918 | 0.929 | +4.60 | +2.27 |
| | exp03 | 0.727 | 0.723 | 0.730 | (4 xe) | 0.897 | 0.889 | +1.20 | +0.20 |

![AP theo nhóm](figures/newscene/ap_by_group.png)

**Hiệu theo cặp (bootstrap theo khối, CI 95%), exp02 − B0 v8s:**

| Nhóm | person + motorbike | person | motorbike | bicycle |
|---|---|---|---|---|
| gate | +0.228 [+0.212, +0.241] | +0.169 [+0.152, +0.180] | +0.288 [+0.268, +0.306] | +0.180 [+0.093, +0.283] |
| gatehigh | +0.180 [+0.152, +0.200] | +0.124 [+0.088, +0.150] | +0.236 [+0.212, +0.253] | +0.099 [+0.016, +0.176] |
| lane_day | −0.026 [−0.063, +0.001] | **−0.068 [−0.112, −0.040]** | +0.016 [−0.023, +0.044] | **−0.066 [−0.123, −0.005]** |
| lane_dusk | +0.073 [+0.051, +0.089] | +0.030 [+0.007, +0.045] | +0.117 [+0.090, +0.138] | **−0.253 [−0.330, −0.174]** |
| lane_night | +0.040 [+0.017, +0.061] | +0.004 [−0.019, +0.025] | +0.075 [+0.045, +0.103] | **−0.221 [−0.307, −0.135]** |
| basement | **−0.087 [−0.116, −0.062]** | **−0.121 [−0.135, −0.110]** | −0.052 [−0.109, −0.007] | (4 xe) |

**exp03 so với exp02** (số phụ): chênh trong khoảng ±0.03, đổi chiều tùy video.
- exp03 hơn ở v11 (+0.026) và tầng hầm (+0.015).
- exp03 thua ở v15 (−0.020).

Không có khác biệt kiến trúc nhất quán khi đổi domain, khớp với kết luận "v8s và 26s hòa" ở cảnh cổng. Hai model fine-tune hỏng theo cùng một kiểu.

## 4. Ở ngưỡng conf dùng thật: lỗi kiểu gì

exp02 ở conf 0.257. Cột "nhầm lớp" là box ghép được với vật thật thuộc lớp khác, IoU ≥ 0.5.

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
   - khác cảnh nhưng vẫn nhìn từ trên cao (lối giữ xe): **rớt 0.06–0.12**, lợi thế fine-tune gần như biến mất;
   - khác hẳn (tầng hầm, camera ngang): **COCO gốc tốt hơn fine-tune** (−0.09).
2. **Fine-tune trên dữ liệu hẹp đánh đổi độ tổng quát lấy độ chuyên.** Model hơn COCO 0.23 ở cổng, nhưng thua COCO ở cảnh khác hẳn, và mất khả năng nhận xe đạp ở mọi cảnh mới.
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
