# Kết quả exp02–exp05: YOLOv8s và YOLO26s, from scratch và từ COCO (gate_v1, imgsz 960)

Phân tích ngày 08/12/2026.
- **Nguồn:** output Kaggle (`DL-traffic-kaggle-output-exp02-05/`, đổi tên từ `DL-traffic-kaggle-output/`; commit `869a35f`, GPU T4 x2) và phân tích lại trên máy local bằng `scripts/analyze_test.py`. Kết quả phân tích nằm ở `G:/My Drive/DL-traffic/exports/analysis_gate_v1/analysis.json`.
- **Thiết kế:** [`exp02_05_design.md`](exp02_05_design.md). **Dữ liệu:** [`dataset_gate_v1.md`](dataset_gate_v1.md).
- **Tập test:** 120 ảnh, gồm v6 (trưa, thưa) và v9 (chạng vạng, đông nhất), với 5 101 person, 1 718 motorbike, 59 bicycle. Tập này không được dùng để chọn epoch hay ngưỡng conf.

## 1. Tóm tắt

1. **Fine-tune trên cảnh cổng là yếu tố lớn nhất:** mAP50-95 tăng từ 0,33–0,35 (COCO zero-shot) lên 0,52–0,54, tức **+0,17 đến +0,21**. Phần tăng dồn gần hết vào cảnh **đông và tối** (mục 4).
2. **Transfer learning (khởi tạo từ COCO) hơn from scratch +0,10 đến +0,12 mAP50-95.** Chênh lệch có ý nghĩa thống kê, nhưng **nhỏ hơn dự đoán** đối với person và motorbike (−0,07 đến −0,09). **Lớp hiếm `bicycle` mất nhiều nhất:** AP50 từ 0,59 xuống 0,32 khi bỏ trọng số COCO. Pretrained giúp nhiều nhất ở chỗ dữ liệu ít.
3. **YOLOv8s và YOLO26s gần như hòa ở person và motorbike** (chênh 0,004–0,006 mAP50-95, nhỏ hơn mức dao động giữa các seed). v8s hơn 26s về mAP tổng (+0,02 đến +0,03), nhưng phần hơn này **đến chủ yếu từ bicycle** (59 vật). Trên val thì 26s lại nhỉnh hơn. Kết luận: không có kiến trúc nào thắng rõ trên dữ liệu này.
4. **Về chi phí, YOLO26s không rẻ hơn trên T4** dù ít hơn 20% FLOPs: suy luận chậm hơn khoảng 17–27%, mỗi epoch train lâu hơn khoảng 50%. Bù lại, 26s hội tụ nhanh gấp đôi (epoch tốt nhất là 38, so với 76 của v8).
5. **Với bài toán đếm, mAP cao nhất không có nghĩa là đếm tốt nhất.** Ở ngưỡng conf chọn trên val, exp03 (26s) có sai số đếm theo ảnh thấp nhất (person 8,0%, motorbike 13,2%). exp02 (v8s) có mAP cao nhất nhưng đếm dư person 9%. Đúng như nguyên tắc ở CLAUDE.md: phải tinh chỉnh conf/IoU theo sai số đếm, không theo mAP.
6. **Lỗi còn lại tập trung ở:**
   - người nhỏ dưới 32 px (recall chỉ 0,42–0,64);
   - cảnh trên 90 vật/ảnh (recall giảm khoảng 12 điểm phần trăm so với cảnh thưa);
   - xe đạp bị nhận thành xe máy (27–56% số xe đạp; theo confusion matrix ở conf 0.30 là 32–61%, mục 10).

## 2. Bảng chính: tập test (số chính thức từ Kaggle, `model.val`)

| Model | Khởi tạo | mAP50 | mAP50-95 | mAP50-95 (person + motorbike) | AP50 person | AP50 bicycle | AP50 motorbike | P | R |
|---|---|---|---|---|---|---|---|---|---|
| B0 YOLOv8s | COCO, không train | 0,512 | 0,333 | 0,362 | 0,666 | 0,394 | 0,478 | 0,638 | 0,431 |
| B0 YOLO26s | COCO, không train | 0,525 | 0,346 | 0,372 | 0,599 | 0,410 | 0,565 | 0,603 | 0,481 |
| **exp02 YOLOv8s** | **COCO → fine-tune** | **0,782** | **0,544** | **0,590** | **0,902** | **0,594** | **0,850** | 0,811 | **0,721** |
| exp03 YOLO26s | COCO → fine-tune | 0,769 | 0,524 | 0,586 | 0,900 | 0,559 | 0,849 | **0,847** | 0,675 |
| exp04 YOLOv8s | from scratch | 0,675 | 0,431 | 0,522 | 0,872 | 0,323 | 0,831 | 0,725 | 0,642 |
| exp05 YOLO26s | from scratch | 0,688 | 0,417 | 0,496 | 0,863 | 0,382 | 0,820 | 0,797 | 0,608 |

AP50-95 từng lớp (person / bicycle / motorbike):

| Model | person | bicycle | motorbike |
|---|---|---|---|
| B0 v8s | 0,439 | 0,276 | 0,285 |
| B0 26s | 0,409 | 0,292 | 0,336 |
| exp02 | 0,608 | 0,452 | 0,571 |
| exp03 | 0,603 | 0,400 | 0,569 |
| exp04 | 0,525 | 0,250 | 0,518 |
| exp05 | 0,504 | 0,258 | 0,488 |

![AP50-95 theo lớp](figures/exp02_05/ap_per_class.png)

## 3. Chênh lệch có thật hay chỉ là nhiễu? (bootstrap)

- **Cách làm:** lấy mẫu lại 120 ảnh test 500 lần, tính lại mAP cho cả 6 model trên **cùng một mẫu** (so sánh cặp). Số liệu là dự đoán chạy lại trên máy local (mục 8).
- **Giới hạn:** bootstrap chỉ đo nhiễu do **chọn ảnh test**, không đo nhiễu do **train** (mỗi cấu hình chỉ chạy 1 seed). Theo kinh nghiệm chung, train lại với seed khác thường lệch vài phần nghìn đến 0,01 mAP. Chênh lệch nhỏ hơn mức đó coi như hòa.

| So sánh (A − B) | Δ mAP50-95 [CI 95%] | Δ mAP50-95 person + motorbike [CI 95%] | Kết luận |
|---|---|---|---|
| exp02 v8s COCO − B0 v8s zero-shot | +0,211 [0,182; 0,242] | +0,229 [0,218; 0,239] | Fine-tune giúp rất rõ |
| exp03 26s COCO − B0 26s zero-shot | +0,166 [0,136; 0,197] | +0,220 [0,208; 0,232] | Fine-tune giúp rất rõ |
| exp02 v8s COCO − exp04 v8s scratch | +0,119 [0,087; 0,152] | +0,068 [0,062; 0,073] | COCO hơn scratch rõ |
| exp03 26s COCO − exp05 26s scratch | +0,102 [0,073; 0,132] | +0,091 [0,084; 0,097] | COCO hơn scratch rõ |
| exp02 v8s COCO − exp03 26s COCO | +0,032 [0,011; 0,054] | +0,006 [0,000; 0,010] | Phần hơn chủ yếu do bicycle; person + motorbike gần như hòa |
| exp04 v8s scratch − exp05 26s scratch | +0,014 [−0,012; 0,036] | +0,028 [0,024; 0,034] | Khi train từ đầu, v8s học person/motorbike tốt hơn 26s |

Vì sao mAP tổng dao động mạnh: `bicycle` chỉ có 59 vật nhưng chiếm 1/3 trọng số của mAP. Một vài xe đạp đúng hay sai cũng đủ làm mAP tổng lệch 0,01–0,03. Vì vậy báo cáo nên đưa **cả mAP person + motorbike** bên cạnh mAP tổng.

## 4. Theo cảnh: fine-tune giúp ở đâu?

mAP50-95 theo từng video (số chạy lại trên máy local):

| Model | v5 sáng, thưa (val) | v10 tối, rất đông (val) | v6 trưa, thưa (test) | v9 chạng vạng, đông nhất (test) |
|---|---|---|---|---|
| B0 v8s zero-shot | 0,663 | **0,246** | 0,439 | **0,308** |
| B0 26s zero-shot | 0,727 | 0,234 | 0,474 | 0,321 |
| exp02 v8s COCO | 0,700 | 0,446 | 0,590 | 0,526 |
| exp03 26s COCO | 0,776 | 0,446 | 0,523 | 0,499 |
| exp04 v8s scratch | 0,603 | 0,366 | 0,426 | 0,414 |
| exp05 26s scratch | 0,520 | 0,357 | 0,409 | 0,395 |

**Nhận xét:**
- **Ở cảnh sáng, thưa (v5), model COCO chưa fine-tune đã khá tốt** (0,66–0,73, gần với model đã fine-tune). **Ở cảnh tối, rất đông (v10) thì sụp** (0,23–0,25), trong khi model fine-tune giữ được 0,45.
- Vậy domain gap của cảnh cổng nằm ở **mật độ, che khuất, ánh sáng yếu và vùng tô đen ngoài ROI**, không nằm ở bản thân các lớp person hay xe máy.
- Fine-tune trên 480 ảnh tăng mAP50-95 gần gấp đôi ở v10 và tăng +0,22 ở v9.

Recall theo độ đông (số vật trong ảnh; ngưỡng conf chọn trên val, mục 5):

| Model | < 30 vật | 30–60 | 60–90 | ≥ 90 |
|---|---|---|---|---|
| B0 v8s | 0,82 | 0,79 | 0,50 | **0,40** |
| B0 26s | 0,84 | 0,73 | 0,42 | 0,32 |
| exp02 v8s COCO | **0,92** | **0,89** | **0,85** | **0,80** |
| exp03 26s COCO | 0,88 | 0,85 | 0,80 | 0,75 |
| exp04 v8s scratch | 0,87 | 0,82 | 0,78 | 0,70 |
| exp05 26s scratch | 0,87 | 0,83 | 0,77 | 0,71 |

**Val khó hơn test** (mAP val 0,46 so với test 0,54 với cùng model), vì v10 (tối, 66 vật/ảnh) khó hơn v9 (chạng vạng). Điều này khớp với cách chia đã chốt: val gồm cảnh tối nhất để chọn model một cách thận trọng.

## 5. Ở ngưỡng conf thực tế: lỗi kiểu gì, đếm sai bao nhiêu?

**Cách chọn ngưỡng:** mỗi model dùng ngưỡng conf có F1 cao nhất **trên val**, rồi áp lên test:

| Model | B0 v8s | B0 26s | exp02 | exp03 | exp04 | exp05 |
|---|---|---|---|---|---|---|
| conf | 0,065 | 0,070 | 0,257 | 0,373 | 0,391 | 0,309 |

Model zero-shot cho conf rất thấp trên ảnh tô đen ngoài ROI (giống điều đã thấy ở bước gán nhãn sẵn ngày 02/12), nên ngưỡng tối ưu của nó chỉ khoảng 0,07.

### 5a. Sai số đếm theo ảnh

Định nghĩa: Σ|đếm được − thật| / Σ thật, tức sai số tuyệt đối tương đối. "Lệch" là tổng có dấu: dương là đếm dư, âm là đếm thiếu. MAE là sai số tuyệt đối trung bình mỗi ảnh.

| Model | person: sai số | person: lệch | person: MAE/ảnh | motorbike: sai số | motorbike: lệch | motorbike: MAE/ảnh |
|---|---|---|---|---|---|---|
| B0 v8s | 35,2% | −17,1% | 15,0 | 34,8% | −5,7% | 5,0 |
| B0 26s | 48,6% | −39,9% | 20,7 | 32,0% | +20,1% | 4,6 |
| exp02 v8s COCO | 10,8% | **+9,2%** | 4,6 | 14,3% | +5,0% | 2,0 |
| **exp03 26s COCO** | **8,0%** | −5,0% | **3,4** | **13,2%** | −3,2% | **1,9** |
| exp04 v8s scratch | 9,4% | −7,1% | 4,0 | 16,4% | −11,4% | 2,3 |
| exp05 26s scratch | 8,7% | −5,8% | 3,7 | 13,5% | −4,3% | 1,9 |

**Đọc bảng:**
- exp02 có mAP cao nhất nhưng ngưỡng chọn theo F1 thấp (0,257), nên **đếm dư person 9%**: có 1 052 box person thừa trên nền.
- exp03 dùng ngưỡng cao hơn (0,373) và có head NMS-free (mỗi vật chỉ một dự đoán), nên đếm sát hơn.
- **Đây chưa phải sai số đếm qua vạch.** Đây là số vật trong một khung hình. Đếm qua vạch còn có tracking, bỏ phiếu lớp và lọc track ngắn, nên các lỗi lẻ tẻ từng frame sẽ được làm mịn.
- Chọn model và ngưỡng cuối cùng phải làm ở bước I (đếm tay, quét conf × IoU trên val).

### 5b. Loại lỗi (exp02 / exp03)

| Lớp | GT | Đúng | FP nền | FP nhầm lớp | FN bỏ sót | FN nhầm lớp |
|---|---|---|---|---|---|---|
| person | 5 101 | 4 472 / 4 195 | 1 052 / 612 | 48 / 37 | 616 / 885 | 13 / 21 |
| motorbike | 1 718 | 1 383 / 1 331 | 341 / 268 | 79 / 64 | 283 / 338 | 52 / 49 |
| bicycle | 59 | 30 / 25 | 4 / 3 | 5 / 4 | 13 / 15 | **16 / 19** |

- Nhầm person với motorbike ít: khoảng 40–55 lần mỗi chiều, khoảng 3% số xe máy. Quy ước kiểu COCO (người lái có box riêng) không gây nhầm lẫn lớn.
- **Xe đạp hay bị nhận thành xe máy:** 16/59 (exp02), 19/59 (exp03), 33/59 (exp04 scratch), 27/59 (exp05 scratch). Từ nhìn chéo trên cao, hai loại xe hai bánh rất giống nhau, mà xe đạp chỉ có 73 mẫu train.
- Lỗi chủ đạo của person và motorbike là **bỏ sót** và **FP nền**, không phải nhầm lớp.

### 5c. Recall theo kích thước vật

![Recall theo cỡ vật](figures/exp02_05/recall_by_size.png)

| Chiều cao box ở thang 960 | < 32 px | 32–48 | 48–64 | 64–96 | ≥ 96 |
|---|---|---|---|---|---|
| Số person trong test | 633 | 1 525 | 1 153 | 1 421 | 369 |
| person: B0 v8s | 0,13 | 0,35 | 0,69 | 0,88 | 0,94 |
| person: exp02 | **0,64** | **0,83** | **0,93** | **0,97** | **0,98** |
| person: exp03 | 0,47 | 0,77 | 0,89 | 0,94 | 0,96 |
| person: exp04 / exp05 | 0,45 / 0,42 | 0,73 / 0,74 | 0,88 / 0,86 | 0,93 / 0,93 | 0,96 / 0,95 |
| motorbike: exp02 / exp03 | 0,72 / 0,65 | 0,75 / 0,73 | 0,92 / 0,88 | 0,93 / 0,90 | 1,00 / 1,00 |

- **Người nhỏ (dưới 32 px, chiếm 12% số person) là điểm yếu lớn nhất.** Model COCO chưa fine-tune gần như không thấy (5–13%).
- exp02 có recall nhỏ cao hơn exp03, một phần vì ngưỡng của exp02 thấp hơn (đổi lại nhiều FP hơn).
- Hướng cải thiện: imgsz 1280, hoặc SAHI (cắt ảnh), hoặc đặt vạch đếm ở vùng gần camera, nơi người đã đủ lớn. Câu cuối cũng là câu trả lời cho câu hỏi của cô về "vật lúc đầu nhỏ và mờ".

## 6. Quá trình train

![mAP50-95 val theo epoch](figures/exp02_05/val_curves.png)

| Run | Epoch tốt nhất / đã chạy | mAP50-95 val tốt nhất | Thời gian | s/epoch | Ghi chú |
|---|---|---|---|---|---|
| exp02 v8s COCO | 76 / 126 (dừng sớm) | 0,463 | 32 phút | 15,4 | val đạt khoảng 0,44 từ epoch 25, sau đó gần như đi ngang |
| exp03 26s COCO | **38** / 88 (dừng sớm) | **0,474** | 34 phút | 23,0 | đạt 0,43 chỉ sau 10 epoch |
| exp04 v8s scratch | 164 / 200 | 0,383 | 51 phút | 15,3 | còn tăng chậm tới khoảng epoch 165 |
| exp05 26s scratch | 172 / 200 | 0,376 | 75 phút | 22,6 | như trên |

- **Pretrained hội tụ nhanh hơn khoảng 5 lần:** epoch 1 đã đạt 0,16–0,22 mAP50-95, trong khi scratch bằng 0.
- Run COCO bắt đầu **overfit nhẹ** sau khoảng epoch 40–80: loss train còn giảm (box 0,81 → 0,70) nhưng loss val đi ngang (khoảng 1,03), và mAP val dao động quanh đỉnh. `patience: 50` dừng đúng lúc.
- Run scratch gần như bão hòa ở epoch 150–200 (val tăng dưới 0,02). Train thêm có thể nhích lên một chút, nhưng **không thể đuổi kịp COCO** với 480 ảnh.
- Giữa val và test, thứ hạng v8/26 đảo nhau (val: 26s > v8s; test: v8s > 26s). Đây thêm một dấu hiệu là hai kiến trúc tương đương trên dữ liệu này.

## 7. Chi phí tính toán (Kaggle, Tesla T4, imgsz 960)

| | YOLOv8s | YOLO26s |
|---|---|---|
| Tham số | 11,1 M | 10,0 M (−11%) |
| GFLOPs @960 | 64,5 | 51,9 (−20%) |
| Suy luận (ms/ảnh, batch 16, fp16) | 12,6–13,2 | 14,7–16,8 (chậm hơn 17–27%) |
| Hậu xử lý (ms/ảnh) | 2,1–3,2 (có NMS) | 1,6–2,6 (không NMS) |
| Train (s/epoch) | 15,4 | 23,0 (+49%) |

- **Ít FLOPs hơn mà vẫn chậm hơn trên GPU:** các khối attention (C2PSA) và cách tổ chức phép tính của YOLO26 tận dụng GPU kém hơn convolution thuần. FLOPs không phải thước đo tốc độ.
- Train chậm hơn vì YOLO26 train **hai head** (one-to-many và one-to-one) với hai lượt gán nhãn TAL mỗi batch.
- Lợi thế NMS-free của YOLO26 thể hiện ở khâu hậu xử lý, nhanh hơn khoảng 0,5–1,5 ms, và quan trọng hơn là **bỏ được một siêu tham số** (ngưỡng IoU của NMS) khi tinh chỉnh đếm.
- Lưu ý: ms/ảnh của exp02–05 được đo trong lúc GPU còn lại đang train hàng đợi kia (chung CPU), nên chỉ dùng để so tương đối.

## 8. Độ tin cậy của các con số

- Bảng ở mục 2 là số chính thức (`model.val` trên Kaggle). Các mục 3–5 dùng dự đoán chạy lại trên máy local (CPU, fp32, letterbox từng ảnh). Số local thấp hơn Kaggle 0,009–0,020 mAP50-95 ở mọi model, và thứ hạng giữ nguyên. Do đó các mục 3–5 chỉ dùng để so sánh tương đối.
- Mỗi cấu hình chỉ 1 seed. Test có 120 ảnh từ 2 video cùng ngày 07/12. Bicycle chỉ có 59 vật.
- Ngưỡng conf chọn trên val. Val chứa v10, quay liền trước v9 (test), nên ngưỡng có thể hợp với test hơn thực tế một chút (rủi ro đã ghi khi chia tập).

## 9. Ý nghĩa cho các bước tiếp theo và cho báo cáo

- **Model cho bước đếm:**
  - Giữ **hai ứng viên**: exp02 (v8s COCO: mAP và recall vật nhỏ cao nhất, có ngưỡng IoU của NMS để tinh chỉnh) và exp03 (26s COCO: đếm theo ảnh sát nhất, không cần NMS).
  - Chọn bằng **sai số đếm qua vạch** trên đoạn đếm tay (bước I), không chọn bằng mAP.
- **Câu hỏi của cô "thêm hoặc xóa lớp ảnh hưởng thế nào":** dùng số liệu bicycle.
  - 73 mẫu train cho AP50 0,32–0,59, và 27–56% số xe đạp bị nhận thành xe máy.
  - Một thí nghiệm rẻ nên làm: **gộp bicycle vào motorbike thành "xe hai bánh"**, train lại một run COCO (khoảng 30 phút), rồi so mAP và sai số đếm.
- **Câu hỏi "vật nhỏ và mờ":** recall người dưới 32 px chỉ 0,47–0,64, nên đặt vạch đếm ở vùng vật đã lớn. Nếu còn quota, thử imgsz 1280 với exp02.
- **Câu hỏi "lệch phân phối":** model COCO zero-shot tốt ở cảnh thưa ban ngày nhưng sụp ở cảnh tối và đông (mục 4). Vì vậy tập train phải có cảnh tối (v7, v8), và val/test chọn cảnh khó.
- **So sánh kiến trúc (tiêu chí 3):**
  - Trên 480 ảnh cảnh cổng, YOLO26s không hơn YOLOv8s về độ chính xác, và chậm hơn trên T4.
  - Ưu điểm thực tế của nó là hội tụ nhanh và bỏ được NMS.
  - Điểm yếu tiềm năng của head một-đối-một ở cụm đông chưa thấy rõ: recall ở cảnh ≥ 90 vật của exp03 thấp hơn exp02 0,05, một phần do ngưỡng conf khác nhau.

## 10. Confusion matrix ở ngưỡng conf dùng thật (conf = 0.30)

Confusion matrix do `model.val` sinh ra (trong `runs/*/test/`) được tính ở **conf = 0.001**, ngưỡng dùng để tính mAP. Vì vậy cột background có tới hàng chục nghìn FP (ví dụ 11 000 box person thừa ở exp02), không phản ánh lúc dùng thật. Mình vẽ lại bằng `scripts/plot_confusion.py`: cùng lớp `ConfusionMatrix` của ultralytics, ghép box theo IoU > 0.5, dùng dự đoán đã cache.

### Vì sao chọn conf = 0.30 (quét trên val, không nhìn test)

| Model | conf tối ưu F1 trên val | F1 ở 0.30 / F1 tối đa | Lệch đếm person ở 0.30 (val) | Lệch đếm motorbike ở 0.30 (val) |
|---|---|---|---|---|
| exp02 v8s COCO | 0,257 | 99,2% | +3,1% | −7,6% |
| exp03 26s COCO | 0,373 | 98,4% | +0,8% | +4,9% |
| exp04 v8s scratch | 0,391 | 98,8% | −0,1% | −6,9% |
| exp05 26s scratch | 0,309 | 99,7% | −6,1% | −9,4% |
| B0 v8s / B0 26s zero-shot | 0,065 / 0,070 | 73,9% / 79,1% | −75,9% / −79,5% | −78,3% / −74,6% |

- 0.30 nằm giữa dải ngưỡng tối ưu (0,26–0,39) của 4 model fine-tune. Ở đó mỗi model giữ được ≥ 98% F1 tối đa của nó, và độ lệch đếm trên val nhỏ nhất.
- Ngưỡng thấp hơn thì đếm dư nhanh: ở 0.20 dư 10–40%. Ngưỡng cao hơn thì đếm thiếu: ở 0.50 thiếu 18–36%.
- Dùng một ngưỡng chung thì 6 ma trận so sánh trực tiếp được với nhau.
- Model COCO zero-shot cho conf rất thấp trên ảnh tô đen ngoài ROI: ở 0.30 nó bỏ sót khoảng 75% số vật. Vì vậy có thêm hình phụ ở ngưỡng tối ưu của nó (0.07).

![Confusion matrix conf 0.30](figures/exp02_05/confusion_conf030.png)

![Confusion matrix B0 conf 0.07](figures/exp02_05/confusion_b0_conf007.png)

**Cách đọc:** cột là lớp thật, hàng là lớp dự đoán. % chia theo cột: ở cột lớp thật là tỉ lệ vật thật rơi vào từng hàng; ở cột background là tỉ lệ trong tổng số FP. Hàng background là vật bị bỏ sót.

### Số chính trên tập test, conf = 0.30

| | exp02 v8s COCO | exp03 26s COCO | exp04 v8s scratch | exp05 26s scratch | B0 v8s (0.07) | B0 26s (0.07) |
|---|---|---|---|---|---|---|
| person tìm đúng | **86%** | 85% | 83% | 79% | 57% | 45% |
| person bị bỏ sót | 13% | 15% | 17% | 20% | 42% | 53% |
| motorbike tìm đúng | 78% | **80%** | 78% | 75% | 43% | 56% |
| motorbike bị bỏ sót | 20% | 17% | 20% | 23% | 52% | 41% |
| bicycle tìm đúng | **46%** | 39% | 17% | 27% | 47% | 54% |
| **bicycle → motorbike** | 32% | 36% | **61%** | 47% | 24% | 22% |
| person ↔ motorbike (mỗi chiều) | ≤ 2% | ≤ 2% | ≤ 2% | ≤ 2% | 1–3% | 1–2% |
| FP: person / motorbike / bicycle | 903 / 330 / 7 | 861 / **487** / 9 | 925 / 339 / 9 | 786 / 326 / 13 | 1114 / 722 / 125 | 728 / 995 / 209 |

### Nhận xét

1. **Nhầm giữa person và motorbike gần như không có** (≤ 2% mỗi chiều ở mọi model fine-tune). Quy ước kiểu COCO (người lái có box `person` riêng, box xe chỉ bao xe) không làm model rối. Lỗi chính của hai lớp này là **bỏ sót** (hàng background: 13–20%) và **box thừa trên nền** (cột background).
2. **FP chủ yếu là person** (63–73% số FP). Phần lớn là người ở xa hoặc bị che. Trong đó có thể có cả người mà nhãn đã bỏ theo quy tắc (thấy dưới khoảng 1/3, sát mép vùng đen). Cần xem ảnh để tách "FP thật" với "nhãn thiếu"; đó là việc của error analysis bằng hình.
3. **exp03 ở conf 0.30 dư box motorbike** (487 FP, so với 330 của exp02). Ngưỡng tối ưu của nó là 0,37, cao hơn. Đây là ví dụ cụ thể cho thấy mỗi kiến trúc có thang conf khác nhau, nên khi chọn ngưỡng cho bước đếm phải chọn riêng cho từng model.
4. **Xe đạp chủ yếu bị nhận thành xe máy, ít khi bị bỏ sót:** 32–61% sang motorbike, chỉ 20–25% vào background.
   - **Train from scratch làm việc này nặng hơn nhiều** (61% ở exp04): không có hiểu biết sẵn từ COCO, model gần như coi xe đạp là xe máy.
   - Điểm đáng chú ý: **model COCO chưa fine-tune ít nhầm hơn** (22–24%) và tìm đúng xe đạp ngang bằng exp02 (47% so với 46%). Fine-tune trên 73 xe đạp và 5 951 xe máy (tỉ lệ khoảng 1:80) đã kéo bộ phân lớp lệch về phía xe máy.
   - AP bicycle tăng sau fine-tune (0,39 → 0,59) là nhờ **bớt FP** (125–209 box xe đạp thừa còn 7–9), không nhờ tìm thêm xe đạp.
   - Đây là bằng chứng trực tiếp cho câu hỏi của cô về **lệch phân phối nhãn**. Hướng xử lý: gộp thành "xe hai bánh", tăng trọng số hoặc lấy mẫu dư lớp bicycle, hoặc gán thêm nhãn xe đạp.
5. **Fine-tune giảm bỏ sót person từ 42–53% xuống 13–15%**, và giảm bỏ sót motorbike từ 41–52% xuống 17–20%. Đây là con số dễ hiểu nhất cho slide.
