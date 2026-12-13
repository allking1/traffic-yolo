# Báo cáo Kết quả Huấn luyện Mô hình RF-DETR — Dự án Đếm Phương tiện Giao thông HUST (`hust-traffic-cnt1`)

> [!IMPORTANT]
> **Tóm tắt kết quả chính:**
> 1. **Fine-tune trên dữ liệu đa camera V2 ([`finetune-rfdetr.ipynb`](https://colab.research.google.com/drive/1yBbZNsjp6PMr2CkiBXv11qJlStQ06ObF) — `rfdetr_large_704_tight_ds_v2`)** hội tụ nhanh sau **~3 giờ 07 phút** (dừng sớm tại epoch 72, đạt đỉnh **Epoch 57** với `val/ema_mAP_50:95 = 0.6081`, `val/ema_mAP_50 = 0.8570`). Trên tập **Test V2 đóng băng (320 ảnh, 4 miền camera)**, mô hình đạt **`test/mAP_50:95 = 0.5987`**, **`test/mAP_50 = 0.8418`**, **`test/F1 = 0.8067`** và tổng quát hóa **zero-shot OOD** xuất sắc sang góc camera mới `Cam C` (`v13+v14`: `F1@0.50` đạt `1.000` cho `bicycle`, `0.950` cho `motorbike`, `0.958` cho `person`).
> 2. **Cải thiện rõ rệt lớp thiểu số `bicycle`:** Khi đánh giá công bằng trên cùng tập **V1 Benchmark (`v6 + v9`, 120 ảnh)**, mô hình **Fine-tune V2** vượt **Fine-tune V1 Baseline** ở lớp `bicycle` (**`F1 = 0.692` vs `0.643`**, `+0.049`; `Count MAE = 0.19` vs `0.23`/ảnh) trong khi giữ nguyên hiệu năng `motorbike` (`0.826` vs `0.823`) và `person` (`0.878` vs `0.881`).
> 3. **Train From Scratch không dùng Pretrained ([`train-rfdetr-scratch.ipynb`](https://drive.google.com/file/d/1EK3xXLi1D_oqTTsClxWs2w292ZmMxG1i/view) — `rfdetr_large_704_tight_scratch_v1`)** cần thời gian gấp **2.6×** (**~8 giờ 07 phút**, 242 epochs, đạt đỉnh **Epoch 206**) trên `425` ảnh gốc V1 nhưng giảm mạnh chất lượng so với bản Pretrained V1 (`test/mAP_50:95`: **`0.3662` vs `0.6055`**, giảm **`-0.2393`**; `test/mAP_50`: **`0.6436` vs `0.8554`**, giảm **`-0.2118`**; `bicycle F1`: **`0.373` vs `0.643`**, giảm **`-0.270`**).

---

## 1. Tổng quan & Bảng Đối chiếu 3 Thực nghiệm

Cả ba thực nghiệm đều sử dụng kiến trúc **`RFDETRLarge`** (`33.6 M` tham số trong tóm tắt PyTorch Lightning / `33,933,218` tham số nguyên thủy; backbone `dinov2_windowed_small` với `patch_size=16`, `num_windows=2`, `dec_layers=4`, `hidden_dim=256`, `num_queries=300`) ở độ phân giải **`704×704`** (`scale_jitter=True` với scale `[864]`), huấn luyện trên GPU **Tesla T4 (`14.6 GB` VRAM)** với mixed precision `16-mixed`, batch hiệu dụng `16` (`batch_size=4 × grad_accum_steps=4`), `use_ema=True` (`ema_decay=0.993`), `eval_max_dets=500`, `seed=42`.

### 1.1. Bảng tổng hợp cấu hình, thời gian, Validation & Test COCO

| Tiêu chí | Thực nghiệm 1: Fine-tune V2 (`ds_v2`) | Tham chiếu: Fine-tune V1 Baseline (`v2`) | Thực nghiệm 2: From Scratch V1 (`scratch_v1`) |
| :--- | :--- | :--- | :--- |
| **Tên Experiment** | `rfdetr_large_704_tight_ds_v2` | `rfdetr_large_704_tight_v2` | `rfdetr_large_704_tight_scratch_v1` |
| **Nguồn Notebook / Log** | `finetune-rfdetr.ipynb` + Drive logs | Drive logs + tham chiếu trong 2 notebook | `train-rfdetr-scratch.ipynb` + Drive logs |
| **Khởi tạo trọng số** | Pretrained (`rf-detr-large-2026.pth`) | Pretrained (`rf-detr-large-2026.pth`) | **Random Init 100%** (`pretrain_weights=None`, offline) |
| **Bộ dữ liệu** | `hust-traffic-cnt1` **V2** (`1,175` ảnh, 4 miền cam) | `hust-traffic-cnt1` **V1** (`685` ảnh, `Cam A`) | `hust-traffic-cnt1` **V1** (`685` ảnh, `Cam A`) |
| **Lịch LR & Regularization** | `lr=1e-4`, `lr_enc=5e-5`, layer decay `0.8`, `wd=1e-4`, warmup `3.0` | `lr=1e-4`, `lr_enc=5e-5`, layer decay `0.8`, `wd=1e-4`, warmup `3.0` | `lr=lr_enc=2e-4`, layer decay `1.0`, `wd=5e-4`, warmup `10.0` |
| **Thời gian chạy (Tesla T4)** | **3 giờ 07 phút 02 giây** (`11,222.7s`) | — *(không lưu file `.ipynb` gốc)* | **8 giờ 06 phút 44 giây** (`29,204.4s`) |
| **Số Epoch chạy / Best Epoch** | `73` (`0..72`, patience `15`) / **Epoch 57** | `77` (`0..76`, patience `15`) / **Epoch 65** | `242` (`0..241`, patience `35`) / **Epoch 206** |
| **Best Val EMA `mAP@50:95`** | `0.6081` *(trên `valid` V2 — 210 ảnh)* | `0.6164` *(trên `valid` V1 — 140 ảnh)* | `0.4151` *(trên `valid` V1 — 140 ảnh)* |
| **Best Val EMA `mAP@50`** | `0.8570` | `0.8314` | `0.6987` |
| **Best Val EMA `mAP@75` / `mAR`** | `0.6519` / `0.7073` | `0.6657` / `0.7312` | `0.4484` / `0.5284` |
| **Best Val `F1` (`P` / `R`)** | `0.8130` (`0.8414` / `0.7890`) | `0.8233` (`0.8935` / `0.7738`) | `0.6774` (`0.7052` / `0.6886`) |
| **Best Val Loss (`train` / `val`)** | `5.3085` / `4.8318` | `5.5569` / `4.6272` | `6.0802` / `6.6425` |
| **Test COCO `mAP@50:95`** | **`0.5987`** *(Test V2: 320 ảnh)* | **`0.6055`** *(Test V1: 120 ảnh)* | **`0.3662`** *(Test V1: 120 ảnh)* |
| **Test COCO `mAP@50`** | **`0.8418`** *(Test V2: 320 ảnh)* | **`0.8554`** *(Test V1: 120 ảnh)* | **`0.6436`** *(Test V1: 120 ảnh)* |
| **Test COCO `mAP@75` / `mAR`** | `0.6620` / `0.7040` | `0.6564` / — | `0.3550` / `0.5079` |
| **Test COCO `F1` (`P` / `R`)** | `0.8067` (`0.8785` / `0.7558`) | `0.7931` (`—` / `—`) | `0.6373` (`0.8302` / `0.5758`) |
| **Test Loss** | `5.0472` | — | `7.4858` |
| **Ngưỡng `ClassThresholds` tối ưu** | `bike=0.35`, `moto=0.40`, `person=0.45` | `bike=0.30`, `moto=0.40`, `person=0.45` | `bike=0.25`, `moto=0.40`, `person=0.45` |

> [!NOTE]
> **Lưu ý khi đọc chỉ số Test COCO tổng hợp:** `Test V2` gồm **320 ảnh** (`v6, v9, v12, v13, v14`, bổ sung góc rộng mật độ cao `v12` có nhiều vật thể nhỏ và miền OOD `Cam C`), khác về phân bố với `Test V1` (**120 ảnh** chỉ gồm `v6 + v9`). Để đối chiếu ngang hàng hoàn toàn công bằng giữa cả 3 mô hình, hãy sử dụng lát cắt **V1 Benchmark (`v6 + v9`)** ở bảng dưới đây.

### 1.2. Đối chiếu công bằng trên cùng tập V1 Benchmark (`v6 + v9`, 120 ảnh, 6,878 boxes)

| Lớp (Ground Truth) | Fine-tune V2 (`F1@0.5` / `MAE`) | Fine-tune V1 Baseline (`F1@0.5` / `MAE`) | From Scratch V1 (`F1@0.5` / `MAE`) | Chênh lệch V2 vs V1 (`ΔF1`) | Chênh lệch Scratch vs V1 (`ΔF1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`bicycle`** (`59` boxes) | **`0.692` / `0.19`** | `0.643` / `0.23` | `0.373` / `0.40` | **`+0.049`** | `-0.270` |
| **`motorbike`** (`1,718` boxes) | **`0.826` / `1.55`** | `0.823` / `1.57` | `0.740` / `2.17` | **`+0.003`** | `-0.083` |
| **`person`** (`5,101` boxes) | `0.878` / `2.73` | **`0.881` / `2.88`** | `0.772` / `6.83` | `-0.003` *(MAE tốt hơn `-0.15`)* | `-0.109` |

---

## 2. Dữ liệu & Chiến lược Tiền xử lý (`hust-traffic-cnt1` V1 vs V2)

Cả hai notebook đều áp dụng **Video-Disjoint Split** (chống rò rỉ khung hình cùng video giữa `train/valid/test`) và **Tight ROI Crop** (`mask.getbbox() + 16px pad` trên pixel có cường độ `> 8`) để cắt bỏ vùng nền đen cố định từ camera, dịch chuyển tọa độ bounding box và lưu `roi_offset` vào COCO JSON nhằm cộng bù lại tọa độ gốc `1920×1080` khi suy luận (`predict_full_frame`). Kiểm tra toàn vẹn sau xử lý ghi nhận **0 box ngoài biên (OOB)**, **0 rò rỉ video**, và **0 box bị loại (`< 2px`)**.

| Bộ dữ liệu & Split | Tập Video | Ảnh (Gốc → Sau xử lý) | Tổng Boxes | `person` | `motorbike` | `bicycle` | Tỷ lệ Ngày / Đêm | Kích thước trung vị sau crop |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V1 `train`** (`BIKE_OVERSAMPLE=2`) | `v1, v2, v3, v4, v8, v10` | `425 → 486` | `23,203` | `15,970` | `7,085` | `148` | `57.8% / 42.2%` | `1336×768` |
| **V1 `valid`** | `v5, v7` | `140 → 140` | `4,770` | `3,116` | `1,612` | `42` | `14.4% / 85.6%` | `1291×679` |
| **V1 `test`** | `v6, v9` | `120 → 120` | `6,878` | `5,101` | `1,718` | `59` | `20.7% / 79.3%` | `1280×680` |
| **V2 `train`** (`BIKE_OVERSAMPLE=1`) | `v1, v2, v3, v4, v8, v10, v11, v15` | `645 → 645` | `30,565` | `21,489` | `8,387` | **`689`** | `53.6% / 46.4%` | `1344×784` |
| **V2 `valid`** | `v5, v7, v16` | `210 → 210` | `8,678` | `6,122` | `2,400` | `156` | `7.9% / 92.1%` | `1312×824` |
| **V2 `test`** | `v6, v9, v12, v13, v14` | `320 → 320` | `13,157` | `9,330` | `3,717` | `110` | `58.5% / 41.5%` | `1776×808` |

* **Điểm khác biệt dữ liệu V2:** Tổng dữ liệu tăng từ **685 ảnh (10 video, `Cam A`)** lên **1,175 ảnh / 52,400 boxes (16 video, 4 miền camera)**: `Cam A` cổng gần (`v1–v10`), `Cam A-Wide` góc rộng (`v12`), `Cam B` hành lang dọc (`v11, v15, v16`), và `Cam C` cửa hầm góc ngang (`v13, v14` — hoàn toàn OOD). Số lượng box `bicycle` tăng **×5.46** toàn cục (`175 → 955` trên raw) và **×9.4** trên `train` (`689` boxes = `2.25%`), cho phép đặt `BIKE_OVERSAMPLE = 1` để tránh nhân đôi `v11/v15` làm lệch ~45% tập train sang `Cam B`.
* **Hiệu quả Tight ROI Crop trên V2:** Theo phân tích trong notebook V2, cắt ROI động giúp chiều rộng vật thể trung vị tại `704×704` tăng **`23.8px → 30.8px`** và giảm tỷ lệ box nhỏ `<16px` từ **`19.7% → 7.9%`**.

---

## 3. Kết quả chi tiết Thực nghiệm 1: Fine-tune trên Dataset V2 (`finetune-rfdetr.ipynb`)

### 3.1. Quá trình huấn luyện & Hội tụ trên Validation

* **Augmentation (Albumentations):** `HorizontalFlip(p=0.5)`, `RandomBrightnessContrast((-0.35, 0.20), (-0.20, 0.25), p=0.6)`, `RandomGamma(75..140, p=0.4)`, `ColorJitter(p=0.4)`, `RandomShadow(p=0.35)`, `OneOf([GaussNoise, ISONoise, MotionBlur], p=0.35)`, và `Affine(scale=(0.80, 1.25), translate=±5%, rotate=±3°, p=0.40)` mở rộng tỷ lệ để bao phủ biến thiên kích thước từ `Cam A-Wide` (`v12`) tới `Cam C` (`v13/v14`).
* **Diễn biến hội tụ:** Bắt đầu từ epoch 0 (`train/loss = 11.45`, `val/loss = 8.49`, `val/ema_mAP_50:95 = 0.1447`), mô hình vượt mốc `0.4021` ngay tại epoch 3, `0.5519` tại epoch 10, `0.5884` tại epoch 20 và đạt đỉnh **EMA `mAP@50:95 = 0.6081` tại Epoch 57** (`val/ema_mAP_50 = 0.8570`, `val/ema_AP/bicycle = 0.4845`, `val/ema_AP/motorbike = 0.6422`, `val/ema_AP/person = 0.6977`). Early stopping kích hoạt sau 15 epochs không cải thiện (`min_delta = 0.002`) tại **Epoch 72** (`train/loss = 5.2588`, `val/loss = 4.8144`).

### 3.2. Hiệu chỉnh ngưỡng `ClassThresholds` trên `valid` V2 (`210` ảnh: `v5, v7, v16`)

Hàm mục tiêu quét ngưỡng trên `valid` tối ưu đồng thời `F1@0.50` và `Count MAE` (`F1 - 0.15 × norm_MAE`):

| Lớp | Ngưỡng tối ưu (`best_thr`) | Precision | Recall | `F1@0.50` | `Count MAE` (xe/ảnh) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`bicycle`** | **`0.35`** | `0.705` | `0.660` | `0.682` | `0.30` |
| **`motorbike`** | **`0.40`** | `0.872` | `0.840` | `0.856` | `1.04` |
| **`person`** | **`0.45`** | `0.927` | `0.900` | `0.913` | `1.61` |

### 3.3. Đánh giá đa miền trên `test` V2 (`320` ảnh) & `valid/v16` (`70` ảnh)

**Chỉ số COCO tổng hợp trên `test` V2 (320 ảnh):**
`mAP@50:95 = 0.5987` | `mAP@50 = 0.8418` | `mAP@75 = 0.6620` | `mAR = 0.7040` | `F1 = 0.8067` | `Precision = 0.8785` | `Recall = 0.7558` | `test/loss = 5.0472`.

**Bảng phân rã theo từng miền camera:**

| Lát cắt miền (Số ảnh) | Lớp | Thr | Prec | Recall | `F1@0.50` | GT | Pred | Count MAE/ảnh |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TEST TỔNG HỢP V2** (`320 ảnh`: `v6,v9,v12,v13,v14`) | `bicycle` | `0.35` | `0.829` | `0.573` | **`0.677`** | `110` | `76` | `0.14` |
| | `motorbike` | `0.40` | `0.875` | `0.808` | **`0.840`** | `3,717` | `3,433` | `1.59` |
| | `person` | `0.45` | `0.910` | `0.881` | **`0.895`** | `9,330` | `9,025` | `1.75` |
| **V1 BENCHMARK** (`v6 + v9`, `120 ảnh`) | `bicycle` | `0.35` | `0.771` | `0.627` | **`0.692`** | `59` | `48` | `0.19` |
| | `motorbike` | `0.40` | `0.839` | `0.813` | **`0.826`** | `1,718` | `1,666` | `1.55` |
| | `person` | `0.45` | `0.895` | `0.862` | **`0.878`** | `5,101` | `4,911` | `2.73` |
| **Cam A — Ngày nắng bóng cây** (`v6`, `50 ảnh`) | `bicycle` | `0.35` | `0.667` | `0.750` | `0.706` | `8` | `9` | `0.06` |
| | `motorbike` | `0.40` | `0.866` | `0.829` | `0.847` | `351` | `336` | `0.94` |
| | `person` | `0.45` | `0.910` | `0.911` | `0.910` | `1,063` | `1,064` | `1.42` |
| **Cam A — Ban đêm đông** (`v9`, `70 ảnh`) | `bicycle` | `0.35` | `0.795` | `0.608` | `0.689` | `51` | `39` | `0.29` |
| | `motorbike` | `0.40` | `0.832` | `0.809` | `0.820` | `1,367` | `1,330` | `1.99` |
| | `person` | `0.45` | `0.891` | `0.849` | `0.869` | `4,038` | `3,847` | `3.67` |
| **Cam A-Wide — Góc rộng / Vật thể nhỏ** (`v12`, `100 ảnh`) | `bicycle` | `0.35` | **`0.917`** | **`0.468`** | `0.620` | `47` | `24` | `0.23` |
| | `motorbike` | `0.40` | `0.908` | `0.792` | `0.846` | `1,873` | `1,634` | `3.09` |
| | `person` | `0.45` | `0.920` | `0.893` | `0.907` | `3,464` | `3,364` | `1.94` |
| **Cam C OOD — Cửa hầm góc ngang** (`v13 + v14`, `100 ảnh`) | `bicycle` | `0.35` | `1.000` | `1.000` | **`1.000`** | `4` | `4` | `0.00` |
| | `motorbike` | `0.40` | `0.925` | `0.976` | **`0.950`** | `126` | `133` | `0.13` |
| | `person` | `0.45` | `0.968` | `0.949` | **`0.958`** | `765` | `750` | `0.37` |
| **Valid Cam B — Hành lang đêm** (`v16`, `70 ảnh`) | `bicycle` | `0.35` | `0.696` | `0.702` | `0.699` | `114` | `115` | `0.61` |
| | `motorbike` | `0.40` | `0.869` | `0.869` | `0.869` | `788` | `788` | `1.06` |
| | `person` | `0.45` | `0.946` | `0.910` | `0.928` | `3,006` | `2,893` | `2.19` |

**Tóm tắt nhanh theo từng video:**

| Video (Split) | Số ảnh | Tổng Boxes | `bicycle` F1 (MAE) | `motorbike` F1 (MAE) | `person` F1 (MAE) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v6` `[test]` | `50` | `1,422` | `0.706 (0.06)` | `0.847 (0.94)` | `0.910 (1.42)` |
| `v9` `[test]` | `70` | `5,456` | `0.689 (0.29)` | `0.820 (1.99)` | `0.869 (3.67)` |
| `v12` `[test]` | `100` | `5,384` | `0.620 (0.23)` | `0.846 (3.09)` | `0.907 (1.94)` |
| `v13` `[test]` | `30` | `320` | `1.000 (0.00)` | `0.968 (0.10)` | `0.953 (0.43)` |
| `v14` `[test]` | `70` | `575` | `1.000 (0.00)` | `0.939 (0.14)` | `0.961 (0.34)` |
| `v16` `[valid]` | `70` | `3,908` | `0.699 (0.61)` | `0.869 (1.06)` | `0.928 (2.19)` |

---

## 4. Kết quả chi tiết Thực nghiệm 2: Train From Scratch trên Dataset V1 (`train-rfdetr-scratch.ipynb`)

### 4.1. Xác nhận 0% Pretrained Weights & Diễn biến huấn luyện

* **Kiểm chứng khởi tạo ngẫu nhiên:** Đặt `pretrain_weights=None`, `patch_size=16`, khóa `HF_HUB_OFFLINE=1` và `TRANSFORMERS_OFFLINE=1`; log cảnh báo `PretrainWeightsCompatibilityWarning` & `"not loading DINOv2 backbone weights"` xác nhận toàn bộ `33,933,218` tham số được khởi tạo ngẫu nhiên (`mean=-0.00022, std=0.01949`).
* **Diễn biến hội tụ:** Tại epoch 0, `train/loss = 16.7232`, `val/loss = 15.5144`, `val/ema_mAP_50:95 = 0.00001`. Sau pha `warmup_epochs=10.0`, điểm EMA hợp lệ đầu tiên sau `skip_best_epochs=15` là `0.1298` (epoch 15), tăng chậm lên `0.2003` (epoch 31), `0.3018` (epoch 69), `0.3439` (epoch 100), `0.4017` (epoch 174), và chạm trần **EMA `mAP@50:95 = 0.4151` tại Epoch 206** (`val/ema_mAP_50 = 0.6987`, `val/ema_AP/bicycle = 0.2618`, `val/ema_AP/motorbike = 0.4991`, `val/ema_AP/person = 0.4843`). Early stopping (`patience=35`) dừng ở **Epoch 241** (`train/loss = 5.8285`, `val/loss = 6.6287`).

### 4.2. Hiệu chỉnh ngưỡng trên `valid` V1 (`140` ảnh) & Đánh giá trên `test` V1 (`120` ảnh)

* **Ngưỡng tối ưu trên `valid` V1 (quét `0.05..0.75`):**
  * `bicycle`: `best_thr = 0.25` | `F1 = 0.441` (`P=0.577, R=0.357`) | `Count MAE = 0.24/ảnh`
  * `motorbike`: `best_thr = 0.40` | `F1 = 0.807` (`P=0.845, R=0.772`) | `Count MAE = 1.49/ảnh`
  * `person`: `best_thr = 0.45` | `F1 = 0.820` (`P=0.854, R=0.789`) | `Count MAE = 2.53/ảnh`
* **COCO Test V1 (`120` ảnh):** `mAP@50:95 = 0.3662` | `mAP@50 = 0.6436` | `mAP@75 = 0.3550` | `mAR = 0.5079` | `F1 = 0.6373` | `Precision = 0.8302` | `Recall = 0.5758` | `test/loss = 7.4858`.

| Lát cắt Test V1 | Lớp | Thr | Prec | Recall | `F1@0.50` | GT | Pred | Count MAE/ảnh |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TEST TỔNG HỢP** (`120 ảnh`) | `bicycle` | `0.25` | `0.442` | `0.322` | `0.373` | `59` | `43` | `0.40` |
| | `motorbike` | `0.40` | `0.771` | `0.712` | `0.740` | `1,718` | `1,586` | `2.17` |
| | `person` | `0.45` | `0.832` | `0.720` | `0.772` | `5,101` | `4,415` | `6.83` |
| **Ngày nắng bóng cây** (`v6` — `50 ảnh`) | `bicycle` | `0.25` | `0.333` | `0.125` | **`0.182`** | `8` | `3` | `0.14` |
| | `motorbike` | `0.40` | `0.701` | `0.655` | `0.677` | `351` | `328` | `1.54` |
| | `person` | `0.45` | `0.771` | `0.782` | `0.776` | `1,063` | `1,078` | `2.30` |
| **Ban đêm đông** (`v9` — `70 ảnh`) | `bicycle` | `0.25` | `0.450` | `0.353` | `0.396` | `51` | `40` | `0.59` |
| | `motorbike` | `0.40` | `0.789` | `0.726` | `0.757` | `1,367` | `1,258` | `2.61` |
| | `person` | `0.45` | `0.852` | `0.704` | `0.771` | `4,038` | `3,337` | `10.07` |

* **Chênh lệch tuyệt đối so với Pretrained Baseline V1:** `test/mAP_50:95` giảm **`-0.2393`**, `test/mAP_50` giảm **`-0.2118`**, `test/mAP_75` giảm **`-0.3014`**, `test/F1` giảm **`-0.1558`**. Ở mức từng lớp, `bicycle` chịu thiệt hại nặng nề nhất (**`-0.270`** F1, đặc biệt ở `v6` ban ngày bóng cây chỉ đạt `F1=0.182`), còn `person` ban đêm đông (`v9`) hụt mạnh về số lượng (`Pred = 3,337` vs `GT = 4,038`, `Count MAE = 10.07/ảnh`).

---

## 5. Tham chiếu Baseline Pretrained V1 (`rfdetr_large_704_tight_v2`)

Từ nhật ký thực nghiệm lưu trên Google Drive (`metrics.csv`, `training_config.json`, `best_thresholds.json`) và số liệu đối chiếu ghi nhận trong cả hai notebook:

* **Quá trình huấn luyện:** Khởi tạo từ `rf-detr-large-2026.pth` trên dữ liệu V1 (`486` ảnh train sau oversample `2×` `bicycle`), chạy `77` epochs (`0..76`) và đạt đỉnh tại **Epoch 65** với `val/ema_mAP_50:95 = 0.6164`, `val/ema_mAP_50 = 0.8314`, `val/ema_mAP_75 = 0.6657`, `val/ema_mAR = 0.7312`, `val/F1 = 0.8233`, `val/precision = 0.8935`, `val/recall = 0.7738`, `val/loss = 4.6272`; `val/ema_AP` từng lớp đạt `bicycle = 0.5136`, `motorbike = 0.6602`, `person = 0.6754`.
* **Test V1 (`120 ảnh` `v6+v9`):** `mAP@50:95 = 0.6055`, `mAP@50 = 0.8554`, `mAP@75 = 0.6564`, `F1 = 0.7931`; ngưỡng `ClassThresholds` (`0.30` / `0.40` / `0.45`) cho `F1@0.50 / MAE` lần lượt là `bicycle = 0.643 / 0.23`, `motorbike = 0.823 / 1.57`, `person = 0.881 / 2.88`.

---

## 6. Biểu đồ Trực quan & Hình ảnh Kiểm chứng từ Notebook

### 6.1. Đường cong Loss và Validation EMA mAP theo Epoch

![Đường cong huấn luyện và hội tụ Validation EMA mAP](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/17b97d3c-eea8-4bbf-ba4d-a44ed22ea5c0/chart_training_curves.png)

### 6.2. Validation EMA AP theo từng lớp (`bicycle`, `motorbike`, `person`)

![Validation EMA AP theo từng lớp qua các epoch](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/17b97d3c-eea8-4bbf-ba4d-a44ed22ea5c0/chart_per_class_ap.png)

### 6.3. So sánh V1 Benchmark & Phân rã đa miền của Fine-tune V2

![So sánh V1 Benchmark và hiệu năng đa miền của mô hình V2](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/17b97d3c-eea8-4bbf-ba4d-a44ed22ea5c0/chart_benchmark_domains.png)

### 6.4. Hình ảnh kiểm chứng trích xuất trực tiếp từ hai Notebook

> [!NOTE]
> Đầu ra trực quan hóa suy luận ở Cell 12 của [`finetune-rfdetr.ipynb`](https://colab.research.google.com/drive/1yBbZNsjp6PMr2CkiBXv11qJlStQ06ObF) được Colab lưu dưới trạng thái thu gọn (`"Output hidden; open in https://colab.research.google.com to view."`) nên không chứa ảnh nhúng trong file `.ipynb`. Ba hình ảnh nhúng đầy đủ từ hai notebook được trình bày trong carousel dưới đây.

````carousel
![Kiểm tra Tight ROI Crop và Ground Truth trên cả 4 miền camera V2 (finetune-rfdetr.ipynb, Cell 4)](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/17b97d3c-eea8-4bbf-ba4d-a44ed22ea5c0/roi_crop_v2.png)
<!-- slide -->
![Kiểm tra Tight ROI Crop và Ground Truth trên dữ liệu V1 (train-rfdetr-scratch.ipynb, Cell 4)](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/17b97d3c-eea8-4bbf-ba4d-a44ed22ea5c0/roi_crop_v1.png)
<!-- slide -->
![Minh họa suy luận full-frame 1920x1080 của mô hình From Scratch trên 4 ảnh v6 và v9 (train-rfdetr-scratch.ipynb, Cell 12)](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/17b97d3c-eea8-4bbf-ba4d-a44ed22ea5c0/scratch_inference_vis.png)
````

---

## 7. Phân tích Kỹ thuật, Điểm nghẽn & Khuyến nghị Bước tiếp theo

1. **Giá trị quyết định của Pretrained Backbone (`DINOv2 + COCO`):** Với quy mô dữ liệu vừa (`425–645` ảnh), kiến trúc ViT + DETR không có inductive bias cục bộ như CNN nên khi train từ đầu (`From Scratch`) cần hơn `200` epochs (`~8.1 giờ`), đồng thời `val/loss` chững lại ở `6.64` trong khi `train/loss` tiếp tục giảm xuống `5.83` (dấu hiệu thiếu tổng quát hóa ở nhánh đặc trưng thị giác cơ bản). Ngược lại, fine-tune từ checkpoint pretrained hội tụ chỉ trong `57–65` epochs (`~3.1 giờ`) và đạt `mAP@50:95` cao hơn **`+0.239`** trên cùng tập test V1.
2. **Hiệu quả mở rộng dữ liệu đa miền V2:** Mô hình `rfdetr_large_704_tight_ds_v2` không chỉ cải thiện `+0.049` F1 cho `bicycle` trên V1 Benchmark mà còn chứng minh khả năng tổng quát hóa **zero-shot OOD** cực tốt trên `Cam C` (`v13+v14` cửa hầm chưa từng thấy: `F1@0.50` từ `0.950` đến `1.000`, `Count MAE <= 0.37`/ảnh) và duy trì ổn định trên `Cam B` ban đêm (`v16`: `bike=0.699`, `moto=0.869`, `person=0.928`).
3. **Hai điểm nghẽn chính cần xử lý tiếp:**
   * **Vật thể nhỏ ở góc rộng `Cam A-Wide (v12)`:** Dù Precision cho `bicycle` đạt tới **`0.917`**, Recall chỉ đạt **`0.468`** (`24/47` xe được phát hiện, `F1=0.620`), và `motorbike` cũng bị đếm thiếu (`Recall = 0.792`, `1,634/1,873`, `Count MAE = 3.09`/ảnh) do mật độ khung hình tới `114` đối tượng và kích thước box nhỏ hơn khi nén về `704×704`.
   * **Đếm thiếu trong cảnh đêm cực đông (`Cam A v9`):** `person` có `Recall = 0.849` (`3,847/4,038` boxes), dẫn tới `Count MAE = 3.67` người/ảnh do che khuất dày đặc và thiếu sáng.
4. **Đề xuất hành động cụ thể:**
   * **Thử nghiệm suy luận độ phân giải cao hoặc cắt lát (SAHI / tiled ROI) riêng cho `Cam A-Wide (v12)`**, hoặc fine-tune thêm ở `resolution = 896` / `960` với `GRADIENT_CHECKPOINTING = True` trên Colab L4/A100 để khôi phục Recall cho `bicycle` nhỏ.
   * **Chạy Active Learning (`RUN_MINE_BICYCLES = True` ở Cell 13):** Lọc thêm các frame khó chứa `bicycle` (`conf 0.15..0.60`) từ video thô góc rộng `Cam A-Wide` và `Cam A` ban đêm để bổ sung vào bộ V3.
   * **Hiệu chỉnh ngưỡng riêng theo camera (`per-camera ClassThresholds`):** Hạ nhẹ ngưỡng `bicycle` (ví dụ `0.25–0.30`) và `motorbike` (`0.35`) riêng khi triển khai trên camera góc rộng `Cam A-Wide` do Precision hiện đang dư thừa (`0.917` và `0.908`), giúp cân bằng lại Recall và giảm `Count MAE`.
   * **Xuất mô hình triển khai:** Bật `RUN_EXPORT = True` ở Cell 13 của `finetune-rfdetr.ipynb` để xuất `checkpoint_best_total.pth` của `rfdetr_large_704_tight_ds_v2` sang `ONNX` / `TensorRT` phục vụ pipeline đếm thời gian thực.
