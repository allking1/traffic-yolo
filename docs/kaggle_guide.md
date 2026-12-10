# Hướng dẫn train trên Kaggle (từng bước)

- **Lần 2 (12/12/2026), đang dùng:** exp06 và exp07 trên `gate_v2`, chạy nền bằng **Save & Run All (Commit)**. Xem mục 1–8.
- **Lần 1 (08/12/2026):** exp02–exp05 trên `gate_v1`. Phần riêng của lần đó nằm ở Phụ lục A.

> Tên nút trên giao diện Kaggle có thể hơi khác so với ghi ở đây (Kaggle hay đổi giao diện), nhưng vị trí và ý nghĩa thì giống.

---

## 0. Tổng quan lần 2: sẽ xảy ra những gì

```
Máy bạn: D:\traffic-yolo\work\datasets\gate_v2.zip   (bản giống hệt: G:\My Drive\DL-traffic\datasets\gate_v2.zip)
   │  (1) upload một lần thành Dataset Private "gate-v2"
   ▼
Kaggle Notebook (GPU T4 x2, Internet On)  →  Save Version → Save & Run All (Commit), chạy nền
   ô 1: EXPS = 'exp06,exp07', RUN_SMOKE = False
   ô 2: git clone repo + pip install        (code lấy từ GitHub, luôn là bản mới nhất)
   ô 3: python scripts/kaggle_run.py --mode train --exps exp06,exp07
          ├─ kiểm tra GPU / dataset gate_v2 / Internet
          ├─ chuẩn bị dataset: data.yaml (exp06) và data_ctrl480.yaml (exp07)
          ├─ GPU 0: exp06 (700 ảnh train)   ┐ chạy song song, khoảng 1 giờ
          │  GPU 1: exp07 (480 ảnh train)   ┘
          ├─ mỗi run tự đánh giá best.pt trên test gộp (320 ảnh), in bảng tóm tắt
          └─ nén thành DL-traffic_kaggle_output.zip
   │  (2) tải zip ở tab Output
   ▼
Máy bạn: giải nén vào D:\traffic-yolo\DL-traffic-kaggle-output-exp06_07\  →  Claude chấm theo cảnh ở máy local
```

**Hai run và câu hỏi của chúng:**

| Run | Train | Val (chọn epoch) | Ý nghĩa |
|---|---|---|---|
| exp06 | 700 ảnh = 480 ảnh cổng của exp02 + 220 ảnh lối giữ xe (v11, v15) | 155 ảnh = val cũ + v16 | exp06 so với exp02: thêm dữ liệu cảnh mới có giúp tổng quát hóa không |
| exp07 | 480 ảnh = 260 ảnh cổng (ngẫu nhiên, seed 0, chia theo tỉ lệ từng video) + đúng 220 ảnh lối giữ xe đó | giống exp06 | exp07 so với exp02: tác dụng của *đa dạng* (cùng số ảnh); exp07 so với exp06: tác dụng của *số lượng* |

- Khối `train` của exp06 và exp07 giống hệt exp02: YOLOv8s COCO, 200 epoch, patience 50, imgsz 960, batch 16, AdamW, seed 0. Test tự động kiểm tra điều này.
- **Không cần smoke test lần này.** Pipeline đã chạy trên Kaggle ở lần 1. Code mới đã chạy thử trọn vẹn trên máy local (giả lập Kaggle, từ chính file `gate_v2.zip`). Nếu có lỗi, log báo ngay trong vài phút đầu (mục 6).
- Tập test (v12 cổng góc cao, v13 + v14 tầng hầm, v6 + v9 cổng) **không tham gia** chọn epoch hay chọn tham số. Ngày mai Claude chấm riêng từng cảnh ở máy local.

---

## 1. Tạo Dataset `gate-v2` (một lần)

File cần upload: **`D:\traffic-yolo\work\datasets\gate_v2.zip`**, 193 MB (bản giống hệt nằm ở `G:\My Drive\DL-traffic\datasets\gate_v2.zip`). md5 `8bf73345b7464eac490d23c8422da7c1`.

1. Trên Kaggle: menu trái *Datasets* → **New Dataset** (hoặc nút *Create* → *New Dataset*).
2. Kéo thả `gate_v2.zip` vào khung upload. **Không giải nén trước**: Kaggle tự giải nén.
3. *Title*: **`gate-v2`**.
4. *Visibility*: **Private**. Bắt buộc, vì ảnh có mặt học sinh.
5. Bấm **Create**, đợi Kaggle xử lý xong (khoảng 1–3 phút).
6. **Kiểm tra:** trang dataset → tab *Data*. Phải thấy thư mục `gate_v2/`, bên trong có:
   - `data.yaml`, `data_ctrl480.yaml`, `train_ctrl480.txt` (bắt buộc cho exp07);
   - `data_test_gate.yaml`, `data_test_gatehigh.yaml`, `data_test_basement.yaml` và 3 file `test_*.txt` (dùng ngày mai);
   - `images/` (`train`, `val`, `test`), `labels/`, `manifest.csv`, `stats.md`.

   Nếu chỉ thấy một file `gate_v2.zip` chưa giải nén: xóa dataset và tạo lại.

---

## 2. Chuẩn bị notebook

Dùng lại notebook của lần 1 là nhanh nhất, vì GPU và Internet đã được bật sẵn.

### Cách A (khuyên dùng): sửa 2 ô trong notebook cũ

1. Mở notebook lần 1 → **Edit**.
2. Thay **ô 1** bằng nội dung dưới đây (copy nguyên văn, chỉ có ký tự ASCII):

   ```python
   # Experiments to run: configs/experiments/<name>.yaml, comma separated
   EXPS = 'exp06,exp07'
   # False = full training (use with Save Version > Save & Run All (Commit))
   # True  = smoke test only (about 10 min), prints s/epoch and a time estimate
   RUN_SMOKE = False
   ```

3. **Ô 2 giữ nguyên.**
4. Thay **ô 3** bằng:

   ```python
   MODE = 'smoke' if RUN_SMOKE else 'train'
   print('MODE =', MODE, '| EXPS =', EXPS)
   !python -X utf8 scripts/kaggle_run.py --mode {MODE} --exps {EXPS}
   ```

### Cách B: import notebook mới

1. Lấy file `D:\traffic-yolo\notebooks\kaggle_train.ipynb` (chạy `git pull` trước), hoặc mở <https://raw.githubusercontent.com/allking1/traffic-yolo/main/notebooks/kaggle_train.ipynb> rồi Ctrl+S, lưu với đuôi `.ipynb`.
2. Trong notebook (cũ hoặc mới tạo bằng *Create → New Notebook*): **File → Import Notebook** → chọn file → *Import*.
3. Kiểm tra notebook có đúng **3 ô code**, nội dung như mục 3 bên dưới.

---

## 3. Nội dung 3 ô code (để đối chiếu hoặc gõ tay)

**Ô 1**
```python
# Experiments to run: configs/experiments/<name>.yaml, comma separated
EXPS = 'exp06,exp07'
# False = full training (use with Save Version > Save & Run All (Commit))
# True  = smoke test only (about 10 min), prints s/epoch and a time estimate
RUN_SMOKE = False
```

**Ô 2**
```python
import os
REPO = '/tmp/traffic-yolo'
if not os.path.isdir(REPO):
    !git clone -q https://github.com/allking1/traffic-yolo.git {REPO}
%cd {REPO}
!git pull -q --ff-only
!git log -1 --format='Code: %h %s (%cd)' --date=short
!pip install -q -r requirements.txt
```

**Ô 3**
```python
MODE = 'smoke' if RUN_SMOKE else 'train'
print('MODE =', MODE, '| EXPS =', EXPS)
!python -X utf8 scripts/kaggle_run.py --mode {MODE} --exps {EXPS}
```

---

## 4. Cấu hình phiên (cột phải của notebook)

1. **Input**:
   - **+ Add Input** → tab *Your Work* hoặc *Datasets* → tìm **gate-v2** → bấm **+**.
   - `gate-v1` để lại hay gỡ đều được. Script chỉ tìm `gate_v2/`.
   - Nếu Input còn output của version notebook lần 1: nên gỡ cho gọn. Để lại cũng không sao, vì script chỉ nối tiếp run của exp06 và exp07.
2. **Session options**:
   - *Accelerator*: **GPU T4 x2**. Mỗi run được một GPU riêng, chạy song song. Nếu chỉ có 1 GPU, hai run chạy lần lượt và lâu gấp đôi.
   - *Internet*: **On**.
3. Bản Commit dùng đúng Input và Session options đang chọn ở đây.

---

## 5. Chạy: Save & Run All (Commit)

1. Kiểm tra lại ô 1: `EXPS = 'exp06,exp07'` và **`RUN_SMOKE = False`**. Bản Commit chạy **đúng nội dung đã lưu**.
2. Góc phải trên: bấm **Save Version**.
3. Trong hộp thoại:
   - *Version name*: ví dụ `exp06-07 gate_v2` (tùy chọn).
   - *Version type*: chọn **Save & Run All (Commit)**. Không chọn *Quick Save*: bản đó chỉ lưu notebook, không chạy.
   - *Advanced settings* (nếu có): giữ mặc định, tức là lưu output (*Always save output*).
   - Bấm **Save**.
4. Kaggle tạo một phiên chạy nền mới, chạy lại 3 ô từ đầu trên máy GPU. Bạn **đóng trình duyệt được**. Phiên chạy nền vẫn trừ quota GPU, khoảng 1 giờ.

**Không cần bấm Run All trong phiên tương tác trước.** Bấm Run All rồi mới Commit thì phải chạy 2 lần, tốn gấp đôi quota.

---

## 6. Theo dõi khi đang chạy

Mở trang notebook → mục *Versions* (hoặc số version cạnh tên notebook) → bấm version đang chạy → tab **Logs**.

**Trong 3–5 phút đầu, phải thấy:**
```
MODE = train | EXPS = exp06,exp07
Config: exp06, exp07
== 1. Kiem tra moi truong
  GPU: 2 ['Tesla T4', 'Tesla T4']
  Dataset gate_v2: ['/kaggle/input/.../gate_v2']
  Internet: OK
== 2. Noi tiep tu version truoc (neu co)
  Không có run cũ (của các config này) trong Input.
== 3. Train 2 config
  gate_v2/data.yaml
  train: 700 ảnh (images/train)
  val: 155 ảnh (images/val)
  test: 320 ảnh (images/test)
  gate_v2/data_ctrl480.yaml
  train: 480 ảnh (train_ctrl480.txt)
  ...
Hàng đợi device 0: exp06  -> log ...
Hàng đợi device 1: exp07  -> log ...
```

- Đến đây là mọi phần mới (dataset, danh sách ảnh của exp07, chia GPU) đã chạy thông.
- Nếu thay vào đó là dòng `[LỖI] ...`: phiên dừng ngay, gần như không tốn quota. Xem mục 9.

**Sau đó, cứ 5 phút log in phần cuối của từng hàng đợi:**
```
----- 14:05:12 (đã chạy 35 phút) -----
[device 0] đang chạy
    ...  95/200  ...
[device 1] đang chạy
```

- Mỗi run xong sẽ in dòng `[test] best.pt: mAP50=... mAP50-95=...`. Đây là test gộp cả 3 cảnh, chỉ để kiểm tra nhanh, không phải số cho báo cáo.
- Cuối log có khối `== 4. Tom tat`, mỗi run một dòng (số epoch, số phút, epoch tốt nhất), rồi dòng `XONG.`

**Thời gian dự kiến:**
- exp02 lần 1: 32 phút, 15,4 s/epoch, dừng sớm nhờ patience.
- exp06 nhiều ảnh hơn (700 so với 480): khoảng 45–60 phút.
- exp07: khoảng 35–45 phút.
- Cả phiên: khoảng 1 giờ, thừa nhiều so với giới hạn 12 giờ.

---

## 7. Lấy kết quả về máy

1. Khi version báo **Complete**: mở version → tab **Output**.
2. Tải **`DL-traffic_kaggle_output.zip`**.
3. Giải nén vào thư mục **mới** `D:\traffic-yolo\DL-traffic-kaggle-output-exp06_07\`. Kết quả sẽ có dạng `D:\traffic-yolo\DL-traffic-kaggle-output-exp06_07\DL-traffic\runs\exp06_y8s_960_gatev2_coco\...`.
   - **Không** giải nén đè vào `DL-traffic-kaggle-output\` của lần 1, vì `logs_kaggle/queue0_device0.log` trùng tên và sẽ ghi đè log của exp02–05.
   - Thư mục này đã nằm trong `.gitignore`.
4. Báo Claude.

Trong zip có:
- `runs/exp06_y8s_960_gatev2_coco/` và `runs/exp07_y8s_960_gatev2ctrl480_coco/`: `weights/best.pt`, `results.csv`, `run_meta.json` (mã commit, config, thời gian), `test_metrics.json` (test gộp);
- `logs_kaggle/`: log đầy đủ của 2 hàng đợi.

---

## 8. Ngày mai Claude làm gì với kết quả (để biết trước)

- Chấm exp02, exp06, exp07 và B0 trên từng tập test theo cảnh: `test_gatehigh` (v12, lệch gần), `test_basement` (v13 + v14, lệch xa), `test_gate` (v6 + v9, kiểm tra không quên cảnh cổng). Kèm bootstrap CI theo cặp.
- Chọn conf theo F1 trên **val**, không bao giờ trên test.
- Zero-shot exp02 trên từng video mới (câu hỏi 1).

---

## 9. Lỗi thường gặp

| Thông báo | Nguyên nhân | Cách xử lý |
|---|---|---|
| `[LỖI] Cần đúng 1 thư mục gate_v2/` | Chưa thêm dataset gate-v2, hoặc dataset chưa giải nén | Mục 1 bước 6 và mục 4 bước 1, rồi Save Version lại |
| `Thấy 2 bản gate_v2` | Thêm dataset 2 lần | Gỡ bớt một input |
| `[LỖI] Dataset gate_v2 không có data_ctrl480.yaml` | Upload nhầm bản zip cũ (dựng trước 11/12) | Upload lại `gate_v2.zip` (md5 ở mục 1) thành một version mới của dataset |
| `[LỖI] Không thấy config .../exp06.yaml` | Code trên GitHub chưa có commit mới, hoặc gõ sai `EXPS` | Kiểm tra dòng `Code: <mã commit> ...` ở ô 2 có ngày 11/12 hoặc mới hơn; kiểm tra ô 1 |
| `[LỖI] Không có GPU` | Chưa chọn Accelerator | Session options → Accelerator → GPU T4 x2 |
| `[CHÚ Ý] Chỉ có 1 GPU` | Chọn "GPU T4" hoặc P100 | Vẫn chạy được (lần lượt, lâu gấp đôi) |
| `[LỖI] Không có Internet` hoặc `git clone` lỗi | Internet Off | Session options → Internet On |
| `CUDA out of memory` ở epoch đầu | Batch 16 ở 960 vượt bộ nhớ (ít khả năng trên T4 16 GB) | ultralytics tự giảm batch, thử lại tối đa 3 lần; nếu vẫn lỗi thì báo Claude |
| Log dừng ở `exp0x.yaml kết thúc, mã thoát 1` | Một run lỗi | Mở `logs_kaggle/queue*.log` trong Output, gửi Claude đoạn trước dòng đó |
| Bản Commit không train mà chỉ chạy smoke | `RUN_SMOKE = True` khi Save Version | Sửa ô 1, Save Version lại |
| Version bị dừng giữa chừng | Hết quota, lỗi máy | Phụ lục B (nối tiếp, không train lại từ đầu) |

---

## Phụ lục A. Lần 1 (08/12): exp02–exp05 trên gate_v1

- **Dataset:** `gate-v1` (`gate_v1.zip`, 97 MB, md5 `271b7576613fdf7ca5cac15856889da9`).
- **Ô 1:** `EXPS = 'exp02,exp03,exp04,exp05'`.
  - `--exps` mặc định cũng là bộ này.
  - Với bộ này, script chia GPU 0 = exp02 → exp04 (YOLOv8s), GPU 1 = exp03 → exp05 (YOLO26s). Sau khi train, script chạy thêm Baseline 0 (COCO chưa fine-tune) và bảng tổng hợp `exports/tables/gate_v1_test.md`.
- **Smoke test** (`RUN_SMOKE = True`, bấm *Run All* trong phiên tương tác, khoảng 10–15 phút):
  - chạy 2 config đại diện là exp03 (YOLO26s COCO) và exp04 (YOLOv8s scratch);
  - in khối `KET QUA SMOKE`, gồm s/epoch và ước tính tổng giờ so với giới hạn 12 giờ.
- **Kết quả lần 1:** `docs/exp02_05_results.md`. Output ở `D:\traffic-yolo\DL-traffic-kaggle-output\`.

**Lỗi `(kh ... _IncompleteInputError` ở lần chạy đầu tiên.**
- *Nguyên nhân:* ô code có chú thích tiếng Việt có dấu bị cắt hỏng khi đưa lên Kaggle, ô chỉ còn `(kh`.
- *Đã sửa:*
  - mọi ô code chỉ dùng ký tự ASCII, có test tự động chặn ký tự có dấu;
  - notebook chỉ còn 3 ô code ngắn, toàn bộ logic nằm ở `scripts/kaggle_run.py`, lấy về bằng `git clone`.
- *Nếu vẫn gặp:* gõ tay 3 ô như mục 3.

## Phụ lục B. Nếu bị dừng giữa chừng (quá 12 giờ, lỗi, hết quota)

Run nào đã xong thì không mất. Run dở dang vẫn có `last.pt` trong Output của version đó.

1. Mở lại notebook (*Edit*).
2. Cột phải → *Input* → **+ Add Input** → tab *Your Work* → mục *Notebooks* → chọn **chính notebook này**, version bị dừng → Add. Output của version đó trở thành một input.
3. Giữ nguyên ô 1, rồi **Save Version → Save & Run All (Commit)**.
4. Khối `== 2. Noi tiep tu version truoc` in `Đã copy N run cũ.` Chỉ run của các config trong `EXPS` được copy. Sau đó:
   - run đã xong: `đã train xong ... -> bỏ qua`;
   - run dở dang: `run dở dang -> resume` (train tiếp từ epoch đã dừng);
   - run chưa bắt đầu: train mới.

## Phụ lục C. Chuẩn bị tài khoản (đã làm ở lần 1)

- Xác minh số điện thoại: *Settings* → *Phone verification*. Không xác minh thì không bật được GPU và Internet.
- Quota GPU: khoảng 30 giờ mỗi tuần. Mỗi lần chạy nền (Commit) tối đa 12 giờ.

## Phụ lục D. Vì sao làm như thế này (để giải thích khi cần)

- **Notebook mỏng, logic trong `scripts/`:** sửa code ở máy, push lên GitHub, Kaggle chỉ `git clone`. Mọi con số truy ngược được về đúng commit, vì `run_meta.json` ghi mã commit.
- **Mỗi GPU một run, thay vì một run dùng 2 GPU (DDP):** mỗi run vẫn là single-GPU (batch 16, BatchNorm, seed như nhau). Nhờ vậy exp06 và exp07 so sánh được trực tiếp với exp02 của lần 1.
- **exp07 dùng file danh sách (`train_ctrl480.txt`) thay vì copy ảnh ra thư mục riêng:** cùng ảnh, cùng nhãn với exp06, zip không phình to. Danh sách do seed cố định chọn và được ghi lại, không chọn theo kết quả.
- **`--auto`:** mỗi config tự biết phải train mới, train tiếp, chỉ đánh giá test, hay bỏ qua. Bị ngắt lúc nào cũng chỉ cần chạy lại.
- **Config exp06/exp07 được commit trước khi xem bất kỳ kết quả nào trên v12 hay tầng hầm.** Nhờ vậy hai tập này vẫn là tập test sạch.
