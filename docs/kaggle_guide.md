# Hướng dẫn train exp02–exp05 trên Kaggle (từng bước)

Viết ngày 08/12/2026. Thứ cần train: 4 run YOLOv8s và YOLO26s, mỗi model một lần from scratch và một lần từ COCO, trên `gate_v1`, imgsz 960. Thiết kế thí nghiệm ở [`exp02_05_design.md`](exp02_05_design.md).

> Tên nút trên giao diện Kaggle có thể hơi khác so với ghi ở đây (Kaggle hay đổi giao diện), nhưng vị trí và ý nghĩa thì giống.

---

## 0. Tổng quan: sẽ xảy ra những gì

```
Máy bạn: G:\My Drive\DL-traffic\datasets\gate_v1.zip
   │  (1) upload một lần thành Dataset Private "gate-v1"
   ▼
Kaggle Notebook (GPU T4 x2, Internet On)
   ô 1: RUN_SMOKE = True/False
   ô 2: git clone repo + pip install        (code lấy từ GitHub, luôn là bản mới nhất)
   ô 3: python scripts/kaggle_run.py        (toàn bộ logic nằm ở đây)
          ├─ kiểm tra GPU / dataset / Internet
          ├─ nối tiếp run của version trước (nếu có)
          ├─ smoke:  đo s/epoch, ước tính tổng thời gian
          └─ train:  GPU 0: exp02 → exp04 (YOLOv8s)   ┐ chạy song song
                     GPU 1: exp03 → exp05 (YOLO26s)   ┘
                     → Baseline 0 (COCO chưa fine-tune) → bảng tổng hợp → nén zip
   │  (2) tải DL-traffic_kaggle_output.zip ở tab Output
   ▼
Máy bạn: giải nén vào G:\My Drive\  →  Claude đọc G:\My Drive\DL-traffic\runs\
```

**Thời gian bạn bỏ ra:** chuẩn bị khoảng 15 phút (chỉ một lần), smoke test khoảng 15 phút. Phần train thật chạy nền vài giờ, bạn có thể đóng trình duyệt.

---

## 1. Lỗi `(kh ... _IncompleteInputError` lần trước: nguyên nhân và cách đã sửa

Thông báo lỗi lần trước:

```
File "/tmp/ipykernel_49/2724375108.py", line 1
    (kh
       ^
_IncompleteInputError: incomplete input
```

**Ý nghĩa:**
- Python nhận được một ô có nội dung chỉ là `(kh`: một dấu ngoặc mở không bao giờ được đóng. Vì vậy nó báo "input chưa hoàn chỉnh" (incomplete input).
- Mình đã tái hiện: chạy một ô chỉ chứa `(kh` thì IPython in ra đúng thông báo trên.

**Nguyên nhân:**
- Trong file notebook gốc, ô đầu là `RUN_SMOKE = True   # ... False: train thật (khi Save & Run All)`. Cụm `(khi` nằm trong **dòng chú thích tiếng Việt có dấu**.
- Khi đưa lên Kaggle, nội dung ô bị cắt hỏng, chỉ còn đúng mảnh `(kh`.
- File gốc không sai: mình đã chạy toàn bộ notebook cũ bằng IPython 9.19 + Python 3.13, mọi ô đều biên dịch và chạy đúng. Nhiều khả năng lỗi do ký tự tiếng Việt có dấu bị xử lý sai ở bước import, hoặc khi copy và dán.

**Đã sửa (commit mới trên GitHub):**
1. **Mọi ô code trong notebook Kaggle giờ chỉ dùng ký tự ASCII**: không dấu tiếng Việt, kể cả trong chú thích. Có test tự động chặn không cho thêm ký tự có dấu vào. Tiếng Việt chỉ còn ở ô chữ (markdown), mà ô chữ có hỏng cũng không làm notebook lỗi.
2. **Notebook chỉ còn 3 ô code ngắn.** Toàn bộ logic chuyển vào `scripts/kaggle_run.py`, lấy từ GitHub bằng `git clone` nên không đi qua bước import notebook. Nếu import vẫn trục trặc, bạn gõ tay 3 ô (mục 4, cách B) trong khoảng 1 phút.

---

## 2. Chuẩn bị tài khoản (một lần)

1. Đăng nhập [kaggle.com](https://www.kaggle.com).
2. **Xác minh số điện thoại:** bấm ảnh đại diện (góc phải trên) → *Settings* → mục *Phone verification*. Không xác minh thì **không bật được GPU và Internet**.
3. Quota GPU: khoảng 30 giờ mỗi tuần. Mỗi lần chạy nền (Commit) tối đa 12 giờ. Số giờ còn lại hiện ở cột phải khi chọn Accelerator.

---

## 3. Tạo Dataset `gate-v1` (một lần)

File cần upload: **`G:\My Drive\DL-traffic\datasets\gate_v1.zip`**, 97 MB. Bản giống hệt nằm ở `D:\traffic-yolo\work\datasets\gate_v1.zip`. md5 `271b7576613fdf7ca5cac15856889da9`.

1. Trên Kaggle: menu trái *Datasets* → **New Dataset** (hoặc nút *Create* → *New Dataset*).
2. Kéo thả `gate_v1.zip` vào khung upload. **Không giải nén trước**: Kaggle tự giải nén file zip.
3. Đặt tên (*Title*) là **`gate-v1`**.
4. *Visibility*: chọn **Private**. Bắt buộc, vì ảnh có mặt học sinh.
5. Bấm **Create**. Đợi Kaggle xử lý xong, khoảng 1–3 phút.
6. **Kiểm tra:** mở trang dataset → tab *Data* (hoặc *Data Explorer*). Phải thấy thư mục `gate_v1/`, bên trong có `data.yaml`, `images/` (`train`, `val`, `test`), `labels/`, `manifest.csv`.
   - Nếu chỉ thấy một file `gate_v1.zip` chưa giải nén: xóa dataset, tạo lại, và để ý tùy chọn giải nén nếu Kaggle hỏi.
   - Script tìm `gate_v1/data.yaml` ở bất kỳ độ sâu nào dưới `/kaggle/input`, nên đường dẫn mount cụ thể không quan trọng.

---

## 4. Tạo notebook

### Cách A (khuyên dùng): import file notebook

1. Lấy file notebook mới nhất. Chọn một trong hai:
   - trên máy: trong `D:\traffic-yolo`, chạy `git pull` trước, rồi dùng file `D:\traffic-yolo\notebooks\kaggle_train.ipynb`;
   - hoặc mở <https://raw.githubusercontent.com/allking1/traffic-yolo/main/notebooks/kaggle_train.ipynb>, bấm Ctrl+S và lưu thành `kaggle_train.ipynb`. Chú ý đuôi file phải là `.ipynb`, không phải `.txt`.
2. Kaggle: *Create* → **New Notebook**.
3. Trong notebook mới: menu **File → Import Notebook** → chọn file `kaggle_train.ipynb` → *Import*.
4. **Kiểm tra ngay sau khi import.** Notebook phải có đúng **3 ô code**:
   - Ô 1 có 3 dòng, dòng cuối là `RUN_SMOKE = True`.
   - Ô 2 bắt đầu bằng `import os` và có dòng `!git clone -q https://github.com/allking1/traffic-yolo.git {REPO}`.
   - Ô 3 có dòng `!python -X utf8 scripts/kaggle_run.py --mode {MODE}`.
   - Nếu ô nào bị cắt cụt hoặc có ký tự lạ: xóa hết các ô và làm theo cách B.

### Cách B (dự phòng): gõ tay 3 ô

Tạo notebook mới (*Create* → *New Notebook*), xóa ô mẫu có sẵn, rồi tạo 3 ô code với nội dung dưới đây (copy nguyên văn). Cả ba ô chỉ có ký tự ASCII.

**Ô 1**
```python
# True  = smoke test only (about 10-15 min), prints s/epoch and a time estimate
# False = full training of exp02-exp05 (use with Save Version > Save & Run All)
RUN_SMOKE = True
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
print('MODE =', MODE)
!python -X utf8 scripts/kaggle_run.py --mode {MODE}
```

---

## 5. Cấu hình phiên (cột phải của notebook)

Nếu không thấy cột phải, bấm biểu tượng mũi tên hoặc dấu `>|` ở mép phải màn hình.

1. **Input** → **+ Add Input** → tab *Your Work* hoặc *Datasets* → tìm **gate-v1** → bấm **+** (Add).
   - Sau khi thêm, phần Input liệt kê `gate-v1`.
2. **Session options**:
   - *Accelerator*: **GPU T4 x2**. Hai GPU thì 4 run chạy thành 2 hàng đợi song song. P100 hay "GPU T4" một chiếc vẫn chạy được, nhưng lâu gấp đôi.
   - *Internet*: **On**. Cần để `git clone` code, `pip install` thư viện và tải trọng số `yolov8s.pt`, `yolo26s.pt`.
   - *Persistence*, *Environment*: để mặc định.
3. Khi đổi Accelerator, Kaggle khởi động lại phiên. Đó là bình thường.

---

## 6. Lần chạy đầu: smoke test (`RUN_SMOKE = True`, khoảng 10–15 phút)

**Mục đích:**
- kiểm tra mọi thứ chạy thông trên đúng máy Kaggle;
- đo tốc độ thật (s/epoch) để biết 4 run có vừa một lần chạy nền 12 giờ không.

Smoke test chỉ dùng khoảng 100 ảnh và 3 epoch, chạy 2 config đại diện:
- exp03 (YOLO26s, COCO);
- exp04 (YOLOv8s, from scratch, đi qua nhánh khởi tạo ngẫu nhiên).

Bấm **Run All** (thanh trên cùng), hoặc chạy lần lượt từng ô bằng Shift+Enter.

**Kết quả mong đợi từng ô:**

| Ô | Mong đợi | Nếu khác |
|---|---|---|
| 1 | Không in gì (chỉ gán biến) | – |
| 2 | Dòng `Code: <mã commit> ...` có ngày 08/12 hoặc mới hơn. pip cài khoảng 1 phút, có thể in vài cảnh báo vàng về phiên bản thư viện: bỏ qua được | `git clone` lỗi → kiểm tra Internet On |
| 3 | Thấy lần lượt các khối `== 1. Kiem tra moi truong`, `== 2. ...`, `== 3. Smoke test ...`, log train, và cuối cùng là khối **`== KET QUA SMOKE`** rồi dòng `Smoke OK.` | Xem mục 10 |

Đầu ô 3 phải có:
```
== 1. Kiem tra moi truong
  GPU: 2 ['Tesla T4', 'Tesla T4']
  Dataset gate_v1: ['/kaggle/input/.../gate_v1']
  Internet: OK
```

Cuối ô 3 có dạng như sau (số là ví dụ):
```
== KET QUA SMOKE (bao lai cac dong nay)
  exp03 (yolo26s.pt): smoke 9.0 s/epoch -> train đủ 480 ảnh khoảng 43 s/epoch
  exp04 (yolov8s.yaml): smoke 8.0 s/epoch -> train đủ 480 ảnh khoảng 38 s/epoch
  Trường hợp xấu nhất (không run nào dừng sớm, 200 epoch/run): khoảng 4.8 giờ (...12 giờ).
  -> Vừa trong một lần Commit.
```

**Gửi lại cho Claude các dòng trong khối `KET QUA SMOKE`.**
- Ước tính này thiên về cao: epoch đầu có thêm thời gian khởi động, và thời gian val không tăng theo số ảnh train.
- "Trường hợp xấu nhất" giả sử không run nào dừng sớm. Thực tế hai run COCO thường dừng sớm nhờ `patience`.
- Nếu ước tính vượt 12 giờ: vẫn chạy được, version sau sẽ train tiếp (mục 9). Hoặc Claude giảm số epoch cho cả 4 config.

---

## 7. Chạy thật (Commit, chạy nền)

1. Sửa ô 1 thành **`RUN_SMOKE = False`**.
   - Rất quan trọng: bản Commit chạy **đúng nội dung đã lưu**. Nếu quên sửa thì nó chỉ chạy smoke test.
2. Góc phải trên: **Save Version**.
3. Trong hộp thoại: *Version type* chọn **Save & Run All (Commit)** → bấm **Save**.
4. Kaggle tạo một phiên chạy nền mới, chạy lại 3 ô từ đầu trên máy GPU. Bạn **đóng trình duyệt được**.
5. **Theo dõi:** trang notebook → phần *Versions* (hoặc biểu tượng đồng hồ/số version) → bấm version đang chạy → tab **Logs**.
   - Cứ 5 phút log in phần cuối của từng hàng đợi:
     ```
     ----- 14:05:12 (đã chạy 35 phút) -----
     [device 0] đang chạy
         ...  45/200  ...  (dòng tiến trình của ultralytics)
     [device 1] đang chạy
     ```
   - Mỗi run xong in dòng `[test] best.pt: mAP50=... mAP50-95=...`.
6. Phiên chạy nền đang chạy vẫn trừ quota GPU, kể cả khi bạn đóng trình duyệt.

---

## 8. Lấy kết quả về máy

1. Khi version báo **Complete** (hoặc *Successful*): mở version → tab **Output**.
2. Tải **`DL-traffic_kaggle_output.zip`**, khoảng vài trăm MB.
3. Giải nén vào **`G:\My Drive\`**, để có đường dẫn `G:\My Drive\DL-traffic\runs\exp02_y8s_960_gatev1_coco\...`.
   - Trong zip có thư mục gốc `DL-traffic/`. Nếu Windows hỏi gộp thư mục thì chọn gộp (*Yes*).
4. Báo Claude. Claude đọc `runs/*/test_metrics.json`, `results.csv`, confusion matrix và `exports/tables/gate_v1_test.md`, rồi điền EXPERIMENTS.md và làm error analysis.

Trong zip có:
- `runs/exp02…exp05/`: `weights/best.pt`, `results.csv`, `run_meta.json`, `test_metrics.json`, `test/` (confusion matrix, PR curve trên tập test);
- `runs/baseline0_yolov8s_960_test/`, `runs/baseline0_yolo26s_960_test/`: COCO chưa fine-tune;
- `runs/*_smoke/`: kết quả smoke test, không dùng cho báo cáo;
- `exports/tables/gate_v1_test.md` và `.csv`: bảng so sánh tất cả các run;
- `logs_kaggle/`: log đầy đủ của 2 hàng đợi.

---

## 9. Nếu bị dừng giữa chừng (quá 12 giờ, lỗi, hết quota)

Run nào đã xong thì không mất. Run dở dang vẫn có `last.pt` trong Output của version đó.

1. Mở lại notebook (*Edit*).
2. Cột phải → *Input* → **+ Add Input** → tab *Your Work* → mục *Notebooks* → chọn **chính notebook này**, version bị dừng → Add. Output của version đó trở thành một input.
3. Kiểm tra `RUN_SMOKE = False` → **Save Version → Save & Run All (Commit)**.
4. Khối `== 2. Noi tiep tu version truoc` sẽ in `Đã copy N run cũ.` Sau đó:
   - run đã xong: `đã train xong ... -> bỏ qua`;
   - run dở dang: `run dở dang -> resume` (train tiếp từ epoch đã dừng, không train lại từ đầu);
   - run chưa bắt đầu: train mới.

---

## 10. Lỗi thường gặp

| Thông báo | Nguyên nhân | Cách xử lý |
|---|---|---|
| `(kh` … `_IncompleteInputError: incomplete input` (hoặc một ô bị cắt cụt) | Nội dung ô bị hỏng khi import hoặc copy (mục 1) | Dùng notebook mới (ô code ASCII), kiểm tra 3 ô như mục 4A; nếu vẫn hỏng thì gõ tay (4B) |
| `[LỖI] Không có GPU` | Chưa chọn Accelerator | Session options → Accelerator → GPU T4 x2, chạy lại từ ô 1 |
| `[CHÚ Ý] Chỉ có 1 GPU` | Chọn "GPU T4" hoặc P100 | Vẫn chạy được (lần lượt, lâu gấp đôi). Nên đổi sang GPU T4 x2 |
| `[LỖI] Cần đúng 1 thư mục gate_v1/` | Chưa thêm dataset, hoặc dataset chưa giải nén | Mục 3 bước 6 và mục 5 bước 1 |
| `Thấy 2 bản gate_v1` | Thêm dataset 2 lần | Gỡ bớt một input |
| `[LỖI] Không có Internet` hoặc `git clone` lỗi | Internet Off, hoặc chưa xác minh số điện thoại | Mục 2 và mục 5 |
| `CUDA out of memory` ở epoch đầu | Batch 16 ở 960 vượt bộ nhớ (ít khả năng xảy ra trên T4 16 GB) | ultralytics tự giảm batch và thử lại tối đa 3 lần; nếu vẫn lỗi thì báo Claude |
| Log dừng ở `exp0x.yaml kết thúc, mã thoát 1` | Một run lỗi | Mở `logs_kaggle/queue*.log` trong Output, gửi Claude đoạn trước dòng đó |
| Version bị dừng sau 12 giờ | Giới hạn của Kaggle | Mục 9 |
| Bản Commit chỉ chạy smoke | Quên đặt `RUN_SMOKE = False` trước khi Save Version | Sửa ô 1, Save Version lại |

---

## 11. Vì sao làm như thế này (để giải thích khi cần)

- **Notebook mỏng, logic trong `scripts/`:** sửa code ở máy, push lên GitHub, Kaggle chỉ `git clone`. Mọi con số trong báo cáo truy ngược được về đúng commit, vì `run_meta.json` ghi lại mã commit.
- **Hai hàng đợi, mỗi GPU một run, thay vì một run dùng 2 GPU (DDP):** mỗi run vẫn là single-GPU (batch 16, BatchNorm, seed như nhau), nên 4 run so sánh được với nhau và với Colab. Thời gian chờ vẫn giảm gần một nửa.
- **`--auto`:** mỗi config tự biết phải train mới, train tiếp, chỉ đánh giá test, hay bỏ qua. Nhờ vậy bị ngắt lúc nào cũng chỉ cần chạy lại.
- **Đánh giá test tự động:** `best.pt` được chọn theo tập val (v10 + một phần v5). Tập test (v6 trưa + v9 cao điểm) không tham gia chọn model, nên mới là con số trung thực cho báo cáo.
- **Baseline 0:** model COCO chưa fine-tune, đánh giá trên cùng tập test, để đo xem fine-tune trên cảnh cổng thêm được bao nhiêu.
