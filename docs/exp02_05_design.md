# exp02–exp05: thiết kế ma trận 2x2 (kiến trúc x khởi tạo)

Viết ngày 08/12/2026. Dữ liệu: `gate_v1` (`docs/dataset_gate_v1.md`). Config ở `configs/experiments/exp0[2-5].yaml`.

| | Khởi tạo từ COCO (fine-tune) | Khởi tạo ngẫu nhiên (from scratch) |
|---|---|---|
| **YOLOv8s** | exp02 `yolov8s.pt` | exp04 `yolov8s.yaml` |
| **YOLO26s** | exp03 `yolo26s.pt` | exp05 `yolo26s.yaml` |
| COCO zero-shot, không train (Baseline 0) | `yolov8s.pt`, `yolo26s.pt` | – |

## Câu hỏi mà ma trận trả lời

- **Đọc theo hàng (cùng kiến trúc, đổi khởi tạo):** transfer learning giúp được bao nhiêu khi tập train chỉ có 480 ảnh? Dự đoán: run scratch kém hơn nhiều. Backbone khởi tạo ngẫu nhiên phải tự học từ cạnh, kết cấu đến hình dạng chỉ từ khoảng 18 nghìn box của 3 lớp, trong khi trọng số COCO đã học từ 118 nghìn ảnh và 80 lớp, trong đó có sẵn `person`, `bicycle`, `motorcycle`.
- **Đọc theo cột (cùng khởi tạo, đổi kiến trúc):** YOLO26 có hơn YOLOv8 trên cảnh đông, nhiều vật nhỏ và bị che khuất không?
- **Baseline 0 so với fine-tune:** COCO đã "biết" người và xe máy. Fine-tune trên cảnh cổng (ảnh tô đen ngoài ROI, nhìn chéo từ trên cao, cụm xe dày) thêm được bao nhiêu? Đây là số đo trực tiếp của domain gap. Từ 06/12 nhãn theo quy ước COCO, nên phép so sánh này công bằng: Baseline 0 chỉ giữ dự đoán lớp person, bicycle, motorcycle.

## Khác biệt kiến trúc (đã đối chiếu mã nguồn ultralytics 8.4.220)

| | YOLOv8s | YOLO26s |
|---|---|---|
| Khối backbone/neck | C2f | C3k2, thêm C2PSA (self-attention theo vị trí) ở cuối backbone |
| Head | Tách nhánh phân lớp và hồi quy box, anchor-free | Vẫn tách nhánh, anchor-free, nhưng có **2 head**: one-to-many và one-to-one |
| Hồi quy box | DFL: mỗi cạnh là một phân phối trên 16 bin (`reg_max: 16`) | **Bỏ DFL** (`reg_max: 1`): mỗi cạnh hồi quy thẳng một số |
| Gán nhãn khi train | TAL, top-k = 10 mẫu dương cho mỗi vật | Head o2m dùng TAL top-10; head o2o dùng top-7 rồi thu về **1** mẫu dương cho mỗi vật |
| Loss | BCE + CIoU + DFL | Tổng có trọng số của hai head; trọng số o2m **giảm dần** từ 0,8 xuống 0,1 trong quá trình train (`utils/loss.py`) |
| Hậu xử lý | **NMS** (conf, IoU) | **Không cần NMS** (`end2end: True`): mỗi vật chỉ có một dự đoán, lấy top-k theo conf |
| Params / GFLOPs ở 640 | 11,1 M / 28,6 | 10,0 M / 22,7 (đo khi chạy thử) |

**Vì sao điều này quan trọng với bài toán đếm:**
- Với v8, ngưỡng IoU của NMS là một tham số phải tinh chỉnh. IoU thấp thì nuốt mất xe đi sát nhau, IoU cao thì box trùng còn sót lại và bị đếm dư.
- Với YOLO26, ngưỡng đó không còn. Nhược điểm của head một-đối-một vẫn bị kiểm chứng ở cảnh đông: hai xe dính sát có thể chỉ được một dự đoán. Error analysis trên tập test sẽ xem điều này có xảy ra không.
- Bỏ DFL giúp head nhẹ hơn và xuất mô hình dễ hơn. Box có thể kém chính xác hơn một chút; so mAP50-95 (đòi hỏi box chính xác) với mAP50 để thấy.

## Các tham số được ghim, và vì sao

- **Khối `train` giống hệt nhau ở cả 4 config.** Chỉ `model` và `pretrained` khác nhau (`tests/test_experiments.py` kiểm tra), nên mỗi phép so sánh chỉ đổi đúng một yếu tố.
- `epochs: 200`, `patience: 50`. Cùng số epoch nên lịch learning rate, vốn giảm tuyến tính theo tổng epoch, giống nhau giữa 4 run. Run COCO sẽ dừng sớm nhờ patience; run scratch cần nhiều epoch. Số epoch có thể giảm còn 150 cho **cả 4 run** nếu smoke test cho thấy quá lâu.
- `optimizer: AdamW`, `lr0: 0.001429`, `momentum: 0.9`. Đây đúng là lựa chọn của `optimizer=auto` ở quy mô này: khoảng 30 iteration mỗi epoch, dưới 10 nghìn iteration, nên `auto` chọn AdamW với lr = 0.002·5/(4+nc). Ghi tường minh để kết quả không phụ thuộc vào luật của `auto`. Với tập lớn hơn, `auto` sẽ chuyển YOLO26 sang MuSGD, và khi đó hai kiến trúc không còn được train bằng cùng optimizer.
- `imgsz: 960`: xem phần thống kê kích thước box trong `docs/dataset_gate_v1.md`.
- `pretrained: false` bắt buộc khi model là file `.yaml`. `train.py` báo lỗi nếu khai báo mơ hồ, và ghi `init: scratch|coco` vào `run_meta.json`. Khi chạy thử đã xác nhận: run COCO in "Transferred 355/355" (v8) và "708/708" (26), còn run scratch không chuyển trọng số nào.
- `seed: 0`, `deterministic: true`, `cache: ram`.

## Đánh giá

- `best.pt` được chọn theo mAP50-95 trên **val**. Sau khi train, `train.py` tự đánh giá trên **test** và ghi `runs/<run>/test_metrics.json`, gồm P, R, mAP, AP từng lớp, params, GFLOPs, ms/ảnh. Confusion matrix nằm ở `runs/<run>/test/`.
- `scripts/eval_test.py --coco ... --summary` chạy Baseline 0 rồi gom kết quả thành bảng `exports/tables/gate_v1_test.md`.
- Tốc độ (ms/ảnh) chỉ so sánh được giữa các run chạy trên cùng loại GPU.
- mAP chưa phải đích cuối. Model dùng cho bước đếm sẽ được chọn và tinh chỉnh theo **sai số đếm** (PLAN bước I).

## Nơi chạy

Kaggle "GPU T4 x2" (`notebooks/kaggle_train.ipynb` gọi `scripts/kaggle_run.py`, hướng dẫn ở `docs/kaggle_guide.md`), dùng `scripts/run_queues.py`:
- GPU 0 chạy exp02 → exp04, GPU 1 chạy exp03 → exp05;
- mỗi run vẫn là single-GPU, nên cùng thiết lập với khi chạy trên Colab (`notebooks/colab_train.ipynb`, phương án dự phòng).
