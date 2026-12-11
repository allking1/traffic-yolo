# Thêm model khác YOLO (Faster R-CNN, RF-DETR, ...) vào giao diện và bộ đếm

Hướng dẫn cho bạn trong nhóm đã train xong một detector khác (Faster R-CNN, RF-DETR, hoặc framework khác) và muốn chạy nó trong giao diện demo, `scripts/count_video.py`, để so sánh với YOLO.

## 0. Ý tưởng: chỉ thay phần detector

```
Video → [DETECTOR] → ByteTrack (riêng mỗi lần chạy) → bộ đếm qua vạch / mật độ → bảng, biểu đồ, video
          ↑ thay được
```

Mọi thứ sau detector chỉ cần mỗi frame một danh sách box: tọa độ (x1, y1, x2, y2) theo pixel ảnh gốc, độ tin cậy (conf) và lớp. Code ở [`src/gatecount/detectors.py`](../src/gatecount/detectors.py) bọc từng framework để trả ra đúng dạng đó. Vì vậy:
- **Tracker, logic đếm, vạch, k, c, m, giao diện giữ nguyên.** So sánh số đếm giữa YOLO và model khác là công bằng: chỉ khác detector.
- Không cần chuyển model sang định dạng YOLO hay train lại.

Hỗ trợ sẵn ba loại:

| `framework` | Dùng cho | Cần cài thêm |
|---|---|---|
| `torchvision` | Faster R-CNN (và RetinaNet, FCOS…) của `torchvision.models.detection` | Không, torchvision có sẵn |
| `rfdetr` | RF-DETR (gói `rfdetr` của Roboflow) | `pip install rfdetr` |
| `custom` | Framework khác (detectron2, mmdetection, YOLOX…): tự viết một lớp nhỏ, xem mục 8 | Thư viện của framework đó |

Model YOLO (ultralytics) vẫn khai báo như cũ, không cần các trường mới.

## 1. Bạn train cần gửi những gì

| # | Thứ cần gửi | Vì sao cần | Ví dụ |
|---|---|---|---|
| 1 | **File trọng số** | Để nạp model | `frcnn_best.pth`, `checkpoint_best_total.pth` |
| 2 | **Framework, phiên bản và kiến trúc chính xác** | Faster R-CNN phải dựng đúng kiến trúc rồi mới nạp trọng số; sai là lỗi lệch kích thước | `torchvision 0.20, fasterrcnn_resnet50_fpn_v2`; `rfdetr 1.x, RFDETRSmall` |
| 3 | **Danh sách lớp với đúng id model trả ra** | Đây là chỗ **dễ sai nhất** (mục 3.3) | `1 = person, 2 = bicycle, 3 = motorbike` (0 là nền) |
| 4 | **Cỡ ảnh lúc train** | Suy luận nên dùng đúng cỡ lúc train | Faster R-CNN `min_size 800, max_size 1333`; RF-DETR `resolution 560` |
| 5 | **Ngưỡng conf chọn trên tập val** (theo F1) | Mỗi kiến trúc có thang điểm conf khác nhau, không dùng chung 0,467 của exp06 | `0.55` |
| 6 | **Dữ liệu train / val đã dùng** và **số test** (mAP50-95 person + motorbike) nếu có | Hiện trên thẻ mô tả model và để so sánh trong báo cáo | "gate_v2, test D3 0.58" |
| 7 | **Quy ước nhãn người lái** | Bộ đếm tách "người trên xe" theo quy ước COCO: người lái là một box person riêng, box xe chỉ bao xe. Model gán nhãn kiểu khác (box xe bao cả người, không có box người lái) thì nhóm "người trên xe" luôn bằng 0 | "COCO: người lái là person riêng" |

Cách lưu trọng số nên dùng:
- **Faster R-CNN:** `torch.save(model.state_dict(), "frcnn_best.pth")`, hoặc dict có khóa `model` / `state_dict` / `model_state_dict`. Nếu lưu cả đối tượng model (`torch.save(model, ...)`) thì vẫn nạp được, nhưng phải bật `trust_pickle` (mục 3.1).
- **RF-DETR:** file checkpoint mà `rfdetr` ghi ra khi train (thường là `checkpoint_best_total.pth`).

Trọng số **không commit** lên GitHub (repo public, file lớn). Đặt vào `weights/` trên máy, và chép lên Drive `DL-traffic/exports/weights/` để cả nhóm tải, giống các file `exp*.pt`.

## 2. Cài thư viện

- **Faster R-CNN:** không cần cài gì; môi trường `traffic-yolo` đã có `torch` và `torchvision`.
- **RF-DETR:** trong môi trường `traffic-yolo`:
  ```
  conda activate traffic-yolo
  pip install rfdetr
  ```
  Gói này có thể kéo theo bản `torch` khác. Cài xong, kiểm tra không làm hỏng YOLO:
  ```
  python -c "import ultralytics, rfdetr, torch; print(ultralytics.__version__, torch.__version__, torch.cuda.is_available())"
  python -X utf8 -m pytest -q
  ```
  Nếu `torch` bị đổi sang bản CPU trên máy có card NVIDIA, cài lại bản CUDA theo [`team_setup.md`](team_setup.md).
- **Máy có card NVIDIA** nên dùng PyTorch bản CUDA: hai kiến trúc này nặng hơn YOLOv8s nhiều.

## 3. Khai báo trong `configs/models.yaml`

Thêm một mục vào danh sách `models:`. Các trường giống model YOLO, thêm ba trường:

| Trường | Bắt buộc | Ý nghĩa |
|---|---|---|
| `framework` | Có | `torchvision` / `rfdetr` / `custom` |
| `classes` | Có | `{id model trả ra: tên lớp}`. Tên dùng `person`, `bicycle`, `motorbike` (chấp nhận `pedestrian`, `people`, `motorcycle`, `motor`). Lớp khác (car, truck…) có thể khai báo hoặc bỏ, đều bị bỏ qua khi đếm |
| `options` | Tùy | Tùy chọn của từng framework (bảng ở các mục dưới) |

### 3.1 Faster R-CNN (torchvision)

```yaml
  - key: frcnn
    name: "Faster R-CNN R50-FPN v2 · D3 + D7"
    weights: weights/frcnn_best.pth
    arch: Faster R-CNN ResNet50-FPN v2
    init: COCO pretrained (fine-tune)
    imgsz: 800                       # chỉ để hiển thị; cỡ ảnh thật theo options.min_size
    conf: 0.55                       # ngưỡng F1 trên val của model này
    train_data: "giống exp06 (gate_v2)"
    val_data: "giống exp06"
    unseen: "C8, D3 góc cao"
    test: {D3: 0.58}                 # nếu đã chấm; bỏ dòng này nếu chưa
    note: "Do bạn X train trên Colab, 30 epoch."
    framework: torchvision
    classes: {1: person, 2: bicycle, 3: motorbike}
    options:
      builder: fasterrcnn_resnet50_fpn_v2
      min_size: 800
      max_size: 1333
```

| `options` | Mặc định | Ý nghĩa |
|---|---|---|
| `builder` | `fasterrcnn_resnet50_fpn` | Tên hàm trong `torchvision.models.detection`: `fasterrcnn_resnet50_fpn`, `fasterrcnn_resnet50_fpn_v2`, `fasterrcnn_mobilenet_v3_large_fpn`, `retinanet_resnet50_fpn`, `fcos_resnet50_fpn`… |
| `num_classes` | id lớn nhất trong `classes` + 1 | Số lớp lúc train, **tính cả nền** (Faster R-CNN 3 lớp thì `num_classes = 4`). Khai báo nếu lúc train dùng số khác |
| `min_size`, `max_size` | 800, 1333 | Cỡ ảnh lúc train (cạnh ngắn, cạnh dài tối đa) |
| `max_det` | 300 | Số box tối đa mỗi ảnh. torchvision mặc định 100, ít với cảnh cổng đông (100–130 đối tượng) |
| `state_key` | tự tìm | Khóa chứa state_dict nếu checkpoint là dict có tên khóa lạ |
| `trust_pickle` | false | Bật nếu file là cả đối tượng model. **Chỉ bật với file do nhóm tạo**: nạp pickle có thể chạy code tùy ý |

Ngưỡng IoU (NMS) mà giao diện dùng (0,7) được đưa vào NMS bên trong Faster R-CNN.

### 3.2 RF-DETR

```yaml
  - key: rfdetr_s
    name: "RF-DETR Small · D3 + D7"
    weights: weights/rfdetr_small_best.pth
    arch: RF-DETR Small
    init: COCO pretrained (fine-tune)
    imgsz: 512
    conf: 0.5
    train_data: "giống exp06 (gate_v2), xuất COCO từ Roboflow"
    val_data: "giống exp06"
    unseen: "C8, D3 góc cao"
    note: "Do bạn Y train, rfdetr 1.x."
    framework: rfdetr
    classes: {1: bicycle, 2: motorbike, 3: person}   # ĐÚNG theo categories trong _annotations.coco.json
    options:
      variant: RFDETRSmall
```

| `options` | Mặc định | Ý nghĩa |
|---|---|---|
| `variant` | `RFDETRBase` | Lớp đã dùng lúc train: `RFDETRNano`, `RFDETRSmall`, `RFDETRMedium`, `RFDETRBase`, `RFDETRLarge` |
| `resolution` | mặc định của biến thể | Cỡ ảnh lúc train, nếu đã đổi |
| `num_classes` | đọc từ checkpoint | Số lớp lúc train, nếu nạp báo lệch |
| `device` | gói tự chọn | Ép thiết bị, ví dụ `cpu` |

RF-DETR là DETR: không có bước NMS, nên ô IoU không ảnh hưởng.

### 3.3 Khai báo `classes` đúng: chỗ dễ sai nhất

Model chỉ trả ra **số** (id lớp). Khai báo sai thì xe máy bị đếm thành người, và **không có lỗi nào báo**.

- **Faster R-CNN (torchvision):** id 0 luôn là **nền**. Lớp thật bắt đầu từ 1, theo đúng nhãn dùng lúc train. Nếu lúc train nhãn là `person = 1, bicycle = 2, motorbike = 3` thì `classes: {1: person, 2: bicycle, 3: motorbike}`.
- **RF-DETR / dataset COCO xuất từ Roboflow:**
  - Mở `train/_annotations.coco.json`, tìm mục `"categories"`, chép đúng cặp `id: name`.
  - Roboflow thường thêm một **lớp cha id 0** (tên project). Lớp này không có box nào, bỏ qua.
  - Roboflow thường **sắp tên lớp theo bảng chữ cái** (ví dụ `1 bicycle, 2 motorbike, 3 person`), **không** theo thứ tự của `data.yaml` YOLO.
- **Kiểm tra lại bằng mắt** với script ở mục 4: xem bảng id model trả ra và ảnh mẫu có tô màu theo lớp.

## 4. Kiểm tra trước khi dùng: `scripts/check_model.py`

```
python -X utf8 scripts/check_model.py --model frcnn --video "video/video 4.MOV"
```

Script nạp model bằng đúng code của giao diện, chạy trên 20 frame rải đều trong 60 s đầu, rồi in ra:

1. **Lớp của model và cách ánh xạ** sang person / bicycle / motorbike; báo lớp nào bị thiếu.
2. **Id lớp model thực sự trả ra** (conf ≥ 0,05) cùng số box. Nếu hơn 30% box thuộc id không được ánh xạ, script cảnh báo: `classes` gần như chắc chắn khai báo sai (lệch 1 vì nền, hoặc nhầm thứ tự).
3. **Số box mỗi lớp mỗi frame** ở conf gợi ý, và **thời gian suy luận** mỗi frame.
4. **Ảnh mẫu có box** ở `work/check_model/<key>.jpg` (xanh lá = người, cam = xe đạp, tím = xe máy). Mở ra xem: người phải màu xanh lá, xe máy màu tím. Thư mục `work/` không commit vì ảnh có học sinh.

Ví dụ với exp06 trên video 4: id 0 person 516 box, id 2 motorbike 259 box, id 1 bicycle 19 box. Trung bình 27,8 người và 11,1 xe máy mỗi frame; 35 ms/frame trên GPU Intel.

Đối chiếu nhanh: số người và xe máy mỗi frame nên **cùng cỡ** với exp06 trên cùng video. Lệch gấp nhiều lần thì kiểm tra lại `classes`, `conf` và cỡ ảnh.

## 5. Chạy

- **Giao diện:** mở lại giao diện (`run_demo.bat`). Model mới hiện trong danh sách ① Model; thẻ mô tả ghi framework. Mọi thứ còn lại giống YOLO: vẽ vạch, Chạy, Tạm dừng, Chạy tiếp, đổi model khi tạm dừng (tracker giữ nguyên ID).
- **Dòng lệnh**, cùng code với giao diện:
  ```
  python -X utf8 scripts/count_video.py --model frcnn --video "video/video 4.MOV" --out work/cmp/frcnn_v4 --mode count --line 300 600 1600 600 --duration 60
  ```

**Thiết bị:** model ngoài YOLO chạy bằng PyTorch.

| Máy | Chạy trên |
|---|---|
| Card NVIDIA (PyTorch bản CUDA) | GPU |
| Mac Apple Silicon | GPU (MPS) |
| GPU Intel (máy chỉ có iGPU) | **CPU**. OpenVINO trong giao diện chỉ dùng cho YOLO; dòng trạng thái ghi rõ "CPU (PyTorch · … không chạy được OpenVINO)" |

**Tốc độ:** Faster R-CNN và RF-DETR nặng hơn YOLOv8s nhiều. Đo trên máy Core Ultra 5 (CPU), video 1080p: Faster R-CNN **MobileNetV3** mất khoảng 0,4–0,5 s/frame; bản **ResNet50-FPN** còn chậm hơn nhiều lần. Trên CPU nên tăng stride, chạy đoạn ngắn (ô Độ dài), tắt "Phát đúng tốc độ", rồi xem video phát lại khi xong. Tốt nhất là chạy trên máy có card NVIDIA.

## 6. So sánh với YOLO trong báo cáo

- **Đếm (quan trọng nhất):** chạy cùng video, cùng vạch, cùng k, c, m, chỉ đổi model, rồi so số đếm và sai số so với đếm tay. Vì tracker và bộ đếm dùng chung, khác biệt chỉ đến từ detector. Mỗi model dùng conf của chính nó (chọn trên val).
- **Detection (mAP):** chấm mọi model trên **cùng tập test** (gate test D3, D3 góc cao, C8) và **cùng công cụ**. `model.val` của ultralytics và COCOeval (pycocotools) tính mAP hơi khác nhau. Nên chấm tất cả bằng một công cụ, hoặc ghi rõ công cụ cạnh từng số.
- **Tốc độ:** ghi ms/frame trên cùng một máy (dòng trạng thái của giao diện, hoặc mục 3 của `check_model.py`).
- **Ghi vào `EXPERIMENTS.md`** như các thí nghiệm YOLO: tên run, kiến trúc, dữ liệu, mAP, AP từng lớp, thời gian train, nhận xét.

## 7. Giới hạn đã biết

- OpenVINO và export chỉ áp dụng cho YOLO.
- Ô **imgsz** trong giao diện không áp dụng cho model ngoài YOLO; cỡ ảnh lấy theo `options` (`min_size` / `resolution`).
- Model không có lớp `bicycle` hoặc `motorbike` vẫn chạy được, nhưng nhóm đó luôn bằng 0. Thẻ model và `check_model.py` có báo.
- Quy ước nhãn người lái khác COCO thì nhóm "người trên xe" không đúng (mục 1, dòng 7).

## 8. Framework khác: viết adapter (`framework: custom`)

Với detectron2, mmdetection, YOLOX…, viết một file Python, ví dụ `adapters/detectron2_frcnn.py`, có một lớp như sau:

```python
import numpy as np

class Detectron2FRCNN:
    def __init__(self, weights: str, options: dict):
        # dựng model và nạp trọng số bằng thư viện của framework đó
        ...

    def detect(self, img_bgr: np.ndarray, conf: float, iou: float):
        """img_bgr: ảnh BGR (OpenCV) cỡ gốc. Trả về (xyxy N x 4 theo pixel ảnh gốc, conf N, id lớp N)."""
        ...
        return xyxy, scores, class_ids
```

Khai báo:

```yaml
    framework: custom
    classes: {0: person, 1: bicycle, 2: motorbike}
    options:
      adapter: "adapters/detectron2_frcnn.py:Detectron2FRCNN"   # đường dẫn tương đối gốc repo : tên lớp
      # các khóa khác trong options được truyền nguyên vào __init__
```

Ba điều cần đúng:
- **Box theo pixel ảnh gốc**, không phải ảnh đã resize.
- **Ảnh vào là BGR**; nhiều framework cần RGB, nên đổi trong `detect`.
- Trả về **mọi box có conf ≥ `conf`**. Phần lọc lớp và ngưỡng còn lại do code chung làm.

`tests/test_detectors.py` có một adapter mẫu chạy hết pipeline đếm, có thể xem làm ví dụ. File adapter là code chạy trên máy: chỉ dùng file của nhóm.

## 9. Lỗi thường gặp

| Hiện tượng | Nguyên nhân | Cách sửa |
|---|---|---|
| `size mismatch for roi_heads.box_predictor...` | `num_classes` hoặc `builder` khác lúc train | Đặt `options.num_classes` (tính cả nền) và `builder` đúng như lúc train |
| `Không nạp được ... ở chế độ an toàn` | File lưu cả đối tượng model | Lưu lại bằng `state_dict()`, hoặc bật `trust_pickle: true` nếu chắc chắn file của nhóm |
| `Chưa cài RF-DETR` | Chưa `pip install rfdetr` trong môi trường `traffic-yolo` | Mục 2 |
| Xe máy bị tô màu người (hoặc ngược lại), số đếm vô lý | `classes` sai | Mục 3.3, chạy lại `check_model.py` |
| `models.yaml: ... phải khai báo classes` | Thiếu `classes` | Thêm `classes` |
| Rất ít box, số đếm thấp | conf quá cao so với thang điểm của model | Chọn conf theo F1 trên val của chính model đó |
| Chạy rất chậm | Đang chạy CPU | Máy có card NVIDIA: cài PyTorch bản CUDA. Không thì tăng stride, chạy đoạn ngắn |
