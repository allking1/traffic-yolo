"""Detector ngoài ultralytics (Faster R-CNN của torchvision, RF-DETR, hoặc code tự viết) cho cùng pipeline.

Phần sau detector (ByteTrack riêng của job, bộ đếm, vẽ, mật độ) chỉ cần mỗi frame một danh sách box:
(x1, y1, x2, y2) theo pixel ảnh gốc, conf, chỉ số lớp. Mỗi adapter ở đây bọc một framework để trả ra đúng
dạng mà analyzer đang đọc từ ultralytics:

    model.names                         -> {chỉ số lớp: tên}
    model.predict(img_bgr, conf=, iou=, imgsz=, classes=, device=, verbose=)[0].boxes
        .xyxy / .conf / .cls            -> torch.Tensor (N x 4, N, N)

Khai báo trong configs/models.yaml (xem docs/add_model.md):
    framework: torchvision | rfdetr | custom     (bỏ trống = ultralytics)
    classes:   {id đầu ra của model: tên lớp}    (bắt buộc với framework ngoài ultralytics)
    options:   tùy framework (builder, min_size, variant, adapter, ...)
"""
from __future__ import annotations

import importlib
import importlib.util
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

FRAMEWORKS = ("ultralytics", "torchvision", "rfdetr", "custom")


# ====================================================================== kết quả cùng dạng ultralytics
class Boxes:
    def __init__(self, xyxy, conf, cls):
        import torch
        self.xyxy = torch.as_tensor(np.asarray(xyxy, np.float32).reshape(-1, 4))
        self.conf = torch.as_tensor(np.asarray(conf, np.float32).reshape(-1))
        self.cls = torch.as_tensor(np.asarray(cls, np.float32).reshape(-1))

    def __len__(self) -> int:
        return len(self.conf)


class Result:
    def __init__(self, boxes: Boxes):
        self.boxes = boxes


def torch_device(device) -> str:
    """Tham số device kiểu ultralytics ('0', 'cpu', 'mps', 'intel:gpu', None) -> device của PyTorch."""
    import torch
    d = "" if device is None else str(device)
    if d.isdigit():
        return f"cuda:{d}"
    if d in ("cuda", "mps", "cpu") or d.startswith("cuda:"):
        return d
    if d.startswith("intel"):                 # OpenVINO chỉ dùng cho YOLO: model khác chạy PyTorch trên CPU
        return "cpu"
    return "cuda:0" if torch.cuda.is_available() else "cpu"


class ExternalDetector:
    """Lớp chung: con chỉ cần cài `_detect(img_bgr, conf, iou, imgsz, device) -> (xyxy, conf, cls)` với cls là
    id đầu ra của model (khóa của `classes` trong models.yaml)."""

    framework = "?"

    def __init__(self, weights: str, classes: dict, options: dict | None = None):
        if not classes:
            raise ValueError(f"Model {self.framework} cần khai báo 'classes' trong models.yaml "
                             f"(id đầu ra của model -> tên lớp), xem docs/add_model.md")
        self.weights = str(weights)
        self.names = {int(k): str(v) for k, v in classes.items()}
        self.options = dict(options or {})

    def _detect(self, img_bgr: np.ndarray, conf: float, iou: float, imgsz: int, device):
        raise NotImplementedError

    def predict(self, img_bgr, conf=0.25, iou=0.7, imgsz=None, classes=None, device=None, verbose=False, **_):
        xyxy, cf, cls = self._detect(img_bgr, float(conf), float(iou), imgsz, device)
        xyxy = np.asarray(xyxy, np.float32).reshape(-1, 4)
        cf = np.asarray(cf, np.float32).reshape(-1)
        cls = np.asarray(cls).reshape(-1).astype(np.int64)
        keep = cf >= conf
        if classes is not None:
            keep &= np.isin(cls, list(classes))
        return [Result(Boxes(xyxy[keep], cf[keep], cls[keep]))]


# ====================================================================== Faster R-CNN (torchvision)
class TorchvisionDetector(ExternalDetector):
    """Model detection của torchvision.models.detection (fasterrcnn_resnet50_fpn[_v2],
    fasterrcnn_mobilenet_v3_large_fpn, retinanet_*, fcos_*, ...).

    options:
      builder:   tên hàm dựng trong torchvision.models.detection (mặc định fasterrcnn_resnet50_fpn)
      num_classes: số lớp lúc train, TÍNH CẢ NỀN (mặc định = id lớn nhất trong classes + 1)
      min_size / max_size: cỡ ảnh lúc train (torchvision mặc định 800 / 1333)
      state_key: khóa chứa state_dict trong checkpoint (mặc định tự tìm: model / state_dict / model_state_dict)
      trust_pickle: true nếu file là cả đối tượng model (torch.save(model)) chứ không phải state_dict.
        Chỉ bật với file của nhóm: nạp pickle có thể chạy code tùy ý.
      max_det: số box tối đa mỗi ảnh (mặc định 300; torchvision mặc định 100 là ít với cảnh cổng đông)
    """

    framework = "torchvision"

    def __init__(self, weights, classes, options=None):
        super().__init__(weights, classes, options)
        import torch
        import torchvision
        o = self.options
        builder = o.get("builder", "fasterrcnn_resnet50_fpn")
        fn = getattr(torchvision.models.detection, builder, None)
        if fn is None:
            raise ValueError(f"torchvision không có model '{builder}'")
        n_cls = int(o.get("num_classes", max(self.names) + 1))
        obj = load_checkpoint(self.weights, trust_pickle=bool(o.get("trust_pickle", False)))
        if isinstance(obj, torch.nn.Module):
            model = obj
        else:
            kw = {"weights": None, "weights_backbone": None, "num_classes": n_cls}
            for k in ("min_size", "max_size"):
                if k in o:
                    kw[k] = int(o[k])
            model = fn(**kw)
            model.load_state_dict(find_state_dict(obj, o.get("state_key")))
        if hasattr(model, "roi_heads"):
            model.roi_heads.detections_per_img = int(o.get("max_det", 300))
        elif hasattr(model, "detections_per_img"):
            model.detections_per_img = int(o.get("max_det", 300))
        self.model = model.eval()
        self._dev = None

    def _detect(self, img_bgr, conf, iou, imgsz, device):
        import torch
        dev = torch_device(device)
        if dev != self._dev:
            self.model.to(dev)
            self._dev = dev
        rh = getattr(self.model, "roi_heads", None)
        if rh is not None:                     # ngưỡng và NMS bên trong Faster R-CNN
            rh.score_thresh, rh.nms_thresh = min(conf, 0.05), iou
        elif hasattr(self.model, "score_thresh"):
            self.model.score_thresh, self.model.nms_thresh = min(conf, 0.05), iou
        x = torch.from_numpy(np.ascontiguousarray(img_bgr[:, :, ::-1])).permute(2, 0, 1).float().div(255).to(dev)
        with torch.inference_mode():
            out = self.model([x])[0]
        return out["boxes"].cpu().numpy(), out["scores"].cpu().numpy(), out["labels"].cpu().numpy()


def load_checkpoint(path: str, trust_pickle: bool = False):
    """torch.load an toàn: mặc định chỉ nạp tensor (weights_only). File là cả đối tượng model thì phải bật
    trust_pickle trong models.yaml."""
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:                     # noqa: BLE001
        if not trust_pickle:
            raise ValueError(
                f"Không nạp được {Path(path).name} ở chế độ an toàn (chỉ tensor). Nếu file là cả model "
                f"(torch.save(model)), nhờ bạn train lưu lại bằng torch.save(model.state_dict(), ...) hoặc đặt "
                f"options: {{trust_pickle: true}} nếu chắc chắn file do nhóm tạo. Lỗi gốc: {e}") from e
        return torch.load(path, map_location="cpu", weights_only=False)


def find_state_dict(obj, key: str | None = None) -> dict:
    if key:
        return obj[key]
    if isinstance(obj, dict):
        for k in ("model", "state_dict", "model_state_dict", "model_state"):
            if k in obj and isinstance(obj[k], dict):
                return obj[k]
        if all(hasattr(v, "shape") for v in obj.values()):
            return obj
    raise ValueError("Checkpoint không có state_dict (thử options.state_key)")


# ====================================================================== RF-DETR (gói rfdetr của Roboflow)
class RFDETRDetector(ExternalDetector):
    """RF-DETR (pip install rfdetr). DETR không cần NMS nên bỏ qua iou.

    options:
      variant: lớp trong gói rfdetr đã dùng lúc train: RFDETRNano / RFDETRSmall / RFDETRMedium / RFDETRBase /
               RFDETRLarge (mặc định RFDETRBase). Sai biến thể thì nạp trọng số lỗi lệch kích thước.
      resolution: cỡ ảnh lúc train nếu khác mặc định của biến thể
      num_classes: số lớp lúc train (mặc định tự đọc từ checkpoint)
    Lưu ý id lớp: dataset COCO xuất từ Roboflow thường có lớp cha id 0 (tên project) và các lớp thật từ 1.
    Khai báo `classes` đúng id mà model trả ra (xem docs/add_model.md, mục kiểm tra lớp).
    """

    framework = "rfdetr"

    def __init__(self, weights, classes, options=None):
        super().__init__(weights, classes, options)
        if importlib.util.find_spec("rfdetr") is None:
            raise ImportError("Chưa cài RF-DETR: pip install rfdetr (xem docs/add_model.md)")
        rfdetr = importlib.import_module("rfdetr")
        o = self.options
        variant = o.get("variant", "RFDETRBase")
        cls = getattr(rfdetr, variant, None)
        if cls is None:
            raise ValueError(f"Gói rfdetr không có '{variant}'")
        kw = {"pretrain_weights": self.weights}
        for k in ("resolution", "num_classes"):
            if k in o:
                kw[k] = int(o[k])
        if "device" in o:
            kw["device"] = o["device"]
        self.model = cls(**kw)

    def _detect(self, img_bgr, conf, iou, imgsz, device):
        from PIL import Image
        det = self.model.predict(Image.fromarray(np.ascontiguousarray(img_bgr[:, :, ::-1])), threshold=conf)
        return det.xyxy, det.confidence, det.class_id


# ====================================================================== code tự viết
class CustomDetector(ExternalDetector):
    """Framework khác (detectron2, mmdetection, YOLOX, ...): viết một file python có lớp

        class MyDetector:
            def __init__(self, weights: str, options: dict): ...
            def detect(self, img_bgr, conf: float, iou: float):  # -> (xyxy N x 4, conf N, id lớp N)

    rồi khai báo options: {adapter: "adapters/my_detector.py:MyDetector"} (đường dẫn tương đối gốc repo)."""

    framework = "custom"

    def __init__(self, weights, classes, options=None):
        super().__init__(weights, classes, options)
        spec = self.options.get("adapter")
        if not spec or ":" not in spec:
            raise ValueError("framework custom cần options.adapter = 'đường/dẫn/file.py:TênLớp'")
        file, name = spec.rsplit(":", 1)
        from gatecount.paths import REPO
        path = Path(file) if Path(file).is_absolute() else REPO / file
        mod_spec = importlib.util.spec_from_file_location(f"gatecount_adapter_{path.stem}", path)
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        self.impl = getattr(mod, name)(self.weights, self.options)

    def _detect(self, img_bgr, conf, iou, imgsz, device):
        return self.impl.detect(img_bgr, conf, iou)


ADAPTERS = {"torchvision": TorchvisionDetector, "rfdetr": RFDETRDetector, "custom": CustomDetector}


def load_external(framework: str, weights: str, classes: dict, options: dict | None = None):
    """Nạp detector ngoài ultralytics (cache theo framework + trọng số + khai báo)."""
    if framework not in ADAPTERS:
        raise ValueError(f"framework '{framework}' không hỗ trợ; dùng một trong {FRAMEWORKS}")
    return _load_cached(framework, str(weights), json.dumps(classes or {}, sort_keys=True, default=str),
                        json.dumps(options or {}, sort_keys=True, default=str))


@lru_cache(maxsize=4)
def _load_cached(framework: str, weights: str, classes_json: str, options_json: str):
    return ADAPTERS[framework](weights, json.loads(classes_json), json.loads(options_json))
