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

import hashlib
import importlib
import importlib.util
import inspect
import json
import re
import sys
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
    if d.startswith("intel"):                 # GPU Intel: PyTorch không dùng được -> CPU (RF-DETR tự chạy OpenVINO)
        return "cpu"
    return "cuda:0" if torch.cuda.is_available() else "cpu"


class ExternalDetector:
    """Lớp chung: con chỉ cần cài `_detect(img_bgr, conf, iou, imgsz, device) -> (xyxy, conf, cls)` với cls là
    id đầu ra của model (khóa của `classes` trong models.yaml).

    options chung cho mọi framework:
      conf_per_class: {tên lớp: ngưỡng} chọn trên val của chính model. Box được giữ khi conf >= max(conf của giao
        diện, ngưỡng của lớp đó). Tên phải đúng tên trong `classes` (gõ sai là báo lỗi, không im lặng về 0).
    """

    framework = "?"
    openvino = False          # True: chạy được trên GPU Intel qua OpenVINO khi giao diện chọn thiết bị đó

    def __init__(self, weights: str, classes: dict, options: dict | None = None):
        if not classes:
            raise ValueError(f"Model {self.framework} cần khai báo 'classes' trong models.yaml "
                             f"(id đầu ra của model -> tên lớp), xem docs/add_model.md")
        self.weights = str(weights)
        self.names = {int(k): str(v) for k, v in classes.items()}
        self.options = dict(options or {})
        cpc = self.options.get("conf_per_class") or {}
        unknown = [k for k in cpc if k not in self.names.values()]
        if unknown:
            raise ValueError(f"conf_per_class có lớp {unknown} không nằm trong classes {self.names}")
        self.class_floor = {i: float(cpc[n]) for i, n in self.names.items() if n in cpc}

    def _detect(self, img_bgr: np.ndarray, conf: float, iou: float, imgsz: int, device):
        raise NotImplementedError

    def predict(self, img_bgr, conf=0.25, iou=0.7, imgsz=None, classes=None, device=None, verbose=False, **_):
        xyxy, cf, cls = self._detect(img_bgr, float(conf), float(iou), imgsz, device)
        xyxy = np.asarray(xyxy, np.float32).reshape(-1, 4)
        cf = np.asarray(cf, np.float32).reshape(-1)
        cls = np.asarray(cls).reshape(-1).astype(np.int64)
        thr = np.array([max(conf, self.class_floor.get(int(c), 0.0)) for c in cls], np.float32)
        keep = cf >= thr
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
      tight_crop: true nếu lúc train ảnh được cắt sát vùng không đen (ảnh đã tô đen ngoài ROI, cắt theo bbox của
        pixel xám > 8, nới 16 px). Suy luận cắt y như vậy rồi cộng lại tọa độ. Ảnh không có vùng đen thì không cắt.
      conf_per_class: xem ExternalDetector.
    Id lớp: lấy từ chính checkpoint (class_names); nếu checkpoint ghi danh sách lớp thì `classes` trong models.yaml
    phải khớp, lệch là báo lỗi ngay (xem docs/add_model.md mục 3.3).

    Thiết bị: PyTorch (CUDA nếu có, không thì CPU). Khi giao diện chọn GPU Intel (device 'intel:gpu'), model được
    export sang OpenVINO bằng chính gói rfdetr (một lần, cache ở work/ov/) rồi chạy trên GPU Intel.
    """

    framework = "rfdetr"
    openvino = True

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
        check_class_order(rfdetr_class_map(self.model), self.names, f"checkpoint {Path(self.weights).name}")
        self.tight_crop = bool(o.get("tight_crop", False))
        self._ov = {}                          # thiết bị OpenVINO -> RFDETRInference

    def _runtime(self, device):
        d = "" if device is None else str(device)
        if not d.startswith("intel"):
            return self.model
        ov_dev = d.split(":", 1)[1] if ":" in d else "gpu"
        if ov_dev not in self._ov:
            from rfdetr import RFDETRInference
            self._ov[ov_dev] = RFDETRInference(str(self._openvino_xml()), device=ov_dev)
        return self._ov[ov_dev]

    def _openvino_xml(self) -> Path:
        """Export OpenVINO một lần cho mỗi file trọng số (theo đường dẫn, cỡ, ngày sửa), cache ở work/ov/."""
        from gatecount.devices import OV_ROOT
        src = Path(self.weights)
        st = src.stat()
        h = hashlib.md5(f"{src.resolve()}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:8]
        stem = re.sub(r"\W", "_", src.stem)
        d = OV_ROOT / f"rfdetr_{stem}_{h}"
        found = sorted(d.glob("*.xml")) if d.is_dir() else []
        if found:
            return found[0]
        # float32: lưu trọng số đủ chính xác; GPU Intel tự chạy f16, đo trên video 4 vẫn khớp 100% box với PyTorch
        return Path(self.model.export(output_dir=str(d), format="openvino", openvino_precision="float32",
                                      openvino_static_shape=True, verbose=False))

    def _detect(self, img_bgr, conf, iou, imgsz, device):
        from PIL import Image
        img, (ox, oy) = nonblack_crop(img_bgr) if self.tight_crop else (img_bgr, (0, 0))
        det = self._runtime(device).predict(Image.fromarray(np.ascontiguousarray(img[:, :, ::-1])), threshold=conf)
        xyxy = np.asarray(det.xyxy, np.float32).reshape(-1, 4) + np.array([ox, oy, ox, oy], np.float32)
        return xyxy, det.confidence, det.class_id


def rfdetr_class_map(model) -> dict | None:
    """{id model trả ra: tên lớp} theo đúng cách gói rfdetr gán tên cho dự đoán (None nếu không đọc được)."""
    try:
        from rfdetr.utilities.class_names import prediction_labels
        return dict(prediction_labels(model).class_id_to_name)
    except Exception:                          # noqa: BLE001  bản rfdetr cũ / gói giả trong test
        names = getattr(model, "class_names", None)
        return dict(enumerate(names)) if isinstance(names, (list, tuple)) else None


def nonblack_crop(img: np.ndarray, thr: int = 8, pad: int = 16):
    """Cắt sát vùng có nội dung (pixel xám > thr), nới pad px, như bước tight ROI crop lúc train RF-DETR.
    Trả về (ảnh cắt, (x0, y0)). Ảnh không có vùng đen (hoặc đen hết) thì trả nguyên ảnh."""
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) > thr
    ys, xs = np.flatnonzero(g.any(1)), np.flatnonzero(g.any(0))
    if len(xs) == 0:
        return img, (0, 0)
    h, w = g.shape
    x0, y0 = max(int(xs[0]) - pad, 0), max(int(ys[0]) - pad, 0)
    x1, y1 = min(int(xs[-1]) + 1 + pad, w), min(int(ys[-1]) + 1 + pad, h)
    if (x0, y0, x1, y1) == (0, 0, w, h):
        return img, (0, 0)
    return img[y0:y1, x0:x1], (x0, y0)


# ====================================================================== code tự viết
class CustomDetector(ExternalDetector):
    """Framework khác (detectron2, mmdetection, YOLOX, ...): viết một file python có lớp

        class MyDetector:
            def __init__(self, weights: str, options: dict): ...
            def detect(self, img_bgr, conf: float, iou: float):  # -> (xyxy N x 4, conf N, id lớp N)

    rồi khai báo options: {adapter: "adapters/my_detector.py:MyDetector"} (đường dẫn tương đối gốc repo).

    Tùy chọn phía adapter:
      - file nằm trong thư mục có __init__.py: thư mục được nạp thành package riêng, nên adapter nhiều file
        dùng được import tương đối (`from . import model`), xem _import_adapter;
      - `detect(..., device=None)`: nhận thiết bị PyTorch mà giao diện chọn ('cuda:0', 'mps', 'cpu');
      - thuộc tính `classes` (list tên lớp theo id model trả ra): được đối chiếu với `classes` trong models.yaml,
        lệch là báo lỗi ngay thay vì đếm xe máy thành xe đạp mà không ai biết."""

    framework = "custom"

    def __init__(self, weights, classes, options=None):
        super().__init__(weights, classes, options)
        spec = self.options.get("adapter")
        if not spec or ":" not in spec:
            raise ValueError("framework custom cần options.adapter = 'đường/dẫn/file.py:TênLớp'")
        file, name = spec.rsplit(":", 1)
        from gatecount.paths import REPO
        path = Path(file) if Path(file).is_absolute() else REPO / file
        mod = _import_adapter(path)
        self.impl = getattr(mod, name)(self.weights, self.options)
        check_class_order(getattr(self.impl, "classes", None), self.names, spec)
        try:
            self._pass_device = "device" in inspect.signature(self.impl.detect).parameters
        except (TypeError, ValueError):
            self._pass_device = False

    def _detect(self, img_bgr, conf, iou, imgsz, device):
        if self._pass_device:
            return self.impl.detect(img_bgr, conf, iou, device=torch_device(device))
        return self.impl.detect(img_bgr, conf, iou)


def _import_adapter(path: Path):
    """Nạp file adapter. File đứng một mình: module rời như trước. File nằm trong thư mục có __init__.py: nạp thư
    mục đó thành package tên `gatecount_adapter_<thư mục>` (đăng ký trong sys.modules, KHÔNG thêm gì vào sys.path)
    rồi import file như module con, để `from . import x` trong adapter chạy được và không va tên module của repo."""
    if not path.is_file():
        raise FileNotFoundError(f"Không thấy file adapter {path}")
    pkg_dir = path.parent
    if not (pkg_dir / "__init__.py").is_file():
        mod_spec = importlib.util.spec_from_file_location(f"gatecount_adapter_{path.stem}", path)
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        return mod
    pkg = "gatecount_adapter_" + re.sub(r"\W", "_", pkg_dir.name)
    if pkg not in sys.modules:
        ps = importlib.util.spec_from_file_location(pkg, pkg_dir / "__init__.py",
                                                    submodule_search_locations=[str(pkg_dir)])
        pm = importlib.util.module_from_spec(ps)
        sys.modules[pkg] = pm
        try:
            ps.loader.exec_module(pm)
        except BaseException:
            del sys.modules[pkg]
            raise
    return importlib.import_module(f"{pkg}.{path.stem}")


def check_class_order(adapter_classes, names: dict, where: str = "adapter") -> None:
    """Adapter / checkpoint tự khai lớp (list: id = vị trí; dict: {id: tên}) thì phải khớp `classes` của models.yaml."""
    if isinstance(adapter_classes, (list, tuple)):
        adapter_classes = dict(enumerate(adapter_classes))
    if not isinstance(adapter_classes, dict) or not adapter_classes:
        return
    own = {int(i): str(n).lower() for i, n in adapter_classes.items()}
    bad = {i: n for i, n in names.items() if own.get(i) != n.lower()}
    if bad:
        raise ValueError(f"Thứ tự lớp của {where} {adapter_classes} khác `classes` trong "
                         f"models.yaml {names}. Ghép sai thì xe máy bị đếm thành lớp khác mà không có lỗi nào "
                         f"báo: sửa `classes` theo đúng thứ tự adapter trả ra (docs/add_model.md mục 3.3).")


ADAPTERS = {"torchvision": TorchvisionDetector, "rfdetr": RFDETRDetector, "custom": CustomDetector}


def supports_openvino(framework: str) -> bool:
    """Framework chạy được trên GPU Intel qua OpenVINO: YOLO (ultralytics) và RF-DETR (gói rfdetr tự export)."""
    fw = framework or "ultralytics"
    return fw == "ultralytics" or bool(getattr(ADAPTERS.get(fw), "openvino", False))


def load_external(framework: str, weights: str, classes: dict, options: dict | None = None):
    """Nạp detector ngoài ultralytics (cache theo framework + trọng số + khai báo)."""
    if framework not in ADAPTERS:
        raise ValueError(f"framework '{framework}' không hỗ trợ; dùng một trong {FRAMEWORKS}")
    return _load_cached(framework, str(weights), json.dumps(classes or {}, sort_keys=True, default=str),
                        json.dumps(options or {}, sort_keys=True, default=str))


@lru_cache(maxsize=4)
def _load_cached(framework: str, weights: str, classes_json: str, options_json: str):
    return ADAPTERS[framework](weights, json.loads(classes_json), json.loads(options_json))
