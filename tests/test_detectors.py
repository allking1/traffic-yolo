"""Detector ngoài ultralytics (src/gatecount/detectors.py): Faster R-CNN torchvision, RF-DETR (gói giả), custom."""
import sys
import types

import cv2
import numpy as np
import pytest
import torch

from gatecount import analyzer as az
from gatecount import detectors as dt
from gatecount.counting import Line
from gatecount.models import ClassMap, load_registry

CLASSES = {1: "person", 2: "bicycle", 3: "motorbike"}      # torchvision: id 0 là nền


@pytest.fixture(autouse=True)
def _clear_cache():
    dt._load_cached.cache_clear()
    yield
    dt._load_cached.cache_clear()


@pytest.fixture
def frcnn_ckpt(tmp_path):
    """Faster R-CNN MobileNet khởi tạo ngẫu nhiên (không tải gì), lưu kiểu state_dict trong khóa 'model'."""
    import torchvision
    m = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None,
                                                                     num_classes=4)
    p = tmp_path / "frcnn.pth"
    torch.save({"model": m.state_dict(), "epoch": 3}, p)
    return p, m


def test_torchvision_loads_state_dict_and_predicts(frcnn_ckpt):
    p, _ = frcnn_ckpt
    det = dt.load_external("torchvision", str(p), CLASSES, {"builder": "fasterrcnn_mobilenet_v3_large_fpn",
                                                            "min_size": 320, "max_size": 640})
    assert det.names == CLASSES and det.model.roi_heads.detections_per_img == 300
    r = det.predict(np.zeros((120, 160, 3), np.uint8), conf=0.0, iou=0.5, classes=[1, 3], device="cpu")[0]
    b = r.boxes
    assert isinstance(b.xyxy, torch.Tensor) and b.xyxy.shape[1] == 4 and len(b) == len(b.conf) == len(b.cls)
    assert set(b.cls.int().tolist()) <= {1, 3}                                # lọc theo classes
    assert det.model.roi_heads.nms_thresh == 0.5                              # iou -> NMS của Faster R-CNN
    assert ClassMap(det.names).ids == [1, 2, 3]


def test_torchvision_full_pickle_needs_trust(tmp_path, frcnn_ckpt):
    _, m = frcnn_ckpt
    p = tmp_path / "full.pt"
    torch.save(m, p)                                                          # cả đối tượng model (pickle)
    with pytest.raises(ValueError, match="trust_pickle"):
        dt.load_external("torchvision", str(p), CLASSES, {"builder": "fasterrcnn_mobilenet_v3_large_fpn"})
    det = dt.load_external("torchvision", str(p), CLASSES, {"trust_pickle": True})
    assert det.model is not None


def test_filter_conf_and_classes():
    class D(dt.ExternalDetector):
        framework = "test"

        def _detect(self, img, conf, iou, imgsz, device):
            return [[0, 0, 5, 5], [1, 1, 6, 6], [2, 2, 8, 8]], [0.9, 0.2, 0.8], [1, 1, 7]

    r = D("w", {1: "person", 7: "car"}).predict(np.zeros((8, 8, 3), np.uint8), conf=0.5, classes=[1])[0]
    assert r.boxes.conf.tolist() == pytest.approx([0.9]) and r.boxes.cls.tolist() == [1.0]
    with pytest.raises(ValueError, match="classes"):
        D("w", {})


def test_rfdetr_with_fake_package(monkeypatch):
    seen = {}

    class FakeRF:
        def __init__(self, **kw):
            seen["init"] = kw

        def predict(self, image, threshold):
            seen["img"], seen["thr"] = np.asarray(image), threshold
            return types.SimpleNamespace(xyxy=np.array([[1, 2, 3, 4], [5, 6, 7, 8]], float),
                                         confidence=np.array([0.9, 0.6]), class_id=np.array([1, 3]))

    mod = types.ModuleType("rfdetr")
    mod.RFDETRSmall = FakeRF
    monkeypatch.setitem(sys.modules, "rfdetr", mod)
    monkeypatch.setattr(dt.importlib.util, "find_spec", lambda name: object())
    det = dt.load_external("rfdetr", "ck.pth", CLASSES, {"variant": "RFDETRSmall", "resolution": 560})
    assert seen["init"] == {"pretrain_weights": "ck.pth", "resolution": 560}
    img = np.zeros((4, 4, 3), np.uint8)
    img[..., 0] = 255                                                         # BGR: xanh dương
    r = det.predict(img, conf=0.5, classes=[1, 2, 3])[0]
    assert seen["thr"] == 0.5 and seen["img"][0, 0].tolist() == [0, 0, 255]  # đưa vào RF-DETR ảnh RGB
    assert r.boxes.cls.tolist() == [1.0, 3.0]


def test_rfdetr_missing_package_message(monkeypatch):
    monkeypatch.setattr(dt.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match="pip install rfdetr"):
        dt.load_external("rfdetr", "ck.pth", CLASSES)


ADAPTER = '''
import numpy as np

class Mover:
    """Một xe máy đi xuống 2 px mỗi frame (vị trí theo độ sáng ảnh = chỉ số frame)."""
    def __init__(self, weights, options):
        self.speed = options.get("speed", 2)

    def detect(self, img_bgr, conf, iou):
        y = 4 + self.speed * int(round(float(img_bgr.mean()) / 8))
        return np.array([[20, y - 6, 30, y]], float), np.array([0.9]), np.array([5])
'''


@pytest.fixture
def tiny_video(tmp_path):
    p = tmp_path / "tiny.avi"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(30):
        w.write(np.full((48, 64, 3), i * 8, np.uint8))
    w.release()
    return p


def test_custom_adapter_runs_full_count_job(tmp_path, tiny_video):
    """framework custom đi hết pipeline: ByteTrack riêng + bộ đếm, như model YOLO."""
    f = tmp_path / "my_adapter.py"
    f.write_text(ADAPTER, encoding="utf-8")
    cfg = az.RunConfig(weights="none", conf=0.5, framework="custom", class_names={5: "motorcycle"},
                       model_options={"adapter": f"{f}:Mover"}, line=Line((0, 24), (64, 24)).to_dict(),
                       margin=2, k=3, confirm=2)
    job = az.CountJob(tiny_video, cfg, tmp_path / "out")
    list(job.run())
    assert job.counter.counts["motorbike"] == {"in": 1, "out": 0}
    again = az.RunConfig.from_json(tmp_path / "out" / "run_config.json")    # JSON: khóa lớp thành chuỗi
    assert again.framework == "custom" and again.class_names == {"5": "motorcycle"}
    job2 = az.CountJob(tiny_video, again, tmp_path / "out2")                 # chạy lại từ run_config.json được
    list(job2.run())
    assert job2.counter.table() == job.counter.table()


def test_registry_validates_external_models(tmp_path):
    base = ("test_columns: {}\nmodels:\n  - {key: a, name: A, weights: w.pt, arch: x, init: x, imgsz: 640, "
            "conf: 0.3, train_data: x, note: x, default: true}\n")
    ok = base + ("  - {key: f, name: F, weights: f.pth, arch: Faster R-CNN, init: x, imgsz: 800, conf: 0.5, "
                 "train_data: x, note: x, framework: torchvision, classes: {1: person, 2: motorbike}, "
                 "options: {builder: fasterrcnn_resnet50_fpn_v2}}\n")
    (tmp_path / "ok.yaml").write_text(ok, encoding="utf-8")
    spec = load_registry(tmp_path / "ok.yaml").get("f")
    rf = spec.run_fields()
    assert rf["framework"] == "torchvision" and rf["class_names"] == {1: "person", 2: "motorbike"}
    assert rf["model_options"] == {"builder": "fasterrcnn_resnet50_fpn_v2"} and "torchvision" in spec.describe_md()
    bad = base + ("  - {key: f, name: F, weights: f.pth, arch: x, init: x, imgsz: 800, conf: 0.5, "
                  "train_data: x, note: x, framework: torchvision}\n")
    (tmp_path / "bad.yaml").write_text(bad, encoding="utf-8")
    with pytest.raises(ValueError, match="classes"):
        load_registry(tmp_path / "bad.yaml")
    (tmp_path / "bad2.yaml").write_text(bad.replace("framework: torchvision", "framework: yolox"), encoding="utf-8")
    with pytest.raises(ValueError, match="framework"):
        load_registry(tmp_path / "bad2.yaml")


def test_torch_device_mapping():
    assert dt.torch_device("0") == "cuda:0" and dt.torch_device("cpu") == "cpu"
    assert dt.torch_device("intel:gpu") == "cpu" and dt.torch_device("mps") == "mps"


# ---------------------------------------------------------------- adapter nhiều file (package) + kiểm tra thứ tự lớp
PKG_MODEL = '''
SCALE = 2.0
'''

PKG_ADAPTER = '''
import numpy as np
from . import netdef            # import tương đối: chỉ chạy được khi thư mục được nạp thành package

class PkgDet:
    classes = ["person", "motorbike", "bicycle"]

    def __init__(self, weights, options):
        self.devices = []

    def detect(self, img_bgr, conf, iou, device=None):
        self.devices.append(device)
        return (np.array([[1, 1, 3, 3], [2, 2, 4, 4]], float) * netdef.SCALE,
                np.array([0.9, 0.8]), np.array([1, 2]))
'''


@pytest.fixture
def pkg_adapter(tmp_path):
    d = tmp_path / "my_pkg"
    d.mkdir()
    (d / "__init__.py").write_text("", encoding="utf-8")
    (d / "netdef.py").write_text(PKG_MODEL, encoding="utf-8")
    (d / "adapter.py").write_text(PKG_ADAPTER, encoding="utf-8")
    yield d / "adapter.py"
    for m in [m for m in sys.modules if m.startswith("gatecount_adapter_my_pkg")]:
        del sys.modules[m]


def test_custom_package_adapter_relative_import_and_device(pkg_adapter):
    before = list(sys.path)
    det = dt.load_external("custom", "w", {0: "person", 1: "motorbike", 2: "bicycle"},
                           {"adapter": f"{pkg_adapter}:PkgDet"})
    assert sys.path == before                                                 # không đụng sys.path
    r = det.predict(np.zeros((8, 8, 3), np.uint8), conf=0.5, device="cpu")[0]
    assert r.boxes.xyxy[0].tolist() == [2, 2, 6, 6] and r.boxes.cls.tolist() == [1.0, 2.0]
    assert det.impl.devices == ["cpu"]                                        # device của giao diện tới adapter
    assert ClassMap(det.names)(1) == "motorbike" and ClassMap(det.names)(2) == "bicycle"


def test_custom_adapter_class_order_mismatch_is_an_error(pkg_adapter):
    with pytest.raises(ValueError, match="Thứ tự lớp"):                      # chép nhầm classes của model YOLO
        dt.load_external("custom", "w", {0: "person", 1: "bicycle", 2: "motorbike"},
                         {"adapter": f"{pkg_adapter}:PkgDet"})


# ---------------------------------------------------------------- Faster R-CNN VGG16 của nhóm 4 (adapters/frcnn_vgg16)
FRCNN_W = az.REPO / "weights" / "frcnn_vgg16_ft_soict.pt"


def _frcnn_spec():
    return load_registry().get("frcnn-vgg16")


def test_frcnn_vgg16_registry_entry():
    s = _frcnn_spec()
    assert s.framework == "custom" and s.classes == {0: "person", 1: "motorbike", 2: "bicycle"}
    assert ClassMap(s.classes).ids == [0, 1, 2] and ClassMap(s.classes).missing == []
    assert s.conf == min(s.options["conf_per_class"].values())                # conf = ngưỡng lớp thấp nhất
    assert "0.225" in s.describe_md() and "IoU **0.3**" in s.describe_md()


def test_frcnn_vgg16_rejects_typo_in_conf_per_class():
    s = _frcnn_spec()
    opts = {**s.options, "conf_per_class": {"person": 0.2, "motorcycle": 0.3}}  # sai tên -> ngưỡng 0 nếu im lặng
    with pytest.raises(ValueError, match="motorcycle"):
        dt.load_external("custom", "khong_co.pt", s.classes, opts)


@pytest.mark.skipif(not FRCNN_W.is_file(), reason="chưa có weights/frcnn_vgg16_ft_soict.pt")
def test_frcnn_vgg16_real_weights_on_frame():
    s = _frcnn_spec()
    det = dt.load_external("custom", str(s.path), s.classes, s.options)
    img = np.zeros((540, 960, 3), np.uint8)
    cv2.rectangle(img, (100, 100), (160, 260), (90, 90, 90), -1)
    r = det.predict(img, conf=0.1, iou=0.7, classes=ClassMap(s.classes).ids, device="cpu")[0]
    b = r.boxes
    thr = np.array([s.options["conf_per_class"][s.classes[int(c)]] for c in b.cls.tolist()])
    assert (b.conf.numpy() >= thr - 1e-6).all()                              # ngưỡng theo lớp được áp dụng
    if len(b):
        assert float(b.xyxy[:, [0, 2]].max()) <= 960 and float(b.xyxy[:, [1, 3]].max()) <= 540  # pixel ảnh gốc
    assert det.impl.infer.nms_thr == 0.3 and det.impl.dev.type == "cpu"


# ---------------------------------------------------------------- ngưỡng theo lớp (chung), RF-DETR: cắt sát, lớp, OpenVINO
class _Fixed(dt.ExternalDetector):
    framework = "test"

    def _detect(self, img, conf, iou, imgsz, device):
        return [[0, 0, 5, 5], [1, 1, 6, 6], [2, 2, 8, 8]], [0.42, 0.42, 0.42], [0, 1, 2]


def test_conf_per_class_floor_and_typo():
    names = {0: "bicycle", 1: "motorbike", 2: "person"}
    d = _Fixed("w", names, {"conf_per_class": {"person": 0.45, "motorbike": 0.40, "bicycle": 0.35}})
    r = d.predict(np.zeros((8, 8, 3), np.uint8), conf=0.1)[0]
    assert r.boxes.cls.tolist() == [0.0, 1.0]                                 # person 0.42 < 0.45 bị loại
    assert len(d.predict(np.zeros((8, 8, 3), np.uint8), conf=0.43)[0].boxes) == 0   # conf giao diện cao hơn
    with pytest.raises(ValueError, match="motorcycle"):
        _Fixed("w", names, {"conf_per_class": {"motorcycle": 0.4}})


def test_nonblack_crop():
    img = np.zeros((100, 200, 3), np.uint8)
    img[30:60, 50:120] = 100
    crop, (x0, y0) = dt.nonblack_crop(img, pad=16)
    assert (x0, y0) == (34, 14) and crop.shape[:2] == (60 - 14 + 16, 120 - 34 + 16)
    full = np.full((50, 50, 3), 90, np.uint8)
    assert dt.nonblack_crop(full)[1] == (0, 0) and dt.nonblack_crop(full)[0] is full       # không vùng đen
    assert dt.nonblack_crop(np.zeros((9, 9, 3), np.uint8))[1] == (0, 0)


def _fake_rfdetr(monkeypatch, seen, class_names=None):
    class FakeRF:
        def __init__(self, **kw):
            self.class_names = class_names

        def predict(self, image, threshold):
            seen.setdefault("sizes", []).append(image.size)
            return types.SimpleNamespace(xyxy=np.array([[1, 2, 3, 4]], float), confidence=np.array([0.9]),
                                         class_id=np.array([1]))

        def export(self, output_dir, **kw):
            seen["export"] = kw
            return f"{output_dir}/m.xml"

    class FakeInference:
        def __init__(self, path, device):
            seen["ov"] = (path, device)

        def predict(self, image, threshold):
            seen["ov_pred"] = True
            return types.SimpleNamespace(xyxy=np.zeros((0, 4)), confidence=np.zeros(0), class_id=np.zeros(0, int))

    mod = types.ModuleType("rfdetr")
    mod.RFDETRLarge, mod.RFDETRInference = FakeRF, FakeInference
    monkeypatch.setitem(sys.modules, "rfdetr", mod)
    monkeypatch.setattr(dt.importlib.util, "find_spec", lambda name: object())


def test_rfdetr_tight_crop_offsets_boxes(monkeypatch):
    seen = {}
    _fake_rfdetr(monkeypatch, seen)
    det = dt.load_external("rfdetr", "ck.pth", {1: "motorbike"}, {"variant": "RFDETRLarge", "tight_crop": True})
    img = np.zeros((100, 200, 3), np.uint8)
    img[40:80, 100:180] = 120                                                 # vùng ROI, ngoài là đen
    r = det.predict(img, conf=0.5, device="cpu")[0]
    assert seen["sizes"] == [(80 + 16 + 16, 40 + 16 + 16)]                    # (w, h) của ảnh đã cắt
    assert r.boxes.xyxy[0].tolist() == [1 + 84, 2 + 24, 3 + 84, 4 + 24]        # cộng lại gốc (84, 24)


def test_rfdetr_class_order_checked_against_checkpoint(monkeypatch):
    _fake_rfdetr(monkeypatch, {}, class_names=["bicycle", "motorbike", "person"])
    dt.load_external("rfdetr", "ck.pth", {0: "bicycle", 1: "motorbike", 2: "person"}, {"variant": "RFDETRLarge"})
    with pytest.raises(ValueError, match="Thứ tự lớp"):                      # chép nhầm thứ tự của YOLO
        dt.load_external("rfdetr", "ck.pth", {0: "person", 1: "bicycle", 2: "motorbike"}, {"variant": "RFDETRLarge"})


def test_rfdetr_openvino_on_intel_device(monkeypatch, tmp_path):
    seen = {}
    _fake_rfdetr(monkeypatch, seen)
    w = tmp_path / "ck.pth"
    w.write_bytes(b"x")
    monkeypatch.setattr("gatecount.devices.OV_ROOT", tmp_path / "ov")
    det = dt.load_external("rfdetr", str(w), {1: "motorbike"}, {"variant": "RFDETRLarge"})
    det.predict(np.zeros((8, 8, 3), np.uint8), conf=0.5, device="intel:gpu")
    assert seen["ov"][1] == "gpu" and seen["ov_pred"] and seen["export"]["format"] == "openvino"
    assert seen["export"]["openvino_precision"] == "float32"
    assert dt.supports_openvino("rfdetr") and dt.supports_openvino("ultralytics")
    assert not dt.supports_openvino("custom") and not dt.supports_openvino("torchvision")


RFDETR_W = az.REPO / "weights" / "rfdetr_large_ds_v2.pth"


def test_rfdetr_large_registry_entry():
    s = load_registry().get("rfdetr-large")
    assert s.framework == "rfdetr" and s.classes == {0: "bicycle", 1: "motorbike", 2: "person"}
    assert s.conf == min(s.options["conf_per_class"].values()) and s.options["tight_crop"] is True
    assert ClassMap(s.classes).missing == []


@pytest.mark.skipif(not RFDETR_W.is_file() or dt.importlib.util.find_spec("rfdetr") is None,
                    reason="chưa có weights/rfdetr_large_ds_v2.pth hoặc chưa cài rfdetr")
def test_rfdetr_large_real_weights_cpu():
    s = load_registry().get("rfdetr-large")
    det = dt.load_external("rfdetr", str(s.path), s.classes, s.options)       # kiểm tra thứ tự lớp với checkpoint
    img = np.zeros((540, 960, 3), np.uint8)
    img[100:400, 200:700] = 110
    r = det.predict(img, conf=0.1, classes=ClassMap(s.classes).ids, device="cpu")[0]
    thr = np.array([s.options["conf_per_class"][s.classes[int(c)]] for c in r.boxes.cls.tolist()])
    assert (r.boxes.conf.numpy() >= thr - 1e-6).all()
