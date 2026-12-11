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
