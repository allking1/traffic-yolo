"""Adapter cho giao dien traffic-yolo: Faster R-CNN VGG16 stride 8 (nhom 4).

Khai bao trong configs/models.yaml (muc frcnn-vgg16):

    framework: custom
    weights: weights/frcnn_vgg16_ft_soict.pt
    conf: 0.125                        # = nguong thap nhat trong conf_per_class, xem duoi
    classes: {0: person, 1: motorbike, 2: bicycle}
    options:
      adapter: "adapters/frcnn_vgg16/adapter.py:FasterRCNNVGG16"
      conf_per_class: {person: 0.225, motorbike: 0.300, bicycle: 0.125}
      nms_iou: 0.3

Giao dien (docs/add_model.md muc 8):
    __init__(weights: str, options: dict)
    detect(img_bgr, conf, iou, device=None) -> (xyxy Nx4 theo pixel anh GOC, scores N, class_ids N)
    classes: list ten lop theo id model tra ra (gatecount doi chieu voi `classes` trong models.yaml)

Thu muc nay la mot package (import tuong doi). gatecount nap no thanh package rieng
(gatecount/detectors.py, _import_adapter), khong them gi vao sys.path.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

if __package__ in (None, ""):          # chay truc tiep file nay de tu kiem tra
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "frcnn_vgg16"

from . import common
from . import faster_rcnn as F

# Thu tu lop cua model nay. KHAC traffic-yolo (1=bicycle, 2=motorbike) va khac
# trong so COCO. gatecount kiem tra danh sach nay khop khoa `classes` trong models.yaml.
CLASSES = ["person", "motorbike", "bicycle"]

# Tham so suy dien, trung voi luc cham diem. Doi mot truong thi so chay thuc te
# khong con la so trong MODEL_CARD.
INFER = dict(short=600, max_size=1000, amp=True, score_thr=0.001, topk=200,
             no_bbox_reg=False, nms_thr=0.3, pre_nms_test=6000,
             post_nms_test=300, rpn_nms=0.7, roi_chunk=2048)

# Nguong chon theo F1 tren val gate_v2 (155 anh, IoU 0.5). Xem MODEL_CARD muc 4.
CONF_PER_CLASS = {"person": 0.225, "motorbike": 0.300, "bicycle": 0.125}


class FasterRCNNVGG16:
    def __init__(self, weights, options=None):
        o = dict(options or {})
        self.classes = list(o.get("class_names", CLASSES))
        common.set_classes(self.classes)

        cfg = dict(INFER)
        for k in cfg:                       # cho phep ghi de tung truong qua options
            if k in o:
                cfg[k] = o[k]
        # NMS cua model nay la 0.3 tung lop. Tham so `iou` cua giao dien KHONG
        # duoc dung: thang 0.7 cua YOLO se lam model nha hop trung va dem du.
        cfg["nms_thr"] = float(o.get("nms_iou", cfg["nms_thr"]))
        self._amp = bool(cfg["amp"])
        self.infer = SimpleNamespace(**cfg)

        cpc = dict(CONF_PER_CLASS)
        extra = o.get("conf_per_class") or {}
        unknown = [k for k in extra if k not in self.classes]
        if unknown:                         # go nham ten lop -> nguong 0, im lang nha het hop rac
            raise ValueError(f"conf_per_class co lop {unknown} khong thuoc {self.classes}")
        cpc.update(extra)
        self.conf_per_class = np.array([float(cpc.get(c, 0.0)) for c in self.classes])

        # weights_only: chi nap tensor, khong chay pickle tuy y. File la dict
        # {arch, sd, it, stride} nen nap duoc o che do an toan.
        ck = torch.load(str(weights), map_location="cpu", weights_only=True)
        sd = ck["sd"] if isinstance(ck, dict) and "sd" in ck else ck
        stride = int(ck.get("stride", 8)) if isinstance(ck, dict) else 8
        arch = ck.get("arch", o.get("arch", "vgg16")) if isinstance(ck, dict) else o.get("arch", "vgg16")
        self.net = F.FasterRCNN(arch, len(self.classes), pretrained=False, stride=stride)
        self.net.load_state_dict(sd)        # strict: sai so lop / stride la bao loi lech kich thuoc
        self.net.eval()
        self.dev = None
        self._to(o.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        print(f"[frcnn_vgg16] {weights} · {arch} stride {stride} · it {ck.get('it', '?')} · "
              f"{len(self.classes)} lop {self.classes} · NMS {self.infer.nms_thr} · conf/lop "
              f"{ {c: float(t) for c, t in zip(self.classes, self.conf_per_class)} }")

    def _to(self, dev):
        dev = torch.device(dev)
        if dev != self.dev:
            self.net.to(dev)
            self.dev = dev
            # autocast trong faster_rcnn.detect la autocast("cuda"): chi bat tren CUDA
            self.infer.amp = self._amp and dev.type == "cuda"

    @torch.no_grad()
    def detect(self, img_bgr, conf=0.0, iou=None, device=None):
        if device is not None:
            self._to(device)
        # faster_rcnn.detect dat tensor len bien cap module F.DEV; dat lai moi lan
        # de dung thiet bi cua model nay.
        F.DEV = self.dev
        common.set_classes(self.classes)
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        boxes, scores, labels, _ = F.detect(self.net, rgb, self.infer)
        if len(scores) == 0:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int)
        labels = labels.astype(int)
        # Nguong hieu luc = max(nguong cua giao dien, nguong rieng cua lop).
        thr = np.maximum(float(conf or 0.0), self.conf_per_class[labels])
        keep = scores >= thr
        return (boxes[keep].astype(np.float32),
                scores[keep].astype(np.float32),
                labels[keep])


if __name__ == "__main__":                 # tu kiem tra: adapter.py <ckpt> <anh>
    m = FasterRCNNVGG16(sys.argv[1])
    im = cv2.imread(sys.argv[2])
    b, s, l = m.detect(im, conf=0.0)
    names = [m.classes[i] for i in l]
    print(f"{sys.argv[2]}: {len(b)} hop  " +
          "  ".join(f"{c}={names.count(c)}" for c in m.classes))
    print("box dau:", None if not len(b) else [round(float(v), 1) for v in b[0]],
          "anh:", im.shape[1], "x", im.shape[0])
