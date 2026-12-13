"""Danh sách model (configs/models.yaml), mô tả hiển thị, ánh xạ lớp theo TÊN, cache model đã nạp.

Ánh xạ theo tên (không theo chỉ số) để mọi model đều dùng được:
- model của nhóm: 0 person, 1 bicycle, 2 motorbike;
- model COCO gốc: 0 person, 1 bicycle, 3 motorcycle (-> motorbike), cùng 77 lớp khác bị bỏ qua.

Model ngoài ultralytics (Faster R-CNN, RF-DETR, ...): khai báo `framework`, `classes`, `options`
(xem gatecount/detectors.py và docs/add_model.md).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from gatecount.counting import CLASSES
from gatecount.paths import REPO

DEFAULT_REGISTRY = REPO / "configs" / "models.yaml"
ALIASES = {"person": "person", "pedestrian": "person", "people": "person",
           "bicycle": "bicycle", "motorbike": "motorbike", "motorcycle": "motorbike", "motor": "motorbike"}
REQUIRED = ("key", "name", "weights", "arch", "init", "imgsz", "conf", "train_data", "note")
LFS_HEADER = b"version https://git-lfs"


def is_lfs_pointer(path: str | Path) -> bool:
    """File chỉ là con trỏ Git LFS (~130 byte) chứ chưa phải trọng số thật: clone khi máy chưa có git-lfs."""
    p = Path(path)
    try:
        if p.stat().st_size > 1024:
            return False
        with p.open("rb") as f:
            return f.read(len(LFS_HEADER)) == LFS_HEADER
    except OSError:
        return False


@dataclass
class ModelSpec:
    key: str
    name: str
    weights: str
    arch: str = "?"
    init: str = "?"
    imgsz: int = 960
    conf: float = 0.25
    train_data: str = "?"
    val_data: str = "?"
    unseen: str = "?"
    test: dict = field(default_factory=dict)
    note: str = ""
    default: bool = False
    framework: str = "ultralytics"     # ultralytics | torchvision | rfdetr | custom
    classes: dict | None = None        # {id đầu ra của model: tên lớp}; bắt buộc nếu không phải ultralytics
    options: dict = field(default_factory=dict)

    def run_fields(self) -> dict:
        """Các trường RunConfig xác định model (dùng chung cho giao diện và CLI)."""
        return {"weights": str(self.path), "model_key": self.key, "framework": self.framework,
                "class_names": dict(self.classes) if self.classes else None,
                "model_options": dict(self.options) if self.options else None}

    @property
    def path(self) -> Path | str:
        """Đường dẫn trọng số. Tên chuẩn (vd. yolov8s.pt) mà không có file ở gốc repo -> để ultralytics tự tải."""
        p = Path(self.weights)
        if p.is_absolute():
            return p
        if len(p.parts) > 1 or (REPO / p).is_file():
            return REPO / p
        return self.weights

    @property
    def available(self) -> bool:
        p = self.path
        return isinstance(p, str) or (Path(p).is_file() and not is_lfs_pointer(p))

    @classmethod
    def custom(cls, weights: str | Path) -> "ModelSpec":
        p = Path(weights)
        return cls(key=f"custom:{p.name}", name=f"Tự chọn: {p.name}", weights=str(p.resolve()),
                   note="Model ngoài danh sách: không có thông tin dữ liệu train và số test.")

    def describe_md(self, columns: dict | None = None) -> str:
        """Thẻ mô tả (markdown) cho giao diện."""
        fw = "" if self.framework == "ultralytics" else f" · framework **{self.framework}**"
        lines = [f"**{self.name}**" + ("" if self.available else "  — ⚠ chưa có trọng số trên máy"),
                 f"- Kiến trúc: {self.arch}{fw} · khởi tạo: {self.init} · imgsz {self.imgsz} · conf gợi ý **{self.conf}**",
                 f"- Dữ liệu train: {self.train_data}",
                 f"- Dữ liệu val: {self.val_data}",
                 f"- Chưa từng thấy: {self.unseen}"]
        if self.test:
            cols = columns or {}
            cells = " · ".join(f"{cols.get(k, k)}: **{v:.3f}**" for k, v in self.test.items())
            lines.append(f"- Test (mAP50-95 person + motorbike): {cells}")
        if self.note:
            lines.append(f"- Nhận xét: {self.note}")
        cpc = self.options.get("conf_per_class") if self.options else None
        if cpc:
            cells = " · ".join(f"{k} **{float(v):.3f}**" for k, v in cpc.items())
            lines.append(f"- Ngưỡng conf theo lớp (adapter áp dụng): {cells}. Ô conf chỉ có tác dụng khi cao hơn "
                         f"ngưỡng của lớp.")
        if self.options and "nms_iou" in self.options:
            lines.append(f"- NMS riêng của model: IoU **{float(self.options['nms_iou'])}** theo từng lớp "
                         f"(không dùng 0.7 của YOLO).")
        if self.framework == "rfdetr":
            lines.append("- Model ngoài ultralytics: PyTorch (GPU NVIDIA nếu có, không thì CPU); chọn GPU Intel thì "
                         "chạy OpenVINO (export một lần ở work/ov/). Không có NMS. Ô imgsz không áp dụng, cỡ ảnh "
                         "theo checkpoint.")
        elif self.framework != "ultralytics":
            lines.append("- Model ngoài ultralytics: chạy bằng PyTorch (GPU NVIDIA nếu có, không thì CPU; không chạy "
                         "được OpenVINO). Ô imgsz không áp dụng, cỡ ảnh theo `options` trong models.yaml.")
        return "\n".join(lines)


@dataclass
class Registry:
    models: list[ModelSpec]
    test_columns: dict

    def get(self, key: str) -> ModelSpec:
        for m in self.models:
            if m.key == key:
                return m
        raise KeyError(f"Không có model '{key}' trong configs/models.yaml")

    def keys(self) -> list[str]:
        return [m.key for m in self.models]

    @property
    def default(self) -> ModelSpec:
        return next(m for m in self.models if m.default)


def load_registry(path: str | Path = DEFAULT_REGISTRY) -> Registry:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    models = []
    for i, d in enumerate(cfg["models"]):
        miss = [k for k in REQUIRED if k not in d]
        if miss:
            raise ValueError(f"models.yaml: model thứ {i} ({d.get('key')}) thiếu trường {miss}")
        if not 0 < float(d["conf"]) < 1:
            raise ValueError(f"models.yaml: conf của {d['key']} phải nằm trong (0, 1)")
        fw = d.get("framework", "ultralytics")
        if fw not in ("ultralytics", "torchvision", "rfdetr", "custom"):
            raise ValueError(f"models.yaml: framework '{fw}' của {d['key']} không hỗ trợ")
        if fw != "ultralytics":
            cls = d.get("classes") or {}
            if not cls:
                raise ValueError(f"models.yaml: {d['key']} ({fw}) phải khai báo classes: {{id: tên lớp}}")
            if not any(str(n).lower() in ALIASES for n in cls.values()):
                raise ValueError(f"models.yaml: classes của {d['key']} không có lớp nào trong {CLASSES}")
        models.append(ModelSpec(**d))
    keys = [m.key for m in models]
    if len(set(keys)) != len(keys):
        raise ValueError("models.yaml: key bị trùng")
    if sum(m.default for m in models) != 1:
        raise ValueError("models.yaml: phải có đúng một model default: true")
    return Registry(models, cfg.get("test_columns", {}))


class ClassMap:
    """Ánh xạ chỉ số lớp của model -> lớp chuẩn (person / bicycle / motorbike)."""

    def __init__(self, names: dict[int, str] | list[str]):
        if isinstance(names, (list, tuple)):
            names = dict(enumerate(names))
        self.to_canon = {int(i): ALIASES[n.lower()] for i, n in names.items() if n.lower() in ALIASES}
        found = set(self.to_canon.values())
        if not found:
            raise ValueError(f"Model không có lớp nào trong {CLASSES} (lớp của model: {list(names.values())[:10]}...)")
        self.missing = [c for c in CLASSES if c not in found]

    @property
    def ids(self) -> list[int]:
        """Chỉ số lớp truyền cho `classes=` của ultralytics (bỏ qua lớp không dùng ngay từ NMS)."""
        return sorted(self.to_canon)

    def __call__(self, idx: int) -> str | None:
        return self.to_canon.get(int(idx))


@lru_cache(maxsize=4)
def load_model(path: str):
    """Nạp YOLO một lần cho mỗi đường dẫn (giao diện đổi qua lại model không phải nạp lại).
    Đường dẫn .pt (PyTorch) hoặc thư mục *_openvino_model (OpenVINO) đều được; task ghi rõ là detect
    vì model export không phải lúc nào cũng tự đoán được task."""
    from ultralytics import YOLO
    return YOLO(path, task="detect")
