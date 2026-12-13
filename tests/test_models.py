"""configs/models.yaml và ánh xạ lớp theo tên (src/gatecount/models.py)."""
import pytest
import yaml

from gatecount.models import ClassMap, ModelSpec, load_registry


def test_registry_valid_and_one_default():
    reg = load_registry()
    assert reg.default.key == "exp06"
    assert {"exp02", "exp06", "exp07", "b0_v8s"} <= {m.key for m in reg.models}
    for m in reg.models:
        assert 0 < m.conf < 1
        assert set(m.test) <= set(reg.test_columns), m.key


def test_descriptions_name_buildings():
    reg = load_registry()
    md = reg.get("exp06").describe_md(reg.test_columns)
    assert "D3" in md and "D7" in md and "C8" in md and "0.467" in md
    assert "C8" in reg.get("exp02").unseen


def test_registry_rejects_bad_files(tmp_path):
    base = {"key": "a", "name": "A", "weights": "x.pt", "arch": "v8", "init": "coco", "imgsz": 640,
            "conf": 0.3, "train_data": "d", "note": ""}
    cases = [
        [dict(base, default=True), dict(base, default=True)],         # trùng key
        [dict(base, default=True, conf=1.5)],                        # conf ngoài (0, 1)
        [dict(base)],                                                # không có default
        [{k: v for k, v in base.items() if k != "train_data"} | {"default": True}],  # thiếu trường
    ]
    for models in cases:
        p = tmp_path / "m.yaml"
        p.write_text(yaml.safe_dump({"models": models}), encoding="utf-8")
        with pytest.raises(ValueError):
            load_registry(p)


def test_missing_weights_marked_unavailable():
    m = ModelSpec(key="x", name="x", weights="nowhere/none/best.pt")
    assert not m.available and "chưa có trọng số" in m.describe_md()
    assert ModelSpec(key="y", name="y", weights="yolo_not_local_xyz.pt").available  # tên chuẩn: tự tải


def test_classmap_team_model():
    cm = ClassMap({0: "person", 1: "bicycle", 2: "motorbike"})
    assert cm.ids == [0, 1, 2] and cm(2) == "motorbike" and cm.missing == []


def test_classmap_coco_alias_and_ignores_others():
    names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus"}
    cm = ClassMap(names)
    assert cm.ids == [0, 1, 3] and cm(3) == "motorbike" and cm(2) is None


def test_classmap_errors_without_known_classes():
    with pytest.raises(ValueError):
        ClassMap(["car", "truck"])
    assert ClassMap(["person"]).missing == ["bicycle", "motorbike"]


def test_lfs_pointer_is_not_available(tmp_path):
    """Clone khi máy chưa có git-lfs: file trọng số chỉ là con trỏ ~130 byte -> coi như chưa có trọng số."""
    from gatecount.models import ModelSpec, is_lfs_pointer
    ptr = tmp_path / "exp06.pt"
    ptr.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:" + "0" * 64 + "\nsize 22547882\n")
    real = tmp_path / "real.pt"
    real.write_bytes(b"\x80\x02" + b"0" * 4000)
    assert is_lfs_pointer(ptr) and not is_lfs_pointer(real) and not is_lfs_pointer(tmp_path / "missing.pt")
    assert not ModelSpec(key="p", name="p", weights=str(ptr)).available
    assert ModelSpec(key="r", name="r", weights=str(real)).available


def test_committed_weights_are_lfs_tracked():
    """Trọng số trong weights/ đi qua Git LFS (.gitattributes), không vào git thường (giới hạn 100 MB của GitHub)."""
    from gatecount.paths import REPO
    attrs = (REPO / ".gitattributes").read_text(encoding="utf-8")
    for pat in ("weights/*.pt", "weights/*.pth"):
        assert f"{pat} filter=lfs diff=lfs merge=lfs -text" in attrs
