"""Test dựng gate_vN từ export Roboflow: đổi tên, ánh xạ lớp theo tên, đối chiếu tập."""
import csv

import pytest
import yaml

import build_gate_dataset as bgd
from gatecount.gatedata import check_label_line, remap_label_lines, roboflow_to_manifest_name, video_id_of
from gatecount.paths import REPO

RF = ["bicycle", "motorbike", "person"]        # thứ tự chữ cái của Roboflow
GATE = ["person", "bicycle", "motorbike"]      # thứ tự chính thức


def test_official_class_order():
    names = yaml.safe_load((REPO / "configs/data/gate_classes.yaml").read_text(encoding="utf-8"))["names"]
    assert names == GATE


@pytest.mark.parametrize("rf, orig", [
    ("v1_f000000_t000-0s_jpg.rf.858c7a47b2ab387120eaca5f554348d6.jpg", "v1_f000000_t000.0s.jpg"),
    ("v10_f000480_t008-0s_jpg.rf.ade2b5e5a2c37e62ef6337aa0ac1b3e8.jpg", "v10_f000480_t008.0s.jpg"),
    ("v5_f028962_t483-0s_jpg.rf.0a1b.jpg", "v5_f028962_t483.0s.jpg"),
])
def test_roboflow_to_manifest_name(rf, orig):
    assert roboflow_to_manifest_name(rf) == orig


def test_roboflow_name_rejects_unknown_pattern():
    with pytest.raises(ValueError):
        roboflow_to_manifest_name("v1_f000000_t000.0s.jpg")


def test_video_id_handles_two_digits():
    assert video_id_of("v10_f000180_t003.0s.jpg") == "v10"
    assert video_id_of("v1_f000180_t003.0s.jpg") == "v1"


def test_remap_by_name():
    lines = ["0 0.5 0.5 0.1 0.1", "1 0.2 0.2 0.1 0.1", "2 0.3 0.3 0.1 0.2", ""]
    assert remap_label_lines(lines, RF, GATE) == [
        "1 0.5 0.5 0.1 0.1",   # bicycle -> 1
        "2 0.2 0.2 0.1 0.1",   # motorbike -> 2
        "0 0.3 0.3 0.1 0.2",   # person -> 0
    ]


def test_remap_unknown_class_and_bad_line():
    with pytest.raises(ValueError, match="car"):
        remap_label_lines(["0 0.5 0.5 0.1 0.1"], ["car", *RF], GATE)
    with pytest.raises(ValueError, match="ngoài khoảng"):
        remap_label_lines(["3 0.5 0.5 0.1 0.1"], RF, GATE)
    with pytest.raises(ValueError, match="5 trường"):
        remap_label_lines(["0 0.5 0.5 0.1"], RF, GATE)


def test_check_label_line():
    assert check_label_line("0 0.5 0.5 0.1 0.1".split(), 3) is None
    assert check_label_line("0 1.2 0.5 0.1 0.1".split(), 3)
    assert check_label_line("0 0.5 0.5 0 0.1".split(), 3)


def _fake_export(tmp_path, split_of_v5_val="valid"):
    """Export Roboflow nhỏ: v1 (train cả video), v5 giây 483 (val theo videos.yaml), v6 (test)."""
    from PIL import Image
    root = tmp_path / "export"
    files = {"train": ["v1_f000000_t000-0s_jpg.rf.aa.jpg"], "valid": [],
             "test": ["v6_f000360_t006-0s_jpg.rf.cc.jpg"]}
    files[split_of_v5_val].append("v5_f028962_t483-0s_jpg.rf.bb.jpg")
    for d in ("train", "valid", "test"):
        (root / d / "images").mkdir(parents=True, exist_ok=True)
        (root / d / "labels").mkdir(parents=True, exist_ok=True)
    for d, names in files.items():
        for n in names:
            Image.new("RGB", (64, 36)).save(root / d / "images" / n)
            (root / d / "labels" / n.replace(".jpg", ".txt")).write_text("2 0.5 0.5 0.2 0.4\n")
    (root / "data.yaml").write_text("names: ['bicycle', 'motorbike', 'person']\nnc: 3\n")
    man = tmp_path / "manifest.csv"
    with open(man, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "video_id", "t_sec", "wallclock"])
        w.writerow(["v1_f000000_t000.0s.jpg", "v1", "0.0", ""])
        w.writerow(["v5_f028962_t483.0s.jpg", "v5", "482.995", ""])
        w.writerow(["v6_f000360_t006.0s.jpg", "v6", "6.0", ""])
    return root, man


def test_collect_maps_and_checks_split(tmp_path):
    root, man = _fake_export(tmp_path)
    items = bgd.collect(root, bgd.load_manifests([man]), GATE)
    assert {i["name"]: i["split"] for i in items} == {
        "v1_f000000_t000.0s.jpg": "train", "v5_f028962_t483.0s.jpg": "val", "v6_f000360_t006.0s.jpg": "test"}
    assert all(i["lines"] == ["0 0.5 0.5 0.2 0.4"] for i in items)  # person: 2 (Roboflow) -> 0
    st = bgd.compute_stats(items, GATE, 960)
    assert st["instances"]["val"]["person"] == 1


def test_collect_rejects_split_mismatch(tmp_path):
    """Frame v5 giây 483 thuộc val theo videos.yaml; nếu Roboflow để ở test thì phải dừng."""
    root, man = _fake_export(tmp_path, split_of_v5_val="test")
    with pytest.raises(SystemExit, match="videos.yaml nói 'val'"):
        bgd.collect(root, bgd.load_manifests([man]), GATE)
