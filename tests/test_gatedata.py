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


def test_stratified_subset_proportional_and_reproducible():
    """exp07: 260 ảnh cổng từ 480 ảnh cổng của exp02, chia theo tỉ lệ từng video, tái lập được."""
    counts = {"v1": 37, "v2": 37, "v3": 109, "v4": 117, "v5": 50, "v7": 65, "v8": 65}
    by = {v: [f"{v}_f{i:06d}.jpg" for i in range(n)] for v, n in counts.items()}
    a = bgd.stratified_subset(by, 260, seed=0)
    assert len(a) == len(set(a)) == 260
    got = {v: sum(1 for x in a if x.startswith(v + "_")) for v in counts}
    assert got == {"v1": 20, "v2": 20, "v3": 59, "v4": 64, "v5": 27, "v7": 35, "v8": 35}
    assert a == bgd.stratified_subset(by, 260, seed=0)
    assert a != bgd.stratified_subset(by, 260, seed=1)
    with pytest.raises(ValueError):
        bgd.stratified_subset(by, 481)


def test_write_lists_ctrl_and_scene_tests(tmp_path):
    """train_ctrl480 = mọi ảnh train cảnh mới + ảnh cổng bù cho đủ số ảnh cổng; test tách theo cảnh;
    data yaml mới chỉ khác data.yaml ở đúng một khóa."""
    items = ([dict(name=f"v1_f{i:06d}.jpg", split="train", video_id="v1", scene="gate") for i in range(6)]
             + [dict(name=f"v3_f{i:06d}.jpg", split="train", video_id="v3", scene="gate") for i in range(4)]
             + [dict(name=f"v11_f{i:06d}.jpg", split="train", video_id="v11", scene="lane") for i in range(3)]
             + [dict(name="v16_f000000.jpg", split="val", video_id="v16", scene="lane"),
                dict(name="v6_f000000.jpg", split="test", video_id="v6", scene="gate"),
                dict(name="v12_f000000.jpg", split="test", video_id="v12", scene="gatehigh"),
                dict(name="v13_f000000.jpg", split="test", video_id="v13", scene="basement")])
    (tmp_path / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                        "nc: 3\nnames: [person, bicycle, motorbike]\n", encoding="utf-8")
    n = bgd.write_lists(items, tmp_path)
    assert n == {"train_ctrl480": 10, "test_basement": 1, "test_gate": 1, "test_gatehigh": 1}
    lines = (tmp_path / "train_ctrl480.txt").read_text(encoding="utf-8").split()
    assert all(ln.startswith("./images/train/") for ln in lines)
    assert sum("v11_" in ln for ln in lines) == 3                    # đủ mọi ảnh lối giữ xe
    assert sum("v1_" in ln for ln in lines) == 4 and sum("v3_" in ln for ln in lines) == 3   # 7 = 10 - 3
    base = yaml.safe_load((tmp_path / "data.yaml").read_text(encoding="utf-8"))
    ctrl = yaml.safe_load((tmp_path / "data_ctrl480.yaml").read_text(encoding="utf-8"))
    assert ctrl == {**base, "train": "train_ctrl480.txt"}
    th = yaml.safe_load((tmp_path / "data_test_gatehigh.yaml").read_text(encoding="utf-8"))
    assert th == {**base, "test": "test_gatehigh.txt"}
    assert (tmp_path / "test_gatehigh.txt").read_text(encoding="utf-8") == "./images/test/v12_f000000.jpg\n"
    assert bgd.write_lists([i for i in items if i["scene"] == "gate"], tmp_path / "x") == {}   # gate_v1: không ghi gì
