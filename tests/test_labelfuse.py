"""Test gộp nhãn khởi đầu (src/gatecount/labelfuse.py) và đóng zip Roboflow (scripts/build_roboflow_zip.py)."""
import zipfile
from collections import Counter

import numpy as np
import pytest

import build_roboflow_zip as brz
from gatecount import labelfuse as F


def test_video_id_of_handles_two_digit_ids():
    assert F.video_id_of("v10_f000120_t002.0s.jpg") == "v10"
    assert F.video_id_of("v1_f000000_t000.0s.jpg") == "v1"
    with pytest.raises(ValueError):
        F.video_id_of("frame_001.jpg")


def test_rf_name_replaces_every_dot_in_stem():
    assert F.rf_name("v3_f006356_t106.0s.jpg") == "v3_f006356_t106-0s.jpg"
    assert F.rf_name("v10_f005400_t090.1s.jpg") == "v10_f005400_t090-1s.jpg"


def test_iou_ioa_area():
    a, b = (0, 0, 10, 10), (5, 0, 15, 10)
    assert F.area(a) == 100
    assert abs(F.iou(a, b) - 50 / 150) < 1e-9
    assert F.ioa((2, 2, 4, 4), a) == 1.0


def test_fuse_takes_yolo_geometry_and_adds_confident_yolo_only():
    rf = [("motorbike", (100, 100, 200, 200)), ("person", (500, 500, 540, 600))]
    pool = [{"cls": "motorbike", "box": (105, 102, 198, 205), "conf": 0.8},   # khớp VLM
            {"cls": "motorbike", "box": (800, 800, 900, 900), "conf": 0.35},  # chỉ YOLO, đủ ngưỡng 0.30
            {"cls": "person", "box": (10, 10, 30, 60), "conf": 0.2}]          # chỉ YOLO, dưới ngưỡng 0.40
    out = F.fuse(rf, pool)
    by_src = Counter(d["src"] for d in out)
    assert by_src == {"both": 1, "rf_only": 1, "yolo_only": 1}
    both = next(d for d in out if d["src"] == "both")
    assert both["box"] == (105, 102, 198, 205)


def test_fuse_relabels_bicycle_motorbike_by_confident_yolo():
    out = F.fuse([("bicycle", (0, 0, 100, 100))], [{"cls": "motorbike", "box": (2, 2, 100, 100), "conf": 0.7}])
    assert out[0]["cls"] == "motorbike"
    out = F.fuse([("bicycle", (0, 0, 100, 100))], [{"cls": "motorbike", "box": (2, 2, 100, 100), "conf": 0.3}])
    assert out[0]["cls"] == "bicycle"


def test_dedup_prefers_human_then_both_and_drops_inside_box():
    st = Counter()
    boxes = [{"cls": "person", "box": (0, 0, 50, 100), "src": "rf_only", "conf": 0},
             {"cls": "person", "box": (1, 1, 50, 100), "src": "both", "conf": 0.9},
             {"cls": "motorbike", "box": (0, 0, 100, 100), "src": "both", "conf": 0.9},
             {"cls": "motorbike", "box": (10, 10, 50, 50), "src": "yolo_only", "conf": 0.4}]
    out = F.dedup(boxes, st)
    assert sorted((d["cls"], d["src"]) for d in out) == [("motorbike", "both"), ("person", "both")]
    assert st["dedup_iou"] == 1 and st["dedup_inside"] == 1


def test_min_size():
    st = Counter()
    out = F.min_size([{"cls": "person", "box": (0, 0, 10, 14)}, {"cls": "person", "box": (0, 0, 10, 40)}], st)
    assert len(out) == 1 and st["too_small_person"] == 1


def test_clip_to_roi_and_cut_by_edge():
    m = np.zeros((1080, 1920), np.uint8)
    m[:, :1000] = 255                                # ROI = nửa trái
    nb, vis = F.clip_to_roi((900, 100, 1100, 200), m)
    assert nb == (900, 100, 1000, 200) and abs(vis - 0.5) < 1e-6
    assert F.clip_to_roi((1200, 100, 1300, 200), m)[1] == 0.0
    assert F.cut_by_edge((900, 100, 1000, 200), m)    # cạnh phải chạm vùng ngoài ROI
    assert not F.cut_by_edge((100, 100, 200, 200), m)
    assert F.cut_by_edge((0, 100, 50, 200), m)        # chạm mép ảnh


def test_fuse_image_drops_box_mostly_outside_roi():
    m = np.zeros((1080, 1920), np.uint8)
    m[:, :1000] = 255
    rf = [("person", (960, 100, 1060, 300)), ("person", (100, 100, 140, 200))]  # người đầu: chỉ 40% trong ROI
    st = Counter()
    out = F.fuse_image(rf, [], "v1_f000000_t000.0s.jpg", m, st)
    assert len(out) == 1 and out[0]["box"] == (100, 100, 140, 200)
    assert st["outside_roi_person_rf_only"] == 1


def test_size_model_and_fragment_rules():
    rng = np.random.default_rng(0)
    ys = rng.uniform(300, 1080, 200)
    samples = {("S", "motorbike"): [(y, np.exp(0.004 * y + 5) * rng.uniform(0.9, 1.1)) for y in ys]}
    sm = F.SizeModel()
    sm.fit(samples)
    a, b, _ = sm.coef[("S", "motorbike")]
    assert abs(a - 0.004) < 5e-4
    exp_area = np.exp(0.004 * 800 + 5)
    side = exp_area ** 0.5
    assert abs(sm.ratio("S", "motorbike", (0, 800 - side, side, 800)) - 1) < 0.1
    assert sm.ratio("S", "bicycle", (0, 700, 10, 800)) is not None   # xe đạp mượn model xe máy
    assert sm.ratio("X", "person", (0, 0, 1, 1)) is None

    d = {"cls": "motorbike", "src": "both", "conf": 0.9}
    assert F.fragment_reason(d, 0.1, False, 0.22, 0.25) == "tiny"
    assert F.fragment_reason({**d, "conf": 0.5}, 0.21, False, 0.22, 0.25) == "small"
    assert F.fragment_reason(d, 0.21, False, 0.22, 0.25) is None        # conf cao thì tha
    assert F.fragment_reason(d, 0.3, True, 0.22, 0.25) == "cut"
    assert F.fragment_reason({**d, "src": "yolo_only", "conf": 0.4}, 2.5, False, 0.22, 0.25) == "oversize"
    assert F.fragment_reason({**d, "cls": "bicycle"}, 0.01, True, 0.22, 0.25) is None   # mặc định tắt
    assert F.fragment_reason({**d, "cls": "bicycle"}, 0.15, False, 0.22, 0.25, frag_bicycle=0.2) == "tiny"
    assert F.fragment_reason({**d, "cls": "bicycle"}, 0.3, True, 0.22, 0.25, frag_bicycle=0.2) is None
    assert F.fragment_reason({**d, "src": "human"}, 0.01, True, 0.22, 0.25) is None


def test_yolo_lines_clamps_and_uses_roboflow_class_order():
    line = F.yolo_lines([{"cls": "person", "box": (-5, 0, 100, 1080)}])[0].split()
    assert line[0] == "2"                                 # bicycle=0, motorbike=1, person=2
    x1 = (float(line[1]) - float(line[3]) / 2) * 1920
    assert x1 >= 0.49


def test_build_zip_uses_roboflow_names_split_folders_and_skips(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    names = ["v10_f000001_t000.0s", "v10_f000061_t001.0s", "v6_f000001_t000.0s"]
    for n in names:
        (tmp_path / "images" / f"{n}.jpg").write_bytes(b"jpg")
        (tmp_path / "labels" / f"{n}.txt").write_text("2 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    (tmp_path / "manifest.csv").write_text(f"file,split\n{names[0]}.jpg,val\n{names[1]}.jpg,val\n{names[2]}.jpg,test\n",
                                           encoding="utf-8")
    out = tmp_path / "x.zip"
    n = brz.build(tmp_path, out, tmp_path / "labels", skip={"v10_f000061_t001.0s.jpg"})
    assert n == {"valid": 1, "test": 1}
    zn = zipfile.ZipFile(out).namelist()
    assert "valid/images/v10_f000001_t000-0s.jpg" in zn and "valid/labels/v10_f000001_t000-0s.txt" in zn
    assert "test/images/v6_f000001_t000-0s.jpg" in zn
    assert "bicycle, motorbike, person" in zipfile.ZipFile(out).read("data.yaml").decode()
    assert brz.build(tmp_path, tmp_path / "y.zip", only={f"{names[2]}.jpg"}) == {"test": 1}   # chỉ ảnh
    (tmp_path / "manifest.csv").unlink()
    assert brz.build(tmp_path, tmp_path / "z.zip") == {"train": 3}   # manifest cũ không có split -> train


def test_cut_sides():
    m = np.zeros((1080, 1920), np.uint8)
    m[200:, :1000] = 255                               # ROI: bỏ dải trên và nửa phải
    assert F.cut_sides((100, 200, 200, 300), m) == {"top"}
    assert F.cut_sides((900, 500, 1000, 600), m) == {"right"}
    assert F.cut_sides((100, 1000, 200, 1080), m) == {"bottom"}     # chạm mép dưới ảnh
    assert F.cut_sides((100, 500, 200, 600), m) == set()


def test_keep_head_cut_only_when_top_intact():
    """Lối giữ xe (08/12, 10/12): người bị mép dưới cắt, hoặc đầu+vai dẹt sát vùng đen -> giữ; bị mép trên cắt
    (chỉ còn chân) hoặc dải mỏng cao ở mép phải -> bỏ."""
    m = np.zeros((1080, 1920), np.uint8)
    m[100:, :1900] = 255                                # dải trên và dải phải ngoài ROI
    # mẫu fit SizeModel: cùng diện tích 60x200 ở nhiều độ cao -> kỳ vọng ~12000 px ở mọi y
    big = [{"cls": "person", "box": (x, y, x + 60, y + 200), "src": "both", "conf": 0.9}
           for x in range(0, 1800, 160) for y in (250, 450, 650, 850)]
    head = {"cls": "person", "box": (400, 1020, 460, 1080), "src": "both", "conf": 0.8}    # mép dưới, nhỏ
    legs = {"cls": "person", "box": (600, 100, 660, 160), "src": "both", "conf": 0.8}      # mép trên, nhỏ
    weak = {"cls": "person", "box": (800, 1020, 860, 1080), "src": "rf_only", "conf": 0.0}
    side = {"cls": "person", "box": (1880, 600, 1900, 780), "src": "both", "conf": 0.8}     # mép phải, dải mỏng
    flat = {"cls": "person", "box": (1840, 600, 1900, 650), "src": "both", "conf": 0.8}     # mép phải, đầu+vai dẹt
    for keep, expect in ((False, set()), (True, {"head", "flat"})):
        per = {"a.jpg": [dict(b) for b in big] + [dict(head), dict(legs), dict(weak), dict(side), dict(flat)]}
        st = Counter()
        F.filter_fragments(per, lambda n: "S", lambda n: m, 0.22, 0.25, st, 0.0, keep)
        kept = {("head" if d["box"] == head["box"] else "legs" if d["box"] == legs["box"]
                 else "weak" if d["box"] == weak["box"] else "side" if d["box"] == side["box"]
                 else "flat" if d["box"] == flat["box"] else "big")
                for d in per["a.jpg"]}
        assert kept - {"big"} == expect, (keep, kept)
        assert ("kept_head_cut_person" in st) == keep
