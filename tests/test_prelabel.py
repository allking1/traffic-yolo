"""Test luật gộp nhãn tự động (scripts/prelabel.py). Không cần model: dùng box giả."""
from pathlib import Path

import numpy as np
import pytest
import yaml

import prelabel as pl
from gatecount.paths import REPO


def d(*rows):
    """Tạo dets (N, 6) từ các bộ (x1, y1, x2, y2, conf)."""
    return np.array([[*r, 0] for r in rows], float).reshape(-1, 6)


def test_class_config_and_index():
    names = yaml.safe_load((REPO / "configs/data/gate_classes_legacy5.yaml").read_text(encoding="utf-8"))["names"]
    assert names == ["person", "bicycle", "motorbike", "car", "large_vehicle"]
    assert pl.CLS["motorbike"] == 2


def test_geometry():
    a, b = np.array([[0, 0, 10, 10]]), np.array([[5, 0, 15, 10]])
    assert pl.iou(a, b)[0, 0] == pytest.approx(50 / 150)
    assert pl.ioa(a, b)[0, 0] == pytest.approx(0.5)
    kept = pl.nms_agnostic(d((0, 0, 10, 10, 0.9), (1, 0, 11, 10, 0.8), (50, 50, 60, 60, 0.7)), 0.7)
    assert kept[:, 4].tolist() == [0.9, 0.7]


def test_is_rider():
    bike = np.array([100, 150, 160, 200])
    assert pl.is_rider(np.array([110, 90, 150, 180]), bike)          # người ngồi trên xe
    assert not pl.is_rider(np.array([170, 90, 200, 200]), bike)      # người đứng bên cạnh
    assert not pl.is_rider(np.array([140, 90, 200, 190]), bike)      # chồng một phần nhưng tâm lệch khỏi xe
    assert not pl.is_rider(np.array([110, 210, 150, 300]), bike)     # người ở phía dưới (gần camera hơn)


def test_merge_rider_removed_and_pedestrian_kept():
    moto = d((100, 80, 170, 200, 0.8))                       # exp01: xe + người lái
    coco = {"person": d((110, 80, 160, 170, 0.9),            # người lái -> bỏ
                        (300, 50, 340, 200, 0.9)),           # người đi bộ -> giữ
            "motorcycle": d((100, 140, 170, 200, 0.8))}      # chiếc xe (đã nằm trong box exp01 -> không thêm)
    out, st = pl.merge(moto, coco)
    cls = sorted(out[:, 5].astype(int).tolist())
    assert cls == [pl.CLS["person"], pl.CLS["motorbike"]]
    assert st["person_removed_rider"] == 1 and st["moto_added_from_coco"] == 0


def test_merge_keeps_motorbike_when_rider_hides_wheels():
    # người lái phủ phần trên box xe máy (IoU ~0.6), COCO không thấy bánh xe vì bị che -> vẫn giữ motorbike
    moto = d((100, 80, 170, 200, 0.6))
    coco = {"person": d((100, 80, 170, 160, 0.7))}
    out, st = pl.merge(moto, coco)
    assert out[:, 5].astype(int).tolist() == [pl.CLS["motorbike"]]
    assert st["moto_dropped_as_pedestrian"] == 0 and st["person_removed_rider"] == 1


def test_merge_drops_exp01_motorbike_that_is_pedestrian():
    moto = d((300, 50, 340, 200, 0.5))                       # exp01 nhận nhầm người đi bộ là motorbike
    coco = {"person": d((300, 52, 341, 200, 0.9))}           # COCO thấy người, không có xe
    out, st = pl.merge(moto, coco)
    assert out[:, 5].astype(int).tolist() == [pl.CLS["person"]]
    assert st["moto_dropped_as_pedestrian"] == 1


def test_merge_adds_missed_motorbike_with_rider_and_bicycle_union():
    coco = {"motorcycle": d((100, 150, 160, 200, 0.7)),
            "bicycle": d((400, 150, 440, 200, 0.6)),
            "person": d((110, 90, 150, 180, 0.9), (405, 100, 435, 185, 0.9))}
    out, st = pl.merge(d(), coco)
    assert st["moto_added_from_coco"] == 1 and st["bicycle_merged_rider"] == 1
    assert st["person_removed_rider"] == 2
    m = out[out[:, 5] == pl.CLS["motorbike"]][0]
    b = out[out[:, 5] == pl.CLS["bicycle"]][0]
    assert m[:4].tolist() == [100, 90, 160, 200]             # box xe máy mở rộng lên bao người lái
    assert b[:4].tolist() == [400, 100, 440, 200]
    assert not (out[:, 5] == pl.CLS["person"]).any()


def test_merge_car_and_large_vehicle():
    out, _ = pl.merge(d(), {"car": d((0, 0, 50, 30, 0.9)), "bus": d((100, 0, 200, 80, 0.8)),
                            "truck": d((300, 0, 400, 80, 0.8))})
    assert sorted(out[:, 5].astype(int).tolist()) == [pl.CLS["car"]] + [pl.CLS["large_vehicle"]] * 2


def test_visible_fraction_and_yolo_lines():
    img = np.zeros((100, 200, 3), np.uint8)
    img[:, :100] = 120                                        # nửa trái trong ROI
    assert pl.visible_fraction(img, np.array([50, 0, 150, 100])) == pytest.approx(0.5)
    lines = pl.to_yolo_lines(d((0, 0, 100, 50, 0.9)) + [0, 0, 0, 0, 0, 2], 200, 100)
    assert lines == ["2 0.250000 0.250000 0.500000 0.500000"]
    assert pl.to_yolo_lines(d((10, 10, 11, 50, 0.9)), 200, 100) == []  # box quá hẹp bị bỏ


def test_split_coco_person_threshold():
    cd = np.array([[0, 0, 1, 1, 0.28, 0], [0, 0, 1, 1, 0.28, 2], [0, 0, 1, 1, 0.5, 2]], float)
    out = pl.split_coco(cd, conf_coco=0.35, conf_person=0.25)
    assert len(out["person"]) == 1 and len(out["car"]) == 1 and len(out["bus"]) == 0


def test_prelabel_missing_inputs(tmp_path):
    with pytest.raises(SystemExit, match="Không thấy"):
        pl.main(["--frames-zip", str(tmp_path / "x.zip"), "--out-zip", str(tmp_path / "o.zip")])
