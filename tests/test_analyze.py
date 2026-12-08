"""Hàm ghép box của scripts/analyze_test.py (dùng cho phân tích lỗi và sai số đếm)."""
import numpy as np
import pytest

import analyze_test as at


def g(boxes, cls):
    return {"boxes": np.array(boxes, float).reshape(-1, 4), "cls": np.array(cls, int), "w": 1920, "h": 1080}


def p(boxes, cls, conf):
    return {"boxes": np.array(boxes, float).reshape(-1, 4), "cls": np.array(cls, int), "conf": np.array(conf, float)}


def test_box_iou():
    assert at.box_iou(np.array([[0, 0, 10, 10.]]), np.array([[5, 0, 15, 10.]]))[0, 0] == pytest.approx(50 / 150, 1e-6)
    assert at.box_iou(np.zeros((0, 4)), np.array([[0, 0, 1, 1.]])).shape == (0, 1)


def test_greedy_match_class_aware_and_one_to_one():
    gt = g([[0, 0, 10, 10], [20, 0, 30, 10]], [0, 2])
    pr = p([[0, 0, 10, 10], [1, 0, 11, 10], [20, 0, 30, 10]], [0, 0, 0], [0.9, 0.8, 0.7])
    gm, pm = at.greedy_match(gt, pr)
    assert gm.tolist() == [True, False]          # motorbike chỉ có dự đoán sai lớp -> không ghép
    assert pm.tolist() == [True, False, False]   # box trùng thứ hai là FP


def test_per_image_tp_and_threshold_analysis():
    gt = g([[0, 0, 10, 10], [20, 0, 30, 10]], [0, 1])
    pr = p([[0, 0, 10, 10], [20, 0, 30, 10], [50, 50, 60, 60]], [0, 2, 0], [0.9, 0.8, 0.5])
    tp = at.per_image_tp(gt, pr)
    assert tp[:, 0].tolist() == [True, False, False]
    res = at.threshold_analysis([gt], [pr], 0.3, ["person", "bicycle", "motorbike"], 960)
    pc = res["per_class"]
    assert pc["person"]["TP"] == 1 and pc["person"]["FP_nen"] == 1
    assert pc["bicycle"]["FN_nham_lop"] == 1 and res["confusions"] == {"bicycle->motorbike": 1}
    assert pc["person"]["count_bias_per_img"] == 1.0   # đếm được 2 person, thật có 1
