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


def test_scene_of_and_find_run(tmp_path):
    (tmp_path / "manifest.csv").write_text("file,split,scene\na.jpg,test,gatehigh\nb.jpg,test,basement\n",
                                           encoding="utf-8")
    assert at.scene_of(tmp_path) == {"a.jpg": "gatehigh", "b.jpg": "basement"}
    assert at.scene_of(tmp_path / "none") == {}
    r1, r2 = tmp_path / "r1", tmp_path / "r2"
    (r2 / "exp02_x" / "weights").mkdir(parents=True)
    (r2 / "exp02_x" / "weights" / "best.pt").write_bytes(b"x")
    r1.mkdir()
    assert at.find_run([r1, r2], "exp02_x") == r2 / "exp02_x"
    with pytest.raises(SystemExit, match="exp06_y"):
        at.find_run([r1, r2], "exp06_y")


def test_bootstrap_paired_within_scene_and_pair_stats():
    """Model A đúng hết, model B bỏ sót hết person: hiệu AP person > 0 ở mọi mẫu; chỉ lấy mẫu trong nhóm idx."""
    gts = [g([[0, 0, 10, 10]], [0]) for _ in range(6)]
    a = [p([[0, 0, 10, 10]], [0], [0.9]) for _ in range(6)]
    b = [p([[50, 50, 60, 60]], [0], [0.9]) for _ in range(6)]
    tps = {m: [at.per_image_tp(x, y) for x, y in zip(gts, prs)] for m, prs in (("A", a), ("B", b))}
    bs = at.bootstrap(gts, {"A": a, "B": b}, tps, 3, n_boot=20, idx=[0, 1, 2],
                      names=["person", "bicycle", "motorbike"])
    assert np.allclose(bs["A"]["AP50-95 person"], 1.0) and np.allclose(bs["B"]["AP50-95 person"], 0.0)
    assert np.isnan(bs["A"]["AP50-95 bicycle"]).all()          # lớp không có trong nhóm -> nan, không làm hỏng CI
    d = at.pair_stats(bs, [("A", "B")], ["AP50-95 person", "AP50-95 bicycle"])["A - B"]
    assert d["AP50-95 person"]["ci95"][0] > 0.99 and d["AP50-95 person"]["P(a>b)"] == 1.0
    assert "AP50-95 bicycle" not in d


def test_presets_gate_v2_pairs_use_known_models():
    models, pairs = at.PRESETS["gate_v2"]
    assert all(a in models and b in models for a, b in pairs)
    assert pairs[0] == ("exp06 (gate_v2, 700)", "exp02 (gate_v1, 480)")      # so sánh chính của câu hỏi 2
    assert {r for r, _ in models.values()} >= {"exp06_y8s_960_gatev2_coco", "exp07_y8s_960_gatev2ctrl480_coco"}


def test_block_keys_group_by_video_and_window():
    import block_bootstrap as bb
    gts = [{"name": n, "video": n.split("_")[0]} for n in ("v13_a", "v13_b", "v13_c", "v14_a")]
    t = {"v13_a": 3.0, "v13_b": 29.0, "v13_c": 31.0, "v14_a": 3.0}
    assert bb.blocks_of(gts, t, 30) == [("v13", 0), ("v13", 0), ("v13", 1), ("v14", 0)]


def test_newscene_groups_cover_new_videos_once():
    """Câu hỏi 1: mỗi video mới ở đúng một nhóm; nhóm gate là test gate_v1 (v6 + v9); 4 model đều có sẵn."""
    import eval_newscene as en
    vids = [v for vs, _ in en.GROUPS.values() for v in vs]
    assert sorted(vids) == sorted(["v6", "v9", "v11", "v12", "v13", "v14", "v15", "v16"])
    imgs = [{"video": v} for v in ("v1", "v6", "v11", "v13", "v14", "v16")]
    g = en.select_groups(imgs)
    assert g["gate"] == [1] and g["lane_day"] == [2] and g["basement"] == [3, 4] and g["lane_night"] == [5]
    assert all(m in at.MODELS for m in en.MODELS) and all(a in en.MODELS and b in en.MODELS for a, b in en.PAIRS)


def test_metrics_tables_rows_diffs_and_few_classes():
    import metrics_tables as mt

    def m(p, b, mo):
        return {"mAP50": 0.5, "mAP50-95": 0.4, "P": 0.8, "R": 0.7,
                "per_class": {"person": {"AP50": p, "AP50-95": p - 0.2}, "bicycle": {"AP50": b, "AP50-95": b - 0.2},
                              "motorbike": {"AP50": mo, "AP50-95": mo - 0.2}}}
    a, b = mt.row_values(m(0.9, 0.5, 0.7)), mt.row_values(m(0.8, 0.6, 0.7))
    assert a["mAP50 P+M"] == pytest.approx(0.8) and a["mAP50-95 P+M"] == pytest.approx(0.6)
    md = mt.group_table("T", {"images": 5, "instances": {"person": 100, "bicycle": 4, "motorbike": 50}},
                        {"A": a, "B": b}, [("A", "B")])
    assert "| *A − B* |" in md and "+0.100" in md                 # hiệu person AP50
    assert "0.500*" in md and "bicycle dưới 30 instance" in md    # lớp ít mẫu bị đánh dấu
    assert "**0.900**" in md                                      # tốt nhất cột person AP50 in đậm
