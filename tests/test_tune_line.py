"""scripts/tune_line.py: sinh ứng viên vạch quanh vạch mồi, cắt theo ROI/khung hình, chọn c, m trong vùng ổn định."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("shapely")
import tune_line as tl  # noqa: E402


def test_seed_candidates_oriented_and_clipped():
    roi = [[0, 200], [1920, 200], [1920, 1080], [0, 1080]]
    cands = tl.seed_candidates([[600, 500], [1300, 500]], roi, (0.0, 1.0), 1080)
    assert len(cands) == 25
    for c in cands:
        ln = c["line"]
        assert ln.normal @ np.array([0.0, 1.0]) >= 0            # phía VÀO = xuống dưới
        for x, y in (ln.p1, ln.p2):
            assert 0 <= x <= 1920 and 200 - 1e-6 <= y <= 1080
    base = [c for c in cands if c["q"] == 0 and c["angle"] == 0][0]["line"]
    assert base.p1[1] == pytest.approx(500) and base.length == pytest.approx(700 * 1.15)


def test_clip_to_frame_even_when_roi_extends_outside():
    seg = tl.clip_to_roi(np.array([-500.0, 600]), np.array([2500.0, 600]), [[-600, 0], [2600, 0], [2600, 1200],
                                                                              [-600, 1200]])
    assert seg is not None and 0 <= seg[0][0] <= 2 and 1918 <= seg[1][0] <= 1920


def test_pick_plateau_prefers_robust_values_within_tolerance():
    rows = []
    for c in tl.C_SEC:
        for m in tl.M_PCT:
            rows.append({"c_sec": c, "m_pct": m, "clean": 100.0 - (5 if m >= 2.0 else 0)})
    c, m = tl.pick_plateau(pd.DataFrame(rows))
    assert c == max(tl.C_SEC) and m == 1.5          # m 2-3% kém 5% -> loại; trong vùng tốt lấy c, m lớn nhất
