"""Lõi đếm qua vạch (src/gatecount/counting.py): mỗi tình huống trong bảng của docs/demo_guide.md một test.

Vạch chuẩn: P1 = (0, 500), P2 = (1000, 500). Pháp tuyến n = (0, 1) -> phía VÀO là y > 500 (đi xuống).
Dải trễ m = 10 px.
"""
import numpy as np
import pytest

from gatecount.counting import IN, OUT, Line, LineCounter, Obs, anchor_of

LINE = Line((0, 500), (1000, 500))


def box(x, y, w=20, h=40):
    """Box có điểm neo (tâm cạnh đáy) tại (x, y)."""
    return (x - w / 2, y - h, x + w / 2, y)


def make(**kw):
    kw.setdefault("margin", 10)
    kw.setdefault("k", 1)
    kw.setdefault("confirm", 2)
    return LineCounter(LINE, **kw)


def run(counter, tracks, start_frame=0, finish=True):
    """tracks: {tid: (cls, [ (x, y) | None, ... ])}. Mọi track chạy song song theo frame; None = không thấy."""
    n = max(len(p) for _, p in tracks.values())
    emitted = []
    for i in range(n):
        obs = []
        for tid, (cls, path) in tracks.items():
            if i < len(path) and path[i] is not None:
                obs.append(Obs(tid, cls, 0.9, box(*path[i])))
        emitted += counter.update(start_frame + i, (start_frame + i) / 10, obs)
    if finish:
        counter.finish()
    return emitted


def ys(*values, x=500):
    return [(x, y) for y in values]


def total(c, direction):
    return sum(c.counts[g][direction] for g in c.counts)


# ---------------------------------------------------------------- hình học
def test_line_side_and_normal():
    assert LINE.signed_dist((10, 600)) == pytest.approx(100)
    assert LINE.side((10, 505), 10) == 0 and LINE.side((10, 520), 10) == 1 and LINE.side((10, 480), 10) == -1
    assert np.allclose(LINE.normal, [0, 1])
    assert LINE.flipped().signed_dist((10, 600)) == pytest.approx(-100)


def test_line_crossed_by_segment_only():
    assert LINE.crossed_by((500, 400), (500, 600))
    assert not LINE.crossed_by((1100, 400), (1100, 600))     # ngoài đầu mút
    assert not LINE.crossed_by((500, 400), (500, 450))       # cùng phía


def test_line_rejects_degenerate_and_roundtrip():
    with pytest.raises(ValueError):
        Line((1, 1), (1, 1))
    assert Line.from_dict(LINE.to_dict()) == LINE


def test_anchor_is_bottom_center():
    assert anchor_of((10, 20, 30, 80)).tolist() == [20, 80]


# ---------------------------------------------------------------- bảng tình huống
def test_case1_in_then_leave_frame():
    c = make()
    run(c, {1: ("motorbike", ys(*range(400, 720, 20)))})
    assert c.counts["motorbike"] == {IN: 1, OUT: 0}


def test_case2_uturn_counts_in_and_out_with_flag():
    c = make()
    run(c, {1: ("motorbike", ys(400, 450, 520, 560, 600, 560, 520, 450, 400))})
    assert c.counts["motorbike"] == {IN: 1, OUT: 1}
    assert all(e.uturn for e in c.counted_events())
    assert c.n_uturn_tracks() == 1
    assert [r for r in c.table() if r["group"] == "motorbike"][0]["net"] == 0


def test_case3_in_out_in_alternates():
    c = make()
    run(c, {1: ("motorbike", ys(400, 550, 600, 450, 400, 550, 600))})
    assert c.counts["motorbike"] == {IN: 2, OUT: 1}
    assert [e.direction for e in c.counted_events()] == [IN, OUT, IN]


def test_case4_poke_one_frame_not_counted():
    c = make()
    run(c, {1: ("person", ys(450, 480, 520, 480, 450, 420))})
    assert total(c, IN) == total(c, OUT) == 0


def test_case5_jitter_inside_band_not_counted():
    c = make()
    run(c, {1: ("person", ys(450, *([495, 505] * 20)))})
    assert total(c, IN) == total(c, OUT) == 0


def test_case6_jitter_across_band_edges_needs_confirmation():
    c = make()
    run(c, {1: ("person", ys(*([485, 515] * 20)))})
    assert total(c, IN) == total(c, OUT) == 0
    c2 = make()                        # chờ sát vạch rồi đi qua thật (2 frame ở phía mới)
    run(c2, {1: ("person", ys(*([485, 515] * 5), 485, 520, 540, 560))})
    assert c2.counts["pedestrian"] == {IN: 1, OUT: 0}


def test_case6_band_frames_do_not_reset_confirmation():
    c = make()
    run(c, {1: ("person", ys(450, 520, 505, 530, 560))})   # 520 (+1), 505 (trong dải), 530 (+1) -> đủ 2
    assert c.counts["pedestrian"][IN] == 1


def test_case7_go_around_endpoint_not_counted_but_side_updates():
    c = make()
    path = [(1100, y) for y in (400, 450, 550, 600)] + [(500, y) for y in (600, 550, 450, 400)]
    run(c, {1: ("motorbike", path)})
    assert c.counts["motorbike"] == {IN: 0, OUT: 1}


def test_case8_born_inside_never_counts_birth_side():
    c = make()
    run(c, {1: ("person", ys(600, 650, 700, 800))})
    assert total(c, IN) == 0
    c2 = make()
    run(c2, {1: ("person", ys(600, 650, 450, 400))})
    assert c2.counts["pedestrian"] == {IN: 0, OUT: 1}


def test_case9_id_switch_after_crossing_no_double_count():
    c = make()
    run(c, {1: ("motorbike", ys(400, 450, 530, 560)),
            2: ("motorbike", [None] * 4 + ys(580, 620, 700))})
    assert c.counts["motorbike"] == {IN: 1, OUT: 0}


def test_case10_id_switch_during_crossing_is_missed():
    """Giới hạn đã biết: ID cũ mất ở ngoài, ID mới sinh ở trong -> sót một lượt."""
    c = make()
    run(c, {1: ("motorbike", ys(400, 450, 485)),
            2: ("motorbike", [None] * 3 + ys(520, 600, 700))})
    assert total(c, IN) == 0


def test_case11_occlusion_same_id_counted():
    c = make()
    run(c, {1: ("motorbike", ys(400, 420, 440) + [None] * 5 + ys(600, 620)),
            9: ("person", ys(*[100] * 10, x=50))})   # track khác để các frame vẫn chạy
    assert c.counts["motorbike"] == {IN: 1, OUT: 0}


def test_case12_pending_until_k_frames_then_counted_with_crossing_time():
    c = make(k=5)
    em = run(c, {1: ("motorbike", ys(470, 530, 560, 590, 620))})
    assert c.counts["motorbike"][IN] == 1
    assert em[0].frame == 1 and em[0].t == pytest.approx(0.1)    # thời điểm qua vạch, không phải lúc được đếm


def test_case12_pending_cancelled_when_track_dies_early():
    c = make(k=5)
    run(c, {1: ("motorbike", ys(470, 530, 560))})
    assert total(c, IN) == 0
    assert [e.status for e in c.events] == ["cancelled"]


def test_case12_track_expires_after_lost_after_steps():
    c = make(k=5, lost_after=3)
    run(c, {1: ("motorbike", ys(470, 530, 560)), 2: ("person", ys(*[100] * 8, x=50))}, finish=False)
    assert c.tracks[1].finished and c.events[0].status == "cancelled"
    assert not c.tracks[2].finished


def test_case13_pending_in_then_pending_out_cancel_each_other():
    c = make(k=10)
    run(c, {1: ("person", ys(470, 530, 560, 470, 440, *[400] * 10))})
    assert total(c, IN) == total(c, OUT) == 0
    assert [e.status for e in c.events] == ["cancelled", "cancelled"]


def test_case14_big_stride_jump_counted():
    c = make()
    run(c, {1: ("motorbike", ys(400, 700, 750))})
    assert c.counts["motorbike"][IN] == 1


def test_case15_homography_keeps_line_fixed():
    """Camera trôi xuống 100 px: điểm trong frame = điểm tham chiếu + (0, 100). H: frame -> tham chiếu."""
    H = np.array([[1, 0, 0], [0, 1, -100], [0, 0, 1]], float)
    c = make()
    for i, y in enumerate((480, 520, 560, 640, 700, 760)):   # tham chiếu: 380 -> 660, qua vạch 500
        c.update(i, i / 10, [Obs(1, "motorbike", 0.9, box(500, y))], H=H)
    c.finish()
    assert c.counts["motorbike"][IN] == 1
    assert c.counted_events()[0].pt[1] == pytest.approx(540)  # hệ tham chiếu


def test_case16_class_vote_weighted_by_conf():
    c = make()
    path = ys(400, 430, 460, 540, 580, 620)
    for i, (x, y) in enumerate(path):
        cls, conf = ("bicycle", 0.3) if i < 3 else ("motorbike", 0.9)
        c.update(i, i / 10, [Obs(1, cls, conf, box(x, y))])
    c.finish()
    assert c.counts["motorbike"][IN] == 1 and c.counts["bicycle"][IN] == 0


def test_case17_rider_vs_pedestrian():
    c = make()
    for i, y in enumerate((400, 450, 530, 570, 600)):
        moto = (470, y - 80, 530, y)
        rider = (485, y - 140, 515, y - 20)        # điểm neo (500, y-20) nằm trong box xe
        walker = (790, y - 60, 810, y)             # đi bộ, cách xa xe
        c.update(i, i / 10, [Obs(1, "motorbike", 0.9, moto), Obs(2, "person", 0.9, rider),
                             Obs(3, "person", 0.9, walker)])
    c.finish()
    assert c.counts["motorbike"][IN] == 1
    assert c.counts["rider"][IN] == 1
    assert c.counts["pedestrian"][IN] == 1


def test_invariant_net_equals_final_minus_birth_side():
    """Với k = 1 (không có lượt chờ) và quỹ đạo luôn trong phạm vi đoạn vạch:
    ròng của mỗi track = (phía cuối - phía khi sinh) / 2. Nên ròng tổng bằng cách 'đếm theo đối tượng'."""
    rng = np.random.default_rng(0)
    for trial in range(200):
        c = make(confirm=int(rng.integers(1, 4)))
        y = float(rng.uniform(380, 620))
        path = []
        for _ in range(int(rng.integers(5, 60))):
            y = float(np.clip(y + rng.normal(0, 25), 300, 700))
            path.append((float(rng.uniform(100, 900)), y))
        run(c, {1: ("motorbike", path)})
        st = c.tracks[1]
        net = c.counts["motorbike"][IN] - c.counts["motorbike"][OUT]
        expect = 0 if st.birth_side is None else (st.side - st.birth_side) // 2
        assert net == expect, (trial, path)
        assert net in (-1, 0, 1)


def test_id_reused_after_finish_starts_new_track():
    c = make(lost_after=2)
    run(c, {1: ("person", ys(400, 450, 530, 560) + [None] * 4 + ys(400, 450, 530, 560)),
            9: ("person", ys(*[100] * 12, x=50))})
    assert c.counts["pedestrian"][IN] == 2


def test_per_minute_bins_by_crossing_time():
    c = make()
    for tid, t0 in ((1, 10.0), (2, 70.0), (3, 75.0)):
        for j, y in enumerate((400, 530, 560)):
            c.update(int(t0 * 10) + j, t0 + j * 0.1, [Obs(tid, "motorbike", 0.9, box(500, y))])
    c.finish()
    pm = c.per_minute()
    assert [r["t_start"] for r in pm] == [0, 60]
    assert [r["motorbike_in"] for r in pm] == [1, 2]


def test_flipped_line_swaps_direction():
    c = LineCounter(LINE.flipped(), margin=10, k=1, confirm=2)
    run(c, {1: ("motorbike", ys(400, 530, 560))})
    assert c.counts["motorbike"] == {IN: 0, OUT: 1}


def test_doc_example_five_objects():
    """Ví dụ mục 5.4 của docs/tracking_counting.md: số trong tài liệu phải khớp với code."""
    c = LineCounter(LINE, margin=10, k=5, confirm=2, lost_after=61)
    moto_y = [440 + 15 * i for i in range(14)]
    ped_y = [470, 480, 490, 505, 515, 520, 520, 515, 505, 495, 485, 475, 465, 455]
    fp_y = {3: 480, 4: 512, 5: 525, 6: 530}
    jit_y = [496, 505, 498, 507, 494, 503, 497, 506, 495, 504, 499, 505, 496, 503]
    counted_at = {}
    for i in range(14):
        step = i + 1
        frame = 3 * step
        y = moto_y[i]
        obs = [Obs(7, "motorbike", 0.8, (260, y - 80, 340, y)),
               Obs(8, "person", 0.7, (275, y - 130, 325, y - 10)),
               Obs(12, "person", 0.75, (680, ped_y[i] - 120, 720, ped_y[i])),
               Obs(40, "person", 0.6, (880, jit_y[i] - 120, 920, jit_y[i]))]
        if step in fp_y:
            obs.append(Obs(30, "bicycle", 0.3, (480, fp_y[step] - 60, 520, fp_y[step])))
        for e in c.update(frame, frame / 30, obs):
            counted_at[(e.tid, e.direction)] = step
    c.finish()
    assert counted_at == {(12, IN): 6, (7, IN): 7, (8, IN): 8, (12, OUT): 12}
    rows = {r["group"]: (r["in"], r["out"]) for r in c.table()}
    assert rows == {"pedestrian": (1, 1), "rider": (1, 0), "bicycle": (0, 0), "motorbike": (1, 0)}
    assert c.n_uturn_tracks() == 1
    assert [(e.tid, e.status) for e in c.events if e.status != "counted"] == [(30, "cancelled")]
    assert [round(e.t, 1) for e in c.counted_events() if e.tid == 12] == [0.5, 1.1]
