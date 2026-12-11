"""Test ROI, registry video và thuật toán chọn frame (scripts/extract_frames.py)."""
import csv
import json
import zipfile

import cv2
import numpy as np
import pytest

import extract_frames as ef
from gatecount import roi as roimod
from gatecount.videos import load_registry, video_entry


# ------------------------------------------------------------------ registry + ROI

def test_registry_and_roi_config_consistent():
    reg = load_registry()
    cfg = roimod.load_cfg()
    assert len({e.id for e in reg.values()}) == len(reg)
    for e in reg.values():
        r = roimod.roi_for_setup(e.roi_setup, cfg)
        w, h = r.frame_size
        # Đỉnh được phép nằm NGOÀI khung tham chiếu (camera zoom ra thì phần mới lộ ra vẫn thuộc ROI),
        # nhưng không quá nửa khung: lệch xa hơn thì gần như chắc chắn là gõ nhầm tọa độ.
        assert (r.polygon[:, 0] >= -w / 2).all() and (r.polygon[:, 0] <= 1.5 * w).all()
        assert (r.polygon[:, 1] >= -h / 2).all() and (r.polygon[:, 1] <= 1.6 * h).all()
        if e.scene == "gate":  # các setup cổng cũ vẽ gọn trong khung
            assert (r.polygon >= 0).all() and (r.polygon[:, 0] <= w).all() and (r.polygon[:, 1] <= h).all()
        assert 0.2 < r.area_fraction() < 0.85  # ROI phủ phần lớn lối đi nhưng bỏ đường phố, xe đỗ, mái che


def test_registry_scene_and_new_video_splits():
    reg = {e.id: e for e in load_registry().values()}
    assert {e.scene for e in reg.values()} <= {"gate", "gatehigh", "lane", "basement"}
    assert all(reg[f"v{i}"].scene == "gate" for i in range(1, 11))
    # Câu 2 (PLAN.md mục 0.9): cổng góc cao và tầng hầm CHỈ ở test; lối giữ xe chỉ ở train/val
    for e in reg.values():
        splits = {s.split for s in e.segments}
        if e.scene in ("gatehigh", "basement"):
            assert splits == {"test"}, e.id
        if e.scene == "lane":
            assert "test" not in splits, e.id
    assert reg["v15"].split_at(400) == "train" and reg["v15"].split_at(420) is None  # vùng đệm trước v16
    assert reg["v16"].split_at(10) == "val"


def test_roi_lookup_case_insensitive_and_missing():
    assert video_entry("D:/x/VIDEO 3.mov").id == "v3"
    assert roimod.roi_for_video("video 4.MOV").setup == roimod.roi_for_video("video 3.MOV").setup
    with pytest.raises(KeyError, match="chưa được khai báo"):
        video_entry("gate_20991231_0000.mp4")
    with pytest.raises(KeyError, match="không có trong"):
        roimod.roi_for_setup("khong_ton_tai")


def test_roi_mask_scales_and_apply_blackens_outside():
    r = roimod.Roi("t", np.array([[0, 0], [960, 0], [960, 1080], [0, 1080]], float), (1920, 1080))
    m = r.mask(192, 108)
    assert m[:, :90].min() == 255 and m[:, 100:].max() == 0  # nửa trái trong ROI, sau co giãn
    img = np.full((108, 192, 3), 200, np.uint8)
    out = r.apply(img)
    assert out[50, 10].tolist() == [200, 200, 200] and out[50, 150].tolist() == [0, 0, 0]
    assert img[50, 150].tolist() == [200, 200, 200]  # không sửa ảnh gốc
    assert abs(r.area_fraction() - 0.5) < 0.01


# ------------------------------------------------------------------ bù chuyển động camera

def _textured(h=540, w=960, seed=1):
    rng = np.random.default_rng(seed)
    img = cv2.resize(rng.integers(0, 255, (h // 8, w // 8), dtype=np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    for _ in range(150):  # thêm hình khối để có nhiều góc cho ORB
        x, y = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 40))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(10, 40)), y + int(rng.integers(10, 40))), int(rng.integers(0, 255)), -1)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def test_stabilizer_recovers_known_shift():
    from gatecount.stabilize import Stabilizer, transform_points
    big = _textured(700, 1100)
    ref = big[50:590, 50:1010]       # tham chiếu
    moved = big[110:650, 70:1030]    # camera dời: nội dung trong frame dịch lên 60 px, sang trái 20 px
    r = Stabilizer(ref).register(moved)
    assert r.ok and r.inliers >= 40
    p = transform_points(np.array([[480.0, 270.0]]), r.H)[0]  # điểm giữa frame -> tọa độ tham chiếu
    assert abs(p[0] - 500) < 2 and abs(p[1] - 330) < 2


def test_stabilizer_rejects_unrelated_image():
    from gatecount.stabilize import Stabilizer
    r = Stabilizer(_textured(seed=1)).register(_textured(seed=2))
    assert not r.ok and r.H is None


def test_roi_polygon_follows_camera_shift():
    r = roimod.Roi("t", np.array([[100, 100], [200, 100], [200, 200]], float), (1920, 1080))
    H = np.array([[1, 0, 20], [0, 1, -60], [0, 0, 1]], float)  # frame -> tham chiếu: cộng (20, -60)
    poly = r.polygon_in_frame(1920, 1080, H)
    assert poly.tolist() == [[80, 160], [180, 160], [180, 260]]  # trên frame thì ROI lệch ngược lại
    assert r.mask(1920, 1080, H)[170, 150] == 255 and r.mask(1920, 1080)[170, 150] == 0


def test_make_stabilizer_for_every_setup():
    """Ảnh tham chiếu có học sinh nên một số ảnh không được commit (repo public): máy không có ảnh thì bỏ qua
    setup đó, nhưng vẫn kiểm tra mọi setup có ảnh. Không có ảnh nào thì skip cả test."""
    cfg = roimod.load_cfg()
    present = [s for s in cfg["setups"] if roimod.reference_path(s, cfg).is_file()]
    if not present:
        pytest.skip("không có ảnh tham chiếu ROI nào trên máy này (configs/roi/ref/)")
    for setup in present:
        assert len(roimod.make_stabilizer(setup, cfg).kp_ref) > 500


def test_fill_failed_borrows_nearest():
    H1, H2 = np.eye(3), 2 * np.eye(3)
    out, st = ef.fill_failed([None, H1, None, None, H2], [0, 1, 2, 3.6, 4])
    assert st == ["borrowed", "ok", "borrowed", "borrowed", "ok"]
    assert out[0] is H1 and out[2] is H1 and out[3] is H2
    assert ef.fill_failed([None, None], [0, 1])[1] == ["none", "none"]


# ------------------------------------------------------------------ hàm thuần

def test_frame_name():
    assert ef.frame_name("v3", 5400, 90.0) == "v3_f005400_t090.0s.jpg"
    assert ef.frame_name("gate_20261205_0645", 12, 0.4) == "gate_20261205_0645_f000012_t000.4s.jpg"


def test_allocate_quota_sums_and_proportional():
    q = ef.allocate_quota({"v1": 60.5, "v2": 61.0, "v3": 181.1, "v4": 193.5}, 300)
    assert sum(q.values()) == 300
    assert q["v4"] > q["v3"] > q["v2"] >= q["v1"]
    q2 = ef.allocate_quota({"a": 10, "b": 10}, 9, {"a": 2.0})
    assert q2 == {"a": 6, "b": 3}


def _synthetic(n=40):
    """Ứng viên giả: frame i có một khối sáng ở vị trí thay đổi; activity tăng theo i."""
    rng = np.random.default_rng(0)
    thumbs = np.zeros((n, ef.THUMB_H, ef.THUMB_W), np.uint8)
    for i in range(n):
        x = (i * 37) % (ef.THUMB_W - 20)
        thumbs[i, 30:60, x:x + 20] = 220
        thumbs[i] = np.clip(thumbs[i] + rng.integers(0, 3, thumbs[i].shape), 0, 255)
    mask = np.ones((ef.THUMB_H, ef.THUMB_W), bool)
    return np.arange(n, dtype=float), np.linspace(0, 1, n), thumbs, mask


def test_select_frames_quota_gap_and_dense_first():
    times, act, thumbs, mask = _synthetic()
    picks = ef.select_frames(times, act, thumbs, mask, quota=10, dense_frac=0.5, min_gap=2.0, min_diff=1.0)
    idx = [i for i, _ in picks]
    assert len(idx) == 10 and len(set(idx)) == 10
    assert idx == sorted(idx)  # trả về theo thứ tự thời gian
    ts = times[idx]
    assert np.diff(ts).min() >= 2.0
    dense = [i for i, w in picks if w == "dense"]
    assert len(dense) == 5 and 39 in dense  # frame đông nhất luôn được chọn trước


def test_select_frames_rejects_near_duplicates_then_fills():
    times, act, _, mask = _synthetic(12)
    thumbs = np.zeros((12, ef.THUMB_H, ef.THUMB_W), np.uint8)  # mọi frame giống hệt nhau
    picks = ef.select_frames(times, act, thumbs, mask, quota=4, dense_frac=1.0, min_gap=1.0, min_diff=5.0)
    reasons = [w for _, w in picks]
    assert len(picks) == 4 and reasons.count("dense") == 1 and reasons.count("fill") == 3


def test_select_frames_gap_tolerates_odd_fps():
    # fps 30.0009: ứng viên "mỗi giây" cách nhau 0.99997 s, vẫn phải chọn được frame liền kề
    times, act, thumbs, mask = _synthetic(10)
    times = np.round(np.arange(10) * 30.0009) / 30.0009
    picks = ef.select_frames(times, act, thumbs, mask, quota=10 - 1, min_gap=1.0, min_diff=0.0)
    assert len(picks) == 9


def test_select_frames_quota_larger_than_candidates():
    times, act, thumbs, mask = _synthetic(5)
    assert len(ef.select_frames(times, act, thumbs, mask, quota=9)) == 5


def test_activity_scores_detects_object():
    thumbs = np.full((9, 20, 30), 100, np.uint8)
    thumbs[4, :, :15] = 200  # chỉ frame 4 có "vật" phủ nửa ảnh
    act = ef.activity_scores(thumbs, np.ones((20, 30), bool))
    assert abs(act[4] - 0.5) < 1e-6 and act[0] == 0


def test_activity_rolling_background_ignores_slow_lighting_change():
    n = 60
    thumbs = np.stack([np.full((20, 30), 60 + 2 * i, np.uint8) for i in range(n)])  # sáng dần, không có vật
    thumbs[50, :, :15] += 100                                                      # frame 50 có vật
    mask, times = np.ones((20, 30), bool), np.arange(n, dtype=float)
    glob = ef.activity_scores(thumbs, mask)
    roll = ef.activity_scores(thumbs, mask, times, window=5)
    assert glob[0] == 1.0          # nền toàn cục: frame đầu "khác nền" hoàn toàn chỉ vì tối hơn
    assert roll[0] == 0.0 and abs(roll[50] - 0.5) < 1e-6


# ------------------------------------------------------------------ end-to-end trên video giả

def test_extract_frames_end_to_end(tmp_path, monkeypatch):
    vdir = tmp_path / "videos"
    vdir.mkdir()
    vw = cv2.VideoWriter(str(vdir / "video 1.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (480, 270))
    for i in range(80):  # 8 giây, một khối chạy ngang
        f = np.full((270, 480, 3), 90, np.uint8)
        x = 10 + i * 5
        cv2.rectangle(f, (x, 150), (x + 40, 200), (230, 230, 230), -1)
        vw.write(f)
    vw.release()
    out = tmp_path / "frames"
    monkeypatch.setenv("GATECOUNT_DRIVE", str(tmp_path / "drive"))
    ef.main(["--video-dir", str(vdir), "--videos", "video 1.mp4", "--total", "4", "--out", str(out),
             "--to-drive"])

    rows = list(csv.DictReader(open(out / "manifest.csv", encoding="utf-8")))
    assert len(rows) == 4
    assert rows[0]["wallclock"].startswith("2026-09-29 07:5")
    # video giả không giống ảnh tham chiếu thật -> không khớp được, ROI giữ cố định (đã có cảnh báo)
    assert {r["reg_status"] for r in rows} == {"none"}
    assert json.loads((out / "homographies.json").read_text(encoding="utf-8"))[rows[0]["file"]] is None
    for r in rows:
        img = cv2.imread(str(out / "images" / r["file"]))
        assert img.shape == (270, 480, 3)
        assert img[5, 470].max() == 0          # góc trên phải nằm ngoài ROI -> tô đen
        assert cv2.imread(str(out / "images_raw" / r["file"]))[5, 470].max() > 0
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["total_selected"] == 4
    with zipfile.ZipFile(tmp_path / "gate_frames_v1.zip") as z:
        names = z.namelist()
    assert "manifest.csv" in names and sum(n.startswith("images/") for n in names) == 4
    assert (tmp_path / "drive" / "datasets" / "gate_frames_v1.zip").is_file()

    with pytest.raises(SystemExit, match="đã có dữ liệu"):  # không ghi đè khi chưa có --overwrite
        ef.main(["--video-dir", str(vdir), "--videos", "video 1.mp4", "--total", "4", "--out", str(out)])


# ------------------------------------------------------------------ chia tập train/val/test theo video / khối thời gian

def test_parse_split_whole_and_segments():
    from gatecount.videos import parse_split
    whole = parse_split("test")
    assert len(whole) == 1 and whole[0].split == "test" and whole[0].contains(0) and whole[0].contains(1e6)
    segs = parse_split([["val", 480, None], ["train", 0, 420]])
    assert [s.split for s in segs] == ["train", "val"]  # sắp theo thời gian
    assert segs[0].contains(419.9) and not segs[0].contains(420)
    assert parse_split(None) == []
    with pytest.raises(ValueError, match="không hợp lệ"):
        parse_split("dev")
    with pytest.raises(ValueError, match="chồng nhau"):
        parse_split([["train", 0, 500], ["val", 480, None]])
    with pytest.raises(ValueError, match="giây_cuối"):
        parse_split([["train", 100, 50]])


def test_registry_split_rules():
    """Cách chia đã chốt 07/12: mỗi video thuộc đúng một tập, trừ v5 (khối thời gian có vùng đệm)."""
    reg = {e.id: e for e in load_registry().values()}
    assert all(e.segments for e in reg.values()), "video nào cũng phải khai báo split"
    assert {reg[v].segments[0].split for v in ("v6", "v9")} == {"test"}
    assert reg["v10"].segments[0].split == "val"
    v5 = reg["v5"]
    assert v5.split_at(100) == "train" and v5.split_at(450) is None and v5.split_at(500) == "val"
    # buổi tối quay liền: test (v9) không được liền kề train; giữa chúng phải có val (v10)
    order = sorted((reg[v] for v in ("v7", "v8", "v9", "v10")), key=lambda e: e.recorded_at)
    assert [e.id for e in order] == ["v9", "v10", "v7", "v8"]


def test_video_entry_id_v10_not_confused_with_v1():
    assert video_entry("video 10.MOV").id == "v10"
    assert video_entry("video 1.mp4").id == "v1"


def test_candidate_targets_respects_window():
    t = ef.candidate_targets(total=600, fps=10, step=1.0)
    assert t[0] == 0 and t[-1] == 590 and len(t) == 60
    keep = lambda s: 20 <= s < 30  # noqa: E731
    assert ef.candidate_targets(600, 10, 1.0, keep=keep) == list(range(200, 300, 10))
    assert ef.candidate_targets(600, 10, 1.0, max_seconds=5) == [0, 10, 20, 30, 40]


def test_resolve_quota_explicit_and_rest():
    d = {"v7": 300.0, "v8": 300.0, "v5": 420.0}
    assert ef.resolve_quota(d, 0, explicit=["v7=70", "v8=60", "v5=50"]) == {"v7": 70, "v8": 60, "v5": 50}
    q = ef.resolve_quota(d, 180, explicit=["v5=50"])
    assert q["v5"] == 50 and q["v7"] + q["v8"] == 130
    with pytest.raises(SystemExit, match="không có video id"):
        ef.resolve_quota(d, 100, explicit=["v99=5"])


def test_extract_frames_split_filter(tmp_path):
    vdir = tmp_path / "videos"
    vdir.mkdir()
    vw = cv2.VideoWriter(str(vdir / "video 1.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (480, 270))
    for i in range(60):
        f = np.full((270, 480, 3), 90, np.uint8)
        cv2.rectangle(f, (10 + i * 6, 150), (50 + i * 6, 200), (230, 230, 230), -1)
        vw.write(f)
    vw.release()
    with pytest.raises(SystemExit, match="không có khối nào thuộc tập val"):
        ef.main(["--video-dir", str(vdir), "--videos", "video 1.mp4", "--split", "val", "--out", str(tmp_path / "a")])
    out = tmp_path / "b"
    ef.main(["--video-dir", str(vdir), "--videos", "video 1.mp4", "--split", "train", "--quota", "v1=3",
             "--out", str(out), "--zip-name", "t.zip"])
    rows = list(csv.DictReader(open(out / "manifest.csv", encoding="utf-8")))
    assert len(rows) == 3 and {r["split"] for r in rows} == {"train"}
