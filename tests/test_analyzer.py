"""src/gatecount/analyzer.py: đọc video, file tracker tạm, job detect/count chạy với model giả (không cần trọng số)."""
import csv

import cv2
import numpy as np
import pytest
import torch
import yaml

from gatecount import analyzer as az
from gatecount.counting import Line


@pytest.fixture
def tiny_video(tmp_path):
    """Video 64x48, 10 fps, 30 frame; frame i có giá trị pixel = i * 8 (để kiểm tra đúng frame)."""
    p = tmp_path / "tiny.avi"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(30):
        w.write(np.full((48, 64, 3), i * 8, np.uint8))
    w.release()
    return p


def test_iter_frames_stride_start_duration(tiny_video):
    got = [(fi, round(t, 2)) for fi, t, _ in az.iter_frames(tiny_video, start=1.0, duration=1.0, stride=3)]
    assert got == [(10, 1.0), (13, 1.3), (16, 1.6), (19, 1.9)]
    imgs = [img for _, _, img in az.iter_frames(tiny_video, stride=10)]
    assert len(imgs) == 3 and abs(int(imgs[1].mean()) - 80) <= 4
    with pytest.raises(ValueError):
        next(az.iter_frames(tiny_video, stride=0))


def test_video_meta_and_read_frame(tiny_video):
    m = az.video_meta(tiny_video)
    assert (m["w"], m["h"], m["frames"]) == (64, 48, 30) and m["duration"] == pytest.approx(3.0)
    assert abs(int(az.read_frame(tiny_video, 5).mean()) - 40) <= 4


def test_make_tracker_yaml_sets_thresholds(tmp_path):
    p = az.make_tracker_yaml(tmp_path / "t.yaml", conf=0.467, track_buffer=90)
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    assert cfg["tracker_type"] == "bytetrack"
    assert cfg["track_high_thresh"] == cfg["new_track_thresh"] == 0.467
    assert cfg["track_low_thresh"] == 0.1 and cfg["track_buffer"] == 90
    low = yaml.safe_load(az.make_tracker_yaml(tmp_path / "u.yaml", conf=0.07).read_text(encoding="utf-8"))
    assert low["track_low_thresh"] == 0.07           # low không được vượt high (model COCO conf thấp)


def test_run_config_roundtrip(tmp_path):
    c = az.RunConfig(weights="w.pt", conf=0.4, line={"p1": [0, 1], "p2": [5, 1]}, roi=[[0, 0], [9, 0], [9, 9]])
    c.to_json(tmp_path / "c.json")
    assert az.RunConfig.from_json(tmp_path / "c.json") == c


def test_in_polygon_and_project():
    poly = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    assert az.in_polygon((5, 5), poly) and not az.in_polygon((15, 5), poly) and az.in_polygon((99, 99), None)
    H_inv = np.array([[1, 0, 3], [0, 1, 4], [0, 0, 1]], float)
    assert az.project([[1, 1]], H_inv).tolist() == [[4, 5]]


def test_detect_summary():
    rows = [{"frame": i, "t_sec": i / 10, "person": p, "bicycle": 0, "motorbike": 1, "total": p + 1}
            for i, p in enumerate([1, 5, 3])]
    s = {r["class"]: r for r in az.detect_summary(rows)}
    assert s["person"]["max"] == 5 and s["person"]["frame_of_max"] == 1 and s["person"]["mean"] == 3.0


# ---------------------------------------------------------------- job với model giả
class _Boxes:
    def __init__(self, xyxy, cls, conf, ids=None):
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32).reshape(-1, 4)
        self.cls = torch.tensor(cls, dtype=torch.float32)
        self.conf = torch.tensor(conf, dtype=torch.float32)
        self.id = None if ids is None else torch.tensor(ids, dtype=torch.float32)

    def __len__(self):
        return len(self.cls)


class _Res:
    def __init__(self, boxes):
        self.boxes = boxes


class FakeModel:
    """Kiểu COCO (motorcycle ở chỉ số 3). Một xe máy đi xuống 2 px mỗi frame từ y = 4, một xe ô tô (bị bỏ qua).
    Vị trí xe tính theo CHỈ SỐ FRAME (đọc từ độ sáng ảnh), nên chạy tiếp sau tạm dừng vẫn đúng quỹ đạo."""
    names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle"}

    def __init__(self):
        self.calls = 0
        self.confs = []

    def predict(self, img, **kw):
        assert kw["classes"] == [0, 1, 3]
        self.confs.append(kw["conf"])
        self.calls += 1
        fi = int(round(float(img.mean()) / 8))           # frame i có độ sáng i * 8 (fixture tiny_video)
        y = 4 + 2 * fi
        return [_Res(_Boxes([[20, y - 6, 30, y], [40, 2, 50, 10]], [3, 2], [0.9, 0.9]))]


@pytest.fixture
def fake_model(monkeypatch):
    m = FakeModel()
    monkeypatch.setattr(az, "load_model", lambda path: m)
    return m


def test_detect_job_counts_and_outputs(tiny_video, tmp_path, fake_model):
    cfg = az.RunConfig(weights="fake.pt", conf=0.5, stride=2, duration=1.0)
    job = az.DetectJob(tiny_video, cfg, tmp_path / "out", display_width=32)
    steps = list(job.run())
    assert steps[-1].done and len(job.rows) == 5
    assert all(r["motorbike"] == 1 and r["total"] == 1 for r in job.rows)   # car bị bỏ
    assert steps[0].vis.shape[1] == 32
    with open(steps[-1].outputs["per_frame"], encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 5


def test_count_job_counts_crossing_and_recount_matches(tiny_video, tmp_path, fake_model):
    line = Line((0, 24), (64, 24))                    # ngang giữa ảnh; VÀO = đi xuống
    cfg = az.RunConfig(weights="fake.pt", conf=0.5, line=line.to_dict(), margin=2, k=3, confirm=2)
    out = tmp_path / "out"
    job = az.CountJob(tiny_video, cfg, out)
    steps = list(job.run())
    assert set(fake_model.confs) == {az.TRACK_CONF}        # ByteTrack cần cả box yếu (tầng ghép 2)
    assert job.counter.counts["motorbike"] == {"in": 1, "out": 0}
    assert sum(len(s.new_events) for s in steps) == 1
    assert (out / "events.csv").is_file() and (out / "run_config.json").is_file()
    c2 = az.recount_from_tracks(out / "tracks.csv", line, 2, k=3, confirm=2)
    assert c2.table() == job.counter.table()


def test_count_job_requires_line(tiny_video, tmp_path, fake_model):
    with pytest.raises(ValueError):
        az.CountJob(tiny_video, az.RunConfig(weights="fake.pt", conf=0.5), tmp_path)


def test_stop_pauses_then_resume_continues_without_gaps(tiny_video, tmp_path, fake_model):
    cfg = az.RunConfig(weights="fake.pt", conf=0.5, stride=2)
    job = az.DetectJob(tiny_video, cfg, tmp_path / "o")
    steps = list(job.run(should_stop=lambda: len(job.rows) >= 4))
    last = steps[-1]
    assert last.paused and not last.done and not job.done and len(job.rows) == 4
    assert last.outputs["per_frame"].is_file() and job.next_fi == 8      # frame 0,2,4,6 xong -> tiếp từ 8
    assert 0 < last.progress < 1
    steps2 = list(job.run())
    assert steps2[-1].done and job.done
    assert [r["frame"] for r in job.rows] == list(range(0, 30, 2))       # không lặp, không sót frame
    assert job.finalize() is job.outputs                                  # kết thúc lần nữa: không làm gì


def _count_cfg(**kw):
    line = Line((0, 24), (64, 24))
    base = dict(weights="fake.pt", conf=0.5, line=line.to_dict(), margin=2, k=3, confirm=2)
    return az.RunConfig(**{**base, **kw})


def test_pause_resume_count_equals_uninterrupted(tiny_video, tmp_path, fake_model):
    ref = az.CountJob(tiny_video, _count_cfg(), tmp_path / "a")
    list(ref.run())
    job = az.CountJob(tiny_video, _count_cfg(), tmp_path / "b")
    list(job.run(should_stop=lambda: job.n_done >= 9))                    # dừng ngay trước khi xe qua vạch
    assert job.counter.counts["motorbike"]["in"] == 0
    list(job.run())
    assert job.counter.table() == ref.counter.table() and len(job.frames_log) == 30
    assert sorted(int(t) for _, _, d, _, _ in job.frames_log for t in d[:, 0]) == [1] * 30   # một ID suốt video


def test_paused_snapshot_does_not_finish_counter(tiny_video, tmp_path, fake_model):
    job = az.CountJob(tiny_video, _count_cfg(k=20), tmp_path / "o")
    step = list(job.run(should_stop=lambda: job.n_done >= 15))[-1]       # đã qua vạch nhưng chưa đủ k = 20
    assert step.paused and step.outputs["events"].is_file()
    with open(step.outputs["events"], encoding="utf-8") as f:
        assert [r["status"] for r in csv.DictReader(f)] == ["cancelled"]  # bản sao bị kết thúc, lượt chờ bị hủy
    assert [e.status for e in job.counter.events] == ["pending"]          # còn bộ đếm của job vẫn chờ
    list(job.run())
    assert job.counter.counts["motorbike"]["in"] == 1                     # đủ k ở frame 20 -> được đếm


def test_apply_recount_params_matches_fresh_run(tiny_video, tmp_path, fake_model):
    new_line = Line((0, 40), (64, 40)).to_dict()
    fresh = az.CountJob(tiny_video, _count_cfg(line=new_line, margin=4, k=2, confirm=3), tmp_path / "f")
    list(fresh.run())
    job = az.CountJob(tiny_video, _count_cfg(), tmp_path / "o")
    list(job.run(should_stop=lambda: job.n_done >= 20))
    assert job.counter.counts["motorbike"]["in"] == 1                     # vạch cũ y = 24 đã được đếm
    changed = job.apply(_count_cfg(line=new_line, margin=4, k=2, confirm=3, show_ids=False))
    assert set(changed) == {"line", "margin", "k", "confirm"}             # show_ids: hiển thị, không ghi lịch sử
    assert job.counter.counts["motorbike"]["in"] == 0                     # đếm lại: vạch mới y = 40 chưa tới
    list(job.run())
    assert job.counter.table() == fresh.counter.table()
    assert job.counter.counts["motorbike"]["in"] == 1
    cfg = __import__("json").loads((tmp_path / "o" / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["changes_during_run"][0]["from_frame"] == 20 and "k" in cfg["changes_during_run"][0]["changed"]


def test_apply_from_now_params(tiny_video, tmp_path, fake_model):
    job = az.CountJob(tiny_video, _count_cfg(), tmp_path / "o")
    list(job.run(should_stop=lambda: job.n_done >= 6))
    with pytest.raises(ValueError):
        job.apply(_count_cfg(start=1.0))                                  # bắt đầu: phải chạy lại từ đầu
    job.apply(_count_cfg(stride=3, conf=0.3))
    assert job.tracker.args.track_high_thresh == 0.3                      # tracker cũ giữ track, đổi ngưỡng
    list(job.run())
    assert [f for f, *_ in job.frames_log] == list(range(6)) + list(range(6, 30, 3))
    assert [s for *_, s in job.frames_log] == [1] * 6 + [3] * 8
    job2 = az.CountJob(tiny_video, _count_cfg(), tmp_path / "p")
    list(job2.run(should_stop=lambda: job2.n_done >= 6))
    job2.apply(_count_cfg(duration=0.5))                                   # độ dài ngắn hơn chỗ đã chạy -> kết thúc
    assert list(job2.run())[-1].done and job2.done


def test_finalize_while_paused_writes_video(tiny_video, tmp_path, fake_model):
    job = az.CountJob(tiny_video, _count_cfg(save_video=True), tmp_path / "o")
    list(job.run(should_stop=lambda: job.n_done >= 5))
    out = job.finalize()
    assert job.done and out["video"].is_file() and out["events"].is_file()
    with pytest.raises(RuntimeError):
        job.apply(_count_cfg(k=4))


# ---------------------------------------------------------------- hiển thị, tốc độ, video kết quả
def test_pace_delay():
    assert az.pace_delay(2.0, 1.5) == pytest.approx(0.5)     # máy nhanh: chờ cho khớp thời gian thực
    assert az.pace_delay(1.0, 3.0) == 0.0                     # máy chậm: không chờ
    assert az.pace_delay(10.0, 0.0, max_sleep=1.0) == 1.0     # không chờ quá lâu một lần


def test_steps_carry_timings_and_canvas_size(tiny_video, tmp_path, fake_model):
    cfg = az.RunConfig(weights="fake.pt", conf=0.5, duration=0.5)
    job = az.DetectJob(tiny_video, cfg, tmp_path / "o", display_width=32)
    steps = list(job.run())
    assert {"model", "vẽ", "đọc"} <= set(steps[0].timings)
    assert steps[0].vis.shape[:2] == (24, 32)                 # vẽ trên ảnh đã thu nhỏ, giữ tỉ lệ
    assert np.allclose(job.S[:2, :2], np.diag([0.5, 0.5]))


def test_video_sink_writes_playable_mp4(tmp_path):
    sink = az.VideoSink(tmp_path / "v", 10, (64, 48))
    for i in range(12):
        sink.write(np.full((48, 64, 3), i * 10, np.uint8))
    sink.close()
    cap = cv2.VideoCapture(str(sink.path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert sink.path.suffix == ".mp4" and n == 12


def test_count_job_saves_video_when_asked(tiny_video, tmp_path, fake_model):
    line = Line((0, 24), (64, 24))
    cfg = az.RunConfig(weights="fake.pt", conf=0.5, line=line.to_dict(), margin=2, k=3, save_video=True)
    steps = list(az.CountJob(tiny_video, cfg, tmp_path / "o").run())
    assert steps[-1].outputs["video"].is_file()


def test_draw_line_on_scaled_canvas_stays_inside():
    img = np.zeros((360, 640, 3), np.uint8)
    S = np.diag([1 / 3, 1 / 3, 1.0])                          # frame 1920x1080 -> canvas 640x360
    az.draw_line(img, Line((300, 540), (1620, 540)), 11, S)
    ys, xs = np.nonzero(img.max(axis=2))
    assert 90 <= xs.min() and xs.max() <= 560 and img[180, 320].any()   # vạch nằm giữa canvas


def test_stride_change_keeps_k_c_in_time(tiny_video, tmp_path, fake_model):
    """Đoạn đầu stride 1, đổi sang stride 3 với k, c quy đổi theo (k 9 -> 3, c 3 -> 1): khi đếm lại, mỗi frame
    của đoạn đầu chỉ tính 1/3 bước, nên k, c vẫn là 0,9 s và 0,3 s như trước."""
    job = az.CountJob(tiny_video, _count_cfg(stride=1, k=9, confirm=3), tmp_path / "o")
    list(job.run(should_stop=lambda: job.n_done >= 16))                  # xác nhận qua vạch ở frame 13 (c = 3)
    assert job.counter.counts["motorbike"]["in"] == 1
    live_frame = job.counter.events[0].frame
    job.apply(_count_cfg(stride=3, k=3, confirm=1))
    assert job.counter.counts["motorbike"]["in"] == 1                     # đếm lại có trọng số: vẫn 1 lượt
    assert job.counter.tracks[1].n_obs == pytest.approx(16 / 3)           # 16 frame stride 1 = 16/3 bước stride 3
    assert job.counter.events[0].frame == live_frame                      # cùng frame qua vạch như lúc chạy
    job2 = az.CountJob(tiny_video, _count_cfg(stride=1, k=9, confirm=3), tmp_path / "p")
    list(job2.run(should_stop=lambda: job2.n_done >= 16))
    job2.apply(_count_cfg(stride=3))                                       # chỉ đổi stride, không quy đổi k
    assert job2.counter.counts["motorbike"]["in"] == 0                    # k = 9 bước stride 3 = 2,7 s: còn chờ
    list(job.run())
    assert job.counter.counts["motorbike"]["in"] == 1                     # chạy tiếp không đếm thêm


def test_counter_weighted_steps_expire_and_confirm():
    from gatecount.counting import LineCounter, Obs
    c = LineCounter(Line((0, 24), (64, 24)), margin=2, k=2, confirm=1, lost_after=2)
    obs = lambda y: [Obs(5, "person", 0.9, (10, y - 10, 20, y))]            # noqa: E731
    c.update(0, 0.0, obs(10), w=0.5)
    c.update(1, 0.1, obs(30), w=0.5)              # phía mới mới được 0,5 bước < c = 1: chưa xác nhận
    assert c.events == []
    c.update(2, 0.2, obs(32), w=0.5)              # đủ 1 bước: tạo lượt; n_obs = 1,5 < k = 2: chờ
    assert [e.status for e in c.events] == ["pending"]
    c.update(3, 0.3, obs(34), w=0.5)              # n_obs = 2 = k: đếm
    assert c.counts["pedestrian"]["in"] == 1
    for f in range(4, 7):
        c.update(f, f / 10, [], w=1.0)
    assert 5 not in c.active                      # mất dấu > lost_after bước: kết thúc


def test_result_video_keeps_timing_when_stride_changes(tiny_video, tmp_path, fake_model):
    """Video kết quả mở ở stride 2 (5 ảnh/giây). Đổi sang stride 1 giữa chừng: chỉ ghi 1/2 số ảnh; đổi sang
    stride 4: mỗi ảnh ghi 2 lần -> độ dài video luôn khớp đoạn đã chạy."""
    job = az.CountJob(tiny_video, _count_cfg(stride=2, save_video=True), tmp_path / "o")
    list(job.run(should_stop=lambda: job.n_done >= 5))                   # frame 0..8 -> 5 ảnh
    job.apply(_count_cfg(stride=1, save_video=True))
    list(job.run(should_stop=lambda: job.n_done >= 13))                  # frame 10..17 -> 4 ảnh
    job.apply(_count_cfg(stride=4, save_video=True))
    out = list(job.run())[-1].outputs                                     # frame 18, 22, 26 -> 1 + 2 + 2 ảnh
    cap = cv2.VideoCapture(str(out["video"]))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert n == 14                                                        # = frame 0, 2, ..., 26 ở stride 2
