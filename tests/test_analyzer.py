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
    """Kiểu COCO (motorcycle ở chỉ số 3). Một xe máy đi xuống 4 px mỗi frame từ y = 4, một xe ô tô (bị bỏ qua)."""
    names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle"}

    def __init__(self):
        self.calls = 0
        self.persist_flags = []

    def _boxes(self, with_ids):
        y = 4 + 2 * self.calls
        self.calls += 1
        xyxy = [[20, y - 6, 30, y], [40, 2, 50, 10]]
        return _Boxes(xyxy, [3, 2], [0.9, 0.9], [1, 2] if with_ids else None)

    def predict(self, img, **kw):
        assert kw["classes"] == [0, 1, 3]
        return [_Res(self._boxes(False))]

    def track(self, img, persist, **kw):
        self.persist_flags.append(persist)
        assert kw["conf"] == az.TRACK_CONF
        return [_Res(self._boxes(True))]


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
    assert fake_model.persist_flags[0] is False and all(fake_model.persist_flags[1:])
    assert job.counter.counts["motorbike"] == {"in": 1, "out": 0}
    assert sum(len(s.new_events) for s in steps) == 1
    assert (out / "events.csv").is_file() and (out / "run_config.json").is_file()
    c2 = az.recount_from_tracks(out / "tracks.csv", line, 2, k=3, confirm=2)
    assert c2.table() == job.counter.table()


def test_count_job_requires_line(tiny_video, tmp_path, fake_model):
    with pytest.raises(ValueError):
        az.CountJob(tiny_video, az.RunConfig(weights="fake.pt", conf=0.5), tmp_path)


def test_stop_flag_ends_early_with_outputs(tiny_video, tmp_path, fake_model):
    cfg = az.RunConfig(weights="fake.pt", conf=0.5)
    job = az.DetectJob(tiny_video, cfg, tmp_path / "o")
    steps = list(job.run(should_stop=lambda: len(job.rows) >= 4))
    assert len(job.rows) == 4 and steps[-1].done and "per_frame" in steps[-1].outputs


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
