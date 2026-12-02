"""Test nhỏ, chạy nhanh trên CPU cho các hàm tiện ích và cấu hình."""
from collections import Counter
from pathlib import Path

import pytest
import yaml

import build_public_dataset as bpd
import train
from gatecount.paths import REPO, get_paths


def test_base_name_strips_roboflow_suffix():
    assert bpd.base_name("cam_03_00001_jpg.rf.ab12cd") == "cam_03_00001"
    assert bpd.base_name("cam_01_00001") == "cam_01_00001"


@pytest.mark.parametrize("base,group", [
    ("12h_10_9_22_mp4-0000", "12h_10_9_22"),
    ("Dai-Co-Viet-Giai-Phong_7h30-1-9-22_0017", "Dai-Co-Viet-Giai-Phong_7h30-1-9-22"),
    ("Cua-Nam-Dien-Bien-Phu_16h15-15-9-22_0000", "Cua-Nam-Dien-Bien-Phu_16h15-15-9-22"),
])
def test_it_group(base, group):
    assert bpd.it_group(base) == group


def test_read_labels_maps_clips_and_drops(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("3 0.5 0.5 0.2 0.2\n9 0.5 0.5 0.1 0.1\n0 0.99 0.5 0.1 0.1\n2 0.5 0.5 0 0.1\n")
    stats = Counter()
    out = bpd.read_labels(f, {0: 0, 2: 2, 3: 1}, stats)
    assert out[0].startswith("1 0.500000 0.500000 0.200000")
    assert len(out) == 2  # lớp 9 bị bỏ (không có trong map), box w=0 bị bỏ
    assert stats["dropped_unmapped"] == 1 and stats["dropped_degenerate"] == 1 and stats["clipped"] == 1


def test_classmap_consistent():
    cm = yaml.safe_load((REPO / "configs/classmap/vehicles_v0.yaml").read_text(encoding="utf-8"))
    for src, m in cm["sources"].items():
        for k, v in m.items():
            assert v in cm["names"], f"{src}:{k} -> {v} không có trong names"


def test_experiment_config_valid():
    exp = yaml.safe_load((REPO / "configs/experiments/exp01.yaml").read_text(encoding="utf-8"))
    assert {"name", "model", "data", "train"} <= exp.keys()
    from ultralytics.cfg import get_cfg
    get_cfg(overrides=exp["train"])  # ultralytics báo lỗi nếu có tham số train sai tên


def test_paths_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("GATECOUNT_DRIVE", str(tmp_path))
    assert get_paths()["drive"] == Path(tmp_path)


def test_best_metrics(tmp_path):
    f = tmp_path / "results.csv"
    f.write_text("epoch,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B)\n"
                 "1,0.5,0.4,0.45,0.20\n2,0.6,0.5,0.55,0.30\n3,0.6,0.5,0.50,0.25\n")
    assert train.best_metrics(f)["epoch"] == 2


def test_track_video_missing_inputs(tmp_path):
    import track_video
    with pytest.raises(SystemExit, match="Không thấy video"):
        track_video.main(["--video", str(tmp_path / "x.mp4"), "--out", str(tmp_path)])
    v = tmp_path / "v.mp4"
    v.write_bytes(b"")
    with pytest.raises(SystemExit, match="Không thấy trọng số"):
        track_video.main(["--video", str(v), "--out", str(tmp_path), "--weights", str(tmp_path / "w/best.pt")])
    with pytest.raises(SystemExit, match="không đọc được video"):
        track_video.main(["--video", str(v), "--out", str(tmp_path)])


def test_train_missing_dataset(monkeypatch, tmp_path):
    monkeypatch.setenv("GATECOUNT_DRIVE", str(tmp_path))
    monkeypatch.setenv("GATECOUNT_WORK", str(tmp_path / "work"))
    with pytest.raises(SystemExit, match="Không thấy dataset"):
        train.main([str(REPO / "configs/experiments/exp01.yaml")])
    with pytest.raises(SystemExit, match="để resume"):
        train.main([str(REPO / "configs/experiments/exp01.yaml"), "--resume"])


def test_existing_run_guard_and_corrupt_last(monkeypatch, tmp_path):
    """Run đã có last.pt: train thường bị chặn (kèm tiến độ); last.pt hỏng thì resume báo rõ.
    (Resume phải giải nén lại dataset ở phiên mới: đã kiểm bằng giả lập end-to-end, xem commit.)"""
    monkeypatch.setenv("GATECOUNT_DRIVE", str(tmp_path))
    monkeypatch.setenv("GATECOUNT_WORK", str(tmp_path / "work"))
    cfg = REPO / "configs/experiments/exp01.yaml"
    name = yaml.safe_load(cfg.read_text(encoding="utf-8"))["name"]
    run = tmp_path / "runs" / name
    (run / "weights").mkdir(parents=True)
    (run / "weights" / "last.pt").write_bytes(b"x")
    (run / "args.yaml").write_text("epochs: 40\n")
    (run / "results.csv").write_text("epoch,time\n1,190\n")
    with pytest.raises(SystemExit, match=r"đã train 1/40 epoch"):
        train.main([str(cfg)])
    with pytest.raises(SystemExit, match="bị hỏng"):
        train.main([str(cfg), "--resume"])


def test_resume_on_finished_run_does_not_train(monkeypatch, tmp_path):
    """Checkpoint đã strip (epoch=-1, không optimizer) -> báo xong, KHÔNG để ultralytics train coco8."""
    import shutil
    pt = REPO / "work" / "weights" / "yolo11s.pt"  # checkpoint phát hành sẵn cũng ở dạng đã strip
    if not pt.is_file():
        pytest.skip("chưa có work/weights/yolo11s.pt")
    monkeypatch.setenv("GATECOUNT_DRIVE", str(tmp_path))
    monkeypatch.setenv("GATECOUNT_WORK", str(tmp_path / "work"))
    cfg = REPO / "configs/experiments/exp01.yaml"
    name = yaml.safe_load(cfg.read_text(encoding="utf-8"))["name"]
    (tmp_path / "runs" / name / "weights").mkdir(parents=True)
    shutil.copy(pt, tmp_path / "runs" / name / "weights" / "last.pt")
    with pytest.raises(SystemExit, match="đã train XONG"):
        train.main([str(cfg), "--resume"])
