"""Config exp02-05 (ma trận v8/26 x scratch/COCO) và các nhánh mới của train.py / run_queues.py / paths.py."""
from pathlib import Path

import pytest
import yaml

import run_queues
import train
from gatecount.paths import REPO, get_paths

EXPS = {
    "exp02": ("exp02_y8s_960_gatev1_coco", "yolov8s.pt", "coco"),
    "exp03": ("exp03_y26s_960_gatev1_coco", "yolo26s.pt", "coco"),
    "exp04": ("exp04_y8s_960_gatev1_scratch", "yolov8s.yaml", "scratch"),
    "exp05": ("exp05_y26s_960_gatev1_scratch", "yolo26s.yaml", "scratch"),
}


def load(e):
    return yaml.safe_load((REPO / f"configs/experiments/{e}.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("e", EXPS)
def test_config_name_model_init(e):
    exp = load(e)
    name, model, init = EXPS[e]
    assert (exp["name"], exp["model"], exp["data"]) == (name, model, "gate_v1")
    assert train.model_init(exp) == init
    from ultralytics.cfg import get_cfg
    get_cfg(overrides=exp["train"])  # ultralytics báo lỗi nếu có tham số train sai tên


def test_train_blocks_differ_only_in_pretrained():
    """Mỗi so sánh chỉ đổi một yếu tố: ngoài model và pretrained, khối train phải giống hệt nhau."""
    blocks = {e: {k: v for k, v in load(e)["train"].items() if k != "pretrained"} for e in EXPS}
    ref = blocks["exp02"]
    for e, b in blocks.items():
        assert b == ref, f"{e} khác exp02 ở: {set(b.items()) ^ set(ref.items())}"
    assert ref["imgsz"] == 960


def test_model_init_rejects_ambiguous():
    with pytest.raises(SystemExit, match="pretrained: false"):
        train.model_init({"name": "x", "model": "yolov8s.yaml", "train": {}})
    with pytest.raises(SystemExit, match="kiến trúc"):
        train.model_init({"name": "x", "model": "yolov8s.pt", "train": {"pretrained": False}})


def test_find_extracted_nested_and_duplicate(tmp_path):
    d = tmp_path / "datasets" / "user" / "gate-v1" / "gate_v1"
    d.mkdir(parents=True)
    (d / "data.yaml").write_text("names: [a]\n")
    assert train.find_extracted(tmp_path, "gate_v1") == d
    assert train.find_extracted(tmp_path, "gate_v2") is None
    assert train.find_extracted(None, "gate_v1") is None
    d2 = tmp_path / "other" / "gate_v1"
    d2.mkdir(parents=True)
    (d2 / "data.yaml").write_text("names: [a]\n")
    with pytest.raises(SystemExit, match="2 bản"):
        train.find_extracted(tmp_path, "gate_v1")


def test_prepare_dataset_from_extracted(tmp_path):
    """Kaggle: không có zip, dataset đã giải nén dưới kaggle_input -> copy vào work, đếm cả test."""
    src = tmp_path / "input" / "gate-v1" / "gate_v1"
    for s in ("train", "val", "test"):
        (src / "images" / s).mkdir(parents=True)
        (src / "images" / s / "a.jpg").write_bytes(b"x")
    (src / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames: [a]\n")
    y = train.prepare_dataset("gate_v1", tmp_path / "drive", tmp_path / "work", tmp_path / "input")
    cfg = yaml.safe_load(y.read_text(encoding="utf-8"))
    assert Path(cfg["path"]) == (tmp_path / "work" / "datasets" / "gate_v1").resolve()
    assert (tmp_path / "work" / "datasets" / "gate_v1" / train.DONE_MARK).exists()
    with pytest.raises(SystemExit, match="Kaggle"):
        train.prepare_dataset("gate_v9", tmp_path / "drive", tmp_path / "work", tmp_path / "input")


def test_paths_kaggle_block(monkeypatch):
    monkeypatch.setenv("GATECOUNT_ENV", "kaggle")
    for k in ("DRIVE", "WORK", "KAGGLE_INPUT"):
        monkeypatch.delenv(f"GATECOUNT_{k}", raising=False)
    p = get_paths()
    assert p["env"] == "kaggle"
    assert p["drive"].as_posix() == "/kaggle/working/DL-traffic"
    assert p["work"].as_posix() == "/tmp/work"
    assert p["kaggle_input"].as_posix() == "/kaggle/input"
    monkeypatch.setenv("GATECOUNT_ENV", "nowhere")
    with pytest.raises(ValueError):
        get_paths()


def test_parse_queue(tmp_path):
    a, b = tmp_path / "a.yaml", tmp_path / "b.yaml"
    a.write_text("x: 1")
    b.write_text("x: 1")
    dev, cfgs = run_queues.parse_queue(f"1:{a},{b}")
    assert dev == "1" and cfgs == [a, b]
    with pytest.raises(SystemExit, match="dạng"):
        run_queues.parse_queue("a.yaml")
    with pytest.raises(SystemExit, match="Không thấy config"):
        run_queues.parse_queue(f"0:{tmp_path / 'missing.yaml'}")


def test_restore_runs_copies_only_missing(tmp_path):
    prev = tmp_path / "input" / "nb-output" / "DL-traffic" / "runs"
    for r in ("exp02_x", "exp04_y"):
        (prev / r / "weights").mkdir(parents=True)
        (prev / r / "weights" / "last.pt").write_bytes(b"old")
    dst = tmp_path / "working" / "runs"
    (dst / "exp02_x" / "weights").mkdir(parents=True)
    (dst / "exp02_x" / "weights" / "last.pt").write_bytes(b"current")
    got = run_queues.restore_runs(tmp_path / "input", dst)
    assert got == ["exp04_y"]
    assert (dst / "exp02_x" / "weights" / "last.pt").read_bytes() == b"current"
    assert (dst / "exp04_y" / "weights" / "last.pt").read_bytes() == b"old"
    assert run_queues.restore_runs(None, dst) == []


def test_last_lines_strips_progress_and_ansi(tmp_path):
    f = tmp_path / "q.log"
    f.write_bytes(b"a\r\n\x1b[34mtrain\x1b[0m: 1/6\r 6/6 done\r\nb\n")
    assert run_queues.last_lines(f, 5) == ["a", "6/6 done".rjust(9), "b"]
