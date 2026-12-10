"""Config exp02-07 (exp02-05: ma trận v8/26 x scratch/COCO; exp06/07: đổi dữ liệu) và các nhánh của
train.py / run_queues.py / kaggle_run.py / paths.py."""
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
    "exp06": ("exp06_y8s_960_gatev2_coco", "yolov8s.pt", "coco"),
    "exp07": ("exp07_y8s_960_gatev2ctrl480_coco", "yolov8s.pt", "coco"),
}
DATA = {"exp06": ("gate_v2", "data.yaml"), "exp07": ("gate_v2", "data_ctrl480.yaml")}


def load(e):
    return yaml.safe_load((REPO / f"configs/experiments/{e}.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("e", EXPS)
def test_config_name_model_init(e):
    exp = load(e)
    name, model, init = EXPS[e]
    assert (exp["name"], exp["model"]) == (name, model)
    assert (exp["data"], exp.get("data_yaml", "data.yaml")) == DATA.get(e, ("gate_v1", "data.yaml"))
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
    # exp06/07 so với exp02 chỉ khác dữ liệu: cùng model, cùng khối train (kể cả pretrained)
    assert load("exp06")["train"] == load("exp02")["train"] == load("exp07")["train"]
    assert load("exp06")["model"] == load("exp07")["model"] == load("exp02")["model"]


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


def test_prepare_dataset_with_list_yaml(tmp_path):
    """exp07: data_ctrl480.yaml có train là file danh sách .txt; đếm đúng, ghi data_ctrl480_abs.yaml riêng,
    và báo lỗi nếu danh sách trỏ tới ảnh không có."""
    src = tmp_path / "input" / "gate-v2" / "gate_v2"
    for s in ("train", "val", "test"):
        (src / "images" / s).mkdir(parents=True)
    for n in ("a", "b", "c"):
        (src / "images" / "train" / f"{n}.jpg").write_bytes(b"x")
    (src / "images" / "val" / "v.jpg").write_bytes(b"x")
    (src / "images" / "test" / "t.jpg").write_bytes(b"x")
    base = "path: .\nval: images/val\ntest: images/test\nnames: [a]\n"
    (src / "data.yaml").write_text("train: images/train\n" + base)
    (src / "data_ctrl480.yaml").write_text("train: train_ctrl480.txt\n" + base)
    (src / "train_ctrl480.txt").write_text("./images/train/a.jpg\n./images/train/c.jpg\n")
    y = train.prepare_dataset("gate_v2", tmp_path / "drive", tmp_path / "work", tmp_path / "input",
                              "data_ctrl480.yaml")
    assert y.name == "data_ctrl480_abs.yaml"
    cfg = yaml.safe_load(y.read_text(encoding="utf-8"))
    root = Path(cfg["path"])
    assert train.count_images(root, cfg["train"]) == 2
    assert train.count_images(root, "images/train") == 3
    assert train.prepare_dataset("gate_v2", tmp_path / "drive", tmp_path / "work", None).name == "data_abs.yaml"
    (root / "train_ctrl480.txt").write_text("./images/train/a.jpg\n./images/train/zzz.jpg\n")
    with pytest.raises(SystemExit, match="không tồn tại"):
        train.count_images(root, "train_ctrl480.txt")
    with pytest.raises(SystemExit, match="không có data_x.yaml"):
        train.prepare_dataset("gate_v2", tmp_path / "drive", tmp_path / "work", None, "data_x.yaml")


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
    dst2 = tmp_path / "working2" / "runs"
    assert run_queues.restore_runs(tmp_path / "input", dst2, only=["exp04_y", "exp06_z"]) == ["exp04_y"]
    assert not (dst2 / "exp02_x").exists()


def test_last_lines_strips_progress_and_ansi(tmp_path):
    f = tmp_path / "q.log"
    f.write_bytes(b"a\r\n\x1b[34mtrain\x1b[0m: 1/6\r 6/6 done\r\nb\n")
    assert run_queues.last_lines(f, 5) == ["a", "6/6 done".rjust(9), "b"]


def test_kaggle_queues_cover_all_experiments_once():
    """2 GPU: mỗi config đúng một hàng đợi, mỗi GPU một kiến trúc; 1 GPU hoặc ép device: cả 4 trên một device."""
    import kaggle_run
    for n_gpu, override in ((2, None), (1, None), (0, "cpu")):
        specs = [run_queues.parse_queue(q) for q in kaggle_run.queues_for(n_gpu, override)]
        cfgs = sorted(c.stem for _, cs in specs for c in cs)
        assert cfgs == ["exp02", "exp03", "exp04", "exp05"]
        assert len({d for d, _ in specs}) == len(specs)
    q0, q1 = kaggle_run.queues_for(2)
    assert "exp02" in q0 and "exp04" in q0 and "exp03" in q1 and "exp05" in q1


def test_kaggle_queues_exp06_07():
    """exp06, exp07 trên T4 x2: mỗi GPU một run (song song); 1 GPU: lần lượt; dataset cần là gate_v2."""
    import kaggle_run
    E = kaggle_run.E
    ex = ["exp06", "exp07"]
    assert kaggle_run.queues_for(2, exps=ex) == [f"0:{E}exp06.yaml", f"1:{E}exp07.yaml"]
    assert kaggle_run.queues_for(1, exps=ex) == [f"0:{E}exp06.yaml,{E}exp07.yaml"]
    assert kaggle_run.queues_for(4, exps=ex) == [f"0:{E}exp06.yaml", f"1:{E}exp07.yaml"]
    assert kaggle_run.datasets_of(ex) == ["gate_v2"]
    assert kaggle_run.datasets_of(kaggle_run.EXPS) == ["gate_v1"]


def test_smoke_estimate(tmp_path):
    import json

    import kaggle_run
    for e, spe in (("exp03", 10.0), ("exp04", 8.0)):
        name = load(e)["name"] + "_smoke"
        (tmp_path / name).mkdir()
        (tmp_path / name / "run_meta.json").write_text(json.dumps({"seconds_per_epoch": spe}))
    lines = kaggle_run.smoke_estimate(tmp_path, n_train=480, epochs=200, n_gpu=2)
    text = "\n".join(lines)
    assert "48 s/epoch" in text and "38 s/epoch" in text     # 10*4.8, 8*4.8
    assert "5.3 giờ" in text                                  # 2 run * 200 epoch * 48 s / 3600 (GPU chậm hơn)
    lines1 = kaggle_run.smoke_estimate(tmp_path, n_train=480, epochs=200, n_gpu=1)
    assert "9.6 giờ" in "\n".join(lines1)                     # 2*200*(48+38.4)/3600


def test_smoke_estimate_exp06_07(tmp_path):
    """Smoke chạy chính exp06, exp07; mỗi run ước tính theo số ảnh train của nó (700 và 480)."""
    import json

    import kaggle_run
    for e in ("exp06", "exp07"):
        name = load(e)["name"] + "_smoke"
        (tmp_path / name).mkdir()
        (tmp_path / name / "run_meta.json").write_text(json.dumps({"seconds_per_epoch": 5.0}))
    ex = ["exp06", "exp07"]
    lines = kaggle_run.smoke_estimate(tmp_path, {"exp06": 700, "exp07": 480}, 200, 2, exps=ex, smoke=ex)
    text = " | ".join(lines)
    assert "35 s/epoch" in text and "24 s/epoch" in text     # 5/100*700, 5/100*480
    assert "1.9 giờ" in text                                  # GPU chậm nhất: 200*35/3600
