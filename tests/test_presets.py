"""Cấu hình gợi ý (configs/count_presets.yaml) và cấu hình người dùng tự lưu."""
from pathlib import Path

import pytest
import yaml

from gatecount import presets as ps


def test_frames_for_keeps_seconds_across_strides():
    # k = 0,5 s: 10 frame xử lý/giây -> 5 frame; GPU mạnh 60 frame/giây (stride 1) -> 30 frame
    assert ps.frames_for(0.5, 60, 6) == 5
    assert ps.frames_for(0.5, 60, 1) == 30
    assert ps.frames_for(0.5, 30, 3) == 5
    assert ps.frames_for(0.01, 30, 3) == 1                    # không bao giờ < 1
    assert ps.seconds_for(5, 60, 6) == pytest.approx(0.5)


def test_load_presets_and_conversion(tmp_path):
    f = tmp_path / "p.yaml"
    f.write_text(yaml.safe_dump({"videos": {"video 1.mp4": {
        "ref_frame": 150, "line": [[1, 2], [3, 4]], "k_sec": 0.8, "confirm_sec": 0.3, "margin_px": 12.0,
        "inside": "VÀO = vào trường", "unknown_field": 1}}}, allow_unicode=True), encoding="utf-8")
    p = ps.load_presets(f)["video 1.mp4"]
    assert p.ref_frame == 150 and p.line == [[1, 2], [3, 4]] and p.margin_px == 12.0
    assert p.k_frames(30, 3) == 8 and p.confirm_frames(30, 3) == 3
    assert ps.preset_for("D:/x/VIDEO 1.MP4", {"video 1.mp4": p}) is p
    assert ps.load_presets(tmp_path / "none.yaml") == {}


def test_save_and_load_user(tmp_path):
    assert ps.load_user("video 3.MOV", tmp_path) is None
    p = ps.save_user("D:/v/video 3.MOV", {"k": 7, "line": [[0, 0], [5, 5]]}, tmp_path)
    assert p.parent == tmp_path and " " not in p.name
    d = ps.load_user("video 3.MOV", tmp_path)
    assert d["k"] == 7 and d["line"] == [[0, 0], [5, 5]] and d["video"] == "video 3.MOV" and "saved_at" in d
    p.write_text("{hỏng", encoding="utf-8")
    assert ps.load_user("video 3.MOV", tmp_path) is None     # file hỏng -> coi như chưa lưu


def test_repo_presets_are_valid():
    """configs/count_presets.yaml (do scripts/tune_line.py tạo) đọc được và hợp lệ."""
    if not ps.PRESETS_PATH.is_file():
        pytest.skip("chưa có configs/count_presets.yaml")
    from gatecount.counting import Line
    allp = ps.load_presets()
    assert allp
    for name, p in allp.items():
        assert p.line and len(p.line) == 2, name
        Line(tuple(p.line[0]), tuple(p.line[1]))               # 2 điểm khác nhau
        assert 0 < p.k_sec <= 5 and 0 < p.confirm_sec <= 2, name
        assert p.margin_px is None or 0 < p.margin_px < 200, name
        assert p.roi is None or len(p.roi) >= 3, name
        assert p.ref_frame >= 0
