"""Giao diện dựng được (không mở server) và các hàm thuần của app/demo.py."""
import sys
from pathlib import Path

import pytest

gr = pytest.importorskip("gradio")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import demo  # noqa: E402


def test_build_ui_and_help_text():
    ui = demo.build_ui()
    assert ui is not None
    md = demo.help_markdown()
    assert "RÒNG" in md and "A3." in md and "APP_HELP" not in md


def test_throttle_limits_updates():
    th = demo.Throttle(disp_fps=10)
    assert th.due(100.0) == (True, True, True)
    assert th.due(100.05) == (False, False, False)            # chưa tới 0,1 s
    img, tbl, plot = th.due(100.11)
    assert img and not tbl and not plot
    assert th.due(100.12, force_tbl=True)[1]                  # có lượt mới -> cập nhật bảng ngay


def test_kpi_and_series_complete():
    assert "RÒNG" not in demo.kpi("VÀO", 3) and "3" in demo.kpi("VÀO", 3)
    assert len(demo.SERIES) == 8 and set(demo.SERIES) == set(demo.SERIES_COLORS)
