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


# ---------------------------------------------------------------- cấu hình: gợi ý / lưu / đổi khi đang chạy
@pytest.fixture
def tiny(tmp_path, monkeypatch):
    """Video 64x48 10 fps 30 frame + preset giả + thư mục lưu tạm (không đụng work/demo/saved thật)."""
    import cv2
    import numpy as np
    from gatecount import presets as ps
    p = tmp_path / "tiny.avi"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(30):
        w.write(np.full((48, 64, 3), i * 8, np.uint8))
    w.release()
    pre = ps.Preset(video="tiny.avi", ref_frame=7, line=[[0, 24], [64, 24]], roi=[[0, 0], [64, 0], [64, 48]],
                    k_sec=0.8, confirm_sec=0.3, margin_px=3.0, inside="VÀO = xuống")
    monkeypatch.setattr(demo, "load_presets", lambda: {"tiny.avi": pre})
    monkeypatch.setattr(ps, "SAVED_DIR", tmp_path / "saved")
    return p


def _out(res):
    names = ["model", "custom", "card", "device", "dev_md", "imgsz", "stride", "conf", "start", "duration",
             "roi_blackout", "save_video", "disp_fps", "realtime", "show_ids", "show_trails", "show_conf", "k",
             "confirm", "margin", "stabilize", "kc_md", "frame_sl", "st", "setup_img", "setup_info", "cfg_src",
             "vid_info"]
    assert len(res) == len(names)
    return dict(zip(names, res))


def test_load_video_applies_preset_with_seconds_to_frames(tiny):
    o = _out(demo.load_video(str(tiny), demo.empty_state(), "cpu"))
    st = o["st"]
    assert st["line"] == [[0.0, 24.0], [64.0, 24.0]] and st["frame_idx"] == 7 and len(st["roi"]) == 3
    stride = o["stride"]                                   # gợi ý CPU cho video 10 fps
    assert o["k"]["value"] == demo.frames_for(0.8, 10, stride) and o["confirm"]["value"] == demo.frames_for(0.3, 10, stride)
    assert o["margin"] == 3.0 and "gợi ý" in o["cfg_src"]


def test_save_then_reload_uses_saved(tiny):
    st = _out(demo.load_video(str(tiny), demo.empty_state(), "cpu"))["st"]
    st["line"] = [[1.0, 10.0], [60.0, 12.0]]
    vals = dict(model=demo.REG.default.key, custom="", device="cpu", imgsz="640", stride=2, conf=0.3, start=0,
                duration=0, roi_blackout=False, save_video=True, disp_fps=5, realtime=True, show_ids=True,
                show_trails=False, show_conf=False, k=9, confirm=4, margin=0, stabilize=False)
    st, html = demo.save_config(st, *[vals[k] for k in demo.PARAMS])
    assert "Đã lưu" in html
    o = _out(demo.load_video(str(tiny), demo.empty_state(), "cpu"))
    assert o["st"]["line"] == [[1.0, 10.0], [60.0, 12.0]] and o["k"]["value"] == 9 and o["stride"] == 2
    assert o["imgsz"] == "640" and o["stabilize"] is False and "đã lưu" in o["cfg_src"]
    o2 = _out(demo.reset_to_suggested(o["st"], "cpu"))      # ↺ Khôi phục gợi ý: bỏ qua bản đã lưu
    assert o2["st"]["line"] == [[0.0, 24.0], [64.0, 24.0]] and "gợi ý" in o2["cfg_src"]


def test_pending_warning_only_for_restart_params(tiny):
    st = _out(demo.load_video(str(tiny), demo.empty_state(), "cpu"))["st"]
    v = dict(model=demo.REG.default.key, custom="", device="cpu", imgsz="960", stride=2, conf=0.4, start=0,
             duration=0, roi_blackout=False, save_video=True, disp_fps=5, realtime=True, show_ids=True,
             show_trails=True, show_conf=False, k=5, confirm=2, margin=0, stabilize=True)
    my = demo.start_run("s1", "count", st, v)
    try:
        assert demo.pending_html("s1", st, v) == ""
        assert demo.pending_html("s1", st, {**v, "disp_fps": 20, "show_ids": False}) == ""   # ⚡ áp dụng ngay
        html = demo.pending_html("s1", st, {**v, "imgsz": "640", "k": 8})
        assert "imgsz</b> 960 → 640" in html and "<b>k</b> 5 → 8" in html
        st2 = {**st, "line": [[0, 0], [10, 10]]}
        assert "vạch" in demo.pending_html("s1", st2, v)
        my2 = demo.start_run("s1", "count", st, v)            # Chạy lại: lần cũ thấy số thứ tự đổi
        assert demo.RUN["s1"] == my2 != my
        demo.end_run("s1", my)                                 # lần cũ kết thúc không xóa trạng thái lần mới
        assert demo.RUNNING["s1"]["token"] == my2
    finally:
        demo.RUNNING.pop("s1", None)


def test_throttle_set_fps_live():
    th = demo.Throttle(disp_fps=2)
    th.due(100.0)
    assert not th.due(100.2)[0]
    th.set_fps(10)
    assert th.due(100.31)[0]


def test_gradio_fn_passes_request_and_keeps_generator():
    import inspect

    def gen(st, *vals, request):
        yield (st, len(vals), request)

    w = demo.gradio_fn(gen)
    sig = inspect.signature(w)
    assert list(sig.parameters)[-1] == "request" and sig.parameters["request"].annotation is gr.Request
    assert inspect.isgeneratorfunction(w)
    assert list(w("S", *range(len(demo.PARAMS)), "REQ")) == [("S", len(demo.PARAMS), "REQ")]
    w2 = demo.gradio_fn(lambda st, *vals: (st, vals[0]))
    assert "request" not in inspect.signature(w2).parameters and w2("S", 7, *range(len(demo.PARAMS) - 1)) == ("S", 7)


def test_kc_slider_limits_grow_for_60fps_stride_1():
    """Lỗi Bảo gặp ở video 15 (60 fps): k 1,5 s, hạ stride 6 -> 1 thì k = 90 frame > giới hạn cũ 60 của thanh trượt."""
    st = demo.empty_state()
    st["meta"] = {"fps": 60.0}
    st["stride_prev"] = 6
    st, ku, cu, txt = demo.rescale_kc(1, 15, 2, st)
    assert ku["value"] == 90 and ku["maximum"] >= 90                 # 1,5 s ở 60 frame/giây
    assert cu["value"] == 12 and cu["maximum"] >= 12
    assert ku["maximum"] == demo.frames_for(demo.K_MAX_SEC, 60, 1)
    st, ku, cu, _ = demo.rescale_kc(6, 90, 12, st)                    # quay về stride 6: thanh trượt co lại tối thiểu
    assert ku["value"] == 15 and ku["maximum"] == demo.K_MIN_MAX and cu["maximum"] == demo.C_MIN_MAX
    ku, cu, _ = demo.kc_updates(10_000, 0, 6, st)                     # giá trị ngoài khoảng bị kẹp lại
    assert ku["value"] == ku["maximum"] and cu["value"] == 1
