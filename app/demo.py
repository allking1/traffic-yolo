"""Giao diện demo local: (1) mật độ — số box mỗi lớp từng frame, (2) lưu lượng — đếm lượt qua vạch (ByteTrack).

Chạy:  python -X utf8 app/demo.py   (Windows: bấm đúp run_demo.bat)   -> mở http://127.0.0.1:7860
Chỉ chạy trên máy (127.0.0.1, không share link, tắt analytics): video có học sinh không rời khỏi máy.

Giao diện chỉ là lớp vỏ: mọi xử lý nằm ở src/gatecount/analyzer.py (dùng chung với scripts/count_video.py),
nên cùng run_config.json thì giao diện và CLI ra cùng con số. Hướng dẫn hiển thị trong tab "Giải thích"
được đọc từ docs/demo_guide.md (phần giữa APP_HELP_START và APP_HELP_END).

Hiển thị nhẹ: model xử lý đủ mọi frame (theo stride), nhưng ảnh chỉ gửi lên trình duyệt tối đa N lần/giây,
bảng 2 lần/giây, biểu đồ 1 lần/giây — trình duyệt không vẽ kịp 15-30 ảnh lớn mỗi giây.

Chạy / tạm dừng / chạy tiếp (mỗi tab một lần chạy riêng, hai tab không dừng lẫn nhau):
  ▶ Chạy · ⏸ Tạm dừng (giữ nguyên tracker, bộ đếm, vị trí video) · ▶ Chạy tiếp · ⏹ Kết thúc (đóng video kết quả)
  · ↻ Chạy lại từ đầu.
Đổi thông số khi đang chạy:
  - ⚡ áp dụng ngay (chỉ ảnh hưởng phần xem): số ảnh hiển thị/giây, phát đúng tốc độ, hiện ID / vết / conf.
  - ↻ áp dụng khi ▶ Chạy tiếp:
      k, c, m, vạch, ROI (tab Lưu lượng): đếm lại từ đầu bằng quỹ đạo đã lưu (không chạy lại model);
      model, thiết bị, imgsz, stride, conf, độ dài, bù rung, tô đen ROI, ghi video: từ chỗ dừng trở đi.
  - Bắt đầu và frame vẽ (mốc bù rung): chỉ đổi được bằng ↻ Chạy lại từ đầu.
  Đổi khi đang chạy -> khung vàng liệt kê thông số đã đổi và sẽ được áp dụng thế nào.
Mỗi video có cấu hình gợi ý (configs/count_presets.yaml) và cấu hình người dùng tự lưu (work/demo/saved/).
"""
from __future__ import annotations

import dataclasses
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import cv2  # noqa: E402
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gatecount.analyzer import (CLASS_VI, CountJob, DetectJob, RunConfig, draw_line, draw_roi, preset_roi,  # noqa: E402
                                read_frame, resize_w, video_meta)
from gatecount.counting import GROUP_VI, GROUPS, Line  # noqa: E402
from gatecount.devices import detect_devices, resolve_device, suggest  # noqa: E402
from gatecount.models import ModelSpec, load_registry  # noqa: E402
from gatecount.presets import (frames_for, load_presets, load_user, preset_for, save_user, saved_path,  # noqa: E402
                               seconds_for)  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
SETUP_W = 1280          # cỡ ảnh để vẽ vạch / ROI
OUT_ROOT = REPO / "work" / "demo"
GUIDE = REPO / "docs" / "demo_guide.md"
CUSTOM = "__custom__"
REG = load_registry()
TABLE_EVERY_S, PLOT_EVERY_S = 0.5, 1.0
RUN_LABEL, RERUN_LABEL = "▶ Chạy", "↻ Chạy lại từ đầu"
PAUSE_LABEL, FINISH_LABEL = "⏸ Tạm dừng", "⏹ Kết thúc"
RESUME_LABEL, RESUME_NEW_LABEL = "▶ Chạy tiếp", "▶ Chạy tiếp (áp dụng thông số mới)"
MODES = ("detect", "count")

# Trạng thái theo (phiên trình duyệt, tab). Mỗi lần bấm Chạy / Chạy tiếp lấy một số thứ tự (token) mới: vòng lặp
# cũ thấy token đã đổi thì tự dừng (cách "Chạy lại từ đầu" dừng lần cũ). STOP / FINISH[key] = token của vòng lặp
# bị bấm Tạm dừng / Kết thúc.
SESS: dict[tuple[str, str], dict] = {}   # {"token","state","job","vals","dev_label","total","step"}
TOKEN: dict[tuple[str, str], int] = {}
STOP: dict[tuple[str, str], int] = {}
FINISH: dict[tuple[str, str], int] = {}
LIVE: dict[str, dict] = {}       # thông số ⚡ áp dụng ngay, vòng lặp đọc mỗi frame
ACTIVE = ("loading", "running", "paused")

# Tên các ô điều khiển, đúng thứ tự `params` trong build_ui (hàm chạy nhận theo thứ tự này).
PARAMS = ["model", "custom", "device", "imgsz", "stride", "conf", "start", "duration", "roi_blackout", "save_video",
          "disp_fps", "realtime", "show_ids", "show_trails", "show_conf", "k", "confirm", "margin", "stabilize"]
LIVE_KEYS = ["disp_fps", "realtime", "show_ids", "show_trails", "show_conf"]
# Các thông số ↻ được theo dõi: đổi khi đang chạy / tạm dừng thì báo và áp dụng lúc Chạy tiếp (xem kind()).
WATCH_COMMON = ["model", "custom", "device", "imgsz", "stride", "conf", "start", "duration", "roi_blackout",
                "save_video", "roi"]
WATCH = {"detect": WATCH_COMMON, "count": WATCH_COMMON + ["k", "confirm", "margin", "stabilize", "line", "frame_idx"]}
RESTART_ONLY = ("start", "frame_idx")
RECOUNT_KEYS = ("k", "confirm", "margin", "line", "roi")
LABEL = {"model": "model", "custom": "file .pt", "device": "thiết bị", "imgsz": "imgsz", "stride": "stride",
         "conf": "conf", "start": "bắt đầu", "duration": "độ dài", "roi_blackout": "tô đen ngoài ROI",
         "save_video": "tạo video phát lại", "k": "k", "confirm": "c", "margin": "m", "stabilize": "bù rung",
         "line": "vạch", "roi": "ROI", "frame_idx": "frame vẽ (mốc bù rung)"}

CSS = """
.step-title {font-weight: 700; font-size: 1.05rem; margin: 6px 0 2px 0;}
.kpis {display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin: 4px 0 8px 0;}
.kpi {border-radius: 10px; padding: 10px 12px; background: var(--block-background-fill);
      border: 1px solid var(--border-color-primary);}
.kpi .lbl {font-size: .85rem; opacity: .8;}
.kpi .val {font-size: 1.7rem; font-weight: 700; line-height: 1.2;}
.kpi .sub {font-size: .78rem; opacity: .7;}
.kpi.in .val {color: #16a34a;} .kpi.out .val {color: #ea580c;} .kpi.net .val {color: #2563eb;}
.status {font-size: .92rem; line-height: 1.5;}
.bar {height: 8px; border-radius: 4px; background: var(--border-color-primary); overflow: hidden; margin: 4px 0;}
.bar > div {height: 100%; background: #2563eb;}
.warn {color: #b45309;}
.pending {border-left: 4px solid #f59e0b; background: rgba(245, 158, 11, .10); padding: 8px 10px; border-radius: 6px;
          margin: 4px 0;}
.cfgsrc {font-size: .9rem; border-left: 4px solid #2563eb; background: rgba(37, 99, 235, .07); padding: 6px 10px;
         border-radius: 6px;}
"""


# ====================================================================== model + thiết bị
def model_choices():
    return [(m.name + ("" if m.available else "  (chưa có trọng số)"), m.key) for m in REG.models] + \
           [("Tự chọn file .pt…", CUSTOM)]


def resolve_spec(key: str, custom_path: str) -> ModelSpec:
    if key == CUSTOM:
        p = Path((custom_path or "").strip().strip('"'))
        if not p.is_file():
            raise gr.Error(f"Không thấy file trọng số: {p}")
        return ModelSpec.custom(p)
    spec = REG.get(key)
    if not spec.available:
        raise gr.Error(f"Model {spec.name} chưa có trọng số: cần file {spec.weights} (xem weights/README.md).")
    return spec


def model_card(key):
    if key == CUSTOM:
        return "Nhập đường dẫn file .pt rồi bấm ra ngoài ô."
    return REG.get(key).describe_md(REG.test_columns)


def on_model(key):
    """Người dùng đổi model (sự kiện .input): conf về ngưỡng gợi ý của model đó."""
    if key == CUSTOM:
        return gr.update(visible=True), model_card(key), gr.update()
    return gr.update(visible=False), model_card(key), REG.get(key).conf


def on_custom(path):
    p = Path((path or "").strip().strip('"'))
    return ModelSpec.custom(p).describe_md() if p.is_file() else "⚠ Không thấy file."


def device_choices():
    devs = detect_devices()
    return [(f"Tự động — {devs[0].label}", "auto")] + [(d.label, d.key) for d in devs]


def video_fps(st) -> float:
    return st["meta"]["fps"] if st.get("meta") else 30.0


def device_hint(dev_key, st):
    d = resolve_device(dev_key)
    fps = video_fps(st)
    s = suggest(d.kind, fps)
    return (f"**Đang dùng:** {d.label}  \n**Gợi ý** (video {fps:.0f} fps): imgsz **{s['imgsz']}** · stride **{s['stride']}** · "
            f"hiển thị **{s['display_fps']}** ảnh/giây. {s['note']}")


def kc_text(k, confirm, stride, st):
    fps = video_fps(st)
    eff = fps / max(1, int(stride))
    return (f"k = {int(k)} frame ≈ **{seconds_for(k, fps, stride):.2f} s** · c = {int(confirm)} frame ≈ "
            f"**{seconds_for(confirm, fps, stride):.2f} s** (video {fps:.0f} fps, stride {int(stride)} → "
            f"{eff:.0f} frame xử lý/giây). Đổi stride thì k, c tự đổi theo để giữ nguyên số giây.")


K_MAX_SEC, C_MAX_SEC = 5.0, 2.0       # giới hạn thanh trượt k, c tính theo giây (đổi ra frame theo fps, stride)
K_MIN_MAX, C_MIN_MAX = 60, 30         # thanh trượt không bao giờ ngắn hơn mức này


def kc_limits(st, stride) -> tuple[int, int]:
    """Giá trị tối đa của thanh trượt k, c (frame). Video 60 fps với stride 1 xử lý 60 frame/giây, nên k = 1,5 s
    là 90 frame: thanh trượt cố định 1-60 sẽ báo lỗi "Value 90 is greater than maximum value 60"."""
    fps = video_fps(st)
    return (max(K_MIN_MAX, frames_for(K_MAX_SEC, fps, stride)), max(C_MIN_MAX, frames_for(C_MAX_SEC, fps, stride)))


def kc_updates(k, confirm, stride, st):
    """gr.update cho k, c: đặt giá trị và nới giới hạn thanh trượt theo fps, stride (kẹp giá trị vào giới hạn)."""
    kmax, cmax = kc_limits(st, stride)
    k, confirm = min(max(1, int(k)), kmax), min(max(1, int(confirm)), cmax)
    return gr.update(value=k, maximum=kmax), gr.update(value=confirm, maximum=cmax), kc_text(k, confirm, stride, st)


def rescale_kc(new_stride, k, confirm, st):
    """Người dùng đổi stride: đổi k, c (đếm theo frame xử lý) để giữ nguyên số giây."""
    fps = video_fps(st)
    old = st.get("stride_prev") or new_stride
    k2 = frames_for(seconds_for(k, fps, old), fps, new_stride)
    c2 = frames_for(seconds_for(confirm, fps, old), fps, new_stride)
    st["stride_prev"] = int(new_stride)
    return (st, *kc_updates(k2, c2, new_stride, st))


def apply_suggestion(dev_key, k, confirm, st):
    d = resolve_device(dev_key)
    s = suggest(d.kind, video_fps(st))
    st, ku, cu, txt = rescale_kc(s["stride"], k, confirm, st)
    return str(s["imgsz"]), s["stride"], s["display_fps"], st, ku, cu, txt


# ====================================================================== video + vẽ vạch / ROI
def local_videos() -> list[tuple[str, str]]:
    """(tên hiển thị, đường dẫn) của các video trong thư mục video/ của repo."""
    d = REPO / "video"
    if not d.is_dir():
        return []
    presets = load_presets()
    return [(p.name + ("  ★ có gợi ý" if preset_for(p, presets) else ""), str(p))
            for p in sorted(d.iterdir(), key=lambda x: (len(x.stem), x.stem)) if p.suffix.lower() in VIDEO_EXT]


def empty_state():
    return {"video": None, "meta": None, "frame_idx": 0, "base": None, "scale": 1.0, "line": [], "roi": [],
            "margin": None, "stride_prev": None, "cfg_src": ""}


def render_setup(st):
    if st["base"] is None:
        return None
    img = st["base"].copy()
    h = img.shape[0]
    th = max(2, img.shape[1] // 600)
    if st["roi"]:
        pts = np.array(st["roi"], float)
        if len(pts) >= 3:
            over = img.copy()
            cv2.fillPoly(over, [np.round(pts).astype(np.int32)], (0, 230, 255))
            cv2.addWeighted(over, 0.12, img, 0.88, 0, dst=img)
            draw_roi(img, pts)
        else:
            cv2.polylines(img, [np.round(pts).astype(np.int32)], False, (0, 230, 255), th)
        for p in pts:
            cv2.circle(img, (int(p[0]), int(p[1])), th * 3, (0, 230, 255), -1)
    if len(st["line"]) == 2:
        draw_line(img, Line(tuple(st["line"][0]), tuple(st["line"][1])), st.get("margin") or 0.01 * h)
    for p in st["line"]:
        cv2.circle(img, (int(p[0]), int(p[1])), th * 4, (0, 255, 0), -1)
    return cv2.cvtColor(resize_w(img, SETUP_W), cv2.COLOR_BGR2RGB)


def describe_setup(st):
    if st["video"] is None:
        return "Chưa chọn video (cột trái, mục ②)."
    n_roi = len(st["roi"])
    line = "chưa có — click 2 điểm" if len(st["line"]) < 2 else "✓ " + str([[round(v) for v in p] for p in st["line"]])
    roi = "không (cả khung)" if n_roi < 3 else f"✓ {n_roi} điểm"
    return f"Frame **{st['frame_idx']}** · Vạch: {line} · ROI: {roi}"


def video_info(st):
    if st["video"] is None:
        return ""
    m = st["meta"]
    return f"**{Path(st['video']).name}** · {m['w']}×{m['h']} · {m['fps']:.0f} fps · {m['duration']:.0f} s"


def set_frame(st, idx: int):
    st["frame_idx"] = int(idx)
    st["base"] = read_frame(st["video"], int(idx))
    st["scale"] = st["base"].shape[1] / min(SETUP_W, st["base"].shape[1])


def on_frame(idx, st):
    if st["video"] is None:
        return st, None, describe_setup(st)
    set_frame(st, idx)
    return st, render_setup(st), describe_setup(st)


def on_click(evt: gr.SelectData, st, mode):
    if st["base"] is None:
        return st, None, describe_setup(st)
    x, y = evt.index[0] * st["scale"], evt.index[1] * st["scale"]
    if mode.startswith("Vạch"):
        st["line"] = ([] if len(st["line"]) >= 2 else st["line"]) + [[x, y]]
    else:
        st["roi"].append([x, y])
    return st, render_setup(st), describe_setup(st)


def _edit(fn):
    def h(st):
        fn(st)
        return st, render_setup(st), describe_setup(st)
    return h


clear_line = _edit(lambda st: st.update(line=[]))
clear_roi = _edit(lambda st: st.update(roi=[]))
undo_roi = _edit(lambda st: st.update(roi=st["roi"][:-1]))
flip_line = _edit(lambda st: st.update(line=st["line"][::-1]) if len(st["line"]) == 2 else None)


def load_preset_roi(st):
    if st["base"] is None:
        raise gr.Error("Chưa chọn video")
    p = preset_for(st["video"], load_presets())
    if p and p.roi and p.ref_frame == st["frame_idx"]:
        st["roi"] = [list(map(float, q)) for q in p.roi]
    else:
        poly = preset_roi(st["video"], st["base"])
        if poly is None:
            raise gr.Error("Video này chưa khai báo ROI trong configs/videos.yaml — hãy click để vẽ ROI.")
        st["roi"] = [[float(x), float(y)] for x, y in poly]
    return st, render_setup(st), describe_setup(st)


def on_margin(margin, st):
    st["margin"] = float(margin) if margin else None
    return st, render_setup(st)


# ====================================================================== cấu hình: gợi ý / đã lưu / mặc định
def suggested_values(st, dev_key) -> tuple[dict, str]:
    """Cấu hình gợi ý cho video đang chọn trên thiết bị đang chọn (+ mô tả nguồn gốc)."""
    fps = video_fps(st)
    dev = resolve_device(dev_key)
    s = suggest(dev.kind, fps)
    p = preset_for(st["video"], load_presets()) if st["video"] else None
    model_key = (p.model if p and p.model in REG.keys() else REG.default.key)
    k_sec, c_sec = (p.k_sec, p.confirm_sec) if p else (0.5, 0.2)
    v = {"model": model_key, "custom": "", "device": dev_key, "imgsz": str(s["imgsz"]), "stride": s["stride"],
         "conf": REG.get(model_key).conf, "start": 0, "duration": 0, "roi_blackout": False, "save_video": True,
         "disp_fps": s["display_fps"], "realtime": True, "show_ids": True, "show_trails": True, "show_conf": False,
         "k": frames_for(k_sec, fps, s["stride"]), "confirm": frames_for(c_sec, fps, s["stride"]),
         "margin": round(p.margin_px, 1) if p and p.margin_px else 0, "stabilize": True,
         "line": [list(map(float, q)) for q in p.line] if p and p.line else [],
         "roi": [list(map(float, q)) for q in p.roi] if p and p.roi else None,
         "frame_idx": int(p.ref_frame) if p else 0}
    if p:
        src = (f"★ **Cấu hình gợi ý cho video này** — {p.inside or 'vạch đã đặt sẵn'}. k {k_sec:g} s, c {c_sec:g} s, "
               f"m {p.margin_px:.0f} px. {p.note}")
    else:
        src = "**Mặc định** — video này chưa có gợi ý: hãy vẽ vạch ở tab ①."
    return v, src


def apply_values(v: dict, st, src: str):
    """Đưa một bộ giá trị lên mọi ô điều khiển + vạch/ROI/frame vẽ. Trả về theo thứ tự CFG_OUT."""
    if st["video"] is not None:
        idx = min(int(v.get("frame_idx", 0)), max(0, st["meta"]["frames"] - 1))
        if idx != st["frame_idx"] or st["base"] is None:
            set_frame(st, idx)
        st["line"] = [list(map(float, q)) for q in (v.get("line") or [])][:2]
        if v.get("roi"):
            st["roi"] = [list(map(float, q)) for q in v["roi"]]
        else:                                            # gợi ý không ghi ROI -> ROI khai báo sẵn nếu có
            poly = preset_roi(st["video"], st["base"]) if v.get("roi") is None else None
            st["roi"] = [[float(x), float(y)] for x, y in poly] if poly else []
    st["margin"] = float(v["margin"]) if v.get("margin") else None
    st["stride_prev"] = int(v["stride"])
    st["cfg_src"] = src
    dev_key = v["device"] if v["device"] in [c[1] for c in device_choices()] else "auto"
    model_key = v["model"] if v["model"] in REG.keys() + [CUSTOM] else REG.default.key
    k_upd, c_upd, kc_md = kc_updates(v["k"], v["confirm"], v["stride"], st)
    vals = [model_key, gr.update(value=v.get("custom", ""), visible=model_key == CUSTOM), model_card(model_key),
            dev_key, device_hint(dev_key, st), str(v["imgsz"]), int(v["stride"]), float(v["conf"]),
            float(v["start"]), float(v["duration"]), bool(v["roi_blackout"]), bool(v["save_video"]),
            int(v["disp_fps"]), bool(v["realtime"]), bool(v["show_ids"]), bool(v["show_trails"]),
            bool(v["show_conf"]), k_upd, c_upd, float(v["margin"] or 0), bool(v["stabilize"]), kc_md]
    frame_upd = (gr.update(maximum=max(0, st["meta"]["frames"] - 1), value=st["frame_idx"]) if st["meta"]
                 else gr.update())
    return (*vals, frame_upd, st, render_setup(st), describe_setup(st), cfg_src_html(st), video_info(st))


def cfg_src_html(st):
    return f"<div class='cfgsrc'>{gr_md(st['cfg_src'])}</div>" if st.get("cfg_src") else ""


def gr_md(s: str) -> str:
    """Markdown đậm tối thiểu cho ô HTML (**x** -> <b>x</b>)."""
    parts = s.split("**")
    return "".join(f"<b>{p}</b>" if i % 2 else p for i, p in enumerate(parts))


def load_video(path, st, dev_key):
    """Chọn video: nạp cấu hình đã lưu cho video này, nếu không có thì cấu hình gợi ý, không có nữa thì mặc định."""
    if not path:
        return tuple(gr.update() for _ in range(28))
    path = str(path)
    st = empty_state()
    st.update(video=path, meta=video_meta(path))
    saved = load_user(path)
    if saved:
        v, _ = suggested_values(st, dev_key)
        v.update({k: saved[k] for k in v if k in saved})
        src = (f"💾 **Cấu hình bạn đã lưu** lúc {saved.get('saved_at', '?')} (file {saved_path(path).name}). "
               f"Muốn dùng gợi ý thì bấm ↺ Khôi phục gợi ý.")
        return apply_values(v, st, src)
    v, src = suggested_values(st, dev_key)
    return apply_values(v, st, src)


def on_upload(file, st, dev_key):
    return load_video(getattr(file, "name", file), st, dev_key)


def reset_to_suggested(st, dev_key):
    if st["video"] is None:
        raise gr.Error("Chưa chọn video (cột trái, mục ②).")
    v, src = suggested_values(st, dev_key)
    return apply_values(v, st, src)


def save_config(st, *vals):
    if st["video"] is None:
        raise gr.Error("Chưa chọn video (cột trái, mục ②).")
    v = dict(zip(PARAMS, vals))
    v.update(line=st["line"], roi=st["roi"] if len(st["roi"]) >= 3 else [], frame_idx=st["frame_idx"])
    p = save_user(st["video"], v)
    st["cfg_src"] = (f"💾 **Đã lưu** lúc {datetime.now():%H:%M:%S} → work/demo/saved/{p.name}. Lần sau chọn video "
                     f"này sẽ tự nạp lại đúng các thông số, vạch và ROI này.")
    return st, cfg_src_html(st)


# ====================================================================== chạy chung
def build_cfg(st, v: dict, **extra) -> RunConfig:
    if st["video"] is None:
        raise gr.Error("Chưa chọn video (cột trái, mục ②).")
    spec = resolve_spec(v["model"], v["custom"])
    dev = resolve_device(v["device"])
    backend, device = dev.backend, dev.device
    if spec.framework != "ultralytics" and backend == "openvino":   # OpenVINO chỉ cho YOLO: model khác chạy CPU
        backend, device = "torch", "cpu"
    roi = st["roi"] if len(st["roi"]) >= 3 else None
    return RunConfig(**spec.run_fields(), conf=float(v["conf"]), imgsz=int(v["imgsz"]),
                     stride=int(v["stride"]), start=float(v["start"] or 0), duration=float(v["duration"] or 0),
                     roi=roi, roi_blackout=bool(v["roi_blackout"] and roi), backend=backend, device=device,
                     ref_frame=st["frame_idx"], realtime=bool(v["realtime"]), show_ids=bool(v["show_ids"]),
                     show_trails=bool(v["show_trails"]), show_conf=bool(v["show_conf"]),
                     save_video=bool(v["save_video"]), out_width=1280, **extra)


def watch_snapshot(mode: str, st, v: dict) -> dict:
    """Giá trị các thông số ↻ (để so khi người dùng đổi trong lúc chạy / tạm dừng)."""
    cur = {**v, "line": [[round(a) for a in p] for p in st["line"]],
           "roi": [[round(a) for a in p] for p in st["roi"]], "frame_idx": st["frame_idx"]}
    out = {}
    for key in WATCH[mode]:
        val = cur.get(key)
        out[key] = round(float(val), 4) if isinstance(val, (int, float)) and not isinstance(val, bool) else val
    return out


def kind(mode: str, key: str) -> str:
    """Thông số đổi được áp dụng thế nào khi Chạy tiếp: restart | recount | now."""
    if key in RESTART_ONLY:
        return "restart"
    if mode == "count" and key in RECOUNT_KEYS:
        return "recount"
    return "now"


def show_val(key, val):
    if key in ("line", "roi"):
        return "đã sửa"
    if key == "model":
        return REG.get(val).key if val in REG.keys() else str(val)
    if isinstance(val, bool):
        return "bật" if val else "tắt"
    if isinstance(val, float):
        return f"{val:g}"
    return str(val)


def changed_keys(key, st, v: dict) -> list[str]:
    e = SESS.get(key)
    if not e or e["state"] not in ACTIVE:
        return []
    now = watch_snapshot(key[1], st, v)
    return [k for k in WATCH[key[1]] if now.get(k) != e["vals"].get(k)]


def pending_html(key, st, v: dict, state: str | None = None) -> str:
    """Khung vàng: thông số ↻ đã đổi so với lần chạy hiện tại, và mỗi thông số sẽ được áp dụng thế nào."""
    diff = changed_keys(key, st, v)
    if not diff:
        return ""
    e = SESS[key]
    state = state or e["state"]
    now = watch_snapshot(key[1], st, v)
    t_now = e["step"].t if e.get("step") else float(v.get("start") or 0)

    def items(keys):
        return ", ".join(f"<b>{LABEL[k]}</b>" + ("" if k in ("line", "roi") else
                                                 f" {show_val(k, e['vals'][k])} → {show_val(k, now[k])}") for k in keys)
    groups = {g: [k for k in diff if kind(key[1], k) == g] for g in ("recount", "now", "restart")}
    lines = []
    if groups["recount"]:
        lines.append(f"{items(groups['recount'])}: <b>đếm lại từ đầu</b> bằng quỹ đạo đã lưu (vài giây, không chạy "
                     f"lại model) — kết quả như chạy từ đầu với giá trị mới.")
    if groups["now"]:
        lines.append(f"{items(groups['now'])}: áp dụng <b>từ chỗ dừng</b> (t ≈ {t_now:.1f} s) trở đi; phần đã chạy "
                     f"giữ kết quả cũ.")
    if groups["restart"]:
        lines.append(f"{items(groups['restart'])}: chỉ áp dụng được khi bấm <b>{RERUN_LABEL}</b> "
                     f"(trả lại giá trị cũ nếu muốn chạy tiếp).")
    head = (f"⚠ Đã đổi khi đang chạy — lần chạy này <b>vẫn dùng thông số cũ</b>. Bấm <b>{PAUSE_LABEL}</b> rồi "
            f"<b>{RESUME_LABEL}</b> để áp dụng:" if state in ("loading", "running") else
            f"✎ Thông số đã đổi. Bấm <b>{RESUME_LABEL}</b> để áp dụng:")
    return f"<div class='pending'>{head}<ul style='margin:4px 0 0 18px'>" + \
        "".join(f"<li>{x}</li>" for x in lines) + "</ul></div>"


def resume_label(key, st, v: dict) -> str:
    return RESUME_NEW_LABEL if changed_keys(key, st, v) else RESUME_LABEL


def on_param_change(st, *vals, request: gr.Request):
    """Mọi thay đổi thông số / vạch / ROI: cập nhật khung vàng và nhãn nút Chạy tiếp của từng tab."""
    sid = request.session_hash
    v = dict(zip(PARAMS, vals))
    pend = [pending_html((sid, m), st, v) for m in MODES]
    labels = [gr.update(value=resume_label((sid, m), st, v)) for m in MODES]
    return (*pend, *labels)


def set_live(disp_fps, realtime, show_ids, show_trails, show_conf, request: gr.Request):
    LIVE[request.session_hash] = {"disp_fps": disp_fps, "realtime": realtime, "show_ids": show_ids,
                                  "show_trails": show_trails, "show_conf": show_conf}


def apply_live(sid, job, th):
    lv = LIVE.get(sid)
    if not lv:
        return
    job.cfg.realtime = bool(lv["realtime"])
    job.cfg.show_ids, job.cfg.show_trails, job.cfg.show_conf = (bool(lv["show_ids"]), bool(lv["show_trails"]),
                                                                bool(lv["show_conf"]))
    th.set_fps(lv["disp_fps"])


def new_token(key) -> int:
    TOKEN[key] = TOKEN.get(key, 0) + 1
    STOP.pop(key, None)
    FINISH.pop(key, None)
    return TOKEN[key]


def controls(state: str, resume_text: str | None = None):
    """(Chạy, Tạm dừng, Chạy tiếp, Kết thúc) theo trạng thái: idle | loading | running | paused | done."""
    active = state in ACTIVE
    run = gr.update(value=RERUN_LABEL if active else RUN_LABEL)
    pause = gr.update(interactive=state in ("loading", "running"))
    resume = gr.update(interactive=state == "paused") if resume_text is None else \
        gr.update(interactive=state == "paused", value=resume_text)
    finish = gr.update(interactive=active)
    return run, pause, resume, finish


def out_dir(mode, video):
    return OUT_ROOT / f"{mode}_{Path(video).stem.replace(' ', '_')}_{datetime.now():%m%d_%H%M%S}"


def status_html(step, dev_label, total_s, extra=""):
    pct = step.progress * 100
    tm = " · ".join(f"{k} {v:.0f} ms" for k, v in step.timings.items())
    speed = step.speed
    if step.done:
        head = "✅ Xong" if step.progress >= 0.999 else "⏹ Đã kết thúc (dừng giữa chừng)"
    elif step.paused:
        head = "⏸ Đang tạm dừng"
    else:
        head = "⏳ Đang chạy"
    warn = ""
    if not (step.done or step.paused) and step.n_done > 10 and speed < 0.9:
        warn = (f"<div class='warn'>Máy chậm hơn thời gian thực khoảng {1 / max(speed, 1e-3):.1f} lần — thử: dùng GPU, "
                f"imgsz 640, tăng stride, hoặc xem video phát lại khi xong (cột trái ③ → Áp dụng cấu hình gợi ý).</div>")
    if step.paused:
        warn = (f"<div>Kết quả tạm tới t = {step.t:.1f} s đã được ghi (file bên dưới). Bấm <b>{RESUME_LABEL}</b> để "
                f"chạy tiếp từ đây (có thể đổi thông số trước), <b>{FINISH_LABEL}</b> để đóng video kết quả, hoặc "
                f"<b>{RERUN_LABEL}</b>.</div>")
    return (f"<div class='status'><b>{head}</b> · {pct:.0f}% · t = {step.t:.1f} / {total_s:.0f} s · "
            f"<b>{step.fps:.1f} fps</b> xử lý (x{speed:.2f} thời gian thực) · {dev_label}{extra}"
            f"<div class='bar'><div style='width:{pct:.1f}%'></div></div>"
            f"<span style='opacity:.75'>Thời gian mỗi frame: {tm}</span>{warn}</div>")


def wait_html(msg):
    return f"<div class='status'>⏳ {msg}</div>"


def total_seconds(st, start, duration):
    d = st["meta"]["duration"] - float(start or 0)
    return min(d, float(duration)) if duration else d


def kpi(label, value, sub="", cls=""):
    return (f"<div class='kpi {cls}'><div class='lbl'>{label}</div><div class='val'>{value}</div>"
            f"<div class='sub'>{sub}</div></div>")


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class Throttle:
    """Quyết định lần cập nhật nào được gửi lên trình duyệt (ảnh / bảng / biểu đồ)."""

    def __init__(self, disp_fps: float):
        self.set_fps(disp_fps)
        self.last = {"img": 0.0, "tbl": 0.0, "plot": 0.0}

    def set_fps(self, disp_fps: float) -> None:
        self.img_dt = 1.0 / max(1.0, float(disp_fps))

    def due(self, now: float, force_tbl: bool = False) -> tuple[bool, bool, bool]:
        img = now - self.last["img"] >= self.img_dt
        tbl = force_tbl or now - self.last["tbl"] >= TABLE_EVERY_S
        plot = (img or tbl) and now - self.last["plot"] >= PLOT_EVERY_S
        for k, v in (("img", img), ("tbl", tbl), ("plot", plot)):
            if v:
                self.last[k] = now
        return img, tbl, plot


# ====================================================================== chạy / tạm dừng / chạy tiếp (chung 2 tab)
def run_device_label(cfg: RunConfig, v: dict) -> str:
    """Thiết bị thật sự chạy: model ngoài ultralytics không dùng được OpenVINO nên chạy CPU."""
    dev = resolve_device(v["device"])
    if dev.backend == "openvino" and cfg.backend != "openvino":
        return f"CPU (PyTorch · {cfg.framework} không chạy được OpenVINO)"
    return dev.label


def make_cfg(mode: str, st, v: dict) -> RunConfig:
    if mode == "detect":
        return build_cfg(st, v)
    if len(st["line"]) != 2:
        raise gr.Error("Chưa có vạch: sang tab ① Vẽ vạch, click 2 điểm trên ảnh (hoặc ↺ Khôi phục gợi ý).")
    line = Line(tuple(st["line"][0]), tuple(st["line"][1])).to_dict()
    return build_cfg(st, v, line=line, k=int(v["k"]), confirm=int(v["confirm"]),
                     margin=float(v["margin"]) if v["margin"] else None, stabilize=bool(v["stabilize"]))


def view(mode: str, job, step, e: dict, img=True, tbl=True, plot=True, final=False) -> list:
    """Giá trị các ô kết quả của tab (ảnh, trạng thái, KPI, bảng, biểu đồ, video, file). final: lần cập nhật cuối
    của một vòng lặp (tạm dừng / xong): gửi đủ mọi ô, kèm file kết quả."""
    keep = gr.update()
    extra = ""
    if mode == "count" and getattr(job, "stab", None) and job.stab.n_fail:
        extra = f" · bù rung lỗi {job.stab.n_fail} lần"
    status = status_html(step, e["dev_label"], e["total"], extra) if (tbl or final) else keep
    image = rgb(step.vis) if (img or final) else keep
    video = (str(step.outputs["video"]) if "video" in step.outputs else None) if step.done else (
        None if step.paused else keep)
    files = [str(p) for p in step.outputs.values()] if final else keep
    if mode == "detect":
        return [image, status, detect_kpis(job) if (tbl or final) else keep,
                detect_plot(job.rows) if (plot or final) else keep, summary_table(job) if (plot or final) else keep,
                video, files]
    return [image, status, count_kpis(job) if (tbl or final) else keep, counts_table(job) if (tbl or final) else keep,
            events_table(job) if (tbl or final) else keep, count_plot(job, step.t) if (plot or final) else keep,
            video, files]


N_VIEW = {"detect": 7, "count": 8}


def drive(key, job, my):
    """Chạy job tới khi xong / tạm dừng / kết thúc / bị thay thế, cập nhật giao diện theo nhịp Throttle.
    Mỗi lần trả: các ô kết quả + 4 nút + khung vàng."""
    sid, mode = key
    e = SESS[key]
    keep = gr.update()
    superseded = lambda: TOKEN.get(key) != my                      # noqa: E731
    th = Throttle((LIVE.get(sid) or {}).get("disp_fps", 10))
    should_stop = lambda: superseded() or STOP.get(key) == my or FINISH.get(key) == my   # noqa: E731
    try:
        for step in job.run(should_stop=should_stop):
            if superseded():                       # bị "Chạy lại từ đầu" thay thế: kết thúc gọn, không cập nhật
                if step.paused:
                    job.finalize()
                continue
            apply_live(sid, job, th)
            e["step"] = step
            if step.paused and FINISH.get(key) == my:
                step = dataclasses.replace(step, paused=False, done=True, outputs=job.finalize())
            if step.done or step.paused:
                e["state"] = "done" if step.done else "paused"
                if step.done:
                    e["job"] = None                # giải phóng quỹ đạo trong bộ nhớ
                yield (*view(mode, job, step, e, final=True), *controls(e["state"]), keep if step.paused else "")
                return
            img, tbl, plot = th.due(time.time(), force_tbl=bool(step.new_events))
            if not (img or tbl):
                continue
            yield (*view(mode, job, step, e, img, tbl, plot), keep, keep, keep, keep, keep)
    except Exception:
        if TOKEN.get(key) == my:
            SESS.pop(key, None)                    # lỗi giữa chừng: lần chạy này không chạy tiếp được
        raise
    finally:
        if TOKEN.get(key) == my and key in SESS and SESS[key]["state"] in ("loading", "running"):
            SESS[key]["state"] = "paused"          # trình duyệt ngắt giữa chừng: coi như tạm dừng


def start_run(mode, st, *vals, request: gr.Request):
    """▶ Chạy / ↻ Chạy lại từ đầu: job mới. Lần cũ (đang chạy hoặc tạm dừng) được kết thúc gọn."""
    sid = request.session_hash
    key = (sid, mode)
    v = dict(zip(PARAMS, vals))
    cfg = make_cfg(mode, st, v)
    old = SESS.get(key)
    my = new_token(key)
    if old and old["state"] == "paused" and old.get("job") is not None:
        old["job"].finalize()                      # đang chạy thì vòng lặp cũ tự kết thúc khi thấy token đổi
    dev_label = run_device_label(cfg, v)
    e = SESS[key] = {"token": my, "state": "loading", "job": None, "vals": watch_snapshot(mode, st, v),
                     "dev_label": dev_label, "total": total_seconds(st, v["start"], v["duration"]), "step": None}
    LIVE[sid] = {k: v[k] for k in LIVE_KEYS}
    keep = gr.update()
    yield (keep, wait_html(f"Đang nạp model trên {dev_label}… (lần đầu với GPU Intel mất 10–20 giây)"),
           *[keep] * (N_VIEW[mode] - 4), None, None, *controls("loading", RESUME_LABEL), "")
    job = (DetectJob if mode == "detect" else CountJob)(st["video"], cfg, out_dir(mode, st["video"]))
    if TOKEN.get(key) != my:
        return
    e["job"], e["state"] = job, "running"
    yield from drive(key, job, my)


def resume_run(mode, st, *vals, request: gr.Request):
    """▶ Chạy tiếp: áp dụng thông số mới (nếu có) rồi chạy tiếp từ frame kế tiếp."""
    sid = request.session_hash
    key = (sid, mode)
    e = SESS.get(key)
    if not e or e["state"] != "paused" or e.get("job") is None:
        raise gr.Error("Không có lần chạy nào đang tạm dừng ở tab này.")
    v = dict(zip(PARAMS, vals))
    diff = changed_keys(key, st, v)
    restart = [k for k in diff if kind(mode, k) == "restart"]
    if restart:
        raise gr.Error(f"Đã đổi {', '.join(LABEL[k] for k in restart)}: chỉ áp dụng được khi bấm {RERUN_LABEL}. "
                       f"Trả lại giá trị cũ để chạy tiếp.")
    cfg = make_cfg(mode, st, v)
    job = e["job"]
    my = new_token(key)
    e.update(token=my, state="loading")
    LIVE[sid] = {k: v[k] for k in LIVE_KEYS}
    keep = gr.update()
    msg = "Đang áp dụng thông số mới…" if diff else "Đang chạy tiếp…"
    if any(k in diff for k in ("model", "custom", "device", "imgsz")):
        msg = "Đang nạp model mới… (lần đầu với GPU Intel mất 10–20 giây)"
    yield (keep, wait_html(msg), *[keep] * (N_VIEW[mode] - 2), *controls("loading", RESUME_LABEL), "")
    try:
        job.apply(cfg)
    except Exception as ex:                        # noqa: BLE001
        e["state"] = "paused"
        raise gr.Error(f"Không áp dụng được thông số mới: {ex}") from ex
    if TOKEN.get(key) != my:
        return
    e.update(state="running", vals=watch_snapshot(mode, st, v), dev_label=run_device_label(cfg, v),
             total=total_seconds(st, v["start"], v["duration"]))
    yield from drive(key, job, my)


def pause(mode, st, *vals, request: gr.Request):
    """⏸ Tạm dừng: vòng lặp dừng ở frame kế tiếp, giữ nguyên trạng thái để chạy tiếp."""
    key = (request.session_hash, mode)
    e = SESS.get(key)
    if not e or e["state"] not in ("loading", "running"):
        return gr.update(), gr.update()
    STOP[key] = e["token"]
    return wait_html("Đang tạm dừng…"), pending_html(key, st, dict(zip(PARAMS, vals)), state="paused")


def finish(mode, request: gr.Request):
    """⏹ Kết thúc: đang chạy -> vòng lặp tự kết thúc; đang tạm dừng -> kết thúc ngay (đóng video, ghi file cuối)."""
    key = (request.session_hash, mode)
    e = SESS.get(key)
    keep = gr.update()
    if not e or e["state"] not in ACTIVE:
        return (*[keep] * N_VIEW[mode], *controls("idle"), keep)
    if e["state"] in ("loading", "running"):
        FINISH[key] = e["token"]
        return (keep, wait_html("Đang kết thúc…"), *[keep] * (N_VIEW[mode] - 2), keep, keep, keep, keep, keep)
    job, step = e["job"], e["step"]
    step = dataclasses.replace(step, paused=False, done=True, outputs=job.finalize())
    e.update(state="done", job=None, step=step)
    new_token(key)
    return (*view(mode, job, step, e, final=True), *controls("done"), "")


def detect_kpis(job):
    if not job.rows:
        return ""
    cur = job.rows[-1]
    mean = {k: np.mean([r[k] for r in job.rows]) for k in ("person", "bicycle", "motorbike", "total")}
    cards = [kpi(f"{CLASS_VI[k]} trong frame", cur[k], f"trung bình {mean[k]:.1f}/frame")
             for k in ("person", "motorbike", "bicycle")]
    cards.append(kpi("Tổng box trong frame", cur["total"], f"trung bình {mean['total']:.1f}/frame", "net"))
    return "<div class='kpis'>" + "".join(cards) + "</div>"


def detect_plot(rows):
    if not rows:
        return gr.update()
    df = pd.DataFrame(rows)
    if len(df) > 1500:
        df = df.iloc[:: len(df) // 1500 + 1]
    long = df.melt(id_vars="t_sec", value_vars=["person", "bicycle", "motorbike"], var_name="c", value_name="count")
    long["cls"] = long["c"].map(CLASS_VI)
    return long.rename(columns={"t_sec": "t"})[["t", "count", "cls"]]


def summary_table(job):
    s = job.summary()
    if not s:
        return pd.DataFrame()
    df = pd.DataFrame(s)
    df["class"] = df["class"].map({**CLASS_VI, "total": "Tổng"})
    return df.rename(columns={"class": "Lớp", "mean": "Trung bình/frame", "median": "Trung vị", "max": "Max",
                              "frame_of_max": "Frame có max", "t_of_max": "Lúc max (s)"})


# ====================================================================== tab Lưu lượng
def _sum(job, groups):
    rows = {r["group"]: r for r in job.counter.table()}
    return sum(rows[g]["in"] for g in groups), sum(rows[g]["out"] for g in groups)


def count_kpis(job):
    vi, vo = _sum(job, ("bicycle", "motorbike"))
    pi, po = _sum(job, ("pedestrian", "rider"))
    cards = [
        kpi("Phương tiện VÀO", vi, "xe máy + xe đạp, theo chiều mũi tên", "in"),
        kpi("Phương tiện RA", vo, "ngược chiều mũi tên", "out"),
        kpi("Phương tiện RÒNG", f"{vi - vo:+d}", "= VÀO − RA: số xe bên trong tăng thêm", "net"),
        kpi("Người VÀO", pi, "đi bộ + trên xe", "in"),
        kpi("Người RA", po, "đi bộ + trên xe", "out"),
        kpi("Người RÒNG", f"{pi - po:+d}", "= VÀO − RA", "net"),
        kpi("Tổng lượt qua vạch", vi + vo + pi + po, f"track quay đầu: {job.counter.n_uturn_tracks()}"),
    ]
    return "<div class='kpis'>" + "".join(cards) + "</div>"


def counts_table(job):
    df = pd.DataFrame(job.counter.table())[["name", "in", "out", "net"]]
    df["total"] = df["in"] + df["out"]
    return df.rename(columns={"name": "Nhóm", "in": "VÀO", "out": "RA", "net": "RÒNG (VÀO−RA)", "total": "Tổng lượt"})


def events_table(job, last=40):
    ev = sorted(job.counter.counted_events(), key=lambda e: e.t, reverse=True)[:last]
    return pd.DataFrame([{"Lúc (s)": round(e.t, 1), "ID": e.tid, "Nhóm": GROUP_VI.get(e.group, e.group),
                          "Chiều": "VÀO" if e.direction == "in" else "RA", "Quay đầu": "có" if e.uturn else ""}
                         for e in ev], columns=["Lúc (s)", "ID", "Nhóm", "Chiều", "Quay đầu"])


SERIES = [f"{GROUP_VI[g]} {d}" for g in GROUPS for d in ("VÀO", "RA")]
SERIES_COLORS = {f"{GROUP_VI[g]} {d}": c for g, (ci, co) in {
    "pedestrian": ("#16a34a", "#86efac"), "rider": ("#ea580c", "#fdba74"),
    "bicycle": ("#2563eb", "#93c5fd"), "motorbike": ("#9333ea", "#d8b4fe")}.items()
    for d, c in (("VÀO", ci), ("RA", co))}


def count_plot(job, t_now: float):
    """Số lượt cộng dồn, đủ 8 chuỗi ở MỌI lần cập nhật (biểu đồ phía trình duyệt chốt danh sách chuỗi theo lần
    dữ liệu đầu tiên; gửi thiếu thì chuỗi xuất hiện sau không được vẽ). Tên cột ASCII, tiêu đề tiếng Việt."""
    acc = {s: 0 for s in SERIES}
    rows = [{"t": 0.0, "n": 0, "series": s} for s in SERIES]
    for e in sorted(job.counter.counted_events(), key=lambda e: e.t):
        s = f"{GROUP_VI[e.group]} {'VÀO' if e.direction == 'in' else 'RA'}"
        acc[s] += 1
        rows.append({"t": round(e.t, 2), "n": acc[s], "series": s})
    rows += [{"t": round(t_now, 2), "n": acc[s], "series": s} for s in SERIES]
    return pd.DataFrame(rows)


def gradio_fn(fn):
    """Bọc hàm (st, *vals, request=...) thành hàm có chữ ký tường minh (st, <19 thông số>, request): Gradio chỉ
    truyền gr.Request cho tham số vị trí có chú thích kiểu, không truyền vào tham số keyword sau *args."""
    import inspect
    P = inspect.Parameter
    want_req = "request" in inspect.signature(fn).parameters
    sig = [P("st", P.POSITIONAL_OR_KEYWORD)] + [P(n, P.POSITIONAL_OR_KEYWORD) for n in PARAMS]
    if want_req:
        sig.append(P("request", P.POSITIONAL_OR_KEYWORD, annotation=gr.Request))

    def split(args):
        return (args[:-1], {"request": args[-1]}) if want_req else (args, {})

    if inspect.isgeneratorfunction(fn):
        def wrapper(*args):
            a, kw = split(args)
            yield from fn(*a, **kw)
    else:
        def wrapper(*args):
            a, kw = split(args)
            return fn(*a, **kw)
    wrapper.__signature__ = inspect.Signature(sig)
    wrapper.__annotations__ = {"request": gr.Request} if want_req else {}
    wrapper.__name__ = fn.__name__
    return wrapper


# ====================================================================== bố cục
def help_markdown() -> str:
    """Phần hướng dẫn người dùng của docs/demo_guide.md (một nguồn cho cả tài liệu và giao diện)."""
    try:
        txt = GUIDE.read_text(encoding="utf-8")
        a, b = txt.index("<!-- APP_HELP_START -->"), txt.index("<!-- APP_HELP_END -->")
        return txt[a + len("<!-- APP_HELP_START -->"):b]
    except (OSError, ValueError):
        return "Không đọc được docs/demo_guide.md."


HEADER = """<div style="padding:4px 0 2px 0">
<div style="font-size:1.6rem;font-weight:800">Đếm người & phương tiện bằng YOLO</div>
<div style="opacity:.8">Làm theo các bước ① → ④ ở cột trái, vẽ vạch ở tab ①, rồi chạy tab ② <b>Mật độ</b> hoặc
③ <b>Lưu lượng</b>. Video có ★ đã có sẵn vạch và thông số gợi ý. Ô có <b>⚡</b> đổi lúc đang chạy là áp dụng ngay;
ô có <b>↻</b> áp dụng khi bấm <i>⏸ Tạm dừng</i> rồi <i>▶ Chạy tiếp</i> (k, c, m, vạch, ROI: đếm lại từ đầu, không chạy
lại model; còn lại: từ chỗ dừng). Ô có <b>⟲</b> chỉ đổi được khi <i>Chạy lại từ đầu</i>. Không rõ ô nào: xem tab
<b>❓ Hướng dẫn</b>.
Dữ liệu: <b>D3</b> = cổng · <b>D7</b> = nhà giữ xe · <b>C8</b> = tầng hầm.</div></div>"""

COUNT_HELP = """**Cách đếm:** điểm chân (tâm cạnh đáy box) đi hết qua **dải vàng** quanh vạch và ở phía bên kia ≥ **c** frame
→ +1 lượt. Chiều mũi tên = **VÀO**, ngược lại = **RA**, **RÒNG = VÀO − RA**. Vào rồi quay ra = 1 VÀO + 1 RA.
Chỉ tính đối tượng đã xuất hiện ≥ **k** frame. Nhiều "track quay đầu" = vạch đặt chưa tốt (chỗ đứng chờ / chỗ rẽ)."""


def run_buttons():
    """4 nút điều khiển một tab. Lúc đầu chỉ Chạy bấm được."""
    with gr.Row():
        b_run = gr.Button(RUN_LABEL, variant="primary", min_width=120)
        b_pause = gr.Button(PAUSE_LABEL, interactive=False, min_width=110)
        b_resume = gr.Button(RESUME_LABEL, variant="primary", interactive=False, min_width=120)
        b_finish = gr.Button(FINISH_LABEL, interactive=False, min_width=110)
    return b_run, b_pause, b_resume, b_finish


def for_mode(fn, mode):
    """Gắn tab (detect / count) vào hàm xử lý chung, giữ nguyên chữ ký còn lại (cho gradio_fn đọc)."""
    import functools
    import inspect

    sig = inspect.signature(fn)
    params = [p.replace(annotation=gr.Request) if name == "request" else p   # chú thích thật, không phải chuỗi
              for name, p in sig.parameters.items() if name != "mode"]
    if inspect.isgeneratorfunction(fn):
        @functools.wraps(fn)
        def wrapper(*a, **kw):
            yield from fn(mode, *a, **kw)
    else:
        @functools.wraps(fn)
        def wrapper(*a, **kw):
            return fn(mode, *a, **kw)
    wrapper.__signature__ = sig.replace(parameters=params)
    if "request" in sig.parameters:
        wrapper.__annotations__ = {"request": gr.Request}
    else:
        wrapper.__annotations__ = {}
    return wrapper


def build_ui():
    default = REG.default
    devs = detect_devices()
    sug = suggest(devs[0].kind, 30.0)
    with gr.Blocks(title="Đếm người & phương tiện — YOLO", analytics_enabled=False) as demo:
        st = gr.State(empty_state())
        gr.HTML(HEADER)
        with gr.Row(equal_height=False):
            # ------------------------------------------------ cột trái: thiết lập
            with gr.Column(scale=4, min_width=330):
                gr.HTML("<div class='step-title'>① Model ↻</div>")
                model = gr.Dropdown(model_choices(), value=default.key, show_label=False)
                custom = gr.Textbox(label="Đường dẫn file .pt", visible=False)
                with gr.Accordion("Thông tin model (dữ liệu train, điểm test)", open=False):
                    card = gr.Markdown(default.describe_md(REG.test_columns))

                gr.HTML("<div class='step-title'>② Video</div>")
                vid_local = gr.Dropdown(local_videos(), value=None, label="Video có sẵn (thư mục video/, ★ = có gợi ý)")
                vid_up = gr.File(label="…hoặc kéo thả video vào đây", file_types=["video"], height=120)
                vid_info = gr.Markdown()
                cfg_src = gr.HTML()
                with gr.Row():
                    b_save = gr.Button("💾 Lưu cấu hình", size="sm")
                    b_reset = gr.Button("↺ Khôi phục gợi ý", size="sm")

                gr.HTML("<div class='step-title'>③ Thiết bị & tốc độ</div>")
                device = gr.Dropdown(device_choices(), value="auto", label="Thiết bị chạy model ↻",
                                     info="Tự động = thiết bị nhanh nhất trên máy (GPU nếu có)")
                dev_md = gr.Markdown(device_hint("auto", empty_state()))
                b_sug = gr.Button("Áp dụng cấu hình gợi ý cho thiết bị này", size="sm")
                with gr.Row():
                    imgsz = gr.Dropdown(["640", "960", "1280"], value=str(sug["imgsz"]), label="imgsz ↻",
                                        info="960 = cỡ lúc train; 640 nhanh gấp đôi")
                    stride = gr.Slider(1, 12, value=sug["stride"], step=1, label="stride ↻",
                                       info="xử lý 1 frame mỗi n frame")
                disp_fps = gr.Slider(1, 30, value=sug["display_fps"], step=1, label="Số ảnh hiển thị mỗi giây ⚡",
                                     info="chỉ ảnh hưởng phần xem; cao quá trình duyệt giật")
                realtime = gr.Checkbox(True, label="Phát đúng tốc độ video ⚡ (máy nhanh thì chờ, không tua nhanh)")

                with gr.Accordion("④ Nâng cao", open=False):
                    conf = gr.Slider(0.01, 0.95, value=default.conf, step=0.001, label="conf (ngưỡng tin cậy) ↻",
                                     info="mặc định = ngưỡng F1 trên val của model")
                    with gr.Row():
                        start = gr.Number(0, label="Bắt đầu (giây) ⟲")
                        duration = gr.Number(0, label="Độ dài (giây, 0 = hết video) ↻")
                    roi_blackout = gr.Checkbox(False, label="Tô đen ngoài ROI trước khi detect ↻")
                    with gr.Row():
                        show_ids = gr.Checkbox(True, label="Hiện ID ⚡")
                        show_trails = gr.Checkbox(True, label="Hiện vết ⚡")
                        show_conf = gr.Checkbox(False, label="Hiện conf ⚡ (tab ②)")
                    save_video = gr.Checkbox(True, label="Tạo video phát lại (H.264, có khi bấm Kết thúc hoặc chạy hết) ↻")

            # ------------------------------------------------ cột phải: các tab
            with gr.Column(scale=8):
                with gr.Tabs():
                    with gr.Tab("① Vẽ vạch"):
                        gr.Markdown("Click **2 điểm** để tạo vạch đếm (mũi tên vàng = phía **VÀO**, vùng tô vàng = "
                                    "**dải trễ**). Chuyển sang *Vùng ROI* để click nhiều điểm khoanh vùng quan tâm "
                                    "(không bắt buộc). Video có ★ đã được đặt sẵn vạch gợi ý.")
                        setup_img = gr.Image(show_label=False, interactive=False, format="jpeg", height=520)
                        frame_sl = gr.Slider(0, 1, value=0, step=1, label="Frame dùng để vẽ (cũng là mốc bù rung) ⟲")
                        with gr.Row():
                            draw_mode = gr.Radio(["Vạch đếm (2 điểm)", "Vùng ROI (nhiều điểm)"],
                                                 value="Vạch đếm (2 điểm)", show_label=False, scale=2)
                            b_flip = gr.Button("⇄ Đảo chiều VÀO/RA", size="sm")
                            b_cline = gr.Button("Xóa vạch", size="sm")
                        with gr.Row():
                            b_undo = gr.Button("↶ Bỏ điểm ROI cuối", size="sm")
                            b_croi = gr.Button("Xóa ROI", size="sm")
                            b_preset = gr.Button("Nạp ROI có sẵn", size="sm")
                        setup_info = gr.Markdown(describe_setup(empty_state()))

                    with gr.Tab("② Mật độ"):
                        gr.Markdown("Đếm số người, xe máy, xe đạp **đang có trong từng frame** (nếu đã vẽ ROI thì "
                                    "chỉ đếm trong ROI). Đây là *mật độ*, không phải lưu lượng.")
                        d_run, d_pause, d_resume, d_finish = run_buttons()
                        d_pending = gr.HTML()
                        d_status = gr.HTML()
                        d_kpi = gr.HTML()
                        d_img = gr.Image(show_label=False, interactive=False, format="jpeg", height=540)
                        with gr.Row():
                            d_plot = gr.LinePlot(x="t", y="count", color="cls", title="Số box mỗi lớp theo thời gian",
                                                 x_title="t (s)", y_title="số box", color_title="Lớp", height=260,
                                                 scale=3)
                            d_sum = gr.Dataframe(label="Thống kê từ đầu", interactive=False, scale=2)
                        d_video = gr.Video(label="Video kết quả (phát lại mượt)", interactive=False, autoplay=True)
                        d_files = gr.File(label="File kết quả", file_count="multiple")

                    with gr.Tab("③ Lưu lượng"):
                        gr.Markdown(COUNT_HELP)
                        with gr.Row():
                            k = gr.Slider(1, 60, value=5, step=1, label="k – số frame tối thiểu ↻",
                                          info="lọc box chớp nháy")
                            confirm = gr.Slider(1, 30, value=2, step=1, label="c – số frame xác nhận ↻",
                                                info="ở phía mới ≥ c frame")
                            margin = gr.Number(0, label="m – nửa bề rộng dải trễ (px) ↻",
                                               info="0 = tự động (1% chiều cao)")
                            stabilize = gr.Checkbox(True, label="Bù rung camera ↻")
                        kc_md = gr.Markdown(kc_text(5, 2, sug["stride"], empty_state()))
                        c_run, c_pause, c_resume, c_finish = run_buttons()
                        c_pending = gr.HTML()
                        c_status = gr.HTML()
                        c_kpi = gr.HTML()
                        c_img = gr.Image(show_label=False, interactive=False, format="jpeg", height=540)
                        with gr.Row():
                            c_counts = gr.Dataframe(label="Theo nhóm", interactive=False, scale=1)
                            c_events = gr.Dataframe(label="Nhật ký lượt qua vạch (mới nhất ở trên)",
                                                    interactive=False, max_height=280, scale=1)
                        c_plot = gr.LinePlot(x="t", y="n", color="series", title="Số lượt cộng dồn theo thời gian",
                                             x_title="t (s)", y_title="số lượt", color_title="Nhóm, chiều",
                                             color_map=SERIES_COLORS, height=280)
                        c_video = gr.Video(label="Video kết quả (phát lại mượt)", interactive=False, autoplay=True)
                        c_files = gr.File(label="File kết quả (events.csv, counts.csv, run_config.json…)",
                                          file_count="multiple")

                    with gr.Tab("❓ Hướng dẫn"):
                        gr.Markdown(help_markdown())

        # ---- sự kiện
        params = [model, custom, device, imgsz, stride, conf, start, duration, roi_blackout, save_video,
                  disp_fps, realtime, show_ids, show_trails, show_conf, k, confirm, margin, stabilize]
        assert len(params) == len(PARAMS)
        pending_out = [d_pending, c_pending, d_resume, c_resume]

        def then_pending(ev):
            """Sau mọi sự kiện sửa vạch / ROI / thông số: cập nhật cảnh báo "đã đổi khi đang chạy"."""
            return ev.then(gradio_fn(on_param_change), [st] + params, pending_out, queue=False, show_progress="hidden")

        model.input(on_model, model, [custom, card, conf])
        custom.blur(on_custom, custom, card)
        setup_out = [st, setup_img, setup_info]
        cfg_out = [model, custom, card, device, dev_md, imgsz, stride, conf, start, duration, roi_blackout,
                   save_video, disp_fps, realtime, show_ids, show_trails, show_conf, k, confirm, margin, stabilize,
                   kc_md, frame_sl, st, setup_img, setup_info, cfg_src, vid_info]
        then_pending(vid_local.change(load_video, [vid_local, st, device], cfg_out))
        then_pending(vid_up.upload(on_upload, [vid_up, st, device], cfg_out))
        then_pending(b_reset.click(reset_to_suggested, [st, device], cfg_out))
        b_save.click(gradio_fn(save_config), [st] + params, [st, cfg_src])
        device.change(device_hint, [device, st], dev_md)
        b_sug.click(apply_suggestion, [device, k, confirm, st], [imgsz, stride, disp_fps, st, k, confirm, kc_md])
        stride.release(rescale_kc, [stride, k, confirm, st], [st, k, confirm, kc_md])
        gr.on([k.change, confirm.change], lambda a, b, s, x: kc_text(a, b, s, x), [k, confirm, stride, st], kc_md,
              queue=False, show_progress="hidden")
        then_pending(frame_sl.release(on_frame, [frame_sl, st], setup_out))
        then_pending(setup_img.select(on_click, [st, draw_mode], setup_out))
        for b, fn in ((b_flip, flip_line), (b_cline, clear_line), (b_croi, clear_roi), (b_undo, undo_roi),
                      (b_preset, load_preset_roi)):
            then_pending(b.click(fn, st, setup_out))
        margin.change(on_margin, [margin, st], [st, setup_img])
        gr.on([c.change for c in (model, custom, device, imgsz, stride, conf, start, duration, roi_blackout,
                                  save_video, k, confirm, margin, stabilize)],
              gradio_fn(on_param_change), [st] + params, pending_out, queue=False, show_progress="hidden")
        gr.on([c.change for c in (disp_fps, realtime, show_ids, show_trails, show_conf)], set_live,
              [disp_fps, realtime, show_ids, show_trails, show_conf], None, queue=False, show_progress="hidden")
        # Chạy / Chạy lại / Chạy tiếp: bấm khi đang chạy -> vòng lặp cũ tự dừng (token đổi) trong lúc vòng mới bắt
        # đầu, nên cần trigger_mode="multiple" và không giới hạn số lần chạy đồng thời.
        run_kw = dict(trigger_mode="multiple", concurrency_limit=None)
        tabs = {"detect": ([d_img, d_status, d_kpi, d_plot, d_sum, d_video, d_files],
                           [d_run, d_pause, d_resume, d_finish], d_pending),
                "count": ([c_img, c_status, c_kpi, c_counts, c_events, c_plot, c_video, c_files],
                          [c_run, c_pause, c_resume, c_finish], c_pending)}
        for mode, (view_out, (b_run, b_pause, b_resume, b_finish), pend) in tabs.items():
            outs = view_out + [b_run, b_pause, b_resume, b_finish, pend]
            b_run.click(gradio_fn(for_mode(start_run, mode)), [st] + params, outs, **run_kw)
            b_resume.click(gradio_fn(for_mode(resume_run, mode)), [st] + params, outs, **run_kw)
            b_pause.click(gradio_fn(for_mode(pause, mode)), [st] + params, [view_out[1], pend], queue=False)
            b_finish.click(for_mode(finish, mode), None, outs)
    return demo


def launch_kwargs() -> dict:
    return dict(server_name="127.0.0.1", server_port=int(os.environ.get("DEMO_PORT", 7860)), share=False,
                inbrowser=os.environ.get("DEMO_OPEN") == "1",      # run_demo.bat bật: tự mở trình duyệt
                allowed_paths=[str(OUT_ROOT)], theme=gr.themes.Soft(primary_hue="blue"), css=CSS)


if __name__ == "__main__":
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    build_ui().queue().launch(**launch_kwargs())
