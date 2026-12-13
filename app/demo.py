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
  - áp dụng ngay (ô không ký hiệu, chỉ ảnh hưởng phần xem): số ảnh hiển thị/giây, phát đúng tốc độ, hiện ID / vết / conf.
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
from gatecount.detectors import supports_openvino  # noqa: E402
from gatecount.devices import detect_devices, resolve_device, suggest  # noqa: E402
from gatecount.models import ModelSpec, load_registry  # noqa: E402
from gatecount.presets import (frames_for, load_presets, load_user, preset_for, save_user,  # noqa: E402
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
LIVE: dict[str, dict] = {}       # thông số áp dụng ngay, vòng lặp đọc mỗi frame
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

# ---------------------------------------------------------------------- giao diện: màu, chữ
# Ý tưởng: mặt đường. Nền xám nhựa đường / bê tông, một màu nhấn duy nhất là vàng sơn vạch kẻ đường (trùng màu vạch
# đếm vẽ trên video), xanh lá = VÀO, cam = RA, xanh dương biển chỉ dẫn = RÒNG / thông tin. Chữ Overpass: họ chữ
# dựng theo kiểu chữ biển báo giao thông (Highway Gothic), có đủ dấu tiếng Việt; không tải được thì dùng Segoe UI.
YELLOW, ASPHALT, SIGN_BLUE = "#F2C230", "#1E2221", "#1F5AA6"
THEME = gr.themes.Base(
    primary_hue=gr.themes.Color(c50="#FFF9E0", c100="#FDF0B8", c200="#FAE38A", c300="#F7D65C", c400="#F4CB3F",
                                c500=YELLOW, c600="#D9A916", c700="#B08510", c800="#87650D", c900="#5E460A",
                                c950="#3D2D06"),
    neutral_hue=gr.themes.Color(c50="#F4F5F4", c100="#E9EBEA", c200="#C9CECC", c300="#B9BEBC", c400="#8D9391",
                                c500="#6A706E", c600="#4E5452", c700="#3A3F3E", c800="#2A2E2D", c900=ASPHALT,
                                c950="#151817"),
    font=[gr.themes.GoogleFont("Overpass", weights=(400, 600, 800)), "Segoe UI", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("Overpass", weights=(400, 600, 800)), "Segoe UI", "sans-serif"],  # bảng số liệu
    radius_size=gr.themes.sizes.radius_sm,
).set(
    body_background_fill="#ECEEED", body_background_fill_dark="#151817",
    body_text_color=ASPHALT, body_text_color_dark="#E6E8E7",
    body_text_color_subdued="*neutral_500", body_text_color_subdued_dark="*neutral_400",
    background_fill_primary="#FFFFFF", background_fill_primary_dark="#1E2221",
    background_fill_secondary="#F6F7F6", background_fill_secondary_dark="#232726",
    block_background_fill="#FFFFFF", block_background_fill_dark="#1E2221",
    block_border_color="#C9CECC", block_border_color_dark="#2F3433",
    border_color_primary="#D6D9D8", border_color_primary_dark="#2F3433",
    block_shadow="none", block_shadow_dark="none", block_radius="6px",
    block_label_background_fill="transparent", block_label_background_fill_dark="transparent",
    block_label_border_width="0px", block_label_text_color="*neutral_600", block_label_text_color_dark="*neutral_400",
    block_title_text_color="*neutral_700", block_title_text_color_dark="*neutral_300", block_title_text_weight="600",
    block_info_text_color="*neutral_500", block_info_text_color_dark="*neutral_400",
    input_background_fill="#EEF4FB", input_background_fill_dark="#262A29",
    input_background_fill_focus="#FFFFFF",
    input_border_color="#A9C2E3", input_border_color_dark="#3A3F3E", input_border_width="1px",
    input_border_color_hover="#1F5AA6",
    input_border_color_focus=ASPHALT, input_border_color_focus_dark=YELLOW,
    button_large_radius="4px", button_small_radius="4px", button_medium_radius="4px",
    button_primary_background_fill=YELLOW, button_primary_background_fill_dark=YELLOW,
    button_primary_background_fill_hover="#E4B21E", button_primary_background_fill_hover_dark="#E4B21E",
    button_primary_border_color="#D9A916", button_primary_border_color_dark="#D9A916",
    button_primary_text_color=ASPHALT, button_primary_text_color_dark=ASPHALT,
    button_secondary_background_fill="#FFFFFF", button_secondary_background_fill_dark="#262A29",
    button_secondary_background_fill_hover="#EEF4FB", button_secondary_background_fill_hover_dark="#2F3433",
    button_secondary_border_color="#A9C2E3", button_secondary_border_color_dark="#3A3F3E",
    button_secondary_text_color=SIGN_BLUE, button_secondary_text_color_dark="#E6E8E7",
    button_cancel_background_fill="#FFFFFF", button_cancel_text_color=ASPHALT,
    color_accent=YELLOW, color_accent_soft="*primary_100", color_accent_soft_dark="#3A3212",
    slider_color=YELLOW, slider_color_dark=YELLOW, loader_color=YELLOW, loader_color_dark=YELLOW,
    checkbox_background_color_selected=ASPHALT, checkbox_background_color_selected_dark="#B08510",
    checkbox_border_color_selected=ASPHALT, checkbox_border_color_selected_dark="#B08510",
    checkbox_label_background_fill_selected="*primary_100", checkbox_label_background_fill_selected_dark="#3A3212",
    checkbox_label_border_color_selected="*primary_600",
    link_text_color=SIGN_BLUE, link_text_color_dark="#8DB0DD",
    table_even_background_fill="#F6F7F6", table_even_background_fill_dark="#232726",
    table_odd_background_fill="#FFFFFF", table_odd_background_fill_dark="#1E2221",
)

# Giao diện chỉ dùng theme sáng: bỏ lớp "dark" mà Gradio thêm theo cài đặt hệ điều hành.
FORCE_LIGHT = """() => {
  const fix = () => document.querySelectorAll('.dark').forEach(e => e.classList.remove('dark'));
  fix();
  const mo = new MutationObserver(fix);
  [document.documentElement, document.body].forEach(e => mo.observe(e, {attributes: true, attributeFilter: ['class']}));
}"""

CSS = """
.gradio-container {max-width: 1480px !important;}
.gradio-container, .gradio-container * {font-variant-numeric: tabular-nums;}

/* tiêu đề: dải nhựa đường, chữ ở giữa, mép dưới là vạch kẻ đường nét đứt màu vàng */
.hdr {position: relative; background: #1E2221; border-radius: 8px; padding: 18px 24px 28px; overflow: hidden;
      text-align: center;}
.hdr::after {content: ""; position: absolute; left: 24px; right: 24px; bottom: 11px; height: 3px;
             background: repeating-linear-gradient(90deg, #F2C230 0 40px, transparent 40px 64px);}
.gradio-container .prose .hdr h1 {margin: 0; font-size: 1.75rem; line-height: 1.2; font-weight: 800; color: #FFFFFF;}
.dark .hdr {box-shadow: inset 0 0 0 1px #2F3433;}

/* 5 tab chính ngay dưới tiêu đề, ở giữa */
.main-tabs > .tab-wrapper {justify-content: center; border-bottom: 1px solid var(--block-border-color);
                           margin-bottom: 14px;}
.main-tabs > .tab-wrapper .tab-container {justify-content: center;}
.main-tabs button[role="tab"] {font-size: 1.02rem; font-weight: 600; padding: 10px 22px !important;}
.main-tabs button[role="tab"][aria-selected="true"] {color: var(--body-text-color) !important;}
.main-tabs button[role="tab"][aria-selected="true"]::after {height: 3px !important; background: #F2C230 !important;}

/* khung (card): viền trên màu vàng, tiêu đề có số */
.card {border: 1px solid var(--block-border-color) !important; border-top: 4px solid #F2C230 !important;
       border-radius: 8px !important; background: var(--background-fill-secondary) !important; padding: 14px !important;
       gap: 12px !important;}
.card-title {display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 1.05rem;}
.card-title .n {display: inline-grid; place-items: center; width: 24px; height: 24px; border-radius: 4px;
                background: #1E2221; color: #F2C230; font-size: .88rem; font-weight: 800;}
.dark .card-title .n {background: #F2C230; color: #1E2221;}
.card-title .mk {color: var(--body-text-color-subdued); font-weight: 600;}
.cards {gap: 16px !important; margin-bottom: 4px;}
.card > * {flex-grow: 0 !important;}
.card > .row:last-child, .card > button:last-child {margin-top: auto !important;}
.tools button {width: 100%;}
.seg .wrap {display: grid !important; grid-template-columns: repeat(3, 1fr); gap: 8px;}
.seg .wrap label {justify-content: center;}
.kpi {text-align: center;}

/* dòng chữ phụ */
.note {font-size: .85rem; line-height: 1.45; color: var(--body-text-color-subdued); padding: 0 2px;}
.note p {margin: 0 !important;}

/* ảnh khớp khung: rộng theo cột, cao theo đúng tỉ lệ khung hình, không còn dải trắng */
.frame {padding: 0 !important; overflow: hidden;}
.frame .image-container, .frame .image-frame, .frame button {height: auto !important; max-height: none !important;}
.frame img {width: 100% !important; height: auto !important; max-height: none !important; object-fit: contain;
            display: block;}

/* khung chưa có nội dung thì ẩn (Gradio tách selector theo dấu phẩy: nối từng :not(:has(x))) */
.slot .html-container {padding: 0 !important;}
.slot:not(:has(.status)):not(:has(.pending)):not(:has(.panel)):not(:has(.cfgsrc)) {display: none !important;}
.live:not(:has(img)) {display: none !important;}
.tbl:has(.no-rows) {display: none !important;}
.vid:not(:has(video)) {display: none !important;}
.plot:not(:has(.vega-embed)) {display: none !important;}
.files:not(:has(a)) {display: none !important;}

/* bảng số đếm: mỗi nhóm một khung có tiêu đề, các ô chia bằng đường kẻ */
.panel {display: flex; flex-wrap: wrap; gap: 12px;}
.panel .grp {flex: 3 1 300px; border: 1px solid var(--block-border-color); border-radius: 8px;
             background: var(--block-background-fill); overflow: hidden;}
.panel .grp.total {flex: 1 1 140px;}
.panel .gh {padding: 7px 14px; font-size: .85rem; font-weight: 700; background: var(--background-fill-secondary);
            border-bottom: 1px solid var(--block-border-color); border-left: 4px solid #F2C230;}
.panel .gh span {font-weight: 400; color: var(--body-text-color-subdued); margin-left: 4px;}
.panel .cells {display: grid; grid-template-columns: repeat(auto-fit, minmax(84px, 1fr));}
.kpi {padding: 10px 14px 12px;}
.kpi + .kpi {border-left: 1px solid var(--block-border-color);}
.kpi .lbl {font-size: .8rem; font-weight: 700; color: var(--body-text-color-subdued);}
.kpi .val {font-size: 2rem; font-weight: 800; line-height: 1.1; margin-top: 2px;}
.kpi .sub {font-size: .76rem; color: var(--body-text-color-subdued); margin-top: 2px;}
.kpi.in .val {color: #2F7D4A;} .kpi.out .val {color: #C4561C;} .kpi.net .val {color: #1F5AA6;}
.dark .kpi.in .val {color: #6CC48C;} .dark .kpi.out .val {color: #F08A52;} .dark .kpi.net .val {color: #8DB0DD;}

/* trạng thái chạy */
.status {font-size: .9rem; line-height: 1.5; padding: 10px 14px; border: 1px solid var(--block-border-color);
         border-radius: 8px; background: var(--block-background-fill);}
.status .row {display: flex; flex-wrap: wrap; align-items: center; gap: 2px 16px;}
.status .dot {display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 7px;
              vertical-align: 1px; background: #8D9391;}
.status .dot.run {background: #F2C230; box-shadow: 0 0 0 3px rgba(242, 194, 48, .3);}
.status .dot.ok {background: #2F7D4A;} .status .dot.pause {background: #1F5AA6;}
.status .muted {color: var(--body-text-color-subdued);}
.status .small {font-size: .8rem;}
.bar {height: 5px; background: var(--neutral-200); overflow: hidden; margin: 8px 0 4px; border-radius: 3px;}
.dark .bar {background: var(--neutral-700);}
.bar > div {height: 100%; background: #F2C230; transition: width .4s linear;}
.warn {color: #9A5B00; font-size: .85rem;} .dark .warn {color: #F0B860;}
.pending {border-left: 4px solid #F2C230; background: rgba(242, 194, 48, .13); padding: 8px 12px;
          border-radius: 0 4px 4px 0; font-size: .9rem; line-height: 1.5;}
.pending ul {margin: 2px 0 0 18px;}
.cfgsrc {font-size: .85rem; line-height: 1.45; border-left: 3px solid #1F5AA6; background: rgba(31, 90, 166, .07);
         padding: 6px 10px; border-radius: 0 4px 4px 0;}
.dark .cfgsrc {background: rgba(141, 176, 221, .1); border-left-color: #8DB0DD;}

/* tên bảng, biểu đồ, khung kết quả: căn giữa, to và đậm */
.tbl .header-row {position: relative; min-height: 40px; align-items: center;}
.tbl .header-row .label {position: absolute; left: 0; right: 0; text-align: center; pointer-events: none;}
.tbl .header-row .label p {font-size: 1.08rem !important; font-weight: 700 !important; color: var(--body-text-color) !important;}
.tbl .header-row .toolbar {margin-left: auto;}
.tbl table td, .tbl table th {font-size: .95rem !important;}
.tbl table th {font-weight: 700 !important; background: #EEF4FB !important;}
.plot svg .role-title-text text {font-size: 17px !important; font-weight: 700 !important;}
.vid [data-testid="block-label"], .files [data-testid="block-label"] {position: relative !important; left: auto !important;
    top: auto !important; width: 100%; justify-content: center; border: 0 !important; background: transparent !important;
    font-size: 1.05rem !important; font-weight: 700 !important; color: var(--body-text-color) !important;
    padding: 10px 0 4px !important;}
.panel .gh {text-align: center; font-size: .95rem !important; border-left: 0 !important;
            border-top: 3px solid #F2C230;}

.guide {max-width: 90ch; margin: 0 auto;}
.guide code, .guide pre {font-family: Consolas, ui-monospace, monospace !important;}

@media (prefers-reduced-motion: reduce) {.bar > div {transition: none;}}
@media (max-width: 720px) {.gradio-container .prose .hdr h1 {font-size: 1.3rem;} .kpi .val {font-size: 1.6rem;}
                           .main-tabs button[role="tab"] {padding: 8px 12px !important;}}
"""


# ====================================================================== model + thiết bị
def model_choices():
    """Danh sách gọn Model 1, 2, 3…; tên đầy đủ và thông tin nằm trong mục "Thông tin model"."""
    return [(f"Model {i}" + ("" if m.available else " (chưa có trọng số)"), m.key)
            for i, m in enumerate(REG.models, 1)] + [("Tự chọn file .pt…", CUSTOM)]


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


def short_device(label: str) -> str:
    """'GPU Intel · Intel(R) Arc(TM) …' -> 'GPU Intel'; 'CPU (chậm nhất)' -> 'CPU'."""
    return label.split(" · ")[0].split(" (")[0]


def device_choices():
    devs = detect_devices()
    return [(f"Tự động ({short_device(devs[0].label)})", "auto")] + [(short_device(d.label), d.key) for d in devs]


def video_fps(st) -> float:
    return st["meta"]["fps"] if st.get("meta") else 30.0


def device_hint(dev_key, st):
    """Chi tiết thiết bị đang chọn (danh sách chỉ ghi GPU / CPU)."""
    return resolve_device(dev_key).label


def kc_text(k, confirm, stride, st):
    fps = video_fps(st)
    eff = fps / max(1, int(stride))
    return (f"k ≈ {seconds_for(k, fps, stride):.2f} s, c ≈ {seconds_for(confirm, fps, stride):.2f} s "
            f"({eff:.0f} frame xử lý/giây)")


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
    return [(p.name + ("  ★" if preset_for(p, presets) else ""), str(p))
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
        return "Chưa chọn video (tab Cấu hình)."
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
        src = f"★ **Cấu hình gợi ý**: k {k_sec:g} s, c {c_sec:g} s, m {p.margin_px:.0f} px."
    else:
        src = "**Mặc định**: chưa có vạch, hãy vẽ ở tab Vẽ vạch."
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
        src = f"**Cấu hình đã lưu** lúc {saved.get('saved_at', '?')}."
        return apply_values(v, st, src)
    v, src = suggested_values(st, dev_key)
    return apply_values(v, st, src)


def on_upload(file, st, dev_key):
    return load_video(getattr(file, "name", file), st, dev_key)


def reset_to_suggested(st, dev_key):
    if st["video"] is None:
        raise gr.Error("Chưa chọn video (tab Cấu hình).")
    v, src = suggested_values(st, dev_key)
    return apply_values(v, st, src)


def save_config(st, *vals):
    if st["video"] is None:
        raise gr.Error("Chưa chọn video (tab Cấu hình).")
    v = dict(zip(PARAMS, vals))
    v.update(line=st["line"], roi=st["roi"] if len(st["roi"]) >= 3 else [], frame_idx=st["frame_idx"])
    p = save_user(st["video"], v)
    st["cfg_src"] = f"**Đã lưu** lúc {datetime.now():%H:%M:%S} (work/demo/saved/{p.name})."
    return st, cfg_src_html(st)


# ====================================================================== chạy chung
def build_cfg(st, v: dict, **extra) -> RunConfig:
    if st["video"] is None:
        raise gr.Error("Chưa chọn video (tab Cấu hình).")
    spec = resolve_spec(v["model"], v["custom"])
    dev = resolve_device(v["device"])
    backend, device = dev.backend, dev.device
    if backend == "openvino" and not supports_openvino(spec.framework):   # OpenVINO: YOLO, RF-DETR; còn lại CPU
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
        lines.append(f"{items(groups['recount'])}: <b>đếm lại từ đầu</b> bằng quỹ đạo đã lưu (không chạy lại model)")
    if groups["now"]:
        lines.append(f"{items(groups['now'])}: áp dụng <b>từ chỗ dừng</b> (t ≈ {t_now:.1f} s)")
    if groups["restart"]:
        lines.append(f"{items(groups['restart'])}: chỉ áp dụng khi <b>{RERUN_LABEL}</b>")
    head = (f"Đã đổi thông số. Bấm <b>{PAUSE_LABEL}</b> rồi <b>{RESUME_LABEL}</b> để áp dụng:"
            if state in ("loading", "running") else f"Đã đổi thông số. Bấm <b>{RESUME_LABEL}</b> để áp dụng:")
    return f"<div class='pending'>{head}<ul>" + \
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
        head = ("<span class='dot ok'></span>Xong" if step.progress >= 0.999 else
                "<span class='dot'></span>Đã kết thúc (dừng giữa chừng)")
    elif step.paused:
        head = "<span class='dot pause'></span>Đang tạm dừng"
    else:
        head = "<span class='dot run'></span>Đang chạy"
    warn = ""
    if not (step.done or step.paused) and step.n_done > 10 and speed < 0.9:
        warn = (f"<div class='warn'>Chậm hơn thời gian thực {1 / max(speed, 1e-3):.1f} lần: thử GPU, imgsz 640 "
                f"hoặc tăng stride.</div>")
    if step.paused:
        warn = f"<div class='muted'>Đã ghi kết quả tới t = {step.t:.1f} s.</div>"
    return (f"<div class='status'><div class='row'><b>{head}</b><span>{pct:.0f}%</span>"
            f"<span>t = {step.t:.1f} / {total_s:.0f} s</span><span><b>{step.fps:.1f} fps</b> (x{speed:.2f})</span>"
            f"<span class='muted'>{dev_label}{extra}</span></div>"
            f"<div class='bar'><div style='width:{pct:.1f}%'></div></div>"
            f"<div class='muted small'>Mỗi frame: {tm}</div>{warn}</div>")


def wait_html(msg):
    return f"<div class='status'><span class='dot run'></span>{msg}</div>"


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
    """Thiết bị thật sự chạy: model không dùng được OpenVINO (Faster R-CNN, custom) thì chạy CPU."""
    dev = resolve_device(v["device"])
    if dev.backend == "openvino" and cfg.backend != "openvino":
        return f"CPU (PyTorch · {cfg.framework} không chạy được OpenVINO)"
    return dev.label


def make_cfg(mode: str, st, v: dict) -> RunConfig:
    if mode == "detect":
        return build_cfg(st, v)
    if len(st["line"]) != 2:
        raise gr.Error("Chưa có vạch: sang tab Vẽ vạch, click 2 điểm trên ảnh (hoặc ↺ Khôi phục gợi ý).")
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
    cells = "".join(kpi(CLASS_VI[k], cur[k], f"TB {mean[k]:.1f}/frame") for k in ("person", "motorbike", "bicycle"))
    total = kpi("Số box", cur["total"], f"TB {mean['total']:.1f}/frame", "net")
    return (f"<div class='panel'><div class='grp'><div class='gh'>Đang có trong khung hình</div>"
            f"<div class='cells'>{cells}</div></div><div class='grp total'><div class='gh'>Tổng</div>"
            f"<div class='cells'>{total}</div></div></div>")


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

    def grp(title, sub, n_in, n_out):
        cells = (kpi("VÀO", n_in, "theo mũi tên", "in") + kpi("RA", n_out, "ngược lại", "out") +
                 kpi("RÒNG", f"{n_in - n_out:+d}", "VÀO − RA", "net"))
        return f"<div class='grp'><div class='gh'>{title} <span>{sub}</span></div><div class='cells'>{cells}</div></div>"

    total = kpi("Lượt qua vạch", vi + vo + pi + po, f"quay đầu: {job.counter.n_uturn_tracks()} track")
    return ("<div class='panel'>" + grp("Phương tiện", "xe máy + xe đạp", vi, vo) +
            grp("Người", "đi bộ + trên xe", pi, po) +
            f"<div class='grp total'><div class='gh'>Tổng</div><div class='cells'>{total}</div></div></div>")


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
    "pedestrian": ("#2F7D4A", "#93CBA6"), "rider": ("#C4561C", "#EDAA84"),
    "bicycle": ("#1F5AA6", "#93B4DF"), "motorbike": ("#6B4FA0", "#BBA9DC")}.items()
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


HEADER = """<div class="hdr"><h1>Hệ thống đếm người và phương tiện</h1></div>"""


def card_title(n: int, text: str, mark: str = "") -> str:
    """Tiêu đề một khung (n > 0: khung cấu hình đánh số 1 → 3, làm theo thứ tự)."""
    num = f"<span class='n'>{n}</span>" if n else ""
    mk = f" <span class='mk'>{mark}</span>" if mark else ""
    return f"<div class='card-title'>{num}<span>{text}{mk}</span></div>"


def run_buttons():
    """4 nút điều khiển một tab. Lúc đầu chỉ Chạy bấm được."""
    with gr.Row(equal_height=True, elem_classes="runbar"):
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
    with gr.Blocks(title="Hệ thống đếm người và phương tiện", analytics_enabled=False) as demo:
        st = gr.State(empty_state())
        gr.HTML(HEADER)
        with gr.Tabs(elem_classes="main-tabs"):
            # ------------------------------------------------ 1. cấu hình: model, video, thiết bị
            with gr.Tab("Cấu hình"):
                with gr.Row(equal_height=True, elem_classes="cards"):
                    with gr.Column(variant="panel", min_width=300, elem_classes="card"):
                        gr.HTML(card_title(1, "Model", "↻"))
                        with gr.Group():
                            model = gr.Dropdown(model_choices(), value=default.key, label="Chọn model")
                            custom = gr.Textbox(label="Đường dẫn file .pt", visible=False)
                            with gr.Accordion("Thông tin model", open=False):
                                card = gr.Markdown(default.describe_md(REG.test_columns))
                        with gr.Group(elem_classes="adv"):
                            conf = gr.Slider(0.01, 0.95, value=default.conf, step=0.001, label="conf ↻")
                            with gr.Row(equal_height=True):
                                start = gr.Number(0, label="Bắt đầu (s) ⟲", min_width=100)
                                duration = gr.Number(0, label="Độ dài (s, 0 = hết) ↻", min_width=100)
                        with gr.Accordion("Tùy chọn hiển thị", open=False):
                            roi_blackout = gr.Checkbox(False, label="Tô đen ngoài ROI ↻")
                            save_video = gr.Checkbox(True, label="Tạo video phát lại ↻")
                            show_ids = gr.Checkbox(True, label="Hiện ID")
                            show_trails = gr.Checkbox(True, label="Hiện vết")
                            show_conf = gr.Checkbox(False, label="Hiện conf")
                    with gr.Column(variant="panel", min_width=300, elem_classes="card"):
                        gr.HTML(card_title(2, "Video"))
                        vid_local = gr.Dropdown(local_videos(), value=None, label="Video có sẵn")
                        vid_up = gr.File(label="Hoặc kéo thả video", file_types=["video"], height=124)
                        vid_info = gr.Markdown(elem_classes="note")
                        cfg_src = gr.HTML(elem_classes="slot")
                        with gr.Row(equal_height=True):
                            b_save = gr.Button("Lưu cấu hình", size="md")
                            b_reset = gr.Button("↺ Khôi phục gợi ý", size="md")
                    with gr.Column(variant="panel", min_width=300, elem_classes="card"):
                        gr.HTML(card_title(3, "Thiết bị và tốc độ"))
                        with gr.Group():
                            device = gr.Dropdown(device_choices(), value="auto", label="Thiết bị ↻")
                            with gr.Accordion("Chi tiết thiết bị", open=False):
                                dev_md = gr.Markdown(device_hint("auto", empty_state()), elem_classes="note")
                        with gr.Group():
                            imgsz = gr.Radio(["640", "960", "1280"], value=str(sug["imgsz"]), label="imgsz ↻",
                                             elem_classes="seg")
                            stride = gr.Slider(1, 12, value=sug["stride"], step=1, label="stride ↻")
                            disp_fps = gr.Slider(1, 30, value=sug["display_fps"], step=1, label="Ảnh hiển thị mỗi giây")
                            realtime = gr.Checkbox(True, label="Phát đúng tốc độ video")
                        b_sug = gr.Button("Áp dụng gợi ý cho thiết bị", size="md")

            # ------------------------------------------------ 2. vẽ vạch
            with gr.Tab("Vẽ vạch"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3, min_width=480):
                        setup_img = gr.Image(show_label=False, interactive=False, format="jpeg", height=None,
                                             elem_classes="frame")
                        frame_sl = gr.Slider(0, 1, value=0, step=1, label="Frame vẽ (mốc bù rung) ⟲")
                    with gr.Column(scale=1, min_width=260, variant="panel", elem_classes="card tools"):
                        gr.HTML(card_title(0, "Công cụ"))
                        draw_mode = gr.Radio(["Vạch đếm (2 điểm)", "Vùng ROI (nhiều điểm)"],
                                             value="Vạch đếm (2 điểm)", show_label=False)
                        b_flip = gr.Button("⇄ Đảo chiều VÀO/RA", size="md")
                        b_cline = gr.Button("Xóa vạch", size="md")
                        b_undo = gr.Button("↶ Bỏ điểm ROI cuối", size="md")
                        b_croi = gr.Button("Xóa ROI", size="md")
                        b_preset = gr.Button("Nạp ROI có sẵn", size="md")
                        setup_info = gr.Markdown(describe_setup(empty_state()), elem_classes="note")

            # ------------------------------------------------ 3. mật độ
            with gr.Tab("Mật độ"):
                d_run, d_pause, d_resume, d_finish = run_buttons()
                d_pending = gr.HTML(elem_classes="slot")
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3, min_width=480):
                        d_img = gr.Image(show_label=False, interactive=False, format="jpeg", height=None,
                                         elem_classes="frame live")
                    with gr.Column(scale=2, min_width=320):
                        d_status = gr.HTML(elem_classes="slot")
                        d_kpi = gr.HTML(elem_classes="slot")
                with gr.Row(equal_height=True):
                    d_plot = gr.LinePlot(x="t", y="count", color="cls", title="Số box theo thời gian",
                                         x_title="t (s)", y_title="số box", color_title="Lớp", height=260,
                                         scale=3, elem_classes="plot")
                    d_sum = gr.Dataframe(label="Thống kê", interactive=False, scale=2, elem_classes="tbl")
                d_video = gr.Video(label="Video kết quả", interactive=False, autoplay=True, elem_classes="vid")
                d_files = gr.File(label="File kết quả", file_count="multiple", elem_classes="files")

            # ------------------------------------------------ 4. lưu lượng
            with gr.Tab("Lưu lượng"):
                with gr.Group():
                    with gr.Row(equal_height=True):
                        k = gr.Slider(1, 60, value=5, step=1, label="k: frame tối thiểu ↻")
                        confirm = gr.Slider(1, 30, value=2, step=1, label="c: frame xác nhận ↻")
                        margin = gr.Number(0, label="m: dải trễ (px, 0 = tự động) ↻")
                        stabilize = gr.Checkbox(True, label="Bù rung camera ↻")
                kc_md = gr.Markdown(kc_text(5, 2, sug["stride"], empty_state()), visible=False)
                c_run, c_pause, c_resume, c_finish = run_buttons()
                c_pending = gr.HTML(elem_classes="slot")
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3, min_width=480):
                        c_img = gr.Image(show_label=False, interactive=False, format="jpeg", height=None,
                                         elem_classes="frame live")
                    with gr.Column(scale=2, min_width=320):
                        c_status = gr.HTML(elem_classes="slot")
                        c_kpi = gr.HTML(elem_classes="slot")
                with gr.Row(equal_height=True):
                    c_counts = gr.Dataframe(label="Theo nhóm", interactive=False, scale=1, elem_classes="tbl")
                    c_events = gr.Dataframe(label="Lượt qua vạch (mới nhất trên cùng)", interactive=False,
                                            max_height=280, scale=1, elem_classes="tbl")
                c_plot = gr.LinePlot(x="t", y="n", color="series", title="Số lượt cộng dồn",
                                     x_title="t (s)", y_title="số lượt", color_title="Nhóm, chiều",
                                     color_map=SERIES_COLORS, height=280, elem_classes="plot")
                c_video = gr.Video(label="Video kết quả", interactive=False, autoplay=True, elem_classes="vid")
                c_files = gr.File(label="File kết quả", file_count="multiple", elem_classes="files")

            # ------------------------------------------------ 5. hướng dẫn
            with gr.Tab("Hướng dẫn"):
                gr.Markdown(help_markdown(), elem_classes="guide")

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
                allowed_paths=[str(OUT_ROOT)], theme=THEME, css=CSS, js=FORCE_LIGHT)


if __name__ == "__main__":
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    build_ui().queue().launch(**launch_kwargs())
