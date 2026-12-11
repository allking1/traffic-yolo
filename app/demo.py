"""Giao diện demo local: (1) mật độ — số box mỗi lớp từng frame, (2) lưu lượng — đếm lượt qua vạch (ByteTrack).

Chạy:  python -X utf8 app/demo.py   (Windows: bấm đúp run_demo.bat)   -> mở http://127.0.0.1:7860
Chỉ chạy trên máy (127.0.0.1, không share link, tắt analytics): video có học sinh không rời khỏi máy.

Giao diện chỉ là lớp vỏ: mọi xử lý nằm ở src/gatecount/analyzer.py (dùng chung với scripts/count_video.py),
nên cùng run_config.json thì giao diện và CLI ra cùng con số. Hướng dẫn hiển thị trong tab "Giải thích"
được đọc từ docs/demo_guide.md (phần giữa APP_HELP_START và APP_HELP_END).

Hiển thị nhẹ: model xử lý đủ mọi frame (theo stride), nhưng ảnh chỉ gửi lên trình duyệt tối đa N lần/giây,
bảng 2 lần/giây, biểu đồ 1 lần/giây — trình duyệt không vẽ kịp 15-30 ảnh lớn mỗi giây.
"""
from __future__ import annotations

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

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
SETUP_W = 1280          # cỡ ảnh để vẽ vạch / ROI
OUT_ROOT = REPO / "work" / "demo"
GUIDE = REPO / "docs" / "demo_guide.md"
CUSTOM = "__custom__"
REG = load_registry()
STOP: dict[str, bool] = {}   # cờ Dừng theo phiên trình duyệt
TABLE_EVERY_S, PLOT_EVERY_S = 0.5, 1.0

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


def on_model(key):
    if key == CUSTOM:
        return gr.update(visible=True), "Nhập đường dẫn file .pt rồi bấm ra ngoài ô.", gr.update()
    m = REG.get(key)
    return gr.update(visible=False), m.describe_md(REG.test_columns), m.conf


def on_custom(path):
    p = Path((path or "").strip().strip('"'))
    return ModelSpec.custom(p).describe_md() if p.is_file() else "⚠ Không thấy file."


def device_choices():
    devs = detect_devices()
    return [(f"Tự động — {devs[0].label}", "auto")] + [(d.label, d.key) for d in devs]


def device_hint(dev_key, st):
    d = resolve_device(dev_key)
    fps = st["meta"]["fps"] if st.get("meta") else 30.0
    s = suggest(d.kind, fps)
    return (f"**Đang dùng:** {d.label}  \n**Gợi ý** (video {fps:.0f} fps): imgsz **{s['imgsz']}** · stride **{s['stride']}** · "
            f"hiển thị **{s['display_fps']}** ảnh/giây. {s['note']}")


def apply_suggestion(dev_key, st):
    d = resolve_device(dev_key)
    s = suggest(d.kind, st["meta"]["fps"] if st.get("meta") else 30.0)
    return str(s["imgsz"]), s["stride"], s["display_fps"]


# ====================================================================== video + vẽ vạch / ROI
def local_videos() -> list[tuple[str, str]]:
    """(tên hiển thị, đường dẫn) của các video trong thư mục video/ của repo."""
    d = REPO / "video"
    if not d.is_dir():
        return []
    return [(p.name, str(p)) for p in sorted(d.iterdir(), key=lambda x: (len(x.stem), x.stem))
            if p.suffix.lower() in VIDEO_EXT]


def empty_state():
    return {"video": None, "meta": None, "frame_idx": 0, "base": None, "scale": 1.0, "line": [], "roi": [],
            "margin": None}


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


def load_video(path, st, dev_key):
    if not path:
        return st, None, describe_setup(st), "", gr.update(), gr.update(), gr.update()
    path = str(path)
    st = empty_state()
    st.update(video=path, meta=video_meta(path), base=read_frame(path, 0))
    st["scale"] = st["base"].shape[1] / min(SETUP_W, st["base"].shape[1])
    s = suggest(resolve_device(dev_key).kind, st["meta"]["fps"])
    return (st, render_setup(st), describe_setup(st), video_info(st),
            gr.update(maximum=max(0, st["meta"]["frames"] - 1), value=0), s["stride"], device_hint(dev_key, st))


def on_upload(file, st, dev_key):
    return load_video(getattr(file, "name", file), st, dev_key)


def on_frame(idx, st):
    if st["video"] is None:
        return st, None, describe_setup(st)
    st["frame_idx"] = int(idx)
    st["base"] = read_frame(st["video"], int(idx))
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
    poly = preset_roi(st["video"], st["base"])
    if poly is None:
        raise gr.Error("Video này chưa khai báo ROI trong configs/videos.yaml — hãy click để vẽ ROI.")
    st["roi"] = [[float(x), float(y)] for x, y in poly]
    return st, render_setup(st), describe_setup(st)


def on_margin(margin, st):
    st["margin"] = float(margin) if margin else None
    return st, render_setup(st)


# ====================================================================== chạy chung
def build_cfg(st, key, custom, dev_key, imgsz, conf, stride, start, duration, realtime, roi_blackout,
              show_ids, show_trails, show_conf, save_video, **extra) -> RunConfig:
    if st["video"] is None:
        raise gr.Error("Chưa chọn video (cột trái, mục ②).")
    spec = resolve_spec(key, custom)
    dev = resolve_device(dev_key)
    roi = st["roi"] if len(st["roi"]) >= 3 else None
    return RunConfig(weights=str(spec.path), conf=float(conf), model_key=spec.key, imgsz=int(imgsz),
                     stride=int(stride), start=float(start or 0), duration=float(duration or 0), roi=roi,
                     roi_blackout=bool(roi_blackout and roi), backend=dev.backend, device=dev.device,
                     ref_frame=st["frame_idx"], realtime=bool(realtime), show_ids=bool(show_ids),
                     show_trails=bool(show_trails), show_conf=bool(show_conf), save_video=bool(save_video),
                     out_width=1280, **extra)


def out_dir(mode, video):
    return OUT_ROOT / f"{mode}_{Path(video).stem.replace(' ', '_')}_{datetime.now():%m%d_%H%M%S}"


def status_html(step, dev_label, total_s, extra=""):
    pct = step.progress * 100
    tm = " · ".join(f"{k} {v:.0f} ms" for k, v in step.timings.items())
    speed = step.speed
    head = "✅ Xong" if step.done else "⏳ Đang chạy"
    warn = ""
    if not step.done and step.n_done > 10 and speed < 0.9:
        warn = (f"<div class='warn'>Máy chậm hơn thời gian thực khoảng {1 / max(speed, 1e-3):.1f} lần — thử: dùng GPU, "
                f"imgsz 640, tăng stride, hoặc xem video phát lại khi xong (cột trái ③ → Áp dụng cấu hình gợi ý).</div>")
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
        self.img_dt = 1.0 / max(1.0, float(disp_fps))
        self.last = {"img": 0.0, "tbl": 0.0, "plot": 0.0}

    def due(self, now: float, force_tbl: bool = False) -> tuple[bool, bool, bool]:
        img = now - self.last["img"] >= self.img_dt
        tbl = force_tbl or now - self.last["tbl"] >= TABLE_EVERY_S
        plot = (img or tbl) and now - self.last["plot"] >= PLOT_EVERY_S
        for k, v in (("img", img), ("tbl", tbl), ("plot", plot)):
            if v:
                self.last[k] = now
        return img, tbl, plot


# ====================================================================== tab Mật độ
def run_detect(st, key, custom, dev_key, imgsz, conf, stride, start, duration, realtime, roi_blackout,
               show_ids, show_trails, show_conf, save_video, disp_fps, request: gr.Request):
    sid = request.session_hash
    STOP[sid] = False
    cfg = build_cfg(st, key, custom, dev_key, imgsz, conf, stride, start, duration, realtime, roi_blackout,
                    show_ids, show_trails, show_conf, save_video)
    dev_label = resolve_device(dev_key).label
    keep = gr.update()
    yield (keep, wait_html(f"Đang nạp model trên {dev_label}… (lần đầu với GPU Intel mất 10–20 giây)"),
           keep, keep, keep, None, None)
    job = DetectJob(st["video"], cfg, out_dir("detect", st["video"]))
    total = total_seconds(st, start, duration)
    th = Throttle(disp_fps)
    for step in job.run(should_stop=lambda: STOP.get(sid, False)):
        if step.done:
            yield (rgb(step.vis), status_html(step, dev_label, total), detect_kpis(job), detect_plot(job.rows),
                   summary_table(job), str(step.outputs["video"]) if "video" in step.outputs else None,
                   [str(p) for p in step.outputs.values()])
            return
        img, tbl, plot = th.due(time.time())
        if not (img or tbl):
            continue
        yield (rgb(step.vis) if img else keep, status_html(step, dev_label, total) if tbl else keep,
               detect_kpis(job) if tbl else keep, detect_plot(job.rows) if plot else keep,
               summary_table(job) if plot else keep, keep, keep)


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
def run_count(st, key, custom, dev_key, imgsz, conf, stride, start, duration, realtime, roi_blackout,
              show_ids, show_trails, show_conf, save_video, disp_fps, k, confirm, margin, stabilize,
              request: gr.Request):
    if len(st["line"]) != 2:
        raise gr.Error("Chưa có vạch: sang tab ① Vẽ vạch, click 2 điểm trên ảnh.")
    sid = request.session_hash
    STOP[sid] = False
    line = Line(tuple(st["line"][0]), tuple(st["line"][1])).to_dict()
    cfg = build_cfg(st, key, custom, dev_key, imgsz, conf, stride, start, duration, realtime, roi_blackout,
                    show_ids, show_trails, show_conf, save_video, line=line, k=int(k), confirm=int(confirm),
                    margin=float(margin) if margin else None, stabilize=bool(stabilize))
    dev_label = resolve_device(dev_key).label
    keep = gr.update()
    yield (keep, wait_html(f"Đang nạp model trên {dev_label}… (lần đầu với GPU Intel mất 10–20 giây)"),
           keep, keep, keep, keep, None, None)
    job = CountJob(st["video"], cfg, out_dir("count", st["video"]))
    total = total_seconds(st, start, duration)
    th = Throttle(disp_fps)
    for step in job.run(should_stop=lambda: STOP.get(sid, False)):
        extra = f" · bù rung lỗi {job.stab.n_fail} lần" if job.stab and job.stab.n_fail else ""
        if step.done:
            yield (rgb(step.vis), status_html(step, dev_label, total, extra), count_kpis(job), counts_table(job),
                   events_table(job), count_plot(job, step.t),
                   str(step.outputs["video"]) if "video" in step.outputs else None,
                   [str(p) for p in step.outputs.values()])
            return
        img, tbl, plot = th.due(time.time(), force_tbl=bool(step.new_events))
        if not (img or tbl):
            continue
        yield (rgb(step.vis) if img else keep, status_html(step, dev_label, total, extra) if tbl else keep,
               count_kpis(job) if tbl else keep, counts_table(job) if tbl else keep,
               events_table(job) if tbl else keep, count_plot(job, step.t) if plot else keep, keep, keep)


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


def stop(request: gr.Request):
    STOP[request.session_hash] = True
    return wait_html("Đang dừng… kết quả tới frame hiện tại vẫn được lưu.")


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
③ <b>Lưu lượng</b>. Không rõ ô nào: xem tab <b>❓ Hướng dẫn</b>.
Dữ liệu: <b>D3</b> = cổng · <b>D7</b> = nhà giữ xe · <b>C8</b> = tầng hầm.</div></div>"""

COUNT_HELP = """**Cách đếm:** điểm chân (tâm cạnh đáy box) đi hết qua **dải vàng** quanh vạch và ở phía bên kia ≥ **c** frame
→ +1 lượt. Chiều mũi tên = **VÀO**, ngược lại = **RA**, **RÒNG = VÀO − RA**. Vào rồi quay ra = 1 VÀO + 1 RA.
Chỉ tính đối tượng đã xuất hiện ≥ **k** frame. Nhiều "track quay đầu" = vạch đặt chưa tốt (chỗ đứng chờ / chỗ rẽ)."""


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
                gr.HTML("<div class='step-title'>① Model</div>")
                model = gr.Dropdown(model_choices(), value=default.key, show_label=False)
                custom = gr.Textbox(label="Đường dẫn file .pt", visible=False)
                with gr.Accordion("Thông tin model (dữ liệu train, điểm test)", open=False):
                    card = gr.Markdown(default.describe_md(REG.test_columns))

                gr.HTML("<div class='step-title'>② Video</div>")
                vid_local = gr.Dropdown(local_videos(), value=None, label="Video có sẵn (thư mục video/)")
                vid_up = gr.File(label="…hoặc kéo thả video vào đây", file_types=["video"], height=120)
                vid_info = gr.Markdown()

                gr.HTML("<div class='step-title'>③ Thiết bị & tốc độ</div>")
                device = gr.Dropdown(device_choices(), value="auto", label="Thiết bị chạy model",
                                     info="Tự động = thiết bị nhanh nhất trên máy (GPU nếu có)")
                dev_md = gr.Markdown(device_hint("auto", empty_state()))
                b_sug = gr.Button("Áp dụng cấu hình gợi ý", size="sm")
                with gr.Row():
                    imgsz = gr.Dropdown(["640", "960", "1280"], value=str(sug["imgsz"]), label="imgsz",
                                        info="960 = cỡ lúc train; 640 nhanh gấp đôi")
                    stride = gr.Slider(1, 10, value=sug["stride"], step=1, label="stride",
                                       info="xử lý 1 frame mỗi n frame")
                disp_fps = gr.Slider(1, 30, value=sug["display_fps"], step=1, label="Số ảnh hiển thị mỗi giây",
                                     info="chỉ ảnh hưởng phần xem; cao quá trình duyệt giật")
                realtime = gr.Checkbox(True, label="Phát đúng tốc độ video (máy nhanh thì chờ, không tua nhanh)")

                with gr.Accordion("④ Nâng cao", open=False):
                    conf = gr.Slider(0.01, 0.95, value=default.conf, step=0.001, label="conf (ngưỡng tin cậy)",
                                     info="mặc định = ngưỡng F1 trên val của model")
                    with gr.Row():
                        start = gr.Number(0, label="Bắt đầu (giây)")
                        duration = gr.Number(0, label="Độ dài (giây, 0 = hết video)")
                    roi_blackout = gr.Checkbox(False, label="Tô đen ngoài ROI trước khi detect")
                    with gr.Row():
                        show_ids = gr.Checkbox(True, label="Hiện ID")
                        show_trails = gr.Checkbox(True, label="Hiện vết di chuyển")
                        show_conf = gr.Checkbox(False, label="Hiện conf (tab ②)")
                    save_video = gr.Checkbox(True, label="Tạo video phát lại khi xong (H.264)")

            # ------------------------------------------------ cột phải: các tab
            with gr.Column(scale=8):
                with gr.Tabs():
                    with gr.Tab("① Vẽ vạch"):
                        gr.Markdown("Click **2 điểm** để tạo vạch đếm (mũi tên vàng = phía **VÀO**, vùng tô vàng = "
                                    "**dải trễ**). Chuyển sang *Vùng ROI* để click nhiều điểm khoanh vùng quan tâm "
                                    "(không bắt buộc).")
                        setup_img = gr.Image(show_label=False, interactive=False, format="jpeg", height=520)
                        frame_sl = gr.Slider(0, 1, value=0, step=1, label="Frame dùng để vẽ (cũng là mốc bù rung)")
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
                        with gr.Row():
                            d_run = gr.Button("▶ Chạy", variant="primary")
                            d_stop = gr.Button("⏹ Dừng")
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
                            k = gr.Slider(1, 30, value=5, step=1, label="k – số frame tối thiểu",
                                          info="lọc box chớp nháy")
                            confirm = gr.Slider(1, 10, value=2, step=1, label="c – số frame xác nhận",
                                                info="ở phía mới ≥ c frame")
                            margin = gr.Number(0, label="m – nửa bề rộng dải trễ (px)",
                                               info="0 = tự động (1% chiều cao)")
                            stabilize = gr.Checkbox(True, label="Bù rung camera")
                        with gr.Row():
                            c_run = gr.Button("▶ Chạy", variant="primary")
                            c_stop = gr.Button("⏹ Dừng")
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
        model.change(on_model, model, [custom, card, conf])
        custom.blur(on_custom, custom, card)
        setup_out = [st, setup_img, setup_info]
        load_out = setup_out + [vid_info, frame_sl, stride, dev_md]
        vid_local.change(load_video, [vid_local, st, device], load_out)
        vid_up.upload(on_upload, [vid_up, st, device], load_out)
        device.change(device_hint, [device, st], dev_md)
        b_sug.click(apply_suggestion, [device, st], [imgsz, stride, disp_fps])
        frame_sl.release(on_frame, [frame_sl, st], setup_out)
        setup_img.select(on_click, [st, draw_mode], setup_out)
        b_flip.click(flip_line, st, setup_out)
        b_cline.click(clear_line, st, setup_out)
        b_croi.click(clear_roi, st, setup_out)
        b_undo.click(undo_roi, st, setup_out)
        b_preset.click(load_preset_roi, st, setup_out)
        margin.change(on_margin, [margin, st], [st, setup_img])
        common = [st, model, custom, device, imgsz, conf, stride, start, duration, realtime, roi_blackout,
                  show_ids, show_trails, show_conf, save_video, disp_fps]
        d_run.click(run_detect, common, [d_img, d_status, d_kpi, d_plot, d_sum, d_video, d_files])
        d_stop.click(stop, None, d_status)
        c_run.click(run_count, common + [k, confirm, margin, stabilize],
                    [c_img, c_status, c_kpi, c_counts, c_events, c_plot, c_video, c_files])
        c_stop.click(stop, None, c_status)
    return demo


def launch_kwargs() -> dict:
    return dict(server_name="127.0.0.1", server_port=int(os.environ.get("DEMO_PORT", 7860)), share=False,
                inbrowser=os.environ.get("DEMO_OPEN") == "1",      # run_demo.bat bật: tự mở trình duyệt
                allowed_paths=[str(OUT_ROOT)], theme=gr.themes.Soft(primary_hue="blue"), css=CSS)


if __name__ == "__main__":
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    build_ui().queue().launch(**launch_kwargs())
