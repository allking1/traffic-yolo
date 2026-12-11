"""Giao diện demo local: (1) detect + thống kê box theo frame, (2) đếm lượt qua vạch (ByteTrack).

Chạy:  python -X utf8 app/demo.py      -> mở http://127.0.0.1:7860
Chỉ chạy trên máy (127.0.0.1, không share link, tắt analytics): video có học sinh không rời khỏi máy.

Giao diện chỉ là lớp vỏ: mọi xử lý nằm ở src/gatecount/analyzer.py (dùng chung với scripts/count_video.py),
nên cùng run_config.json thì giao diện và CLI ra cùng con số.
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
from gatecount.models import ModelSpec, load_registry  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
SETUP_W = 1280          # cỡ ảnh hiển thị để vẽ vạch / ROI
OUT_ROOT = REPO / "work" / "demo"
CUSTOM = "__custom__"
REG = load_registry()
STOP: dict[str, bool] = {}   # cờ Dừng theo phiên trình duyệt
UI_EVERY_S = 1.0             # bảng / biểu đồ cập nhật mỗi giây (ảnh thì mỗi frame)


# ====================================================================== model
def model_choices():
    out = []
    for m in REG.models:
        out.append((m.name + ("" if m.available else "  (chưa có trọng số)"), m.key))
    out.append(("Tự chọn file .pt…", CUSTOM))
    return out


def resolve_spec(key: str, custom_path: str) -> ModelSpec:
    if key == CUSTOM:
        p = Path((custom_path or "").strip().strip('"'))
        if not p.is_file():
            raise gr.Error(f"Không thấy file trọng số: {p}")
        return ModelSpec.custom(p)
    spec = REG.get(key)
    if not spec.available:
        raise gr.Error(f"Model {spec.name} chưa có trọng số trên máy: {spec.weights}")
    return spec


def on_model(key, custom_path):
    if key == CUSTOM:
        return (gr.update(visible=True), "Nhập đường dẫn file .pt rồi bấm ra ngoài ô để nạp mô tả.",
                gr.update(), gr.update())
    m = REG.get(key)
    return gr.update(visible=False), m.describe_md(REG.test_columns), m.conf, str(m.imgsz)


def on_custom(path):
    p = Path((path or "").strip().strip('"'))
    if not p.is_file():
        return "⚠ Không thấy file."
    return ModelSpec.custom(p).describe_md()


# ====================================================================== video + vẽ vạch / ROI
def local_videos() -> list[str]:
    dirs = [REPO / "video"]
    try:
        from gatecount.paths import get_paths
        dirs.append(Path(get_paths()["videos"]))
    except Exception:  # noqa: BLE001
        pass
    seen, out = set(), []
    for d in dirs:
        if d.is_dir():
            for p in sorted(d.iterdir(), key=lambda x: (len(x.stem), x.stem)):
                if p.suffix.lower() in VIDEO_EXT and p.name not in seen:
                    seen.add(p.name)
                    out.append(str(p))
    return out


def empty_state():
    return {"video": None, "meta": None, "frame_idx": 0, "base": None, "scale": 1.0,
            "line": [], "roi": [], "draw": "line"}


def render_setup(st):
    """Ảnh frame tham chiếu + vạch (có dải trễ và mũi tên VÀO) + ROI đang vẽ, cỡ hiển thị."""
    if st["base"] is None:
        return None
    img = st["base"].copy()
    h = img.shape[0]
    th = max(2, img.shape[1] // 600)
    if st["roi"]:
        pts = np.array(st["roi"], float)
        if len(pts) >= 3:
            over = img.copy()
            cv2.fillPoly(over, [np.round(pts).astype(np.int32)], (0, 255, 255))
            cv2.addWeighted(over, 0.12, img, 0.88, 0, dst=img)
            draw_roi(img, pts)
        else:
            cv2.polylines(img, [np.round(pts).astype(np.int32)], False, (0, 255, 255), th)
        for p in pts:
            cv2.circle(img, (int(p[0]), int(p[1])), th * 3, (0, 255, 255), -1)
    if len(st["line"]) == 2:
        draw_line(img, Line(tuple(st["line"][0]), tuple(st["line"][1])), st.get("margin") or 0.01 * h)
    for p in st["line"]:
        cv2.circle(img, (int(p[0]), int(p[1])), th * 4, (0, 255, 0), -1)
    return cv2.cvtColor(resize_w(img, SETUP_W), cv2.COLOR_BGR2RGB)


def describe_setup(st):
    if st["video"] is None:
        return "Chưa chọn video."
    m = st["meta"]
    s = (f"**{Path(st['video']).name}** · {m['w']}x{m['h']} · {m['fps']:.2f} fps · {m['duration']:.1f} s · "
         f"frame tham chiếu {st['frame_idx']}")
    s += f"\n\nVạch: {'chưa có' if len(st['line']) < 2 else str([[round(v) for v in p] for p in st['line']])}"
    n_roi = len(st["roi"])
    s += " · ROI: " + ("không (cả khung)" if n_roi < 3 else f"{n_roi} điểm")
    return s


def load_video(path, st):
    if not path:
        return st, None, "Chưa chọn video.", gr.update()
    path = str(path)
    meta = video_meta(path)
    st = empty_state()
    st.update(video=path, meta=meta, base=read_frame(path, 0))
    st["scale"] = st["base"].shape[1] / min(SETUP_W, st["base"].shape[1])
    # gợi ý stride để fps hiệu dụng ~15 (CPU ~7 fps xử lý; tracker cần chuyển động nhỏ giữa 2 frame)
    return (st, render_setup(st), describe_setup(st),
            gr.update(maximum=max(0, meta["frames"] - 1), value=0))


def on_upload(file, st):
    return load_video(file.name if hasattr(file, "name") else file, st)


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


def clear_line(st):
    st["line"] = []
    return st, render_setup(st), describe_setup(st)


def clear_roi(st):
    st["roi"] = []
    return st, render_setup(st), describe_setup(st)


def undo_roi(st):
    st["roi"] = st["roi"][:-1]
    return st, render_setup(st), describe_setup(st)


def flip_line(st):
    if len(st["line"]) == 2:
        st["line"] = st["line"][::-1]
    return st, render_setup(st), describe_setup(st)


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


# ====================================================================== chạy
def build_cfg(st, key, custom, imgsz, conf, stride, start, duration, save_video, roi_blackout, **extra) -> RunConfig:
    if st["video"] is None:
        raise gr.Error("Chưa chọn video")
    spec = resolve_spec(key, custom)
    roi = st["roi"] if len(st["roi"]) >= 3 else None
    return RunConfig(weights=str(spec.path), conf=float(conf), model_key=spec.key, imgsz=int(imgsz),
                     stride=int(stride), start=float(start or 0), duration=float(duration or 0), roi=roi,
                     roi_blackout=bool(roi_blackout and roi), save_video=bool(save_video), ref_frame=st["frame_idx"],
                     **extra)


def out_dir(mode, video):
    return OUT_ROOT / f"{mode}_{Path(video).stem.replace(' ', '_')}_{datetime.now():%m%d_%H%M%S}"


def status_md(step, extra=""):
    return (f"Tiến độ **{step.progress * 100:.1f}%** · t = {step.t:.1f} s · xử lý **{step.fps:.1f} fps** "
            f"(x{step.speed:.2f} thời gian thực){extra}")


def run_detect(st, key, custom, imgsz, conf, stride, start, duration, save_video, roi_blackout,
               request: gr.Request):
    sid = request.session_hash
    STOP[sid] = False
    cfg = build_cfg(st, key, custom, imgsz, conf, stride, start, duration, save_video, roi_blackout)
    job = DetectJob(st["video"], cfg, out_dir("detect", st["video"]))
    last_ui = 0.0
    for step in job.run(should_stop=lambda: STOP.get(sid, False)):
        img = cv2.cvtColor(step.vis, cv2.COLOR_BGR2RGB)
        if step.done:
            yield (img, "✅ Xong. " + status_md(step), cur_table(job.rows[-1:] if job.rows else []),
                   detect_plot(job.rows), summary_table(job), [str(p) for p in step.outputs.values()])
            return
        now = time.time()
        if now - last_ui >= UI_EVERY_S:
            last_ui = now
            yield img, status_md(step), cur_table([step.frame_counts]), detect_plot(job.rows), summary_table(job), None
        else:
            yield img, status_md(step), cur_table([step.frame_counts]), gr.update(), gr.update(), None


def cur_table(rows):
    cols = ["frame", "t_sec", "person", "bicycle", "motorbike", "total"]
    df = pd.DataFrame(rows, columns=cols)
    return df.rename(columns={"t_sec": "t (s)", "person": CLASS_VI["person"], "bicycle": CLASS_VI["bicycle"],
                              "motorbike": CLASS_VI["motorbike"], "total": "Tổng"})


def detect_plot(rows):
    if not rows:
        return gr.update()
    df = pd.DataFrame(rows)
    if len(df) > 1500:                               # đủ để nhìn xu hướng, nhẹ cho trình duyệt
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
                              "frame_of_max": "Frame có max", "t_of_max": "t của max (s)"})


def run_count(st, key, custom, imgsz, conf, stride, start, duration, save_video, roi_blackout,
              k, confirm, margin, stabilize, request: gr.Request):
    if len(st["line"]) != 2:
        raise gr.Error("Chưa có vạch: click 2 điểm trên ảnh (chế độ 'Vạch đếm').")
    sid = request.session_hash
    STOP[sid] = False
    line = Line(tuple(st["line"][0]), tuple(st["line"][1])).to_dict()
    cfg = build_cfg(st, key, custom, imgsz, conf, stride, start, duration, save_video, roi_blackout,
                    line=line, k=int(k), confirm=int(confirm), margin=float(margin) if margin else None,
                    stabilize=bool(stabilize))
    job = CountJob(st["video"], cfg, out_dir("count", st["video"]))
    last_ui = 0.0
    for step in job.run(should_stop=lambda: STOP.get(sid, False)):
        img = cv2.cvtColor(step.vis, cv2.COLOR_BGR2RGB)
        extra = f" · track quay đầu: {job.counter.n_uturn_tracks()}"
        if job.stab:
            extra += f" · bù rung thất bại: {job.stab.n_fail}"
        if step.done:
            yield (img, "✅ Xong. " + status_md(step, extra), counts_table(job), events_table(job), count_plot(job, step.t),
                   [str(p) for p in step.outputs.values()])
            return
        now = time.time()
        if step.new_events or now - last_ui >= UI_EVERY_S:
            last_ui = now
            yield img, status_md(step, extra), counts_table(job), events_table(job), count_plot(job, step.t), None
        else:
            yield img, status_md(step, extra), gr.update(), gr.update(), gr.update(), None


def counts_table(job):
    rows = job.counter.table()
    df = pd.DataFrame(rows)[["name", "in", "out", "net"]]
    tot_v = df[df["name"].isin([GROUP_VI["bicycle"], GROUP_VI["motorbike"]])][["in", "out", "net"]].sum()
    tot_p = df[df["name"].isin([GROUP_VI["pedestrian"], GROUP_VI["rider"]])][["in", "out", "net"]].sum()
    df.loc[len(df)] = ["Tổng phương tiện", *tot_v.tolist()]
    df.loc[len(df)] = ["Tổng số người", *tot_p.tolist()]
    return df.rename(columns={"name": "Nhóm", "in": "VÀO", "out": "RA", "net": "RÒNG"})


def events_table(job, last=40):
    ev = sorted(job.counter.counted_events(), key=lambda e: e.t, reverse=True)[:last]
    return pd.DataFrame([{"t (s)": round(e.t, 1), "ID": e.tid, "Nhóm": GROUP_VI.get(e.group, e.group),
                          "Chiều": "VÀO" if e.direction == "in" else "RA", "Quay đầu": "có" if e.uturn else ""}
                         for e in ev], columns=["t (s)", "ID", "Nhóm", "Chiều", "Quay đầu"])


SERIES = [f"{GROUP_VI[g]} {d}" for g in GROUPS for d in ("VÀO", "RA")]
SERIES_COLORS = {f"{GROUP_VI[g]} {d}": c for g, (ci, co) in {
    "pedestrian": ("#2ca02c", "#98df8a"), "rider": ("#ff7f0e", "#ffbb78"),
    "bicycle": ("#1f77b4", "#aec7e8"), "motorbike": ("#9467bd", "#c5b0d5")}.items()
    for d, c in (("VÀO", ci), ("RA", co))}


def count_plot(job, t_now: float):
    """Số lượt cộng dồn theo thời gian, đủ 8 chuỗi (4 nhóm x 2 chiều) ở MỌI lần cập nhật.
    Lý do: biểu đồ phía trình duyệt chốt danh sách chuỗi / màu theo lần dữ liệu đầu tiên; gửi thiếu chuỗi thì
    chuỗi xuất hiện sau sẽ không được vẽ. Tên cột ASCII (tiêu đề tiếng Việt đặt ở LinePlot)."""
    acc = {s: 0 for s in SERIES}
    rows = [{"t": 0.0, "n": 0, "series": s} for s in SERIES]
    for e in sorted(job.counter.counted_events(), key=lambda e: e.t):
        s = f"{GROUP_VI[e.group]} {'VÀO' if e.direction == 'in' else 'RA'}"
        acc[s] += 1
        rows.append({"t": round(e.t, 2), "n": acc[s], "series": s})
    rows += [{"t": round(t_now, 2), "n": acc[s], "series": s} for s in SERIES]   # kéo đường tới thời điểm hiện tại
    return pd.DataFrame(rows)


def stop(request: gr.Request):
    STOP[request.session_hash] = True
    return "⏹ Đang dừng… (kết quả tới frame hiện tại vẫn được lưu)"


# ====================================================================== bố cục
INTRO = """# Đếm người & phương tiện bằng YOLO
**Bước 1** chọn model và video · **Bước 2** chọn frame tham chiếu, click để vẽ **vạch đếm** (2 điểm) và/hoặc **ROI**
(nhiều điểm, không bắt buộc) · **Bước 3** chạy ở tab *Detect theo frame* (mật độ) hoặc *Đếm qua vạch* (lưu lượng).
Dữ liệu: **D3** = cổng · **D7** = nhà giữ xe · **C8** = tầng hầm. Chạy trên CPU (~7 fps ở imgsz 960): dùng stride để nhanh hơn."""

COUNT_HELP = """**Luật đếm** (chi tiết: `docs/demo_guide.md`): điểm neo = tâm cạnh đáy box. Một lượt được tính khi điểm neo
đi hết qua **dải trễ** (vùng tô vàng ±m quanh vạch), ở phía mới ít nhất **c** frame, và đoạn di chuyển cắt **đoạn** vạch.
Chỉ đếm track đã sống **k** frame. Quay đầu = 1 VÀO + 1 RA (RÒNG 0). Người có điểm neo nằm trong box xe phần lớn thời gian
= *người trên xe*. **Mẹo đặt vạch:** chỗ dòng người/xe đi đều một hướng; tránh chỗ đứng chờ và chỗ rẽ
(nhiều "track quay đầu" = vạch đặt chưa tốt)."""


def build_ui():
    default = REG.default
    with gr.Blocks(title="Đếm người & phương tiện — YOLO", analytics_enabled=False) as demo:
        st = gr.State(empty_state())
        gr.Markdown(INTRO)
        with gr.Row():
            with gr.Column(scale=1):
                model = gr.Dropdown(model_choices(), value=default.key, label="Model")
                custom = gr.Textbox(label="Đường dẫn file .pt", visible=False)
            with gr.Column(scale=2):
                card = gr.Markdown(default.describe_md(REG.test_columns))
        with gr.Row():
            vid_local = gr.Dropdown(local_videos(), label="Video trên máy (thư mục video/)", scale=2)
            vid_up = gr.File(label="…hoặc tải video lên", file_types=["video"], scale=1)
        with gr.Accordion("Tham số chung", open=False):
            with gr.Row():
                imgsz = gr.Dropdown(["640", "960", "1280"], value=str(default.imgsz), label="imgsz",
                                    info="960 = đúng cỡ lúc train; 640 nhanh gấp đôi, kém với vật nhỏ")
                conf = gr.Slider(0.01, 0.95, value=default.conf, step=0.001, label="conf",
                                 info="Mặc định = ngưỡng F1 trên val của model")
                stride = gr.Slider(1, 10, value=2, step=1, label="stride (xử lý 1 frame mỗi n frame)",
                                   info="Gợi ý: fps hiệu dụng 10-15 (30 fps → 2, 60 fps → 4)")
            with gr.Row():
                start = gr.Number(0, label="Bắt đầu (giây)")
                duration = gr.Number(0, label="Độ dài (giây, 0 = tới hết)")
                save_video = gr.Checkbox(False, label="Lưu video kết quả (chậm hơn một chút)")
                roi_blackout = gr.Checkbox(False, label="Tô đen ngoài ROI trước khi detect (giống ảnh lúc train)")

        gr.Markdown("### Bước 2 · Frame tham chiếu, vạch đếm và ROI")
        with gr.Row():
            with gr.Column(scale=3):
                setup_img = gr.Image(label="Click lên ảnh để vẽ", interactive=False, format="jpeg")
                frame_sl = gr.Slider(0, 1, value=0, step=1, label="Frame tham chiếu (dùng để vẽ, và làm mốc bù rung)")
            with gr.Column(scale=1):
                draw_mode = gr.Radio(["Vạch đếm (2 điểm)", "ROI (nhiều điểm)"], value="Vạch đếm (2 điểm)",
                                     label="Đang vẽ")
                with gr.Row():
                    b_flip = gr.Button("⇄ Đảo chiều VÀO")
                    b_cline = gr.Button("Xóa vạch")
                with gr.Row():
                    b_undo = gr.Button("↶ Bỏ điểm ROI cuối")
                    b_croi = gr.Button("Xóa ROI")
                b_preset = gr.Button("Nạp ROI có sẵn (video đã đăng ký)")
                setup_info = gr.Markdown("Chưa chọn video.")

        with gr.Tabs():
            with gr.Tab("1 · Detect theo frame (mật độ)"):
                with gr.Row():
                    d_run = gr.Button("▶ Chạy detect", variant="primary")
                    d_stop = gr.Button("⏹ Dừng")
                d_status = gr.Markdown()
                with gr.Row():
                    d_img = gr.Image(label="Kết quả", interactive=False, format="jpeg", scale=3)
                    with gr.Column(scale=2):
                        d_cur = gr.Dataframe(label="Frame hiện tại", interactive=False)
                        d_sum = gr.Dataframe(label="Tóm tắt từ đầu", interactive=False)
                d_plot = gr.LinePlot(x="t", y="count", color="cls", title="Số box mỗi lớp theo thời gian",
                                     x_title="t (s)", y_title="số box", color_title="Lớp", height=280)
                d_files = gr.File(label="File kết quả", file_count="multiple")
            with gr.Tab("2 · Đếm qua vạch (lưu lượng)"):
                gr.Markdown(COUNT_HELP)
                with gr.Row():
                    k = gr.Slider(1, 30, value=5, step=1, label="k: số frame tối thiểu của track")
                    confirm = gr.Slider(1, 10, value=2, step=1, label="c: số frame xác nhận ở phía mới")
                    margin = gr.Number(0, label="m: nửa bề rộng dải trễ (px, 0 = 1% chiều cao)")
                    stabilize = gr.Checkbox(True, label="Bù rung camera (camera cầm tay / chân máy trôi)")
                with gr.Row():
                    c_run = gr.Button("▶ Chạy đếm", variant="primary")
                    c_stop = gr.Button("⏹ Dừng")
                c_status = gr.Markdown()
                with gr.Row():
                    c_img = gr.Image(label="Kết quả", interactive=False, format="jpeg", scale=3)
                    with gr.Column(scale=2):
                        c_counts = gr.Dataframe(label="Số lượt qua vạch", interactive=False)
                        c_events = gr.Dataframe(label="Nhật ký (mới nhất ở trên)", interactive=False, max_height=300)
                c_plot = gr.LinePlot(x="t", y="n", color="series", title="Số lượt cộng dồn theo thời gian",
                                     x_title="t (s)", y_title="số lượt", color_title="Nhóm, chiều",
                                     color_map=SERIES_COLORS, height=300)
                c_files = gr.File(label="File kết quả (events.csv, counts.csv, run_config.json, …)",
                                  file_count="multiple")

        # ---- sự kiện
        model.change(on_model, [model, custom], [custom, card, conf, imgsz])
        custom.blur(on_custom, custom, card)
        setup_out = [st, setup_img, setup_info]
        vid_local.change(load_video, [vid_local, st], setup_out + [frame_sl])
        vid_up.upload(on_upload, [vid_up, st], setup_out + [frame_sl])
        frame_sl.release(on_frame, [frame_sl, st], setup_out)
        setup_img.select(on_click, [st, draw_mode], setup_out)
        b_flip.click(flip_line, st, setup_out)
        b_cline.click(clear_line, st, setup_out)
        b_croi.click(clear_roi, st, setup_out)
        b_undo.click(undo_roi, st, setup_out)
        b_preset.click(load_preset_roi, st, setup_out)
        margin.change(on_margin, [margin, st], [st, setup_img])
        common = [st, model, custom, imgsz, conf, stride, start, duration, save_video, roi_blackout]
        d_run.click(run_detect, common, [d_img, d_status, d_cur, d_plot, d_sum, d_files])
        d_stop.click(stop, None, d_status)
        c_run.click(run_count, common + [k, confirm, margin, stabilize],
                    [c_img, c_status, c_counts, c_events, c_plot, c_files])
        c_stop.click(stop, None, c_status)
    return demo


if __name__ == "__main__":
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    build_ui().queue().launch(server_name="127.0.0.1", server_port=7860, share=False, inbrowser=False,
                              allowed_paths=[str(OUT_ROOT)])
