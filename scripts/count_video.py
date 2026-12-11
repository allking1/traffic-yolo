"""Đếm lượt qua vạch (hoặc thống kê box theo frame) trên một video, không cần giao diện.

Dùng đúng code của giao diện (src/gatecount/analyzer.py), nên cùng tham số thì ra cùng con số.

Ví dụ:
  # đếm qua vạch, model mặc định (exp06), vạch từ (300, 700) đến (1300, 700), 30 giây đầu, bù rung
  python -X utf8 scripts/count_video.py --video "video/video 12.mp4" --line 300 700 1300 700 \
      --duration 30 --stride 2 --stabilize --out work/demo/v12_test

  # chạy lại y hệt một lần chạy trên giao diện (file run_config.json mà giao diện xuất ra)
  python -X utf8 scripts/count_video.py --video "video/video 12.mp4" --config work/demo/.../run_config.json --out ...

  # đếm lại offline từ tracks.csv (không chạy model) với vạch / k khác -> dùng để tinh chỉnh ở bước I
  python -X utf8 scripts/count_video.py --from-tracks work/demo/v12_test --line 300 720 1300 720 --k 8

  # chức năng 1: số box mỗi lớp từng frame
  python -X utf8 scripts/count_video.py --mode detect --video "video/video 12.mp4" --duration 20 --out ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from gatecount.analyzer import CountJob, DetectJob, RunConfig, preset_roi, read_frame, recount_from_tracks, video_meta
from gatecount.counting import Line
from gatecount.devices import resolve_device
from gatecount.models import ModelSpec, load_registry


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["count", "detect"], default="count")
    ap.add_argument("--video", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--config", type=Path, help="run_config.json (giao diện xuất ra); tham số khác ghi đè lên")
    ap.add_argument("--model", help="key trong configs/models.yaml (mặc định: model default)")
    ap.add_argument("--weights", help="file .pt ngoài danh sách (thay cho --model)")
    ap.add_argument("--conf", type=float, help="mặc định: conf gợi ý của model")
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--iou", type=float)
    ap.add_argument("--stride", type=int)
    ap.add_argument("--start", type=float)
    ap.add_argument("--duration", type=float)
    ap.add_argument("--line", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"),
                    help="vạch, tọa độ pixel gốc của frame tham chiếu. Phía VÀO = bên PHẢI khi nhìn theo hướng P1 -> P2"
                         " trên màn hình (kiểm tra bằng mũi tên trên video output); --flip để đảo")
    ap.add_argument("--flip", action="store_true", help="đảo chiều VÀO / RA")
    ap.add_argument("--ref-frame", type=int, help="frame tham chiếu (vẽ vạch, bù rung)")
    ap.add_argument("--roi-preset", action="store_true", help="dùng ROI đã khai báo cho video này (configs/videos.yaml)")
    ap.add_argument("--roi-blackout", action="store_true", help="tô đen ngoài ROI trước khi detect")
    ap.add_argument("--k", type=int)
    ap.add_argument("--confirm", type=int)
    ap.add_argument("--margin", type=float, help="nửa bề rộng dải trễ (px), mặc định 1%% chiều cao")
    ap.add_argument("--stabilize", action="store_true", help="bù rung camera")
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--from-tracks", type=Path, help="thư mục output cũ có tracks.csv: đếm lại, không chạy model")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "openvino", "cpu"],
                    help="thiết bị: auto = tốt nhất trên máy (GPU NVIDIA > Apple > Intel OpenVINO > CPU)")
    ap.add_argument("--realtime", action="store_true", help="không chạy nhanh hơn thời gian thực")
    return ap.parse_args(argv)


def build_config(a) -> RunConfig:
    reg = load_registry()
    if a.config:
        cfg = RunConfig.from_json(a.config)
    else:
        spec = ModelSpec.custom(a.weights) if a.weights else (reg.get(a.model) if a.model else reg.default)
        cfg = RunConfig(weights=str(spec.path), conf=spec.conf, model_key=spec.key, imgsz=spec.imgsz)
    if a.model and a.config:
        spec = reg.get(a.model)
        cfg.weights, cfg.model_key = str(spec.path), spec.key
    for k in ("conf", "imgsz", "iou", "stride", "start", "duration", "ref_frame", "k", "confirm", "margin"):
        v = getattr(a, k)
        if v is not None:
            setattr(cfg, k, v)
    if a.line:
        cfg.line = Line((a.line[0], a.line[1]), (a.line[2], a.line[3])).to_dict()
    if a.flip and cfg.line:
        cfg.line = Line.from_dict(cfg.line).flipped().to_dict()
    dev = resolve_device(a.device)
    cfg.backend, cfg.device = dev.backend, dev.device
    cfg.realtime = a.realtime
    cfg.stabilize = cfg.stabilize or a.stabilize
    cfg.save_video = cfg.save_video or a.save_video
    cfg.roi_blackout = cfg.roi_blackout or a.roi_blackout
    if a.roi_preset:
        cfg.roi = preset_roi(a.video, read_frame(a.video, cfg.ref_frame))
        if cfg.roi is None:
            raise SystemExit(f"[LỖI] Video {a.video.name} chưa khai báo ROI trong configs/videos.yaml")
    return cfg


def print_table(rows):
    print(f"{'Nhóm':<16}{'VÀO':>6}{'RA':>6}{'RÒNG':>7}")
    for r in rows:
        print(f"{r['name']:<16}{r['in']:>6}{r['out']:>6}{r['net']:>7}")


def main(argv=None):
    a = parse_args(argv)
    if a.from_tracks:
        d = a.from_tracks
        old = RunConfig.from_json(d / "run_config.json") if (d / "run_config.json").is_file() else None
        line = (Line((a.line[0], a.line[1]), (a.line[2], a.line[3])) if a.line
                else Line.from_dict(old.line) if old and old.line else None)
        if line is None:
            raise SystemExit("[LỖI] Cần --line (hoặc run_config.json có vạch) để đếm lại")
        if a.flip:
            line = line.flipped()
        margin = a.margin if a.margin is not None else (old.margin if old and old.margin is not None else None)
        if margin is None:
            margin = 0.01 * (video_meta(a.video)["h"] if a.video else 1080)
        k = a.k or (old.k if old else 5)
        confirm = a.confirm or (old.confirm if old else 2)
        c = recount_from_tracks(d / "tracks.csv", line, margin, k=k, confirm=confirm,
                                lost_after=(old.track_buffer if old else 60) + 1,
                                roi=old.roi if old else None, homography_csv=d / "homography.csv",
                                stride_frames=old.stride if old else None)
        print(f"Đếm lại từ {d / 'tracks.csv'}: vạch {line.to_dict()}, margin {margin:.1f}, k {k}, confirm {confirm}")
        print_table(c.table())
        print(f"Số track quay đầu: {c.n_uturn_tracks()}")
        return
    if not a.video or not a.out:
        raise SystemExit("[LỖI] Cần --video và --out")
    if not a.video.is_file():
        raise SystemExit(f"[LỖI] Không thấy video: {a.video}")
    cfg = build_config(a)
    if a.mode == "count" and not cfg.line:
        raise SystemExit("[LỖI] Chế độ count cần --line X1 Y1 X2 Y2 (hoặc --config có vạch)")
    job = (CountJob if a.mode == "count" else DetectJob)(a.video, cfg, a.out)
    print(f"Video {a.video.name} {job.meta['w']}x{job.meta['h']} @ {job.meta['fps']:.2f} fps | model {cfg.model_key or cfg.weights}"
          f" | conf {cfg.conf} imgsz {cfg.imgsz} stride {cfg.stride} | thiết bị {resolve_device(a.device).label}")
    step = None
    for step in job.run():
        if not step.done and step.n_done % 50 == 0:
            print(f"  {step.progress * 100:5.1f}%  t={step.t:6.1f}s  {step.fps:.1f} fps xử lý (x{step.speed:.2f} thời gian thực)")
    print("Thời gian trung bình mỗi frame (ms):", step.timings, f"| {step.fps:.1f} fps xử lý (x{step.speed:.2f} thời gian thực)")
    if a.mode == "count":
        print_table(job.counter.table())
        print(f"Số track quay đầu: {job.counter.n_uturn_tracks()}"
              + (f" | bù rung thất bại {job.stab.n_fail} frame" if job.stab else ""))
    else:
        for r in job.summary():
            print(r)
    print("Output:", json.dumps({k: str(v) for k, v in step.outputs.items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
