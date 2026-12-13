"""Benchmark tracker cho bài toán đếm lượt qua vạch: cùng MỘT bộ box phát hiện, đổi tracker, đếm bằng bộ đếm
của nhóm, so với số đếm tay (exports/handcount/, xem scripts/make_handcount_clips.py).

Vì sao chạy theo cách này:
- Muốn so tracker công bằng thì mọi tracker phải nhận đúng cùng box. Bước `detect` chạy exp06 MỘT lần (cùng
  cách giao diện chạy: bù rung, conf 0.1 đưa vào tracker, imgsz 960) và lưu box + homography vào cache.
- Bước `track` đưa cache qua từng tracker có sẵn trong ultralytics 8.4.220 (ByteTrack, BoT-SORT, OC-SORT,
  FastTrack, TrackTrack; tắt ReID), với cùng ngưỡng: track_high = new_track = conf của exp06 (0.467),
  track_low = 0.1, track_buffer = 60 — đúng như ByteTrack trong giao diện. Rồi đếm bằng LineCounter với cùng
  vạch, k, c, m. Khác biệt số đếm vì vậy chỉ đến từ tracker.
- Bước `report` ghép kết quả với file đếm tay -> docs/tracker_bench.md.

Kiểm tra tái lập: ByteTrack trên v12 phải cho lại số ở Bảng 4.25 của báo cáo (vạch trong sân, m 11, c 2:
xe máy VÀO/RA = 1/28, người trên xe 2/32) nếu cùng thiết bị suy luận.

Ví dụ:
  python -X utf8 scripts/tracker_bench.py --clip v12 --stage detect
  python -X utf8 scripts/tracker_bench.py --clip v12 --stage track
  python -X utf8 scripts/tracker_bench.py --stage report --gt "exports/handcount/handcount_*.csv"
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import pickle
import time
from pathlib import Path

import numpy as np
import yaml

import _bootstrap  # noqa: F401

from gatecount.analyzer import (TRACK_CONF, CountJob, DetArray, RunConfig, count_frames, in_polygon, iter_frame_range,
                                tracker_args)
from gatecount.counting import CLASSES, GROUP_VI, GROUPS, IN, OUT, Line, Obs, anchor_of, transform_pt
from gatecount.devices import resolve_device
from gatecount.models import load_registry
from gatecount.presets import load_presets
from make_handcount_clips import PRESETS as CLIPS

REPO = Path(__file__).resolve().parents[1]
WORK = REPO / "work" / "tracker_bench"
TRACKERS = ["bytetrack", "botsort", "ocsort", "fasttrack", "tracktrack"]
TRACKER_VI = {"bytetrack": "ByteTrack", "botsort": "BoT-SORT (GMC)", "ocsort": "OC-SORT", "fasttrack": "FastTrack",
              "tracktrack": "TrackTrack"}
TRACK_BUFFER = 60

# Tham số đếm của từng đoạn. v12: đúng cấu hình Bảng 4.25 (stride 2, k 5, c 2, m 11, không ROI).
# v1: theo vạch gợi ý (configs/count_presets.yaml: k 1.5 s, c 0.3 s, m 5.4, ROI gợi ý) ở stride 3 = 10 fps.
BENCH = {"v12": dict(stride=2, k=5, confirm=2, roi=False), "v1": dict(stride=3, k=15, confirm=3, roi=True)}
# v1: đầu P1 của vạch gợi ý nằm sát góc tường nhà bảo vệ, đúng chỗ xe vào cổng rồi rẽ trái men tường. Người đếm
# không chắc các xe cắt sát đầu mút là "trong" hay "ngoài" vạch, máy thì đếm. Nối P1 thêm 10% chiều dài vạch vào
# chân tường để không còn khe đi vòng; vạch chỉ dùng cho benchmark (count_presets.yaml giữ nguyên).
LINE_OVERRIDE = {"v1": (620.8, 243.6, 1323.3, 556.9)}

# đếm tay -> nhóm của bộ đếm
GT_CLASS = {"xe_may": "motorbike", "xe_dap": "bicycle", "nguoi_di_bo": "pedestrian"}
GT_DIR = {"VAO": IN, "VÀO": IN, "RA": OUT}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", choices=sorted(BENCH))
    ap.add_argument("--stage", choices=["detect", "track", "report", "all"], default="all")
    ap.add_argument("--trackers", nargs="+", default=TRACKERS, choices=TRACKERS)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "openvino", "cpu"])
    ap.add_argument("--max-frames", type=int, default=0, help="chỉ để chạy thử nhanh")
    ap.add_argument("--gt", default=str(REPO / "exports" / "handcount" / "handcount_*.csv"),
                    help="glob các file CSV đếm tay")
    ap.add_argument("--out-md", type=Path, default=REPO / "docs" / "tracker_bench.md")
    return ap.parse_args(argv)


# ====================================================================== cấu hình
def clip_config(clip: str, device: str) -> tuple[Path, RunConfig]:
    c, b = CLIPS[clip], BENCH[clip]
    video = REPO / c["video"]
    spec = load_registry().get("exp06")
    cfg = RunConfig(**spec.run_fields(), conf=spec.conf, imgsz=spec.imgsz)
    cfg.start, cfg.duration, cfg.stride = c["start"], c["duration"], b["stride"]
    cfg.line = Line(tuple(c["line"][:2]), tuple(c["line"][2:])).to_dict()
    cfg.ref_frame, cfg.margin, cfg.k, cfg.confirm = c["ref_frame"], c["margin"], b["k"], b["confirm"]
    cfg.stabilize, cfg.track_buffer = True, TRACK_BUFFER
    if b["roi"]:
        p = load_presets().get(video.name)
        cfg.roi = p.roi if p else None
    dev = resolve_device(device)
    cfg.backend, cfg.device = dev.backend, dev.device
    return video, cfg


# ====================================================================== bước 1: detect
def stage_detect(clip: str, device: str, max_frames: int = 0) -> Path:
    """Chạy exp06 một lần, lưu box thô (trước tracker) và H của mọi frame xử lý."""
    video, cfg = clip_config(clip, device)
    out = WORK / clip
    job = CountJob(video, cfg, out / "job")         # dùng lại đúng model, bù rung, ROI blackout của giao diện
    frames, t_det = [], []
    for fi, t, img in iter_frame_range(video, job.f0, job.f_end, cfg.stride):
        H = job.stab(img) if job.stab else None
        H_inv = np.linalg.inv(H) if H is not None else None
        ts = time.perf_counter()
        r = job._infer(job._input(img, H_inv), TRACK_CONF)
        t_det.append(time.perf_counter() - ts)
        d = DetArray.from_boxes(r.boxes)
        frames.append({"fi": fi, "t": t, "xyxy": d.xyxy, "conf": d.conf, "cls": d.cls, "H": H})
        if max_frames and len(frames) >= max_frames:
            break
    cache = {"clip": clip, "video": str(video), "cfg": cfg.__dict__, "names": dict(job.model.names),
             "frames": frames, "det_ms": 1000 * float(np.mean(t_det)), "size": (job.meta["w"], job.meta["h"])}
    out.mkdir(parents=True, exist_ok=True)
    p = out / "dets.pkl"
    with open(p, "wb") as f:
        pickle.dump(cache, f)
    print(f"[{clip}] {len(frames)} frame, detect {cache['det_ms']:.1f} ms/frame ({cfg.backend}) -> {p}")
    return p


# ====================================================================== bước 2: track + đếm
def make_tracker(name: str, conf: float):
    """Tracker của ultralytics với ngưỡng chung. ByteTrack lấy đúng file cấu hình của nhóm (giống giao diện)."""
    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.utils import IterableSimpleNamespace
    if name == "bytetrack":
        args = tracker_args(conf, TRACK_BUFFER)
    else:
        import ultralytics
        p = Path(ultralytics.__file__).parent / "cfg" / "trackers" / f"{name}.yaml"
        args = yaml.safe_load(p.read_text(encoding="utf-8"))
        args.update(track_high_thresh=float(conf), new_track_thresh=float(conf),
                    track_low_thresh=min(0.1, float(conf)), track_buffer=TRACK_BUFFER)
        if "with_reid" in args:
            args["with_reid"] = False
    return TRACKER_MAP[name](IterableSimpleNamespace(**args)), args


def needs_image(args: dict) -> bool:
    return str(args.get("gmc_method", "none")).lower() not in ("none", "")


def run_tracker(cache: dict, name: str) -> dict:
    cfg = RunConfig(**{k: v for k, v in cache["cfg"].items() if k in RunConfig.__dataclass_fields__})
    names = {int(k): v for k, v in cache["names"].items()}
    tracker, args = make_tracker(name, cfg.conf)
    roi = None if not cfg.roi else np.asarray(cfg.roi, np.float64)
    w, h = cache["size"]
    imgs = None
    if needs_image(args):                            # GMC cần ảnh: giải mã lại đúng các frame đã xử lý
        fis = [f["fi"] for f in cache["frames"]]
        imgs = iter_frame_range(cache["video"], fis[0], fis[-1] + 1, cfg.stride)
    blank = np.zeros((h, w, 3), np.uint8)
    frames, t_trk, tids_len = [], [], {}
    for f in cache["frames"]:
        img = blank
        if imgs is not None:
            fi, _, img = next(imgs)
            assert fi == f["fi"], "lệch frame giữa cache và video"
        ts = time.perf_counter()
        tracks = tracker.update(DetArray(f["xyxy"], f["conf"], f["cls"]), img)
        t_trk.append(time.perf_counter() - ts)
        tracks = np.asarray(tracks, np.float64).reshape(-1, 8)
        tracks[:, [0, 2]] = tracks[:, [0, 2]].clip(0, w)
        tracks[:, [1, 3]] = tracks[:, [1, 3]].clip(0, h)
        obs = []
        for x1, y1, x2, y2, tid, cf, ci, _ in tracks:     # giống CountJob._process + _obs
            cname = names.get(int(ci))
            if cname not in CLASSES:
                continue
            xyxy = (float(x1), float(y1), float(x2), float(y2))
            if in_polygon(transform_pt(anchor_of(xyxy), f["H"]), roi):
                obs.append(Obs(int(tid), cname, float(cf), xyxy))
                tids_len[int(tid)] = tids_len.get(int(tid), 0) + 1
        frames.append((f["fi"], f["t"], obs, f["H"]))
    line = Line.from_dict(cfg.line)
    c = count_frames(frames, line, cfg.margin, k=cfg.k, confirm=cfg.confirm, lost_after=TRACK_BUFFER + 1)
    lens = np.array(list(tids_len.values()) or [0])
    return {"tracker": name, "counts": c.counts, "uturn_tracks": c.n_uturn_tracks(),
            "n_events": len(c.counted_events()), "n_tracks": int(len(tids_len)),
            "short_tracks_pct": float(100 * np.mean(lens < cfg.k)), "median_track_len": float(np.median(lens)),
            "track_ms": 1000 * float(np.mean(t_trk)), "gmc": needs_image(args),
            "args": {k: args[k] for k in ("track_high_thresh", "track_low_thresh", "new_track_thresh",
                                          "track_buffer", "match_thresh") if k in args}}


def stage_track(clip: str, trackers: list[str]) -> Path:
    with open(WORK / clip / "dets.pkl", "rb") as f:
        cache = pickle.load(f)
    if clip in LINE_OVERRIDE:
        x1, y1, x2, y2 = LINE_OVERRIDE[clip]
        cache["cfg"]["line"] = Line((x1, y1), (x2, y2)).to_dict()
    res = {"clip": clip, "det_ms": cache["det_ms"], "n_frames": len(cache["frames"]), "results": [],
           "line": cache["cfg"]["line"]}
    for name in trackers:
        try:
            r = run_tracker(cache, name)
        except Exception as e:  # noqa: BLE001 — một tracker lỗi không làm hỏng cả benchmark
            r = {"tracker": name, "error": f"{type(e).__name__}: {e}"}
        res["results"].append(r)
        if "error" in r:
            print(f"[{clip}] {name}: LỖI {r['error']}")
        else:
            m = r["counts"]["motorbike"]
            print(f"[{clip}] {name:<10} xe máy VÀO/RA {m[IN]}/{m[OUT]}  đi bộ {r['counts']['pedestrian'][IN]}/"
                  f"{r['counts']['pedestrian'][OUT]}  quay đầu {r['uturn_tracks']}  track {r['n_tracks']}"
                  f"  ngắn {r['short_tracks_pct']:.0f}%  {r['track_ms']:.1f} ms")
    p = WORK / clip / "results.json"
    p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


# ====================================================================== bước 3: báo cáo
def load_gt(pattern: str) -> dict:
    """{clip: {người đếm: {(nhóm, chiều): số}}} từ các file CSV đếm tay."""
    gt: dict = {}
    for p in sorted(glob.glob(pattern)):
        if Path(p).name == "handcount_template.csv":
            continue
        with open(p, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                clip = (row.get("video") or "").strip()
                g = GT_CLASS.get((row.get("lop") or "").strip())
                d = GT_DIR.get((row.get("chieu") or "").strip().upper())
                who = (row.get("nguoi_dem") or Path(p).stem).strip()
                if not clip or g is None or d is None:
                    continue
                cnt = gt.setdefault(clip, {}).setdefault(who, {})
                cnt[(g, d)] = cnt.get((g, d), 0) + 1
    return gt


def wape(pred: dict, gt: dict, groups=("motorbike", "pedestrian", "bicycle")) -> tuple[float, int, int]:
    """Sai số đếm = Σ|máy − tay| / Σ tay trên các ô (nhóm × chiều)."""
    err = tot = 0
    for g in groups:
        for d in (IN, OUT):
            y, yh = gt.get((g, d), 0), pred[g][d]
            err += abs(yh - y)
            tot += y
    return (err / tot if tot else float("nan")), err, tot


def stage_report(gt_pattern: str, out_md: Path) -> None:
    gt_all = load_gt(gt_pattern)
    lines = ["# Benchmark tracker trên cùng bộ box phát hiện (exp06)", "",
             "Sinh bởi `scripts/tracker_bench.py`. Mọi tracker nhận đúng cùng box (cache một lần chạy exp06),"
             " cùng ngưỡng (track_high = new_track = 0,467; track_low = 0,1; track_buffer = 60; ReID tắt),"
             " đếm bằng cùng bộ đếm và cùng vạch. Đếm tay theo `exports/handcount/HUONG_DAN_DEM_TAY.md`.", ""]
    for clip in BENCH:
        p = WORK / clip / "results.json"
        if not p.is_file():
            continue
        res = json.loads(p.read_text(encoding="utf-8"))
        gts = gt_all.get(clip, {})
        gt_mean = None
        if gts:   # nhiều người đếm -> lấy trung bình làm ground truth, ghi độ lệch giữa người đếm
            keys = {k for c in gts.values() for k in c}
            gt_mean = {k: float(np.mean([c.get(k, 0) for c in gts.values()])) for k in keys}
        lines += [f"## {CLIPS[clip]['note']}", "",
                  f"{res['n_frames']} frame xử lý; detect {res['det_ms']:.1f} ms/frame.", ""]
        if gts:
            lines.append("Đếm tay (VÀO / RA): " + "; ".join(
                f"{who}: xe máy {c.get(('motorbike', IN), 0)}/{c.get(('motorbike', OUT), 0)}, đi bộ "
                f"{c.get(('pedestrian', IN), 0)}/{c.get(('pedestrian', OUT), 0)}, xe đạp "
                f"{c.get(('bicycle', IN), 0)}/{c.get(('bicycle', OUT), 0)}" for who, c in gts.items()))
            if len(gts) > 1:
                a, b = list(gts.values())[:2]
                pa = {g: {IN: a.get((g, IN), 0), OUT: a.get((g, OUT), 0)} for g in GROUPS}
                lines.append(f"Độ lệch giữa hai người đếm (sai số của người 1 so với người 2): {wape(pa, b)[0]:.1%}.")
            lines.append("")
        head = "| Tracker | Xe máy VÀO/RA | Đi bộ VÀO/RA | Xe đạp VÀO/RA | Sai số đếm | Track quay đầu | Số track | Track ngắn | ms/frame |"
        lines += [head, "|---|---|---|---|---|---|---|---|---|"]
        for r in res["results"]:
            if "error" in r:
                lines.append(f"| {TRACKER_VI[r['tracker']]} | lỗi: {r['error'][:60]} | | | | | | | |")
                continue
            ct = r["counts"]
            e = f"{wape(ct, gt_mean)[0]:.1%} ({wape(ct, gt_mean)[1]:.0f}/{wape(ct, gt_mean)[2]:.0f})" if gt_mean else "chưa có GT"
            lines.append(f"| {TRACKER_VI[r['tracker']]} | {ct['motorbike'][IN]}/{ct['motorbike'][OUT]} | "
                         f"{ct['pedestrian'][IN]}/{ct['pedestrian'][OUT]} | {ct['bicycle'][IN]}/{ct['bicycle'][OUT]} | "
                         f"{e} | {r['uturn_tracks']} | {r['n_tracks']} | {r['short_tracks_pct']:.0f}% | {r['track_ms']:.1f} |")
        if gt_mean:
            lines.append(f"| **Đếm tay** | {gt_mean.get(('motorbike', IN), 0):g}/{gt_mean.get(('motorbike', OUT), 0):g} | "
                         f"{gt_mean.get(('pedestrian', IN), 0):g}/{gt_mean.get(('pedestrian', OUT), 0):g} | "
                         f"{gt_mean.get(('bicycle', IN), 0):g}/{gt_mean.get(('bicycle', OUT), 0):g} | | | | | |")
        lines.append("")
    lines += ["Ghi chú:", "- Sai số đếm = Σ|máy − tay| / Σ tay trên các ô (xe máy, đi bộ, xe đạp) × (VÀO, RA)."
              " Người trên xe không đếm tay riêng nên không tính.",
              "- Track ngắn: track sống ít hơn k bước (không bao giờ được đếm). ms/frame: chỉ phần cập nhật tracker"
              " (GMC của BoT-SORT/TrackTrack tính trong đó).",
              "- TrackTrack chạy không có `dets_del` (box bị NMS loại) vì cache chỉ giữ box sau NMS.",
              "- Ground truth v12: một người đếm tay (Toan) trên vạch \"trong sân\".",
              "- Ground truth v1: đếm tay (Toan) cộng 26 lượt ở đầu P1 (sát tường nhà bảo vệ, 25 xe máy + 1 xe đạp VÀO)"
              " được rà bằng cặp ảnh trước/sau qua vạch, ghi riêng ở handcount_v1_Toan_rasoat.csv. Người đếm đã bỏ"
              " các xe cắt sát đầu mút vì không chắc trong hay ngoài vạch; vạch benchmark được nối P1 vào chân tường"
              " (LINE_OVERRIDE) nên không còn khe đi vòng. Chỉ rà các lượt mà ít nhất một tracker đếm, nên lượt mà"
              " mọi tracker cùng bỏ sót ở đoạn này không được tìm: sai số v1 có thể lạc quan. Người đi bộ giữ nguyên"
              " số đếm tay (không bổ sung).",
              "- Mẫu nhỏ (50 và 57 lượt): chênh 2–4 lượt giữa các tracker chưa phải khác biệt chắc chắn.",
              "- Tái lập Bảng 4.25 của báo cáo (v12, vạch trong sân, m 11, c 2, ByteTrack): xe máy RA 28 khớp; VÀO 3"
              " (báo cáo: 1) và 3 track quay đầu (báo cáo: 1). Lần chạy gốc không lưu run_config, tọa độ vạch ở đây"
              " là (1050, 330)–(1150, 1000) lấy theo docs/demo_guide.md nên có thể lệch vài pixel; bù rung tính lại"
              " H mỗi 10 frame xử lý.", ""]
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"-> {out_md}")


def main(argv=None):
    a = parse_args(argv)
    if a.stage in ("detect", "track", "all") and not a.clip:
        raise SystemExit("[LỖI] Cần --clip cho bước detect/track")
    if a.stage in ("detect", "all"):
        stage_detect(a.clip, a.device, a.max_frames)
    if a.stage in ("track", "all"):
        stage_track(a.clip, a.trackers)
    if a.stage in ("report", "all"):
        stage_report(a.gt, a.out_md)


if __name__ == "__main__":
    main()
