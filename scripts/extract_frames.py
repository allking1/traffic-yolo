"""Trích frame cổng trường để gán nhãn (bước A trong PLAN.md).

Ý tưởng: không lấy frame đều đặn, mà chọn frame "đáng gán nhãn".
  1. Lấy ứng viên: 1 frame mỗi --step giây.
  2. Với mỗi ứng viên, tính một ảnh thu nhỏ xám (chỉ trong ROI) để so sánh nhanh.
  3. Ước lượng ĐỘ ĐÔNG mà không cần model: ảnh nền = trung vị (median) của các ứng viên trong cửa sổ
     ±--bg-window giây. Camera cố định nên median gần như là mặt đường trống; dùng cửa sổ trượt thay vì
     cả video vì ánh sáng đổi dần (đã gặp ở video 4). "activity" = tỉ lệ pixel trong ROI khác nền
     rõ rệt, tức là phần ROI đang bị người/xe che. Đây là thước đo thô: nếu một chỗ bị xe chiếm hơn nửa
     thời gian (hàng xe đứng chờ) thì median coi chỗ đó là nền, và activity bị đánh giá thấp.
  4. Chọn frame theo 2 đợt:
     - Đợt "dense" (--dense-frac, mặc định 70% quota): duyệt từ frame đông nhất xuống. Bỏ frame quá gần
       (về thời gian: < --min-gap giây; về nội dung: khác biệt trung bình < --min-diff) so với frame đã chọn.
       Lý do: cảnh đông, che khuất là chỗ model yếu nhất (xem docs/exp01_analysis.md), nên cần nhiều nhãn ở đó.
     - Đợt "uniform" (phần còn lại): rải đều theo thời gian. Lý do: vẫn cần cảnh thưa để tập val/test
       phản ánh đúng phân phối thật, và để model không quen với việc lúc nào cũng có xe.
  5. Quota mỗi video tỉ lệ với độ dài video (có thể nhân hệ số bằng --weight).

Đây cũng là câu trả lời cho câu hỏi của cô "có chọn khung hình quan trọng không" (PLAN.md mục 7).

Bù chuyển động camera (mặc định bật, tắt bằng --no-stabilize): camera bị trôi trong lúc quay (PLAN.md mục 4a),
nên mỗi ứng viên được đăng ký về frame tham chiếu của setup (src/gatecount/stabilize.py). Kết quả dùng để:
  - dời ROI theo camera trước khi tô đen;
  - căn thumbnail về cùng hệ tọa độ, để độ đông và độ khác biệt không bị camera trôi làm nhiễu.
Ứng viên khớp thất bại thì mượn H của ứng viên gần nhất về thời gian (cột reg_status = borrowed trong manifest).
Kiểm tra bằng mắt và số liệu: scripts/check_roi.py.

Output (--out, mặc định work/gate_frames):
  images/       frame đã tô đen ngoài ROI: đây là bản upload lên Roboflow để gán nhãn
  images_raw/   frame gốc chưa tô (để dùng lại nếu sau này đổi ROI)
  previews/     ảnh lưới các frame đã chọn của từng video, để duyệt nhanh bằng mắt
  manifest.csv  file, video, frame, giây, giờ thực tế, activity, lý do chọn
  summary.json  tham số và thống kê
  gate_frames_v1.zip (cạnh thư mục --out): images/ + manifest.csv + summary.json

Ví dụ:
  python -X utf8 scripts/extract_frames.py                    # 4 video, 300 frame
  python -X utf8 scripts/extract_frames.py --to-drive         # và chép zip lên Drive datasets/
  python -X utf8 scripts/extract_frames.py --videos "video 1.mp4" --total 10 --max-seconds 20 --out work/tmp_frames

Theo tập (train/val/test khai báo ở configs/videos.yaml, trường split): --split chỉ lấy các video/khối thời gian
thuộc tập đó, phần còn lại (kể cả vùng đệm) không đọc. --quota đặt số frame cụ thể cho từng video.
  python -X utf8 scripts/extract_frames.py --split test --quota v9=70 v6=50 --dense-frac 0 --min-gap 4 \
      --out work/gate_frames_1207/test --zip-name gate_frames_1207_test.zip
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import time
import zipfile
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from gatecount.paths import get_paths
from gatecount.roi import make_stabilizer, roi_for_video
from gatecount.videos import SPLITS, load_registry, video_entry

THUMB_W, THUMB_H = 192, 108   # ảnh thu nhỏ để so sánh: đủ thấy người/xe, đủ nhỏ để chạy nhanh
DIFF_PIXEL_THR = 25           # pixel khác nền hơn mức này (thang 0-255) thì coi là "có vật"
JPEG_QUALITY = 95


# ---------------------------------------------------------------- hàm thuần (có unit test)

def frame_name(vid: str, frame: int, t_sec: float) -> str:
    """Tên file chứa nhãn thời gian, ví dụ v3_f005400_t090.0s.jpg."""
    return f"{vid}_f{frame:06d}_t{t_sec:05.1f}s.jpg"


def allocate_quota(durations: dict[str, float], total: int, weights: dict[str, float] | None = None) -> dict[str, int]:
    """Chia `total` frame cho các video theo tỉ lệ độ dài x hệ số (phương pháp phần dư lớn nhất,
    để tổng đúng bằng total)."""
    weights = weights or {}
    score = {k: d * weights.get(k, 1.0) for k, d in durations.items()}
    s = sum(score.values())
    if s <= 0:
        raise ValueError("Tổng độ dài video bằng 0")
    raw = {k: total * v / s for k, v in score.items()}
    out = {k: int(math.floor(v)) for k, v in raw.items()}
    rest = total - sum(out.values())
    for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[:rest]:
        out[k] += 1
    return out


def resolve_quota(durations: dict[str, float], total: int, weights: dict[str, float] | None = None,
                  explicit: list[str] | None = None) -> dict[str, int]:
    """Quota mỗi video: video ghi trong `explicit` ("v9=70") lấy đúng số đó; các video còn lại chia
    (total - tổng số đã ghi) theo độ dài x hệ số. Ghi đủ mọi video thì --total bị bỏ qua."""
    fixed = {}
    for kv in explicit or []:
        k, _, v = kv.partition("=")
        if k not in durations:
            raise SystemExit(f"[LỖI] --quota {kv}: không có video id '{k}' trong lần chạy này ({', '.join(durations)})")
        fixed[k] = int(v)
    rest = {k: d for k, d in durations.items() if k not in fixed}
    if not rest:
        return fixed
    left = total - sum(fixed.values())
    if left < len(rest):
        raise SystemExit(f"[LỖI] --total {total} không đủ cho các video chưa ghi quota ({', '.join(rest)})")
    return {**fixed, **allocate_quota(rest, left, weights)}


def thumb_diff(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """Khác biệt trung bình tuyệt đối giữa 2 ảnh thu nhỏ, chỉ tính trong ROI (thang 0-255)."""
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32))[mask].mean())


def activity_scores(thumbs: np.ndarray, mask: np.ndarray, times: np.ndarray | None = None,
                    window: float = 0.0, pixel_thr: int = DIFF_PIXEL_THR) -> np.ndarray:
    """thumbs: (N, H, W) uint8. Trả về activity mỗi frame trong [0, 1].

    window <= 0: một ảnh nền duy nhất = median toàn video.
    window > 0 : nền TRƯỢT = median các ứng viên trong khoảng ±window giây quanh frame đó. Lý do: ánh sáng
                 đổi dần trong video (mây, máy tự chỉnh phơi sáng) làm cả khung "khác nền" dù không có xe;
                 nền trượt theo kịp thay đổi chậm đó, còn người/xe di chuyển nhanh vẫn bị phát hiện.
    """
    t16 = thumbs.astype(np.int16)
    if window <= 0 or times is None:
        bg = np.median(thumbs, axis=0).astype(np.int16)
        return (np.abs(t16 - bg) > pixel_thr)[:, mask].mean(axis=1)
    out = np.empty(len(thumbs))
    for i, t in enumerate(times):
        near = np.abs(times - t) <= window
        bg = np.median(thumbs[near], axis=0).astype(np.int16)
        out[i] = (np.abs(t16[i] - bg) > pixel_thr)[mask].mean()
    return out


def select_frames(times: np.ndarray, activity: np.ndarray, thumbs: np.ndarray, mask: np.ndarray,
                  quota: int, dense_frac: float = 0.7, min_gap: float = 1.0,
                  min_diff: float = 6.0) -> list[tuple[int, str]]:
    """Chọn `quota` chỉ số ứng viên. Trả về [(chỉ số, lý do)], lý do là 'dense', 'uniform' hoặc 'fill'.

    Ràng buộc với mọi frame đã chọn: cách nhau >= min_gap giây và khác biệt >= min_diff.
    'fill' chỉ xuất hiện khi không đủ ứng viên thỏa ràng buộc khác biệt (khi đó chỉ giữ min_gap).
    """
    n = len(times)
    if quota >= n:
        return [(i, "fill") for i in range(n)]
    chosen: list[int] = []
    reasons: list[str] = []

    def ok(i: int, check_diff: bool = True) -> bool:
        for j in chosen:
            # dung sai 0.05 s: fps thật lẻ (30.0009) nên 2 ứng viên "cách 1 giây" thực ra cách 0.99997 s
            if abs(times[i] - times[j]) < min_gap - 0.05:
                return False
            if check_diff and thumb_diff(thumbs[i], thumbs[j], mask) < min_diff:
                return False
        return True

    def take(i: int, why: str) -> None:
        chosen.append(i)
        reasons.append(why)

    # Đợt 1: dense, từ frame đông nhất xuống
    n_dense = int(round(quota * dense_frac))
    for i in np.argsort(-activity, kind="stable"):
        if len(chosen) >= n_dense:
            break
        if ok(int(i)):
            take(int(i), "dense")

    # Đợt 2: uniform, mỗi mốc thời gian lấy ứng viên gần nhất còn thỏa ràng buộc
    n_uni = quota - len(chosen)
    if n_uni > 0:
        t0, t1 = float(times.min()), float(times.max())
        targets = t0 + (np.arange(n_uni) + 0.5) * (t1 - t0) / n_uni
        for tt in targets:
            for i in np.argsort(np.abs(times - tt), kind="stable"):
                i = int(i)
                if i not in chosen and ok(i):
                    take(i, "uniform")
                    break

    # Đợt 3: nếu vẫn thiếu (video ngắn, cảnh tĩnh), bỏ ràng buộc khác biệt, chỉ giữ min_gap
    if len(chosen) < quota:
        for i in np.argsort(-activity, kind="stable"):
            if len(chosen) >= quota:
                break
            i = int(i)
            if i not in chosen and ok(i, check_diff=False):
                take(i, "fill")

    order = np.argsort([times[i] for i in chosen], kind="stable")
    return [(chosen[k], reasons[k]) for k in order]


# ---------------------------------------------------------------- đọc video

@dataclass
class Candidates:
    frames: list[int] = field(default_factory=list)
    times: list[float] = field(default_factory=list)
    small: list[np.ndarray] = field(default_factory=list)     # ảnh xám thu nhỏ CHƯA căn theo tham chiếu
    jpg_raw: list[bytes] = field(default_factory=list)
    H: list[np.ndarray | None] = field(default_factory=list)  # frame -> tham chiếu (độ phân giải gốc)
    reg: list[dict] = field(default_factory=list)             # trạng thái đăng ký ảnh của từng ứng viên
    thumbs: np.ndarray | None = None                          # (N, THUMB_H, THUMB_W), đã căn theo tham chiếu, ngoài ROI = 0


def fill_failed(H: list[np.ndarray | None], times: list[float]) -> tuple[list[np.ndarray | None], list[str]]:
    """Ứng viên đăng ký thất bại thì mượn H của ứng viên thành công gần nhất về thời gian (camera trôi chậm).
    Trả về (danh sách H, trạng thái 'ok' / 'borrowed' / 'none')."""
    good = [i for i, h in enumerate(H) if h is not None]
    out, status = [], []
    for i, h in enumerate(H):
        if h is not None:
            out.append(h)
            status.append("ok")
        elif good:
            j = min(good, key=lambda k: abs(times[k] - times[i]))
            out.append(H[j])
            status.append("borrowed")
        else:
            out.append(None)
            status.append("none")
    return out, status


def scale_H(H: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """H ở độ phân giải gốc -> H ở ảnh co giãn theo (sx, sy) (cả frame lẫn tham chiếu cùng tỉ lệ)."""
    S = np.diag([sx, sy, 1.0])
    return S @ H @ np.linalg.inv(S)


def candidate_targets(total: int, fps: float, step: float, max_seconds: float = 0.0, keep=None) -> list[int]:
    """Chỉ số frame của các ứng viên: 1 frame mỗi `step` giây, trong `max_seconds` đầu (0 = hết video),
    và chỉ giữ giây t mà keep(t) đúng (ví dụ nằm trong khối thời gian của tập val)."""
    last = total if max_seconds <= 0 else min(total, int(max_seconds * fps))
    idx = sorted({int(round(k * step * fps)) for k in range(int(last / (step * fps)) + 1)})
    return [i for i in idx if i < last and (keep is None or keep(i / fps))]


def read_candidates(video: Path, step: float, max_seconds: float, roi, stabilizer=None,
                    keep=None) -> tuple[Candidates, dict]:
    """Đọc tuần tự (không seek, vì seek trên HEVC chậm và không chính xác), giữ 1 frame mỗi `step` giây.
    Ứng viên được lưu ở dạng JPEG trong RAM để chỉ phải giải mã video một lần.
    Có stabilizer thì mỗi ứng viên được đăng ký về frame tham chiếu (bù camera trôi).
    keep(t): chỉ lấy ứng viên ở giây t thỏa điều kiện (dùng khi trích theo tập train/val/test)."""
    cap = cv2.VideoCapture(str(video))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or w == 0 or fps <= 0:
        raise SystemExit(f"[LỖI] OpenCV không đọc được video: {video}")
    last = total if max_seconds <= 0 else min(total, int(max_seconds * fps))
    tlist = candidate_targets(total, fps, step, max_seconds, keep)
    targets = iter(tlist)
    nxt = next(targets, None)
    c = Candidates()
    enc = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    sw, shh = 2 * THUMB_W, 2 * THUMB_H  # giữ ảnh nhỏ gấp đôi thumbnail để warp xong vẫn đủ nét
    idx = 0
    while nxt is not None and idx < last:
        if not cap.grab():
            break
        if idx == nxt:
            ok, img = cap.retrieve()
            if ok:
                r = stabilizer.register(img) if stabilizer is not None else None
                c.frames.append(idx)
                c.times.append(idx / fps)
                c.small.append(cv2.cvtColor(cv2.resize(img, (sw, shh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
                c.jpg_raw.append(cv2.imencode(".jpg", img, enc)[1].tobytes())
                c.H.append(r.H if r is not None and r.ok else None)
                c.reg.append({"inliers": r.inliers if r else 0,
                              "shift_x": round(r.shift[0], 1) if r and r.ok else 0.0,
                              "shift_y": round(r.shift[1], 1) if r and r.ok else 0.0})
            nxt = next(targets, None)
        idx += 1
    cap.release()

    c.H, status = fill_failed(c.H, c.times) if stabilizer is not None else ([None] * len(c.frames),
                                                                             ["off"] * len(c.frames))
    for rg, st in zip(c.reg, status):
        rg["reg_status"] = st
    # Thumbnail căn theo tham chiếu: so sánh độ đông và độ khác biệt trên cùng một hệ tọa độ, không bị camera trôi làm nhiễu
    mask_thumb = roi.mask(THUMB_W, THUMB_H) > 0
    thumbs = []
    for g, Hf in zip(c.small, c.H):
        if Hf is not None:
            g = cv2.warpPerspective(g, scale_H(Hf, sw / w, shh / h), (sw, shh))
        t = cv2.GaussianBlur(cv2.resize(g, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA), (3, 3), 0)
        t[~mask_thumb] = 0
        thumbs.append(t)
    c.thumbs = np.stack(thumbs) if thumbs else np.zeros((0, THUMB_H, THUMB_W), np.uint8)
    c.small = []  # không cần nữa, giải phóng RAM
    # duration_s = độ dài phần video được xét (dùng để chia quota), không phải cả video khi có keep
    info = {"width": w, "height": h, "fps": fps, "frames": total, "video_s": total / fps,
            "duration_s": last / fps if keep is None else len(tlist) * step}
    return c, info


def masked_jpg(c: Candidates, i: int, roi) -> bytes:
    """JPEG của ứng viên i với phần ngoài ROI (đã dời theo camera) tô đen."""
    img = cv2.imdecode(np.frombuffer(c.jpg_raw[i], np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    out = roi.apply(img, roi.mask(w, h, c.H[i]))
    return cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])[1].tobytes()


def contact_sheet(images: list[np.ndarray], labels: list[str], cols: int = 8, tw: int = 320) -> np.ndarray:
    th = tw * 9 // 16
    rows = max(1, math.ceil(len(images) / cols))
    sheet = np.zeros((rows * th, cols * tw, 3), np.uint8)
    for k, (im, lab) in enumerate(zip(images, labels)):
        r, cc = divmod(k, cols)
        t = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.putText(t, lab, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(t, lab, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        sheet[r * th:(r + 1) * th, cc * tw:(cc + 1) * tw] = t
    return sheet


# ---------------------------------------------------------------- main

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = get_paths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video-dir", type=Path, default=p["raw_videos"])
    ap.add_argument("--videos", nargs="*", default=None,
                    help="tên file trong --video-dir; bỏ trống = mọi video có trong configs/videos.yaml")
    ap.add_argument("--out", type=Path, default=p["work"] / "gate_frames")
    ap.add_argument("--total", type=int, default=300, help="tổng số frame cần chọn")
    ap.add_argument("--step", type=float, default=1.0, help="giây giữa 2 ứng viên")
    ap.add_argument("--min-gap", type=float, default=1.0, help="2 frame được chọn phải cách nhau ít nhất bấy nhiêu giây")
    ap.add_argument("--min-diff", type=float, default=6.0,
                    help="khác biệt trung bình tối thiểu (thang 0-255, trong ROI) giữa 2 frame được chọn")
    ap.add_argument("--dense-frac", type=float, default=0.7, help="tỉ lệ quota chọn theo độ đông")
    ap.add_argument("--bg-window", type=float, default=30.0,
                    help="nửa cửa sổ (giây) của nền median trượt khi tính độ đông; 0 = median toàn video")
    ap.add_argument("--weight", nargs="*", default=[], metavar="ID=HỆ_SỐ",
                    help="nhân quota của video, ví dụ v3=1.5")
    ap.add_argument("--max-seconds", type=float, default=0.0, help="chỉ đọc bấy nhiêu giây đầu mỗi video (0 = hết)")
    ap.add_argument("--split", choices=SPLITS, default=None,
                    help="chỉ lấy video/khối thời gian thuộc tập này (configs/videos.yaml, trường split)")
    ap.add_argument("--quota", nargs="*", default=[], metavar="ID=SỐ_FRAME",
                    help="số frame cụ thể cho từng video, ví dụ v9=70 v6=50; video không ghi thì chia phần còn lại "
                         "của --total theo độ dài")
    ap.add_argument("--zip-name", default="gate_frames_v1.zip")
    ap.add_argument("--to-drive", action="store_true", help="chép zip lên <drive>/datasets/")
    ap.add_argument("--overwrite", action="store_true", help="cho phép ghi đè thư mục --out đã có")
    ap.add_argument("--no-stabilize", action="store_true",
                    help="tắt bù chuyển động camera (ROI cố định theo pixel); chỉ để so sánh")
    args = ap.parse_args(argv)
    if not 0 <= args.dense_frac <= 1:
        ap.error("--dense-frac phải trong [0, 1]")
    if args.total < 1 or args.step <= 0:
        ap.error("--total phải >= 1 và --step phải > 0")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    reg = load_registry()
    if args.videos:
        names = args.videos
    elif args.split:
        names = [e.file for e in reg.values() if e.segments_for(args.split)]
    else:
        names = [e.file for e in reg.values()]
    videos = []
    for n in names:
        v = args.video_dir / n
        if not v.is_file():
            raise SystemExit(f"[LỖI] Không thấy video: {v}")
        e = video_entry(v, reg)
        if args.split and not e.segments_for(args.split):
            raise SystemExit(f"[LỖI] {n} không có khối nào thuộc tập {args.split} (configs/videos.yaml)")
        videos.append((v, e, roi_for_video(v, registry=reg)))
    if not videos:
        raise SystemExit(f"[LỖI] Không có video nào thuộc tập {args.split}")

    if args.out.exists() and any(args.out.iterdir()) and not args.overwrite:
        raise SystemExit(f"[LỖI] {args.out} đã có dữ liệu. Thêm --overwrite nếu chắc chắn muốn ghi đè "
                         "(cẩn thận: frame đã upload gán nhãn sẽ bị thay).")
    if args.out.exists():
        shutil.rmtree(args.out)
    for sub in ("images", "images_raw", "previews"):
        (args.out / sub).mkdir(parents=True)

    weights = {}
    for kv in args.weight:
        k, _, val = kv.partition("=")
        weights[k] = float(val)

    # Đọc ứng viên của mọi video trước, vì quota phụ thuộc độ dài thực tế
    cands, infos, stabs = {}, {}, {}
    for v, e, roi in videos:
        t0 = time.time()
        if not args.no_stabilize and e.roi_setup not in stabs:
            stabs[e.roi_setup] = make_stabilizer(e.roi_setup)
        keep = None
        if args.split:
            keep = (lambda e_, sp: (lambda t: e_.split_at(t) == sp))(e, args.split)
        c, info = read_candidates(v, args.step, args.max_seconds, roi, stabs.get(e.roi_setup), keep)
        cands[e.id], infos[e.id] = c, info
        st = [r["reg_status"] for r in c.reg]
        print(f"[đọc] {v.name}: {len(c.frames)} ứng viên, {info['duration_s']:.0f} s, {time.time() - t0:.0f} s xử lý; "
              f"đăng ký ảnh ok {st.count('ok')}, mượn {st.count('borrowed')}, không có {st.count('none') + st.count('off')}")
        if st.count("none"):
            print(f"  [CẢNH BÁO] {v.name}: không frame nào khớp được với ảnh tham chiếu, ROI giữ cố định theo pixel. "
                  "Kiểm tra lại setup ROI của video này.")
    quota = resolve_quota({k: i["duration_s"] for k, i in infos.items()}, args.total, weights, args.quota)

    rows, summary_videos, homographies = [], {}, {}
    for v, e, roi in videos:
        c = cands[e.id]
        thumbs = c.thumbs
        mask = roi.mask(THUMB_W, THUMB_H) > 0
        times = np.asarray(c.times)
        act = activity_scores(thumbs, mask, times, args.bg_window)
        consec = [thumb_diff(thumbs[i], thumbs[i + 1], mask) for i in range(len(thumbs) - 1)]
        picks = select_frames(times, act, thumbs, mask, quota[e.id], args.dense_frac, args.min_gap, args.min_diff)

        sheet_imgs, sheet_labels = [], []
        for i, why in picks:
            name = frame_name(e.id, c.frames[i], c.times[i])
            mj = masked_jpg(c, i, roi)
            (args.out / "images" / name).write_bytes(mj)
            (args.out / "images_raw" / name).write_bytes(c.jpg_raw[i])
            wall = e.recorded_at + timedelta(seconds=c.times[i])
            rows.append({"file": name, "video": e.file, "video_id": e.id, "split": e.split_at(c.times[i]) or "",
                         "roi_setup": e.roi_setup,
                         "frame": c.frames[i], "t_sec": round(c.times[i], 3),
                         "wallclock": wall.strftime("%Y-%m-%d %H:%M:%S"),
                         "activity": round(float(act[i]), 4), "reason": why, **c.reg[i]})
            homographies[name] = None if c.H[i] is None else np.round(c.H[i], 8).tolist()
            sheet_imgs.append(cv2.imdecode(np.frombuffer(mj, np.uint8), cv2.IMREAD_COLOR))
            sheet_labels.append(f"{c.times[i]:.0f}s a={act[i]:.2f} {why[0]}")
        cv2.imwrite(str(args.out / "previews" / f"{e.id}_selected.jpg"), contact_sheet(sheet_imgs, sheet_labels))

        reasons = [w for _, w in picks]
        sel_act = act[[i for i, _ in picks]]
        summary_videos[e.id] = {
            "file": e.file, "roi_setup": e.roi_setup, "roi_area_frac": round(roi.area_fraction(), 3),
            "segments": [[sg.split, sg.start, sg.end] for sg in e.segments],
            "recorded_at": e.recorded_at.strftime("%Y-%m-%d %H:%M:%S"), **infos[e.id],
            "candidates": len(c.frames), "quota": quota[e.id], "selected": len(picks),
            "by_reason": {r: reasons.count(r) for r in ("dense", "uniform", "fill")},
            "activity_all_mean": round(float(act.mean()), 4), "activity_selected_mean": round(float(sel_act.mean()), 4),
            "consecutive_diff_median": round(float(np.median(consec)), 2) if consec else None,
        }
        s = summary_videos[e.id]
        print(f"[chọn] {e.id}: {s['selected']}/{s['candidates']} frame {s['by_reason']}, "
              f"activity TB {s['activity_all_mean']:.3f} -> {s['activity_selected_mean']:.3f}, "
              f"khác biệt 2 ứng viên liền kề (median) {s['consecutive_diff_median']}")

    with open(args.out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    # H (frame -> tham chiếu) của từng frame: dùng lại khi cần đổi tọa độ nhãn sang hệ tham chiếu
    (args.out / "homographies.json").write_text(json.dumps(homographies, indent=0), encoding="utf-8")
    params = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    (args.out / "summary.json").write_text(json.dumps({"params": params, "total_selected": len(rows),
                                                       "videos": summary_videos}, ensure_ascii=False, indent=2),
                                           encoding="utf-8")

    zpath = args.out.parent / args.zip_name
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:  # JPEG đã nén sẵn, nén thêm không lợi gì
        for img in sorted((args.out / "images").iterdir()):
            z.write(img, f"images/{img.name}")
        for f in ("manifest.csv", "summary.json", "homographies.json"):
            z.write(args.out / f, f)
    print(f"[xong] {len(rows)} frame -> {args.out}\n       zip: {zpath} ({zpath.stat().st_size / 1e6:.0f} MB)")

    if args.to_drive:
        dst = get_paths()["drive"] / "datasets" / args.zip_name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(zpath, dst)
        print(f"       đã chép lên Drive: {dst}")


if __name__ == "__main__":
    main()
