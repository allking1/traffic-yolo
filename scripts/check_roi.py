"""Kiểm tra ROI có bám đúng cổng trên toàn bộ video không, khi đã bù chuyển động camera.

Với mỗi video, cứ --every giây lấy một frame:
  - đăng ký về frame tham chiếu của setup (src/gatecount/stabilize.py);
  - vẽ ROI đã dời theo camera (VÀNG) và ROI cố định theo pixel (ĐỎ, cách cũ) để so sánh;
  - đo độ lệch nền: sai khác trung bình giữa frame và ảnh tham chiếu trên vùng nền tĩnh (ngoài ROI),
    trước và sau khi bù. Bù đúng thì độ lệch sau phải giảm rõ (còn lại là do người/xe, lá cây, ánh sáng).

Output (--out, mặc định work/roi_check):
  <id>_roi.jpg       ảnh lưới để duyệt bằng mắt
  registration.csv   mỗi dòng một frame: inlier, độ dịch, độ lệch nền trước/sau
  summary.md         bảng tóm tắt theo video (dán được vào báo cáo)

Ví dụ:
  python -X utf8 scripts/check_roi.py
  python -X utf8 scripts/check_roi.py --videos "video 4.MOV" --every 2
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from gatecount.paths import get_paths
from gatecount.roi import draw_overlay, make_stabilizer, reference_path, roi_for_setup
from gatecount.videos import load_registry, video_entry


def contact_sheet(images: list[np.ndarray], cols: int = 4, tw: int = 480) -> np.ndarray:
    th = tw * 9 // 16
    rows = max(1, -(-len(images) // cols))
    sheet = np.zeros((rows * th, cols * tw, 3), np.uint8)
    for k, im in enumerate(images):
        r, c = divmod(k, cols)
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
    return sheet


def static_misalignment(frame_g: np.ndarray, ref_g: np.ndarray, static: np.ndarray, H: np.ndarray | None) -> float:
    """Sai khác trung bình (thang 0-255) trên vùng nền tĩnh, sau khi đưa frame về tham chiếu bằng H."""
    h, w = ref_g.shape
    warped = frame_g if H is None else cv2.warpPerspective(frame_g, H, (w, h))
    valid = static & (warped > 0) if H is not None else static
    return float(np.abs(warped.astype(np.int16) - ref_g.astype(np.int16))[valid].mean())


def main(argv: list[str] | None = None) -> None:
    p = get_paths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video-dir", type=Path, default=p["raw_videos"])
    ap.add_argument("--videos", nargs="*", default=None)
    ap.add_argument("--every", type=float, default=8.0, help="giây giữa 2 frame kiểm tra")
    ap.add_argument("--out", type=Path, default=p["work"] / "roi_check")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    reg = load_registry()
    names = args.videos or [e.file for e in reg.values()]
    rows = []
    stabs = {}
    for n in names:
        e = video_entry(n, reg)
        roi = roi_for_setup(e.roi_setup)
        if e.roi_setup not in stabs:
            stabs[e.roi_setup] = make_stabilizer(e.roi_setup)
        stab = stabs[e.roi_setup]
        ref = cv2.imread(str(reference_path(e.roi_setup)))
        sm = 0.5  # đo độ lệch ở nửa độ phân giải cho nhanh
        ref_g = cv2.cvtColor(cv2.resize(ref, None, fx=sm, fy=sm), cv2.COLOR_BGR2GRAY)
        static = cv2.resize(roi.mask(ref.shape[1], ref.shape[0]), (ref_g.shape[1], ref_g.shape[0])) == 0
        S = np.diag([sm, sm, 1.0])

        cap = cv2.VideoCapture(str(args.video_dir / n))
        fps = cap.get(cv2.CAP_PROP_FPS)
        stepf = max(1, int(round(args.every * fps)))
        tiles, i = [], 0
        while True:
            if not cap.grab():
                break
            if i % stepf == 0:
                _, f = cap.retrieve()
                r = stab.register(f)
                fg = cv2.cvtColor(cv2.resize(f, None, fx=sm, fy=sm), cv2.COLOR_BGR2GRAY)
                Hs = S @ r.H @ np.linalg.inv(S) if r.ok else None
                before = static_misalignment(fg, ref_g, static, None)
                after = static_misalignment(fg, ref_g, static, Hs) if r.ok else float("nan")
                h, w = f.shape[:2]
                vis = draw_overlay(f, roi, H=r.H if r.ok else None)
                cv2.polylines(vis, [roi.polygon_in_frame(w, h)], True, (0, 0, 255), 2, cv2.LINE_AA)
                lab = f"{e.id} t={i / fps:.0f}s inl={r.inliers} dy={r.shift[1]:+.0f}" + ("" if r.ok else " FAIL")
                cv2.putText(vis, lab, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 8, cv2.LINE_AA)
                cv2.putText(vis, lab, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 255), 3, cv2.LINE_AA)
                tiles.append(vis)
                rows.append({"video_id": e.id, "t_sec": round(i / fps, 2), "ok": r.ok, "inliers": r.inliers,
                             "matches": r.matches, "shift_x": round(r.shift[0], 1), "shift_y": round(r.shift[1], 1),
                             "misalign_before": round(before, 2), "misalign_after": round(after, 2)})
            i += 1
        cap.release()
        cv2.imwrite(str(args.out / f"{e.id}_roi.jpg"), contact_sheet(tiles))
        vr = [x for x in rows if x["video_id"] == e.id]
        okr = [x for x in vr if x["ok"]]
        print(f"[{e.id}] {len(okr)}/{len(vr)} frame khớp được; inlier min {min((x['inliers'] for x in vr), default=0)}; "
              f"dịch dọc {min((x['shift_y'] for x in okr), default=0):+.0f}..{max((x['shift_y'] for x in okr), default=0):+.0f} px; "
              f"lệch nền TB {np.mean([x['misalign_before'] for x in okr]):.1f} -> {np.mean([x['misalign_after'] for x in okr]):.1f}")

    with open(args.out / "registration.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    lines = ["| Video | Frame khớp được | Inlier (min / median) | Dịch dọc so với tham chiếu (px) | Lệch nền trước bù | Lệch nền sau bù |",
             "|---|---|---|---|---|---|"]
    for vid in dict.fromkeys(x["video_id"] for x in rows):
        vr = [x for x in rows if x["video_id"] == vid]
        okr = [x for x in vr if x["ok"]]
        inl = [x["inliers"] for x in vr]
        sy = [x["shift_y"] for x in okr]
        lines.append(f"| {vid} | {len(okr)}/{len(vr)} | {min(inl)} / {int(np.median(inl))} | {min(sy):+.0f} .. {max(sy):+.0f} | "
                     f"{np.mean([x['misalign_before'] for x in okr]):.1f} | {np.mean([x['misalign_after'] for x in okr]):.1f} |")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
