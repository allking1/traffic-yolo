"""Gộp nhãn khởi đầu cho frame cổng trường: Auto Label của Roboflow (model ngôn ngữ thị giác, VLM) + YOLO11x COCO.

Vì sao gộp 2 nguồn (PLAN.md mục 0.4c):
  - VLM hiểu ngữ cảnh, ít bịa box, nhưng box lỏng và hay sót xe trong cụm đông.
  - YOLO COCO chạy trên ảnh gốc độ phân giải cao: box sát vật, bắt thêm xe bị che, nhưng sinh mảnh vụn.
  Khớp 2 nguồn rồi lấy điểm mạnh của từng bên, sau đó lọc bằng luật đo được (ROI, kích thước, mảnh vụn).

Mỗi box là dict: cls, box (x1, y1, x2, y2 theo pixel ảnh 1920x1080), src, conf.
  src: both (cả 2 nguồn thấy) / rf_only / yolo_only / human (ảnh nhóm đã sửa tay, giữ nguyên).
  conf: điểm YOLO (0 nếu chỉ VLM thấy).

Các bước cho mỗi ảnh (hàm fuse_image):
  1. Gom YOLO từ các lượt chạy (nhiều imgsz), NMS theo nhóm lớp (IoU 0.6), giữ conf cao. Bỏ box < 1/3 trong ROI.
  2. Khớp VLM với YOLO (IoU >= 0.4; xe đạp và xe máy khớp chung): khớp được thì lấy hình học YOLO; đổi lớp theo YOLO
     nếu YOLO chắc (conf >= 0.5).
  3. Box chỉ YOLO thấy: thêm nếu conf >= ngưỡng theo lớp (ADD_THR).
  4. Thu box về phần trong ROI; bỏ box gần hết nằm ngoài ROI (người < 0.6, xe < 0.5 diện tích trong ROI).
  5. Khử trùng: NMS cùng lớp IoU 0.6; box nhỏ nằm gần trọn trong box lớn cùng lớp thì bỏ box nhỏ.
  6. Kích thước tối thiểu: cao < 15 px hoặc rộng < 8 px thì bỏ (hướng dẫn gán nhãn mục 3).
Sau khi có mọi ảnh (filter_fragments):
  7. Mảnh vụn: so diện tích box với diện tích "kỳ vọng" của lớp đó tại cùng độ cao trong khung hình (SizeModel, fit
     theo từng setup camera). Luật đầy đủ cho person và motorbike. Xe đạp dáng mảnh nên chỉ có một luật riêng, tắt
     theo mặc định (frag_bicycle): diện tích < frag_bicycle x kỳ vọng của xe máy thì bỏ. Trên video 07/12 (nhiều xe
     đạp lúc tan trường), box xe đạp dưới 0.2 gần như đều là một bánh lẻ hoặc vệt mờ (hướng dẫn: chỉ thấy bánh thì bỏ).
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

import numpy as np

CLASSES = ("bicycle", "motorbike", "person")   # thứ tự Roboflow export (theo chữ cái); chỉ số lớp trong file nhãn
GROUPS = (("person",), ("bicycle", "motorbike"))
ADD_THR = {"motorbike": 0.30, "person": 0.40, "bicycle": 0.50}
COCO_CLS = {0: "person", 1: "bicycle", 3: "motorbike"}
VIS_MIN = {"person": 0.6, "motorbike": 0.5, "bicycle": 0.5}
SRC_RANK = {"human": 3, "both": 2, "yolo_only": 1, "rf_only": 0}
IMG_W, IMG_H = 1920, 1080


# ---------------------------------------------------------------- tên file

def video_id_of(name: str) -> str:
    """'v10_f000120_t002.0s.jpg' -> 'v10'. Không dùng name[:2] (v10 sẽ bị hiểu thành v1)."""
    m = re.match(r"^(v\d+)_f\d+_t", name)
    if not m:
        raise ValueError(f"Tên frame không đúng dạng v<id>_f<frame>_t<giây>s.jpg: {name}")
    return m.group(1)


def rf_name(name: str) -> str:
    """Tên ảnh trên Roboflow: Roboflow đổi mọi dấu '.' trong phần tên thành '-' (v3_..._t106.0s.jpg -> ..._t106-0s.jpg)."""
    stem, ext = name.rsplit(".", 1)
    return stem.replace(".", "-") + "." + ext


# ---------------------------------------------------------------- hình học

def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def ioa(small, big) -> float:
    """Tỉ lệ diện tích của `small` nằm trong `big`."""
    ix = max(0.0, min(small[2], big[2]) - max(small[0], big[0]))
    iy = max(0.0, min(small[3], big[3]) - max(small[1], big[1]))
    return ix * iy / max(1e-6, (small[2] - small[0]) * (small[3] - small[1]))


def area(b) -> float:
    return (b[2] - b[0]) * (b[3] - b[1])


def greedy_match(A, B, thr: float) -> list[tuple[int, int]]:
    """Ghép cặp box A-B theo IoU giảm dần, mỗi box ghép tối đa một lần, chỉ nhận IoU >= thr."""
    pairs = sorted(((iou(a, b), i, j) for i, a in enumerate(A) for j, b in enumerate(B)), reverse=True)
    ua, ub, out = set(), set(), []
    for v, i, j in pairs:
        if v < thr:
            break
        if i in ua or j in ub:
            continue
        ua.add(i)
        ub.add(j)
        out.append((i, j))
    return out


def nms_group(dets: list[dict], thr: float = 0.6) -> list[dict]:
    """NMS theo nhóm lớp (xe đạp và xe máy chung một nhóm), giữ box conf cao."""
    out = []
    for g in GROUPS:
        ds = sorted([d for d in dets if d["cls"] in g], key=lambda d: -d["conf"])
        keep = []
        for d in ds:
            if all(iou(d["box"], k["box"]) < thr for k in keep):
                keep.append(d)
        out += keep
    return out


# ---------------------------------------------------------------- gộp 2 nguồn

def yolo_pool(name: str, runs: list[dict], vis_min: float = 0.33) -> list[dict]:
    """runs: mỗi phần tử là output coco_detect.py {tên ảnh: [[x1,y1,x2,y2,conf,cls,vis], ...]}."""
    dets = []
    for run in runs:
        for x1, y1, x2, y2, c, cls, vis in run.get(name, []):
            if vis >= vis_min:
                dets.append({"cls": cls, "box": (x1, y1, x2, y2), "conf": c})
    return nms_group(dets)


def fuse(rf_boxes: list[tuple[str, tuple]], pool: list[dict], match_thr: float = 0.4) -> list[dict]:
    out = []
    for g in GROUPS:
        A = [b for b in rf_boxes if b[0] in g]
        B = [d for d in pool if d["cls"] in g]
        m = greedy_match([a[1] for a in A], [b["box"] for b in B], match_thr)
        ma, mb = {i for i, _ in m}, {j for _, j in m}
        for i, j in m:
            cls = A[i][0]
            if B[j]["cls"] != cls and B[j]["conf"] >= 0.5:
                cls = B[j]["cls"]
            out.append({"cls": cls, "box": B[j]["box"], "src": "both", "conf": B[j]["conf"]})
        for i, a in enumerate(A):
            if i not in ma:
                out.append({"cls": a[0], "box": a[1], "src": "rf_only", "conf": 0.0})
        for j, b in enumerate(B):
            if j not in mb and b["conf"] >= ADD_THR[b["cls"]]:
                out.append({"cls": b["cls"], "box": b["box"], "src": "yolo_only", "conf": b["conf"]})
    return out


def dedup(boxes: list[dict], st: Counter) -> list[dict]:
    """Ưu tiên human > both > yolo_only > rf_only, rồi box lớn hơn."""
    boxes = sorted(boxes, key=lambda d: (-SRC_RANK[d["src"]], -area(d["box"])))
    keep = []
    for d in boxes:
        dup = False
        for k in keep:
            if k["cls"] != d["cls"]:
                continue
            if iou(d["box"], k["box"]) >= 0.6:
                dup = True
                st["dedup_iou"] += 1
                break
            thr = 0.9 if d["cls"] == "person" else 0.85
            if area(d["box"]) < area(k["box"]) and ioa(d["box"], k["box"]) >= thr:
                dup = True
                st["dedup_inside"] += 1
                break
        if not dup:
            keep.append(d)
    return keep


def min_size(boxes: list[dict], st: Counter) -> list[dict]:
    out = []
    for d in boxes:
        x1, y1, x2, y2 = d["box"]
        if y2 - y1 < 15 or x2 - x1 < 8:
            st[f"too_small_{d['cls']}"] += 1
            continue
        out.append(d)
    return out


def clip_to_roi(box, mask: np.ndarray) -> tuple[tuple, float]:
    """Thu box về phần nằm trong ROI (bao các pixel ROI trong box). Trả (box mới, tỉ lệ diện tích trong ROI)."""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(mask.shape[1], x2), min(mask.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return box, 0.0
    sub = mask[y1:y2, x1:x2] > 0
    vis = float(sub.mean())
    if vis == 0:
        return box, 0.0
    rows, cols = np.where(sub.any(1))[0], np.where(sub.any(0))[0]
    nb = (max(box[0], x1 + cols[0]), max(box[1], y1 + rows[0]),
          min(box[2], x1 + cols[-1] + 1), min(box[3], y1 + rows[-1] + 1))
    return nb, vis


def cut_sides(box, mask: np.ndarray) -> set[str]:
    """Các cạnh của box bị vùng ngoài ROI hoặc mép ảnh cắt (dải 4 px ngay bên ngoài cạnh, quá nửa ngoài ROI):
    tập con của {'top', 'bottom', 'left', 'right'}."""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    H, W = mask.shape
    sides = set()
    for side, (sx1, sy1, sx2, sy2) in (("top", (x1, max(0, y1 - 4), x2, y1)), ("bottom", (x1, y2, x2, min(H, y2 + 4))),
                                       ("left", (max(0, x1 - 4), y1, x1, y2)), ("right", (x2, y1, min(W, x2 + 4), y2))):
        if sx2 <= sx1 or sy2 <= sy1:
            sides.add(side)  # chạm mép ảnh
        elif float((mask[sy1:sy2, max(0, sx1):min(W, sx2)] == 0).mean()) > 0.5:
            sides.add(side)
    return sides


def cut_by_edge(box, mask: np.ndarray) -> bool:
    """Box có cạnh nào bị vùng ngoài ROI hoặc mép ảnh cắt không."""
    return bool(cut_sides(box, mask))


def fuse_image(rf_boxes, runs: list[dict], name: str, mask: np.ndarray, st: Counter) -> list[dict]:
    """Bước 1-6 cho một ảnh."""
    boxes = fuse(rf_boxes, yolo_pool(name, runs))
    for d in boxes:
        st[f"{d['src']}_{d['cls']}"] += 1
    kept = []
    for d in boxes:
        nb, vis = clip_to_roi(d["box"], mask)
        if vis < VIS_MIN[d["cls"]]:
            st[f"outside_roi_{d['cls']}_{d['src']}"] += 1
            continue
        if nb != d["box"]:
            st["clipped"] += 1
        d["box"] = nb
        kept.append(d)
    return min_size(dedup(kept, st), st)


# ---------------------------------------------------------------- mảnh vụn

class SizeModel:
    """Diện tích kỳ vọng theo y đáy box, cho từng (setup, lớp): log(area) = a*y2 + b, fit trên box tin cậy.
    Lý do: camera nhìn chéo từ trên cao nên vật càng xa (y nhỏ) càng nhỏ; quan hệ gần tuyến tính theo log."""

    def __init__(self):
        self.coef: dict[tuple[str, str], tuple[float, float, float]] = {}

    def fit(self, samples: dict[tuple[str, str], list[tuple[float, float]]], min_n: int = 20) -> None:
        for key, pts in samples.items():
            pts = np.array(pts, dtype=np.float64)
            if len(pts) < min_n:
                continue
            y, la = pts[:, 0], np.log(pts[:, 1])
            a, b = np.polyfit(y, la, 1)
            r = la - (a * y + b)
            ok = np.abs(r) < 2.5 * r.std()   # lặp 1 lần bỏ ngoại lai
            a, b = np.polyfit(y[ok], la[ok], 1)
            self.coef[key] = (float(a), float(b), float((la[ok] - (a * y[ok] + b)).std()))

    def ratio(self, setup: str, cls: str, box) -> float | None:
        key = (setup, cls)
        if key not in self.coef:
            key = (setup, "motorbike") if cls == "bicycle" else None
        if key is None or key not in self.coef:
            return None
        a, b, _ = self.coef[key]
        return area(box) / float(np.exp(a * box[3] + b))


def collect_samples(per_image: dict[str, list[dict]], setup_of) -> dict:
    """Box 'both' có conf >= 0.6 coi là thấy rõ: dùng làm mẫu fit SizeModel."""
    s = defaultdict(list)
    for name, boxes in per_image.items():
        for d in boxes:
            if d["src"] == "both" and d["conf"] >= 0.6 and d["cls"] in ("person", "motorbike"):
                s[(setup_of(name), d["cls"])].append((d["box"][3], area(d["box"])))
    return s


def fragment_reason(d: dict, r: float | None, cut: bool, frag: float, frag_person: float,
                    frag_bicycle: float = 0.0, head_visible: bool = False) -> str | None:
    """Lý do bỏ một box là mảnh vụn, None nếu giữ. r = diện tích / diện tích kỳ vọng; cut = bị mép ROI/ảnh cắt.
    head_visible: người bị cắt nhưng vẫn thấy đầu và vai, YOLO cũng thấy (conf >= 0.5), xem
    filter_fragments(keep_head_cut=True): khi đó không bỏ vì lý do "cut"."""
    if d["src"] == "human" or r is None:
        return None
    if d["cls"] == "bicycle":
        return "tiny" if frag_bicycle and r < frag_bicycle else None
    thr = frag_person if d["cls"] == "person" else frag
    if r < 0.2:
        return "tiny"
    if r < thr and d["conf"] < 0.75:
        return "small"
    if r < 0.33 and cut and not head_visible:
        return "cut"
    if d["src"] == "yolo_only" and r > 2.0 and d["conf"] < 0.5:
        return "oversize"
    return None


def filter_fragments(per: dict[str, list[dict]], setup_of, mask_of, frag: float, frag_person: float,
                     st: Counter, frag_bicycle: float = 0.0,
                     keep_head_cut: bool = False) -> tuple[SizeModel, list[tuple[str, dict]]]:
    """Fit SizeModel trên chính tập ảnh rồi bỏ mảnh vụn (sửa `per` tại chỗ). Trả (model, danh sách box đã bỏ).

    keep_head_cut (video 08/12, 10/12): ở lối giữ xe camera nhìn gần như thẳng xuống, nên người đi ngay dưới camera
    bị mép DƯỚI ảnh/ROI cắt mà vẫn thấy rõ đầu và vai, trong khi người ở xa bị mép TRÊN cắt thì chỉ còn chân, và
    người bị mép TRÁI/PHẢI của vùng đen cắt thì chỉ còn một dải mỏng. Quy tắc gán nhãn (docs/labeling_guide.md:
    người phải thấy đầu hoặc thân trên, khoảng một nửa trở lên) chỉ giữ loại thứ nhất. Luật "cut" cũ bỏ cả ba; bật
    cờ này thì người bị cắt được giữ khi: conf >= 0.5, mép TRÊN còn nguyên, và hoặc chỉ mép dưới bị cắt, hoặc box dẹt
    (rộng >= 0.6 x cao: hình đầu + vai nhìn từ trên xuống, kể cả khi nằm sát vùng đen bên trái/phải). Dải mỏng cao,
    hẹp ở mép trái/phải vẫn bị bỏ (đã xem ảnh ghép 10/12). Mặc định tắt để kết quả trên dữ liệu cũ không đổi."""
    sm = SizeModel()
    sm.fit(collect_samples(per, setup_of))
    dropped = []
    for name in per:
        keep, m = [], None
        for d in per[name]:
            r = sm.ratio(setup_of(name), d["cls"], d["box"])
            d["ratio"] = r
            cut, head = False, False
            if r is not None and r < 0.33 and d["cls"] != "bicycle" and d["src"] != "human":
                m = mask_of(name) if m is None else m
                sides = cut_sides(d["box"], m)
                cut = bool(sides)
                bw, bh = d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]
                head = (keep_head_cut and cut and d["cls"] == "person" and d["conf"] >= 0.5 and "top" not in sides
                        and (sides == {"bottom"} or bw >= 0.6 * bh))
            reason = (fragment_reason(d, r, cut, frag, frag_person, frag_bicycle, head)
                      if (frag or frag_person or frag_bicycle) else None)
            if head and reason is None:
                st[f"kept_head_cut_{d['cls']}"] += 1
            if reason:
                st[f"fragment_{reason}_{d['cls']}"] += 1
                d["drop"] = reason
                dropped.append((name, d))
                continue
            keep.append(d)
        per[name] = keep
    return sm, dropped


# ---------------------------------------------------------------- đọc / ghi

def load_rf(path) -> dict[str, list[tuple[str, tuple]]]:
    """JSON nhãn Roboflow đã tải về: {tên ảnh local: {id, boxes: [[lớp, cx, cy, w, h], ...]}} (pixel)."""
    rf = json.load(open(path, encoding="utf-8"))
    return {name: [(lb, (x - w / 2, y - h / 2, x + w / 2, y + h / 2)) for lb, x, y, w, h in v["boxes"]]
            for name, v in rf.items()}


def yolo_lines(boxes: list[dict], w: int = IMG_W, h: int = IMG_H) -> list[str]:
    """Box pixel -> dòng nhãn YOLO (chuẩn hóa). Kẹp vào [0.5, w-0.5] để Roboflow không báo 'annotation trimmed'."""
    out = []
    for d in boxes:
        x1, y1, x2, y2 = d["box"]
        x1, x2 = max(0.5, x1), min(w - 0.5, x2)
        y1, y2 = max(0.5, y1), min(h - 0.5, y2)
        out.append(f"{CLASSES.index(d['cls'])} {(x1 + x2) / (2 * w):.6f} {(y1 + y2) / (2 * h):.6f} "
                   f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return out
