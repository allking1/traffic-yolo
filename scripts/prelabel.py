"""Gán nhãn SẴN tự động cho frame cổng trường (bước B trong PLAN.md), để nhóm chỉ cần SỬA trên Roboflow.

Vì sao gộp 2 model: không model nào một mình ra đúng 5 lớp theo quy ước của ta.
  - exp01 (fine-tune trên IT + SoICT): box motorbike đã BAO NGƯỜI LÁI, đúng quy ước. Nhưng không có lớp person,
    nên hay nhận người đi bộ thành motorbike, và gần như không thấy ô tô ở cảnh cổng.
  - COCO (mặc định yolo11x, model lớn nhất): có person, bicycle, car, bus, truck tốt. Nhưng box motorcycle/bicycle
    của COCO CHỈ BAO CHIẾC XE, người lái là một box person riêng.

Luật gộp (mỗi luật một hàm, có unit test):
  1. motorbike lấy từ exp01.
     - Bỏ box motorbike của exp01 nếu thực chất là NGƯỜI ĐI BỘ: trùng mạnh với một box person của COCO
       (IoU >= --ped-iou) mà bên trong không có chiếc xe máy/xe đạp nào của COCO.
     - Thêm motorbike exp01 bỏ sót: chiếc motorcycle của COCO không nằm trong box motorbike nào của exp01
       thì tạo box mới = hợp của chiếc xe với người lái (luật 3).
  2. Bỏ box person nằm phần lớn trong một box motorbike: đó là người lái. Đo bằng IoA
     (diện tích giao / diện tích box person) >= --rider-ioa.
  3. bicycle (và motorcycle COCO được thêm ở luật 1): gộp box xe với box người đang ngồi trên nó.
     "Người ngồi trên xe": hai box chồng nhau theo chiều ngang ít nhất một nửa bề rộng người, tâm ngang của người
     nằm trong bề rộng xe, chân người (cạnh đáy box person) nằm trong khoảng chiều cao của box xe, và đầu người
     cao hơn mép trên của xe.
  4. car, large_vehicle (bus + truck), person (sau luật 2, 3) lấy từ COCO.
  5. NMS không phân biệt lớp giữa mọi nguồn (IoU >= --nms-iou thì giữ box conf cao hơn), để không còn
     hai box khác lớp cho cùng một vật.
  6. Bỏ box mà phần còn nhìn thấy trong ROI (pixel không bị tô đen) < --min-visible diện tích box.

Đầu vào: zip của scripts/extract_frames.py (images/ đã tô đen ngoài ROI + manifest.csv).
Đầu ra (zip, import thẳng vào Roboflow dạng YOLO): images/, labels/*.txt, data.yaml, manifest.csv,
  prelabel_stats.csv (số box mỗi lớp mỗi frame, số lần mỗi luật được áp dụng), prelabel_summary.json.
Ảnh preview (vẽ sẵn box để duyệt nhanh) ghi riêng vào --previews-dir, KHÔNG nằm trong zip.

Ví dụ:
  Colab : python scripts/prelabel.py --device 0
  Local : python -X utf8 scripts/prelabel.py --coco-weights work/weights/yolo11s.pt --limit 8 --out-zip work/prelabel_test.zip
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import yaml

from gatecount.paths import get_paths

REPO = Path(__file__).resolve().parents[1]
NAMES = yaml.safe_load((REPO / "configs/data/gate_classes_legacy5.yaml").read_text(encoding="utf-8"))["names"]
CLS = {n: i for i, n in enumerate(NAMES)}
COCO = {"person": 0, "bicycle": 1, "car": 2, "motorcycle": 3, "bus": 5, "truck": 7}
COLORS = {"person": (0, 200, 255), "bicycle": (255, 200, 0), "motorbike": (0, 255, 0), "car": (255, 0, 255),
          "large_vehicle": (0, 0, 255)}


# ------------------------------------------------------------------ hình học (có unit test)
# Box là mảng (N, 4) x1 y1 x2 y2; dets là mảng (N, 6) x1 y1 x2 y2 conf cls.

def area(b: np.ndarray) -> np.ndarray:
    b = np.atleast_2d(b)
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def inter(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Diện tích giao, ma trận (len(a), len(b))."""
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    return w * h


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    i = inter(a, b)
    return i / np.maximum(area(a)[:, None] + area(b)[None, :] - i, 1e-9)


def ioa(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Phần trăm diện tích của từng box a nằm trong từng box b."""
    return inter(a, b) / np.maximum(area(a)[:, None], 1e-9)


def is_rider(person: np.ndarray, vehicle: np.ndarray) -> bool:
    """Người (box) có đang ngồi trên xe (box chỉ bao chiếc xe, kiểu COCO) không."""
    px1, py1, px2, py2 = person[:4]
    vx1, vy1, vx2, vy2 = vehicle[:4]
    x_overlap = min(px2, vx2) - max(px1, vx1)
    cx = (px1 + px2) / 2
    return bool(x_overlap >= 0.5 * (px2 - px1) and vx1 <= cx <= vx2      # người nằm trên bề rộng chiếc xe
                and vy1 <= py2 <= vy2 + 0.1 * (vy2 - vy1) and py1 < vy1)  # chân trong xe, đầu cao hơn xe


def nms_agnostic(dets: np.ndarray, thr: float) -> np.ndarray:
    """NMS bỏ qua lớp: hai box trùng IoU >= thr thì giữ box conf cao hơn."""
    if len(dets) == 0:
        return dets
    order = np.argsort(-dets[:, 4], kind="stable")
    keep: list[int] = []
    for i in order:
        if not keep or iou(dets[i:i + 1, :4], dets[keep, :4]).max() < thr:
            keep.append(int(i))
    return dets[sorted(keep)]


def empty() -> np.ndarray:
    return np.zeros((0, 6))


# ------------------------------------------------------------------ luật gộp

def merge(moto: np.ndarray, coco: dict[str, np.ndarray], ped_iou: float = 0.7, rider_ioa: float = 0.6,
          nms_iou: float = 0.7) -> tuple[np.ndarray, Counter]:
    """moto: dets motorbike của exp01 (cột cls bỏ qua). coco: dict tên lớp COCO -> dets.
    Trả về (dets theo 5 lớp chính thức, bộ đếm số lần mỗi luật được áp dụng)."""
    st: Counter = Counter()
    person = coco.get("person", empty())
    cmoto = coco.get("motorcycle", empty())
    cbike = coco.get("bicycle", empty())
    two_wheel = np.vstack([cmoto, cbike]) if len(cmoto) + len(cbike) else empty()

    # Luật 1a: bỏ motorbike exp01 thực chất là người đi bộ
    keep = []
    for m in moto:
        has_wheel = len(two_wheel) and ioa(two_wheel[:, :4], m[None, :4])[:, 0].max() >= 0.5
        ped = len(person) and iou(m[None, :4], person[:, :4])[0].max() >= ped_iou
        if ped and not has_wheel:
            st["moto_dropped_as_pedestrian"] += 1
        else:
            keep.append(m)
    moto = np.array(keep).reshape(-1, 6)
    st["moto_from_exp01"] = len(moto)

    used_person = np.zeros(len(person), bool)

    def with_riders(v: np.ndarray) -> np.ndarray:
        """Hợp box xe (kiểu COCO) với các người đang ngồi trên nó; đánh dấu những người đó đã dùng."""
        box = v.copy()
        for j, p in enumerate(person):
            if not used_person[j] and is_rider(p, v):
                used_person[j] = True
                box[:4] = [min(box[0], p[0]), min(box[1], p[1]), max(box[2], p[2]), max(box[3], p[3])]
        return box

    # Luật 1b: motorcycle COCO mà exp01 bỏ sót -> thêm motorbike (xe + người lái)
    added = []
    for v in cmoto:
        covered = len(moto) and ioa(v[None, :4], moto[:, :4])[0].max() >= 0.5
        if not covered:
            added.append(with_riders(v))
    st["moto_added_from_coco"] = len(added)
    motos = np.vstack([moto] + [a[None] for a in added]) if added else moto
    motos = motos.copy()
    motos[:, 5] = CLS["motorbike"]

    # Luật 3: bicycle = xe + người đạp
    bikes = []
    for v in cbike:
        b = with_riders(v)
        if not np.array_equal(b[:4], v[:4]):
            st["bicycle_merged_rider"] += 1
        bikes.append(b)
    bikes = np.array(bikes).reshape(-1, 6)
    bikes[:, 5] = CLS["bicycle"]

    # Luật 2: bỏ person là người lái (nằm phần lớn trong box motorbike)
    peds = []
    for j, p in enumerate(person):
        if used_person[j]:
            st["person_removed_rider"] += 1
            continue
        if len(motos) and ioa(p[None, :4], motos[:, :4])[0].max() >= rider_ioa:
            st["person_removed_rider"] += 1
            continue
        peds.append(p)
    peds = np.array(peds).reshape(-1, 6)
    peds[:, 5] = CLS["person"]

    # Luật 4: car, large_vehicle
    car = coco.get("car", empty()).copy()
    car[:, 5] = CLS["car"]
    large = np.vstack([coco.get("bus", empty()), coco.get("truck", empty())])
    large[:, 5] = CLS["large_vehicle"]

    allb = np.vstack([peds, bikes, motos, car, large])
    out = nms_agnostic(allb, nms_iou)  # Luật 5
    st["removed_by_nms"] = len(allb) - len(out)
    return out, st


def visible_fraction(img: np.ndarray, box: np.ndarray, black_thr: int = 10) -> float:
    """Tỉ lệ diện tích box không bị tô đen (nằm trong ROI)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in (max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3]))]
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float((img[y1:y2, x1:x2].max(axis=2) > black_thr).mean())


def to_yolo_lines(dets: np.ndarray, w: int, h: int) -> list[str]:
    out = []
    for x1, y1, x2, y2, _, c in dets:
        x1, x2 = np.clip([x1, x2], 0, w)
        y1, y2 = np.clip([y1, y2], 0, h)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        out.append(f"{int(c)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return out


def draw(img: np.ndarray, dets: np.ndarray) -> np.ndarray:
    out = img.copy()
    for x1, y1, x2, y2, conf, c in dets:
        name = NAMES[int(c)]
        col = COLORS[name]
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
        cv2.putText(out, f"{name} {conf:.2f}", (int(x1), max(12, int(y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1,
                    cv2.LINE_AA)
    return out


# ------------------------------------------------------------------ chạy model

def detect(model, img: np.ndarray, imgsz: int, conf: float, classes: list[int], device) -> np.ndarray:
    r = model.predict(img, imgsz=imgsz, conf=conf, classes=classes, device=device, verbose=False)[0]
    b = r.boxes
    if b is None or len(b) == 0:
        return empty()
    return np.hstack([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None], b.cls.cpu().numpy()[:, None]])


def split_coco(cd: np.ndarray, conf_coco: float, conf_person: float) -> dict[str, np.ndarray]:
    """Tách dets COCO theo tên lớp, áp ngưỡng conf riêng cho person và chung cho các lớp còn lại."""
    out = {}
    for n, i in COCO.items():
        thr = conf_person if n == "person" else conf_coco
        out[n] = cd[(cd[:, 5] == i) & (cd[:, 4] >= thr)]
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = get_paths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames-zip", type=Path, default=p["drive"] / "datasets" / "gate_frames_v1.zip")
    ap.add_argument("--out-zip", type=Path, default=p["drive"] / "datasets" / "gate_frames_v1_prelabeled.zip")
    ap.add_argument("--moto-weights", type=Path,
                    default=p["drive"] / "runs" / "exp01_y11s_640_public_v0" / "weights" / "best.pt")
    ap.add_argument("--coco-weights", default="yolo11x.pt", help="tên chuẩn để ultralytics tự tải, hoặc đường dẫn .pt")
    ap.add_argument("--imgsz-moto", type=int, default=960, help="exp01 train ở 640; 960 giúp thấy xe nhỏ ở xa hơn")
    ap.add_argument("--imgsz-coco", type=int, default=1280)
    ap.add_argument("--conf-moto", type=float, default=0.30)
    ap.add_argument("--conf-coco", type=float, default=0.35)
    ap.add_argument("--conf-person", type=float, default=0.25,
                    help="ngưỡng riêng cho person: người đi bộ trong đám đông, sát mép ROI thường chỉ được 0.2-0.35. "
                         "Với nhãn tự động, xóa box thừa nhanh hơn vẽ box thiếu")
    ap.add_argument("--raw-dir", type=Path, default=None,
                    help="thư mục ảnh GỐC chưa tô ROI (work/gate_frames/images_raw). Có thì model COCO chạy trên ảnh gốc: "
                         "COCO chưa từng thấy vùng đen, ảnh đã tô làm conf người đi bộ sát mép ROI giảm rõ "
                         "(0.42 -> 0.34, 0.32 -> 0.23). exp01 thì ngược lại, tìm được nhiều xe máy hơn trên ảnh đã tô "
                         "(22 so với 14 ở v3 t=0), nên exp01 luôn chạy trên ảnh đã tô. "
                         "Box vẫn được lọc theo phần nhìn thấy trên ảnh đã tô, nhãn đi kèm ảnh đã tô")
    ap.add_argument("--ped-iou", type=float, default=0.7,
                    help="bỏ motorbike exp01 nếu trùng box person với IoU >= mức này (và không có bánh xe COCO). "
                         "Đo 02/12 trên 14 ca: người đi bộ bị nhận nhầm có IoU 0.71-0.85 (box gần trùng khít), "
                         "người lái che mất bánh xe có IoU 0.54-0.69 (box người chỉ phủ phần trên). "
                         "0.7 bỏ đúng 5/6 người đi bộ, bỏ nhầm 1/8 xe máy; 0.5 bỏ nhầm 8/8")
    ap.add_argument("--rider-ioa", type=float, default=0.6)
    ap.add_argument("--nms-iou", type=float, default=0.7)
    ap.add_argument("--min-visible", type=float, default=0.33)
    ap.add_argument("--previews", type=int, default=24, help="số frame vẽ box để duyệt nhanh")
    ap.add_argument("--previews-dir", type=Path, default=p["drive"] / "exports" / "prelabel_previews",
                    help="để NGOÀI zip: Roboflow sẽ import mọi ảnh trong zip, kể cả ảnh preview")
    ap.add_argument("--limit", type=int, default=0, help="chỉ xử lý N frame rải đều (chạy thử)")
    ap.add_argument("--device", default=None)
    return ap.parse_args(argv)


def check_inputs(args: argparse.Namespace) -> None:
    if not args.frames_zip.is_file():
        raise SystemExit(f"[LỖI] Không thấy {args.frames_zip}\n  -> Chạy scripts/extract_frames.py --to-drive ở máy local trước.")
    if not args.moto_weights.is_file():
        raise SystemExit(f"[LỖI] Không thấy trọng số exp01: {args.moto_weights}")
    w = Path(args.coco_weights)
    if len(w.parts) > 1 and not w.is_file():
        raise SystemExit(f"[LỖI] Không thấy trọng số COCO: {w}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    check_inputs(args)
    from ultralytics import YOLO  # import muộn: lỗi đầu vào báo ngay

    moto_model = YOLO(str(args.moto_weights))
    moto_names = {v: k for k, v in moto_model.names.items()}
    if "motorbike" not in moto_names:
        raise SystemExit(f"[LỖI] Model {args.moto_weights} không có lớp 'motorbike': {moto_model.names}")
    coco_model = YOLO(args.coco_weights)
    if coco_model.names.get(3) != "motorcycle":
        raise SystemExit(f"[LỖI] {args.coco_weights} không phải model COCO (lớp 3 = {coco_model.names.get(3)})")

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src, out = td / "src", td / "out"
        with zipfile.ZipFile(args.frames_zip) as z:
            z.extractall(src)
        imgs = sorted((src / "images").glob("*.jpg"))
        if args.limit:  # rải đều trên danh sách để có đủ các video
            imgs = [imgs[int(i)] for i in np.linspace(0, len(imgs) - 1, min(args.limit, len(imgs)))]
        (out / "images").mkdir(parents=True)
        (out / "labels").mkdir()
        prev_dir = td / "previews"
        prev_dir.mkdir()
        prev_every = max(1, len(imgs) // max(1, args.previews)) if args.previews else 0

        rows, total, t0, n_raw = [], Counter(), time.time(), 0
        for k, f in enumerate(imgs):
            img = cv2.imread(str(f))  # ảnh đã tô: dùng để lọc box theo ROI và đi kèm nhãn
            h, w = img.shape[:2]
            coco_img = img
            if args.raw_dir is not None and (args.raw_dir / f.name).is_file():
                raw = cv2.imread(str(args.raw_dir / f.name))
                if raw is not None and raw.shape == img.shape:
                    coco_img, n_raw = raw, n_raw + 1
            # exp01 chạy trên ảnh ĐÃ TÔ, COCO chạy trên ảnh GỐC (nếu có): đo thử 02/12, mỗi model tốt hơn ở loại ảnh đó
            moto = detect(moto_model, img, args.imgsz_moto, args.conf_moto, [moto_names["motorbike"]], args.device)
            cd = detect(coco_model, coco_img, args.imgsz_coco, min(args.conf_coco, args.conf_person),
                        list(COCO.values()), args.device)
            coco = split_coco(cd, args.conf_coco, args.conf_person)
            dets, st = merge(moto, coco, args.ped_iou, args.rider_ioa, args.nms_iou)
            vis = np.array([visible_fraction(img, d) for d in dets]) if len(dets) else np.zeros(0)
            st["removed_outside_roi"] = int((vis < args.min_visible).sum())
            dets = dets[vis >= args.min_visible] if len(dets) else dets

            shutil.copy2(f, out / "images" / f.name)
            (out / "labels" / (f.stem + ".txt")).write_text("\n".join(to_yolo_lines(dets, w, h)) + "\n", encoding="utf-8")
            if prev_every and k % prev_every == 0:
                cv2.imwrite(str(prev_dir / f.name), draw(img, dets))
            counts = Counter(NAMES[int(c)] for c in dets[:, 5])
            rows.append({"file": f.name, "n_boxes": len(dets), **{n: counts.get(n, 0) for n in NAMES}, **st})
            total.update(st)
            total.update({f"n_{n}": counts.get(n, 0) for n in NAMES})
            if (k + 1) % 25 == 0 or k + 1 == len(imgs):
                print(f"  {k + 1}/{len(imgs)} frame, {time.time() - t0:.0f} s")

        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / "prelabel_stats.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=keys, restval=0)
            wr.writeheader()
            wr.writerows(rows)
        (out / "data.yaml").write_text(yaml.safe_dump({"names": NAMES, "nc": len(NAMES)}, allow_unicode=True),
                                       encoding="utf-8")
        if (src / "manifest.csv").is_file():
            shutil.copy2(src / "manifest.csv", out / "manifest.csv")
        params = {k: str(v) for k, v in vars(args).items()}
        summary = {"params": params, "frames": len(rows), "detected_on_raw": n_raw, "totals": dict(total),
                   "boxes_per_frame": round(sum(r["n_boxes"] for r in rows) / max(1, len(rows)), 2)}
        (out / "prelabel_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

        # Ghi zip ở đĩa local rồi mới chép sang Drive (ghi thẳng lên Drive mount chậm và dễ hỏng file)
        tmpzip = td / args.out_zip.name
        with zipfile.ZipFile(tmpzip, "w", zipfile.ZIP_STORED) as z:
            for p in sorted(out.rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(out).as_posix())
        args.out_zip.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tmpzip, args.out_zip)
        if any(prev_dir.iterdir()):
            args.previews_dir.mkdir(parents=True, exist_ok=True)
            for p in prev_dir.iterdir():
                shutil.copy2(p, args.previews_dir / p.name)

    print(f"[xong] {len(rows)} frame ({n_raw} frame chạy model trên ảnh gốc), "
          f"trung bình {summary['boxes_per_frame']} box/frame -> {args.out_zip}")
    print("  số box:", {n: total.get(f"n_{n}", 0) for n in NAMES})
    print("  luật đã áp dụng:", {k: v for k, v in total.items() if not k.startswith("n_")})


if __name__ == "__main__":
    main()
