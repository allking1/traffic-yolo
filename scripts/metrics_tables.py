"""Bảng số liệu ĐẦY ĐỦ từ các test_metrics.json chính thức (model.val): mỗi nhóm ảnh (cảnh / video) một bảng gồm
mAP50, mAP50-95 (3 lớp và person + motorbike), AP50 và AP50-95 TỪNG LỚP, P, R; số ảnh và số instance; thêm các
dòng hiệu giữa các cặp model (cùng nhóm ảnh, cùng nhãn).

Cấu trúc đầu vào: <official>/<run>/<nhóm>/test_metrics.json (eval_test.py --scenes, eval_newscene.py --official).
Số ảnh/instance đọc từ danh sách ảnh của nhóm: <data-root>/<yaml-pattern với {g} = nhóm>.

Dùng:
  python -X utf8 scripts/metrics_tables.py --official "G:/My Drive/DL-traffic/exports/analysis_gate_v2/official" \\
      --groups gate gatehigh basement --yaml-pattern "data_test_{g}_abs.yaml" \\
      --models baseline0_yolov8s_960=B0 exp02_y8s_960_gatev1_coco=exp02 exp06_y8s_960_gatev2_coco=exp06 \\
               exp07_y8s_960_gatev2ctrl480_coco=exp07 --diff exp06:exp02 exp07:exp02 exp06:exp07
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import yaml

from gatecount.paths import get_paths

NAMES = ["person", "bicycle", "motorbike"]
FEW = 30


def group_counts(data_root: Path, yaml_file: str) -> dict:
    """Số ảnh và số instance theo lớp của tập test trong một data yaml (thư mục ảnh hoặc danh sách .txt)."""
    cfg = yaml.safe_load((data_root / yaml_file).read_text(encoding="utf-8"))
    root = Path(cfg.get("path") or data_root)
    entry = root / cfg["test"]
    imgs = ([root / ln.strip() for ln in entry.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if entry.is_file() else sorted(entry.glob("*.jpg")))
    cnt = [0, 0, 0]
    for im in imgs:
        lbl = im.parent.parent.parent / "labels" / im.parent.name / f"{im.stem}.txt"
        for ln in lbl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                cnt[int(ln.split()[0])] += 1
    return {"images": len(imgs), "instances": dict(zip(NAMES, cnt))}


def row_values(m: dict) -> dict:
    """Các cột của một dòng bảng từ test_metrics.json."""
    pc = m["per_class"]
    v = {"mAP50": m["mAP50"], "mAP50-95": m["mAP50-95"],
         "mAP50 P+M": (pc["person"]["AP50"] + pc["motorbike"]["AP50"]) / 2,
         "mAP50-95 P+M": (pc["person"]["AP50-95"] + pc["motorbike"]["AP50-95"]) / 2}
    for n in NAMES:
        v[f"{n} AP50"] = pc.get(n, {}).get("AP50")
        v[f"{n} AP50-95"] = pc.get(n, {}).get("AP50-95")
    v["P"], v["R"] = m["P"], m["R"]
    return v


COLS = (["mAP50", "mAP50-95", "mAP50 P+M", "mAP50-95 P+M"]
        + [f"{n} {k}" for n in NAMES for k in ("AP50", "AP50-95")] + ["P", "R"])
HEAD = (["mAP50 (3 lớp)", "mAP50-95 (3 lớp)", "mAP50 (person+motorbike)", "mAP50-95 (person+motorbike)"]
        + [f"{n} {k}" for n in NAMES for k in ("AP50", "AP50-95")] + ["P", "R"])


def group_table(title: str, counts: dict, rows: dict[str, dict], diffs: list[tuple[str, str]]) -> str:
    few = {n for n in NAMES if counts["instances"][n] < FEW}
    inst = ", ".join(f"{n} {counts['instances'][n]:,}".replace(",", " ") for n in NAMES)
    L = [f"#### {title} ({counts['images']} ảnh; {inst})", "",
         "| Model | " + " | ".join(HEAD) + " |", "|---" * (len(HEAD) + 1) + "|"]
    usable = [c for c in COLS if not any(c.startswith(n) for n in few) and not (few and c in ("mAP50", "mAP50-95"))]
    best = {c: max(r[c] for r in rows.values() if r[c] is not None) for c in usable if c not in ("P", "R")}
    for name, r in rows.items():
        cells = []
        for c in COLS:
            x = r[c]
            s = "–" if x is None else f"{x:.3f}"
            if c in best and x is not None and abs(x - best[c]) < 5e-4:
                s = f"**{s}**"
            if any(c.startswith(n) for n in few) or (few and c in ("mAP50", "mAP50-95")):
                s += "*"
            cells.append(s)
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    for a, b in diffs:
        if a in rows and b in rows:
            cells = []
            for c in COLS:
                x, y = rows[a][c], rows[b][c]
                cells.append("–" if x is None or y is None else f"{x - y:+.3f}")
            L.append(f"| *{a} − {b}* | " + " | ".join(cells) + " |")
    if few:
        L += ["", f"\\* {', '.join(sorted(few))} dưới {FEW} instance trong nhóm này: không đủ mẫu, không dùng để kết "
              "luận (mAP 3 lớp cũng bị kéo theo; đọc cột person + motorbike)."]
    return "\n".join(L) + "\n"


def main(argv=None):
    p = get_paths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--official", type=Path, required=True)
    ap.add_argument("--groups", nargs="+", required=True)
    ap.add_argument("--titles", nargs="*", default=None, help="tên hiển thị của từng nhóm (cùng thứ tự --groups)")
    ap.add_argument("--models", nargs="+", required=True, help="<thư mục run>=<tên hiển thị>")
    ap.add_argument("--diff", nargs="*", default=[], help="<tên a>:<tên b> -> thêm dòng hiệu a − b")
    ap.add_argument("--data-root", type=Path, default=p["work"] / "datasets" / "gate_v2")
    ap.add_argument("--yaml-pattern", required=True, help="ví dụ data_test_{g}_abs.yaml")
    ap.add_argument("--out", type=Path, default=None, help="ghi markdown ra file (mặc định chỉ in)")
    args = ap.parse_args(argv)
    models = dict(m.split("=", 1) for m in args.models)
    diffs = [tuple(d.split(":", 1)) for d in args.diff]
    titles = args.titles or args.groups
    parts, data = [], {}
    for g, t in zip(args.groups, titles):
        rows = {}
        for run, name in models.items():
            f = args.official / run / g / "test_metrics.json"
            if not f.is_file():
                raise SystemExit(f"[LỖI] Thiếu {f}")
            rows[name] = row_values(json.loads(f.read_text(encoding="utf-8")))
        counts = group_counts(args.data_root, args.yaml_pattern.format(g=g))
        data[g] = {"counts": counts, "rows": rows}
        parts.append(group_table(t, counts, rows, diffs))
    md = "\n".join(parts)
    if args.out:
        args.out.write_text(md, encoding="utf-8")
        args.out.with_suffix(".json").write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"Đã ghi {args.out}")
    print(md)


if __name__ == "__main__":
    main()
