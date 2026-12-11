"""Bootstrap theo KHỐI THỜI GIAN (mặc định 30 s) cho các cặp model, trên dự đoán đã cache bởi analyze_test.py.

Vì sao cần thêm bước này ngoài bootstrap theo ảnh (analyze_test.py):
- Frame test lấy từ vài video liên tục (v12 5 phút, v13 2 phút, v14 5 phút), cách nhau >= 3 s. Vật tĩnh (tàu lá
  cọ, chậu cây, xe đỗ, một người ngồi yên) xuất hiện ở hàng chục frame liền nhau, nên lỗi của model trên chúng
  lặp lại. Bootstrap theo ảnh coi các frame độc lập -> khoảng tin cậy hẹp hơn thực tế.
- Bootstrap theo khối lấy mẫu lại nguyên khối frame liền nhau (cùng video, cùng cửa sổ 30 s), giữ được tương quan
  trong khối. CI rộng hơn, là con số thận trọng hơn để kết luận.
- Vẫn THEO CẶP: mỗi lần lấy mẫu, mọi model dùng chung một bộ khối.

Dùng:
  python -X utf8 scripts/block_bootstrap.py --analysis-dir "G:/My Drive/DL-traffic/exports/analysis_gate_v2"
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

import analyze_test as at
from gatecount.paths import get_paths


def blocks_of(gts: list[dict], t_of: dict[str, float], block_s: float) -> list[tuple[str, int]]:
    """Khóa khối của từng ảnh: (video, số thứ tự cửa sổ block_s giây)."""
    return [(g["video"], int(t_of[g["name"]] // block_s)) for g in gts]


def block_bootstrap(gts, prs, tps, idx, keys_of_img, nc, names, n_boot, seed=0):
    """Như analyze_test.bootstrap nhưng lấy mẫu lại theo khối: rút có hoàn lại số khối bằng số khối gốc,
    gộp mọi ảnh của các khối được rút."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i in idx:
        groups[keys_of_img[i]].append(i)
    glist = list(groups.values())
    keys = ["mAP50-95_pm"] + [f"AP50-95 {n}" for n in names]
    out = {m: {k: [] for k in keys} for m in prs}
    for _ in range(n_boot):
        draw = [i for b in rng.integers(0, len(glist), len(glist)) for i in glist[b]]
        for m in prs:
            t = at.ap_table(gts, prs[m], tps[m], draw, nc)
            out[m]["mAP50-95_pm"].append(t["mAP50-95_pm"])
            for n in names:
                c = names.index(n)
                out[m][f"AP50-95 {n}"].append(t["per_class"][c]["AP50-95"] if c in t["per_class"] else np.nan)
    return {m: {k: np.array(v, float) for k, v in d.items()} for m, d in out.items()}, len(glist)


def main(argv=None):
    p = get_paths()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-dir", type=Path, required=True)
    ap.add_argument("--preset", default="gate_v2", choices=list(at.PRESETS))
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--block", type=float, default=30.0, help="độ dài khối (giây)")
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args(argv)
    models, pairs = at.PRESETS[args.preset]
    data_root = args.data_root or p["work"] / "datasets" / args.preset
    names = ["person", "bicycle", "motorbike"]
    gts = at.load_split(data_root, "test", names)
    with open(data_root / "manifest.csv", encoding="utf-8") as fh:
        t_of = {r["file"]: float(r["t_sec"]) for r in csv.DictReader(fh)}
    keys_of_img = blocks_of(gts, t_of, args.block)
    prs, tps = {}, {}
    for m, (run, _) in models.items():
        prs[m] = list(np.load(args.analysis_dir / "preds" / f"{run.replace('.pt', '')}_test.npz", allow_pickle=True)["preds"])
        tps[m] = [at.per_image_tp(g, pr) for g, pr in zip(gts, prs[m])]
    res = {"block_seconds": args.block, "n_boot": args.boot, "by_scene": {}}
    for sc in sorted({g["scene"] for g in gts}, key=lambda s: ["gate", "gatehigh", "lane", "basement"].index(s)):
        idx = [i for i, g in enumerate(gts) if g["scene"] == sc]
        cnt = np.bincount(np.concatenate([gts[i]["cls"] for i in idx]), minlength=3)
        bs, nb = block_bootstrap(gts, prs, tps, idx, keys_of_img, 3, names, args.boot)
        keys = ["mAP50-95_pm"] + [f"AP50-95 {n}" for n in names if cnt[names.index(n)] >= at.FEW]
        res["by_scene"][sc] = {"images": len(idx), "blocks": nb, "pairs": at.pair_stats(bs, pairs, keys)}
        print(f"\n== {sc}: {len(idx)} ảnh, {nb} khối {args.block:.0f} s")
        for pr, d in res["by_scene"][sc]["pairs"].items():
            print(f"  {pr}: " + "; ".join(f"{k} {v['mean_diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"
                                          for k, v in d.items()))
    out = args.analysis_dir / f"block_bootstrap_{int(args.block)}s.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nĐã ghi {out}")


if __name__ == "__main__":
    main()
