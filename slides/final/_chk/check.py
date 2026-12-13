"""So từng trang với trang nền mẫu: tìm pixel nội dung lấn vào vùng cấm (dưới mép logo HUST / vạch chân trang, sát mép trái/phải)."""
import glob, sys
import numpy as np
from PIL import Image

def load(p): return np.asarray(Image.open(p).convert("L"), int)
ref_num, ref_nonum = load("_chk/ref-1.png"), load("_chk/ref-2.png")
H, W = ref_num.shape
HEAD = int(H * 0.16)                 # dưới thanh tiêu đề
LOGO_TOP, LOGO_X = 319, 165          # đo từ trang mẫu (100 dpi)
LINE_Y = 331
GAP = 6                              # khoảng hở tối thiểu (px ở 100 dpi ~ 1,5 mm)
skip = set(int(a) for a in sys.argv[1:])
bad = 0
for p in sorted(glob.glob("_chk/p-*.png")):
    n = int(p[-6:-4])
    if n in skip:
        continue
    img = load(p)
    ref = ref_num if n <= 16 else ref_nonum
    diff = np.abs(img - ref) > 40
    diff[:, W - 45:][H - 40:, :] = False            # số trang góc phải dưới
    zones = {
        "dính logo HUST": diff[LOGO_TOP - GAP:, :LOGO_X],
        "dưới vạch chân trang": diff[LINE_Y - GAP:, LOGO_X:W - 45],
        "sát mép trái": diff[HEAD:LOGO_TOP - GAP, :int(0.45 / 16 * W)],
        "sát mép phải": diff[HEAD:LINE_Y - GAP, W - int(0.45 / 16 * W):],
    }
    # dòng thấp nhất có nội dung (so với mép trên logo)
    rows = np.where(diff[HEAD:H - 40, :].any(1))[0]
    low = HEAD + rows.max() if len(rows) else None
    msgs = [f"{k}: {int(v.sum())} px" for k, v in zones.items() if v.sum() > 3]
    flag = "LỖI" if msgs else "ok "
    bad += bool(msgs)
    print(f"trang {n:2d} {flag} nội dung thấp nhất y={low} (logo {LOGO_TOP}, vạch {LINE_Y})  {'; '.join(msgs)}")
print("TỔNG trang lỗi:", bad)
