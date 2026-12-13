import numpy as np
from PIL import Image
ref = np.asarray(Image.open("_chk/ref-1.png").convert("RGB"), int)
H, W, _ = ref.shape
rows = [y for y in range(int(H*0.7), H) if ((ref[y, W//3:W-60, 0] > 150) & (ref[y, W//3:W-60, 1] < 140)).mean() > 0.5]
line_y = min(rows)
g = ref.mean(2)
ys, xs = np.where(g[int(H*0.75):, :W//4] < 160)
print(f"size {W}x{H}; footer line y={line_y} ({line_y/H:.1%}); HUST logo top y={int(H*0.75)+ys.min()} ({(int(H*0.75)+ys.min())/H:.1%}), x<={xs.max()}")
