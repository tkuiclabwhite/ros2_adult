# 把左右手的渲染結果（f_left.png / f_right.png + f_*.json）合成介面用的 hand_o6.png，並印出 ANCHORS
# 用法：python3 compose.py <輸出寬度 px>
import sys, json
from PIL import Image
OUT_W = int(sys.argv[1]) if len(sys.argv) > 1 else 990
ims = {s: Image.open('f_%s.png' % s) for s in ('left', 'right')}
W, H = ims['left'].size
bx = {s: ims[s].split()[3].getbbox() for s in ims}
M = int(12 * W / 900); gap = int(34 * W / 900)
y0 = min(bx[s][1] for s in bx); y1 = max(bx[s][3] for s in bx)
wl = bx['left'][2] - bx['left'][0]; wr = bx['right'][2] - bx['right'][0]
PW = M + wl + gap + wr + M; PH = M + (y1 - y0) + M
pair = Image.new('RGBA', (PW, PH), (0, 0, 0, 0))
off = {'left': M, 'right': M + wl + gap}
names = {'thumb_pitch': 1, 'thumb_yaw': 2, 'index': 3, 'middle': 4, 'ring': 5, 'pinky': 6}
out = {}
for s in ('left', 'right'):
    pair.alpha_composite(ims[s].crop((bx[s][0], y0, bx[s][2], y1)), (off[s], M))
    a = json.load(open('f_%s.json' % s))['anchors']
    for k, n in names.items():
        x = a[k][0] / 100 * W - bx[s][0] + off[s]; y = a[k][1] / 100 * H - y0 + M
        out[('L' if s == 'left' else 'R') + str(n)] = [round(x / PW * 100, 2), round(y / PH * 100, 2)]
pair = pair.resize((OUT_W, round(OUT_W * PH / PW)), Image.LANCZOS)
pair.save('hand_o6.png', optimize=True)
print(pair.size)
print(json.dumps(out))
