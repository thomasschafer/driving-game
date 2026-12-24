"""Draw the model's outlines over the calibrated photos: overlay.py OUT.jpg [cell] [photo,photo]. Yellow is a detail edge, cyan a silhouette."""
import sys

import numpy as np
from PIL import Image, ImageDraw

import ex90
from photos import Camera

out, cell = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else .016
names = sys.argv[3].split(",") if len(sys.argv) > 3 else ["rear34", "front34"]
s = ex90.build(cell)
normal = s.normals(s.v)
edge = np.sort(np.concatenate([s.t[:, [0, 1]], s.t[:, [1, 2]], s.t[:, [2, 0]]]), 1)
owner = np.tile(np.arange(len(s.t)), 3)
order = np.lexsort(edge.T)
edge, owner = edge[order], owner[order]
pair = np.nonzero((edge[:-1] == edge[1:]).all(1))[0]
a, b = owner[pair], owner[pair + 1]
label = s.label.astype(str)
detail = edge[pair][label[a] != label[b]]
sheets = []
for name in names:
    c = Camera(name)
    k = 1500 / c.size[0]
    image = Image.open(c.path).convert("RGB").resize((1500, int(c.size[1] * k)), 3)
    draw = ImageDraw.Draw(image)
    for sign in (1, -1):
        v, n = s.v * [1, sign, 1], normal * [1, sign, 1]
        view = c.eye - v
        facing = (n * view).sum(1) / np.linalg.norm(view, axis=1)
        p = c.project(v) * k
        for i, j in detail:
            if facing[i] > .03 and facing[j] > .03:
                draw.line((*p[i], *p[j]), fill=(255, 240, 0), width=1)
        for t in s.t[(np.sign(facing[s.t]).min(1) < 0) & (np.sign(facing[s.t]).max(1) > 0)]:
            cuts = [p[i] + (p[j] - p[i]) * facing[i] / (facing[i] - facing[j]) for i, j in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])) if facing[i] * facing[j] < 0]
            if len(cuts) == 2:
                draw.line((*cuts[0], *cuts[1]), fill=(0, 230, 255), width=1)
    sheets.append(image)
sheet = Image.new("RGB", (1500, sum(i.height for i in sheets)))
y = 0
for i in sheets:
    sheet.paste(i, (0, y))
    y += i.height
sheet.save(out, quality=88)
