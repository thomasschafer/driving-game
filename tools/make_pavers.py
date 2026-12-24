"""Generate the pavement's herringbone brick paving, which no scan matches: pavers_{c,n,r}.webp, 2.4 m square."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

OUT = Path(__file__).resolve().parent.parent / "public" / "assets" / "textures"
SIZE, CELLS, METRES = 2048, 24, 2.4
rng = np.random.default_rng(11)


def noise(scale, octaves=4, stretch=(1, 1)):
    """Tileable noise in about -1 to 1; scale is the feature size in pixels."""
    total, weight = np.zeros((SIZE, SIZE)), 0
    for o in range(octaves):
        s = scale / 2 ** o
        layer = ndimage.gaussian_filter(rng.normal(size=(SIZE, SIZE)), (max(s * stretch[0], .4), max(s * stretch[1], .4)), mode="wrap")
        total += layer / layer.std() * .5 ** o
        weight += .25 ** o
    return total / np.sqrt(weight) / 2


y, x = np.mgrid[0:SIZE, 0:SIZE] * CELLS / SIZE
wobble = .012
u, v = x + noise(60, 2) * wobble, y + noise(60, 2) * wobble
i, j = np.floor(u).astype(int), np.floor(v).astype(int)
fu, fv = u - i, v - j
k = (i - j) % 4
flat = k < 2
# Each brick is two cells long. Find its first cell, and the position within the brick.
bi, bj = np.where(k == 1, i - 1, i), np.where(k == 2, j - 1, j)
along = np.where(flat, fu + (k == 1), fv + (k == 2)) / 2
across = np.where(flat, fv, fu)
brick = (bi % CELLS) * CELLS * 2 + (bj % CELLS) * 2 + flat
pick = lambda low, high: rng.uniform(low, high, CELLS * CELLS * 2)[brick]

edge = np.minimum(np.minimum(along, 1 - along) * 2, np.minimum(across, 1 - across)) * METRES / CELLS * 1000   # mm to the joint
edge += noise(5, 3) * .8
joint = np.clip((2.6 - edge) / 1.4, 0, 1)
chips = (noise(9, 3) > 1.25) & (edge < 9)
joint = np.maximum(joint, ndimage.gaussian_filter(chips.astype(float), 1.2) * .8)

tones = np.array([(132, 74, 60), (120, 68, 57), (142, 84, 68), (108, 66, 58), (126, 80, 68), (98, 66, 60), (136, 78, 58)], float)
colour = tones[rng.integers(0, len(tones), CELLS * CELLS * 2)[brick]] * pick(.88, 1.10)[..., None]
colour *= (1 + noise(3, 3) * .05 + noise(26, 3) * .05)[..., None]
speckle = noise(1.1, 1)
colour += np.clip(speckle - 1.0, 0, 1)[..., None] * 38 - np.clip(-speckle - 1.0, 0, 1)[..., None] * 34
grime = np.clip(noise(190, 4) * .5 + .45, 0, 1) * .42 + np.clip(noise(30, 3) - .6, 0, 1) * .3
colour = colour * (1 - grime[..., None]) + np.array([92, 82, 74.]) * grime[..., None]
sand = np.array([104, 92, 78.]) * (1 + noise(2, 2) * .12)[..., None] * (.62 + .25 * np.clip(noise(60, 2) + .5, 0, 1))[..., None]
colour = colour * (1 - joint[..., None]) + sand * joint[..., None]

height = np.clip(edge, 0, 6) / 6 * 1.6 + pick(-.5, .5) + noise(2, 3) * .10 + noise(40, 2) * .2
height += pick(-.6, .6) * (along - .5) + pick(-.6, .6) * (across - .5)
height -= joint * 1.4
rough = np.clip(.80 + noise(8, 3) * .05 + joint * .15 - pick(0, .10), 0, 1)
for _ in range(26):   # Trodden chewing gum.
    cx, cy, r = rng.uniform(0, SIZE), rng.uniform(0, SIZE), rng.uniform(5, 11)
    dx, dy = [(a - c + SIZE / 2) % SIZE - SIZE / 2 for a, c in ((np.arange(SIZE)[None], cx), (np.arange(SIZE)[:, None], cy))]
    blob = np.clip((r - np.hypot(dx * rng.uniform(.8, 1.2), dy) + noise(4, 1) * 1.5) / 2, 0, 1)
    colour = colour * (1 - blob[..., None] * .75) + np.array([118, 112, 106.]) * rng.uniform(.6, 1.05) * blob[..., None] * .75
    height = height * (1 - blob) + (height.mean() + 1.2) * blob

pixel = METRES / SIZE * 1000
gx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / (2 * pixel)
gy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) / (2 * pixel)
n = np.stack([-gx, gy, np.ones_like(gx)], 2)
n /= np.linalg.norm(n, axis=2, keepdims=True)
hollow = np.clip((ndimage.gaussian_filter(height, 6, mode="wrap") - height) * .35, 0, .6)
save = lambda a, s: Image.fromarray(np.clip(a, 0, 255).astype("u1")).save(OUT / f"pavers_{s}.webp", quality=88, method=6)
save(colour, "c"), save(n * 127.5 + 127.5, "n"), save(np.stack([1 - hollow, rough, np.zeros_like(rough)], 2) * 255, "r")
meta = json.loads((OUT / "textures.json").read_text())
meta["pavers"] = dict(source="tools/make_pavers.py", size=[METRES, METRES])
(OUT / "textures.json").write_text(json.dumps(meta, indent=1))
