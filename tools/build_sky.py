"""Prepare the sky: split the sun out of a CC0 Poly Haven panorama (kloofendal_48d_partly_cloudy_puresky).

The sun becomes a directional light in the game, so it's painted out here to avoid lighting everything twice. The rest is
stored from the zenith down to the horizon as gamma-encoded 8-bit colour with dither, where linear = SCALE * value ** GAMMA. Run with .venv-bpy/bin/python.
"""
import json
from pathlib import Path

import bpy
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SCALE, GAMMA = 6.0, 2.6

image = bpy.data.images.load(str(ROOT / "assets-src" / "hdri" / "sky8k.hdr"))
w, h = image.size
px = np.empty(w * h * 4, "f4")
image.pixels.foreach_get(px)
px = px.reshape(h, w, 4)[::-1, :, :3].copy()  # Row 0 is now the zenith.
lum = px @ np.array([.2126, .7152, .0722])
bright = lum > lum.max() * .2
rows, cols = np.nonzero(bright)
r, c = np.average(rows, weights=lum[bright]), np.average(cols, weights=lum[bright])
theta, phi = np.pi * (r + .5) / h, 2 * np.pi * (c + .5) / w
rr, cc = np.mgrid[0:h, 0:w]
t, p = np.pi * (rr + .5) / h, 2 * np.pi * (cc + .5) / w
near = np.arccos(np.clip(np.cos(t) * np.cos(theta) + np.sin(t) * np.sin(theta) * np.cos(p - phi), -1, 1))
solid = (np.pi / h) * (2 * np.pi / w) * np.sin(t)
disc = near < np.radians(6)
glow = np.median(px[(near > np.radians(6)) & (near < np.radians(7))], 0)
excess = np.maximum(px - glow, 0) * disc[..., None]
sun = (excess * solid[..., None]).sum((0, 1))
fade = np.clip(near / np.radians(6), 0, 1)[..., None]
px = np.where(disc[..., None], np.minimum(px, glow * (1 + 2.5 * (1 - fade) ** 2)), px)
up = t < np.pi / 2
sky = (px * (solid * np.cos(t) * up)[..., None]).sum((0, 1))
half = px[:h // 2]   # Only what's above the horizon.
code = np.clip(half / SCALE, 0, 1) ** (1 / GAMMA) * 255 + np.random.default_rng(0).random(half.shape) - .5
out = ROOT / "public" / "assets"
Image.fromarray(np.clip(code.round(), 0, 255).astype("u1")).save(out / "sky.webp", quality=95, method=6)
meta = dict(scale=SCALE, gamma=GAMMA, sunElevation=float(np.pi / 2 - theta), sunU=float((c + .5) / w), sunIrradiance=sun.tolist(), skyIrradiance=sky.tolist())
(out / "sky.json").write_text(json.dumps(meta, indent=1))
print(meta, "clipped", float((px > SCALE).mean()))
