"""Tree models (public/assets/trees.glb), a painted leaf texture, and where the LIDAR says each tree stands (trees.json)."""
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

import glb

GREENS = [(74, 98, 38), (88, 112, 44), (62, 88, 34), (102, 122, 52), (80, 104, 48)]


def leaf_texture(path, size=512, seed=3):
    """A spray of leaves on twigs, with colour bled outwards so that mipmaps have no dark fringe."""
    rng, k = random.Random(seed), 4
    image = Image.new("RGBA", (size * k, size * k), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    s = size * k
    for _ in range(9):
        a, r = rng.uniform(0, 2 * np.pi), rng.uniform(.25, .46) * s
        x0, y0, x1, y1 = s / 2, s / 2, s / 2 + r * np.cos(a), s / 2 + r * np.sin(a)
        draw.line((x0, y0, x1, y1), fill=(66, 52, 36, 255), width=int(s * .006))
        for t in np.linspace(.15, 1, 13):
            x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            for side in (-1, 1):
                b = a + side * rng.uniform(.5, 1.3)
                long, wide = s * rng.uniform(.055, .085), s * rng.uniform(.020, .030)
                c = np.array(rng.choice(GREENS)) * rng.uniform(.75, 1.2)
                along, across = np.array([np.cos(b), np.sin(b)]), np.array([-np.sin(b), np.cos(b)])
                u = np.linspace(0, 1, 9)
                w = wide * np.sin(np.pi * u ** .8)
                pts = [tuple(np.array([x, y]) + along * long * i + across * j) for i, j in zip(u, w)] + [tuple(np.array([x, y]) + along * long * i - across * j) for i, j in zip(u[::-1], w[::-1])]
                draw.polygon(pts, fill=(*np.clip(c, 0, 255).astype(int), 255))
                tip = np.array([x, y]) + along * long * .9
                draw.line((x, y, *tip), fill=(*np.clip(c * 1.25, 0, 255).astype(int), 255), width=int(s * .0025))
    image = image.resize((size, size), Image.LANCZOS)
    rgb, alpha = np.asarray(image.convert("RGB")).astype("f4"), np.asarray(image)[..., 3:].astype("f4") / 255
    spread, weight = rgb * alpha, alpha.copy()
    for radius in (2, 6, 18, 60):
        blur = lambda a: ndimage.gaussian_filter(a, (radius, radius, 0))
        c, w = blur(spread), blur(weight)
        fill = np.where(w > 1e-3, c / np.maximum(w, 1e-3), np.array([76, 98, 42.]))
        rgb = np.where(weight > .02, rgb, fill)
        spread, weight = rgb * np.maximum(weight, (w > 1e-3) * .05), np.maximum(weight, (w > 1e-3) * .05)
    Image.fromarray(np.concatenate([np.clip(rgb, 0, 255), alpha * 255], 2).astype("u1"), "RGBA").save(path, quality=90, method=6, exact=True)


def limb(out, a, b, ra, rb, sides=7):
    d = (b - a) / np.linalg.norm(b - a)
    x = np.cross(d, [0, 0, 1.] if abs(d[2]) < .9 else [1., 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(d, x)
    t = np.linspace(0, 2 * np.pi, sides + 1)
    n = np.cos(t)[:, None] * x + np.sin(t)[:, None] * y
    base, length = sum(len(p) for p in out["position"]), np.linalg.norm(b - a)
    out["position"].append(np.concatenate([a + n * ra, b + n * rb]))
    out["normal"].append(np.concatenate([n, n]))
    out["uv"].append(np.concatenate([np.column_stack([t / (2 * np.pi) * max(1, round(ra * 6)), np.full(sides + 1, a[2])]), np.column_stack([t / (2 * np.pi) * max(1, round(ra * 6)), np.full(sides + 1, a[2] + length)])]))
    i = np.arange(sides)
    f = np.concatenate([np.column_stack([i, i + 1, i + sides + 2]), np.column_stack([i, i + sides + 2, i + sides + 1])])
    q = out["position"][-1][f[0]]
    if np.cross(q[1] - q[0], q[2] - q[0]) @ n[0] < 0:
        f = f[:, [0, 2, 1]]
    out["index"].append(f + base)


def tree(seed, cards, card, limbs=True):
    """A broadleaf tree 1 m tall and about 0.7 m across, to be scaled per instance."""
    rng = np.random.default_rng(seed)
    bark, leaf = ({k: [] for k in ("position", "normal", "uv", "index")} for _ in range(2))
    fork = np.array([rng.normal(0, .015), rng.normal(0, .015), .30])
    limb(bark, np.zeros(3), fork, .030, .021)
    centres = []
    for i in range(9 if limbs else 6):
        a, up = i * 2.4 + rng.uniform(-.4, .4), rng.uniform(.42, .86)
        out = .27 * np.sin(np.pi * min(1, (up - .22) / .78)) * rng.uniform(.75, 1.1)
        tip = np.array([np.cos(a) * out, np.sin(a) * out, up])
        mid = fork + (tip - fork) * .5 + [0, 0, .04]
        if limbs:
            limb(bark, fork, mid, .013, .008, 5), limb(bark, mid, tip, .008, .003, 4)
        centres.append((tip, rng.uniform(.12, .17)))
    centres += [(np.array([0, 0, .62]), .22), (np.array([0, 0, .84]), .14)]
    middle = np.array([0, 0, .60])
    for k in range(cards):
        c, r = centres[k % len(centres)]
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        p = c + d * r * rng.uniform(.55, 1.0) ** .5 * [1, 1, .85]
        n = d * .6 + rng.normal(size=3) * .55 + [0, 0, .25]
        n /= np.linalg.norm(n)
        x = np.cross(n, rng.normal(size=3))
        x /= np.linalg.norm(x)
        y, s = np.cross(n, x), card * rng.uniform(.75, 1.25) / 2
        soft = (p - middle) / np.linalg.norm(p - middle) * .75 + d * .35 + [0, 0, .15]
        base = len(leaf["position"]) * 4
        leaf["position"].append(np.array([p - x * s - y * s, p + x * s - y * s, p + x * s + y * s, p - x * s + y * s]))
        leaf["normal"].append(np.repeat((soft / np.linalg.norm(soft))[None], 4, 0))
        leaf["uv"].append(np.array([[0, 0], [1, 0], [1, 1], [0, 1.]]))
        leaf["index"].append(np.array([[0, 1, 2], [0, 2, 3]]) + base)
    return {"bark": {k: np.concatenate(v) for k, v in bark.items()}, "leaves": {k: np.concatenate(v) for k, v in leaf.items()}}


def build(world, line, height, root, blocked):
    import subprocess

    import shapely
    assets = root / "public" / "assets"
    leaf_texture(assets / "textures" / "leaves.webp")
    nodes = [dict(name=f"near{i}", parts=tree(i, 560, .125)) for i in range(3)] + [dict(name=f"far{i}", parts=tree(10 + i, 46, .34, False)) for i in range(2)]
    raw = root / "out" / "trees_raw.glb"
    glb.write(raw, nodes, {"bark": {}, "leaves": {}})
    subprocess.run(["node", root / "tools" / "optimise.mjs", raw, assets / "trees.glb"], check=True, stdout=subprocess.DEVNULL)
    t = np.array(world["trees"])
    gap = shapely.distance(shapely.points(t[:, :2]), line)
    near = (gap < 140) & ~shapely.contains(blocked, shapely.points(t[:, :2])) & (gap > 3.6)
    far = gap >= 140
    z = height(t[:, :2])
    pack = lambda keep: [[round(float(v), 1) for v in (*p[:2], h, p[2], max(p[3] * 2, p[2] * .45))] for p, h in zip(t[keep], z[keep])]
    out = dict(near=pack(near), far=pack(far))
    (assets / "trees.json").write_text(json.dumps(out, separators=(",", ":")))
    print("trees", {k: len(v) for k, v in out.items()})
