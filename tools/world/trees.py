"""Tree models (public/assets/trees.glb), a painted leaf texture, and where the LIDAR says each tree stands (trees.json)."""
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

import glb

GREENS = [(78, 98, 40), (90, 108, 46), (66, 86, 36), (104, 118, 54), (84, 102, 50)]


def leaf_texture(path, size=1024, seed=5):
    """A spray of separate leaves on twigs, with colour bled outwards so that mipmaps have no dark fringe."""
    rng, k = random.Random(seed), 3
    s = size * k
    image = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    middle, placed = np.array([s / 2, s / 2]), []

    def leaf(at, angle, scale):
        long, wide = s * .092 * scale, s * .033 * scale
        along, across = np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])
        centre = at + along * long * .6
        if any(np.hypot(*(centre - c)) < s * .043 for c in placed) or np.abs(centre - middle).max() > s * .455:
            return
        placed.append(centre)
        base = np.array(rng.choice(GREENS)) * rng.uniform(.78, 1.18)
        stalk = at + along * long * .12
        draw.line((*at, *stalk), fill=(96, 104, 56, 255), width=int(s * .003))
        u = np.linspace(0, 1, 15)
        half = wide * np.sin(np.pi * u ** .72) ** .85 * (1 + .05 * np.sin(u * 60))
        bend = along * long * .88 * u[:, None] + across * (np.sin(u * np.pi) * long * rng.uniform(-.07, .07))[:, None]
        rib = stalk + bend
        for side, light in ((1, 1.08), (-1, .86)):
            edge = rib + across * (half * side)[:, None]
            draw.polygon([tuple(p) for p in (*rib, *edge[::-1])], fill=(*np.clip(base * light, 0, 255).astype(int), 255))
            for t in range(3, 13, 2):
                draw.line((*rib[t], *(rib[t] + (edge[min(t + 2, 14)] - rib[t]) * .85)), fill=(*np.clip(base * light * 1.12, 0, 255).astype(int), 255), width=max(1, int(s * .0011)))
        draw.line([tuple(p) for p in rib], fill=(*np.clip(base * 1.35, 0, 255).astype(int), 255), width=int(s * .0022))

    for t in range(7):
        a = t * 2 * np.pi / 7 + rng.uniform(-.25, .25)
        end = middle + np.array([np.cos(a), np.sin(a)]) * s * rng.uniform(.30, .40)
        draw.line((*middle, *end), fill=(78, 64, 44, 255), width=int(s * .004))
        for i, f in enumerate(np.linspace(.22, 1, 8)):
            at = middle + (end - middle) * f
            leaf(at, a + (1 if i % 2 else -1) * rng.uniform(.55, 1.15), rng.uniform(.8, 1.12))
        leaf(end, a, 1.05)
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


def hedge_texture(folder, size=512, seed=8):
    """Clipped hedge, seamless and 1 m square: hedge_c.webp and hedge_n.webp."""
    rng, k = random.Random(seed), 2
    s = size * k
    colour, height = Image.new("RGB", (s, s), (12, 16, 7)), Image.new("L", (s, s), 0)
    paint, relief = ImageDraw.Draw(colour), ImageDraw.Draw(height)
    count = 5200
    for i in range(count):
        depth = i / count
        x, y, a = rng.uniform(0, s), rng.uniform(0, s), rng.uniform(0, 2 * np.pi)
        long, wide = s * rng.uniform(.022, .036), s * rng.uniform(.010, .016)
        along, across = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        base = np.array(rng.choice(GREENS)) * (.28 + .75 * depth) * rng.uniform(.8, 1.2)
        for dx in (-s, 0, s):
            for dy in (-s, 0, s):
                c = np.array([x + dx, y + dy])
                if not (-long < c[0] < s + long and -long < c[1] < s + long):
                    continue
                for side, light in ((1, 1.1), (-1, .85)):
                    paint.polygon([tuple(c - along * long), tuple(c + across * wide * side), tuple(c + along * long)], fill=tuple(np.clip(base * light, 0, 255).astype(int)))
                relief.polygon([tuple(c - along * long), tuple(c + across * wide), tuple(c + along * long), tuple(c - across * wide)], fill=int(60 + 190 * depth))
    colour.resize((size, size), Image.LANCZOS).save(folder / "hedge_c.webp", quality=88, method=6)
    z = ndimage.gaussian_filter(np.asarray(height.resize((size, size), Image.LANCZOS)).astype(float), 1, mode="wrap") / 255 * 14
    gx, gy = (np.roll(z, -1, 1) - np.roll(z, 1, 1)) / 2, (np.roll(z, -1, 0) - np.roll(z, 1, 0)) / 2
    n = np.stack([-gx, gy, np.ones_like(z)], 2)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    Image.fromarray((n * 127.5 + 127.5).astype("u1")).save(folder / "hedge_n.webp", quality=88, method=6)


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
        p = c + d * r * rng.uniform(.25, 1.0) ** .5 * [1, 1, .85]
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
    parts = [{k: np.concatenate(v) for k, v in p.items()} for p in (bark, leaf)]
    count = len(parts[0]["position"])
    parts[1]["index"] = parts[1]["index"] + count
    whole = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    # Red is 1 for bark and 0 for leaves.
    whole["colour"] = np.zeros((len(whole["position"]), 4), "f4") + [0, 0, 0, 1]
    whole["colour"][:count, 0] = 1
    return {"tree": whole}


def build(world, line, height, root, blocked):
    import subprocess

    import shapely
    assets = root / "public" / "assets"
    leaf_texture(assets / "textures" / "leaves.webp")
    hedge_texture(assets / "textures")
    nodes = [dict(name=f"near{i}", parts=tree(i, 1000, .115)) for i in range(3)] + [dict(name=f"far{i}", parts=tree(10 + i, 64, .27, False)) for i in range(1)]
    raw = root / "out" / "trees_raw.glb"
    raw.parent.mkdir(exist_ok=True)
    glb.write(raw, nodes, {"tree": {}})
    subprocess.run(["node", root / "tools" / "optimise.mjs", raw, assets / "trees.glb"], check=True, stdout=subprocess.DEVNULL)
    t = np.array(world["trees"])
    gap = shapely.distance(shapely.points(t[:, :2]), line)
    near = (gap < 140) & ~shapely.contains(blocked, shapely.points(t[:, :2])) & (gap > 3.6)
    far = gap >= 140
    z = height(t[:, :2])
    pack = lambda keep: [[round(float(v), 1) for v in (*p[:2], h, p[2], np.clip(p[3] * 2, p[2] * .45, p[2] * 1.05))] for p, h in zip(t[keep], z[keep])]
    out = dict(near=pack(near), far=pack(far))
    (assets / "trees.json").write_text(json.dumps(out, separators=(",", ":")))
    print("trees", {k: len(v) for k, v in out.items()})
