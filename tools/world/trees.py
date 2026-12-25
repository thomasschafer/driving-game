"""Tree models (public/assets/trees.glb), a painted leaf texture, and where the LIDAR says each tree stands (trees.json)."""
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

import glb
from sprites import bled

GREENS = [(78, 98, 40), (90, 108, 46), (66, 86, 36), (104, 118, 54), (84, 102, 50)]
# Leaves of each kind of tree, in the order they're laid out on the texture: three across, two down.
KINDS = ("lime", "oak", "birch", "conifer", "willow", "plum")
CELL = 680


def cell(kind):
    """The corner of a kind's part of the texture, and its size, with a margin so that small copies don't mix."""
    i, gap = KINDS.index(kind), .006
    return np.array([i % 3 / 3 + gap, 1 - (i // 3 + 1) / 2 + gap]), np.array([1 / 3 - 2 * gap, 1 / 2 - 2 * gap])


def leaf(draw, rng, stalk, angle, long, wide, greens, lobes=0, light=1.0):
    """One leaf with a lit side, a shaded side, a rib and veins."""
    along, across = np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])
    base = np.array(rng.choice(greens)) * rng.uniform(.78, 1.18) * light
    u = np.linspace(0, 1, 27 if lobes else 11)
    half = wide * np.sin(np.pi * u ** (.72 if not lobes else 1.25)) ** .85
    if lobes:
        half = half * (.72 + .34 * np.cos(u * 2 * np.pi * lobes))
    rib = stalk + along * long * u[:, None] + across * (np.sin(u * np.pi) * long * rng.uniform(-.09, .09))[:, None]
    for side, lit in ((1, 1.08), (-1, .86)):
        edge = rib + across * (half * side)[:, None]
        draw.polygon([tuple(p) for p in (*rib, *edge[::-1])], fill=(*np.clip(base * lit, 0, 255).astype(int), 255))
    draw.line([tuple(p) for p in rib], fill=(*np.clip(base * 1.3, 0, 255).astype(int), 255), width=max(1, int(long * .022)))


def spray(kind, size=CELL, seed=5):
    """A twig or two of one kind of tree, filling most of a square."""
    rng, k = random.Random(seed + KINDS.index(kind)), 3
    s = size * k
    image = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    middle, placed = np.array([s / 2, s / 2]), []
    twig = lambda a, b, w: draw.line((*a, *b), fill=(78, 64, 44, 255), width=max(1, int(s * w)))
    inside = lambda p: np.abs(p - middle).max() < s * .47
    if kind in ("lime", "oak", "plum"):
        greens = {"lime": GREENS, "oak": [(74, 92, 34), (88, 104, 40), (62, 82, 30), (100, 112, 46)], "plum": [(74, 32, 40), (92, 40, 46), (60, 26, 36), (104, 52, 50)]}[kind]
        long, wide, lobes = {"lime": (.105, .043, 0), "oak": (.115, .040, 4), "plum": (.090, .030, 0)}[kind]
        for t in range(9):
            a = t * 2 * np.pi / 9 + rng.uniform(-.25, .25)
            end = middle + np.array([np.cos(a), np.sin(a)]) * s * rng.uniform(.28, .40)
            twig(middle, end, .004)
            for i, f in enumerate(np.linspace(.15, 1, 9)):
                at, turn = middle + (end - middle) * f, a + ((1 if i % 2 else -1) * rng.uniform(.5, 1.2) if i < 8 else 0)
                scale = rng.uniform(.8, 1.15)
                centre = at + np.array([np.cos(turn), np.sin(turn)]) * s * long * scale * .5
                if inside(at + (centre - at) * 2.1) and all(np.hypot(*(centre - c)) > s * (.036 if kind != "oak" else .029) for c in placed):
                    placed.append(centre)
                    leaf(draw, rng, at, turn, s * long * scale, s * wide * scale, greens, lobes)
    elif kind == "birch":
        greens = [(82, 102, 42), (96, 114, 48), (70, 92, 36), (106, 122, 56)]
        for t in range(11):
            x = s * (.10 + .08 * t) + rng.uniform(-.02, .02) * s
            p, a, end = np.array([x, s * rng.uniform(.04, .16)]), np.pi / 2 + rng.uniform(-.25, .25), s * rng.uniform(.70, .96)
            while p[1] < end:
                q = p + np.array([np.cos(a), np.sin(a)]) * s * .034
                twig(p, q, .0022)
                for side in (1, -1):
                    if rng.random() < .9 and inside(q):
                        leaf(draw, rng, q, a + side * rng.uniform(.4, 1.1), s * rng.uniform(.040, .058), s * rng.uniform(.017, .022), greens)
                p, a = q, a + rng.gauss((np.pi / 2 - a) * .3, .12)
    elif kind == "willow":
        greens = [(90, 108, 50), (102, 118, 58), (78, 96, 44), (112, 126, 68)]
        for t in range(17):
            x = s * (.06 + .055 * t) + rng.uniform(-.015, .015) * s
            p, a, end = np.array([x, s * rng.uniform(.01, .08)]), np.pi / 2, s * rng.uniform(.66, .98)
            while p[1] < end:
                q = p + np.array([np.cos(a), np.sin(a)]) * s * .026
                twig(p, q, .0018)
                side = 1 if rng.random() < .5 else -1
                if inside(q + [0, s * .02]):
                    leaf(draw, rng, q, np.pi / 2 - side * rng.uniform(.25, .6), s * rng.uniform(.060, .085), s * .0085, greens)
                p, a = q, a + rng.gauss((np.pi / 2 - a) * .3, .06)
    elif kind == "conifer":
        greens = [(38, 62, 34), (48, 74, 40), (32, 54, 32), (60, 84, 46)]
        for t in range(150):
            f = (t / 150) ** .7
            a = np.pi / 2 + rng.gauss(0, .75) * (1 - .4 * f)
            root = np.array([s * (.5 + rng.uniform(-.34, .34) * (1 - f * .6)), s * (.03 + .72 * rng.random() * (1.05 - f * .5))])
            p, light = root, .55 + .6 * f
            for j in range(9):
                q = p + np.array([np.cos(a), np.sin(a)]) * s * .021
                if not inside(q + (q - p) * 2):
                    break
                for side in (1, -1):
                    leaf(draw, rng, p, a + side * rng.uniform(.5, .8), s * .034 * (1 - j / 14), s * .0075, greens, light=light)
                leaf(draw, rng, p, a, s * .032, s * .008, greens, light=light)
                p, a = q, a + rng.gauss(0, .07)
    return image.resize((size, size), Image.LANCZOS)


def leaf_texture(path):
    """Every kind's leaves on one sheet, with colour bled outwards so that small copies have no dark fringe."""
    sheet = Image.new("RGBA", (CELL * 3, CELL * 2), (0, 0, 0, 0))
    for i, kind in enumerate(KINDS):
        sheet.paste(bled(spray(kind), GREENS[0]), (i % 3 * CELL, i // 3 * CELL))
    sheet.save(path, quality=90, method=6, exact=True)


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


def crown(kind, rng, limbs, bark):
    """Trunk and boughs for one kind of tree, 1 m tall. Returns the clumps of leaves as (centre, radius)."""
    up = lambda x, y, z: np.array([x, y, z])
    clumps = []
    if kind in ("lime", "oak", "plum", "willow"):
        fork_at, thick, count, low, high, reach = {"lime": (.26, .021, 10, .34, .86, .25), "oak": (.22, .027, 11, .32, .80, .33), "plum": (.24, .022, 7, .42, .84, .26), "willow": (.30, .028, 9, .60, .86, .27)}[kind]
        fork = up(rng.normal(0, .015), rng.normal(0, .015), fork_at)
        limb(bark, np.zeros(3), fork * [1, 1, .25], thick * 1.25, thick, 8), limb(bark, fork * [1, 1, .25], fork, thick, thick * .8, 8)
        for i in range(count if limbs else 6):
            a, z = i * 2.4 + rng.uniform(-.4, .4), low + (high - low) * ((i + rng.random()) / (count if limbs else 6))
            t = (z - low) / (high - low)
            out = reach * (np.sin(np.pi * (.28 + .60 * t)) if kind != "oak" else (1 - .55 * t ** 2)) * rng.uniform(.8, 1.12)
            tip = up(np.cos(a) * out, np.sin(a) * out, z)
            middle = fork + (tip - fork) * .5 + [0, 0, .045 if kind != "oak" else .0]
            if limbs:
                limb(bark, fork, middle, thick * .48, thick * .28, 5), limb(bark, middle, tip, thick * .28, .003, 4)
            clumps.append((tip, rng.uniform(.11, .155) * (1.1 if kind == "oak" else 1)))
        clumps += [(up(0, 0, .60), .20), (up(0, 0, .84), .13)]
    elif kind == "birch":
        lean = rng.normal(0, .02, 2)
        points = [up(*(lean * z), z) for z in (0, .2, .45, .7, .95)]
        for a, b, r0, r1 in zip(points[:-1], points[1:], (.0165, .0135, .0095, .006), (.0135, .0095, .006, .002)):
            limb(bark, a, b, r0, r1, 7)
        for i in range(15 if limbs else 6):
            z = .30 + .62 * i / (15 if limbs else 6)
            a, out = i * 2.4, .23 * (1 - ((z - .5) / .55) ** 2) * rng.uniform(.7, 1.1)
            root, tip = up(*(lean * z), z - .06), up(np.cos(a) * out, np.sin(a) * out, z + .05)
            if limbs:
                limb(bark, root, tip, .005, .0015, 4)
            clumps.append((tip, rng.uniform(.07, .11)))
        clumps.append((up(*lean, .93), .06))
    else:
        limb(bark, np.zeros(3), up(0, 0, .9), .022, .004, 7)
        clumps = [(up(0, 0, z), .33 * (1 - z) ** .75 + .02) for z in np.linspace(.08, .95, 12)]
    return clumps


def tree(kind, seed, cards, card, limbs=True):
    """A tree 1 m tall and about 0.7 m across, to be scaled per instance."""
    rng = np.random.default_rng(seed)
    bark, leaves = ({k: [] for k in ("position", "normal", "uv", "index")} for _ in range(2))
    clumps, shade = crown(kind, rng, limbs, bark), []
    corner, span = cell(kind)
    middle = np.array([0, 0, .58])
    for k in range(cards):
        c, r = clumps[k % len(clumps)]
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        far, s = rng.uniform(.25, 1.0) ** .5, card * rng.uniform(.75, 1.25) / 2
        tall = s
        if kind == "conifer":
            # Boughs in tiers, drooping outwards from the trunk.
            a, z = rng.uniform(0, 2 * np.pi), (k + rng.random()) / cards
            z = .03 + .95 * z ** 1.25
            out = np.array([np.cos(a), np.sin(a), 0])
            p = out * (.34 * (1 - z) ** .8 + .012) * rng.uniform(.55, 1.0) + [0, 0, z]
            y = -(out * rng.uniform(.35, .7) + [0, 0, -.62])
            y = -y / np.linalg.norm(y)
            x = np.cross(y, out + rng.normal(size=3) * .35)
            s *= .75 + .6 * (1 - z)
            tall, soft, inner = s, out * .8 + [0, 0, .45], .5 + .5 * min(1, np.hypot(*p[:2]) / (.34 * (1 - z) ** .8 + .012))
        elif kind in ("birch", "willow"):
            # Hanging twigs: long curtains on a willow, wisps on a birch.
            p = c + d * r * far * [1, 1, .7]
            out = np.array([*p[:2], 0]) / max(np.hypot(*p[:2]), 1e-3)
            if kind == "willow":
                a, ring = rng.uniform(0, 2 * np.pi), .36 * rng.uniform(.25, 1) ** .6
                out = np.array([np.cos(a), np.sin(a), 0])
                roof = .93 - 1.55 * ring ** 2.0 - .10 * rng.random()
                tall = s * rng.uniform(1.3, 2.2)
                hang = rng.random() ** 1.3 * max(0, roof - .20 - tall) * min(1, ring / .22)
                p = out * ring + [0, 0, roof - hang - tall]
            y = np.array([rng.normal(0, .10), rng.normal(0, .10), 1.0])
            y /= np.linalg.norm(y)
            x = np.cross(y, out + rng.normal(size=3) * .7)
            soft, inner = out * .75 + [0, 0, .5], .45 + .55 * min(1, np.hypot(*p[:2]) / .28) * min(1, .4 + p[2])
        else:
            p = c + d * r * far * [1, 1, .85]
            n = d * .6 + rng.normal(size=3) * .55 + [0, 0, .25]
            x = np.cross(n, rng.normal(size=3))
            y = np.cross(n / np.linalg.norm(n), x / np.linalg.norm(x))
            soft = (p - middle) / np.linalg.norm(p - middle) * .75 + d * .35 + [0, 0, .15]
            inner = np.clip(.25 + .5 * np.clip((p[2] - .25) / .65, 0, 1) + .35 * far * max(0, d[2] * .5 + .5), 0, 1)
        x = x / np.linalg.norm(x)
        base = len(leaves["position"]) * 4
        leaves["position"].append(np.array([p - x * s - y * tall, p + x * s - y * tall, p + x * s + y * tall, p - x * s + y * tall]))
        leaves["normal"].append(np.repeat((soft / np.linalg.norm(soft))[None], 4, 0))
        leaves["uv"].append(corner + span * np.array([[0, 0], [1, 0], [1, 1], [0, 1.]]))
        leaves["index"].append(np.array([[0, 1, 2], [0, 2, 3]]) + base)
        shade += [inner] * 4
    parts = [{k: np.concatenate(v) for k, v in p.items()} for p in (bark, leaves)]
    count = len(parts[0]["position"])
    parts[1]["index"] = parts[1]["index"] + count
    whole = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    # Red is 1 for bark and 0 for leaves, green is 1 for white bark, and blue is how much light gets in from the sky.
    whole["colour"] = np.zeros((len(whole["position"]), 4), "f4") + [0, 0, 0, 1]
    whole["colour"][:count] = [1, kind == "birch", .6, 1]
    whole["colour"][count:, 2] = shade
    return {"tree": whole}


# Cards and their size, near to and far away. An oak in the distance is drawn as a lime.
MODELS = {"lime": (1000, .115, 64, .27), "oak": (1050, .125, None, None), "birch": (620, .115, 60, .22), "conifer": (900, .11, 70, .24), "willow": (720, .10, 70, .20), "plum": (700, .115, 50, .27)}
# A trunk's radius at the ground, as a share of the model's height, before it's scaled to the tree's width.
TRUNK = {"lime": .021 * 1.25, "oak": .027 * 1.25, "birch": .0165, "conifer": .022, "willow": .028 * 1.25, "plum": .022 * 1.25}
# How far from the driven roads trees are solid.
SOLID_WITHIN = 60.0
SLIM = {"birch": .72, "conifer": .62, "willow": 1.25, "oak": 1.08}


def choose(tree, wet, urban, rng):
    """What kind of tree this is likely to be, from its height, its spread and how close it is to water."""
    _, _, height, radius = tree
    spread = radius * 2 / height
    if urban:
        return rng.choices(("lime", "birch"), (.8, .2))[0]
    if wet and height > 5.5 and rng.random() < .62:
        return "willow"
    if height < 6:
        return rng.choices(("plum", "birch", "conifer", "lime"), (.20, .25, .20, .35))[0]
    if spread < .5:
        return rng.choices(("birch", "conifer", "lime"), (.45, .38, .17))[0]
    return rng.choices(("lime", "oak", "birch", "conifer"), (.40, .40, .12, .08) if height < 14 else (.38, .54, .02, .06))[0]


def build(world, line, height, root, lanes, blocked, water, urban):
    """Write the models and where each tree goes. Returns the trunks that a car could reach, as (x, y, radius)."""
    import subprocess

    import shapely
    assets = root / "public" / "assets"
    leaf_texture(assets / "textures" / "leaves.webp")
    hedge_texture(assets / "textures")
    nodes = []
    for i, (kind, (cards, size, few, big)) in enumerate(MODELS.items()):
        nodes.append(dict(name=f"near_{kind}", parts=tree(kind, i, cards, size)))
        if few:
            nodes.append(dict(name=f"far_{kind}", parts=tree(kind, 10 + i, few, big, False)))
    raw = root / "out" / "trees_raw.glb"
    raw.parent.mkdir(exist_ok=True)
    glb.write(raw, nodes, {"tree": {}})
    subprocess.run(["node", root / "tools" / "optimise.mjs", raw, assets / "trees.glb"], check=True, stdout=subprocess.DEVNULL)
    t = np.array(world["trees"])
    spots = shapely.points(t[:, :2])
    gap = shapely.distance(spots, line)
    near = (gap < 140) & ~shapely.contains(blocked, spots) & (gap > 3.6)
    far, wet = gap >= 140, shapely.distance(spots, water) < 9
    paved = shapely.contains(urban, spots)
    z, rng = height(t[:, :2]), random.Random(77)
    out = dict(near={k: [] for k in KINDS}, far={k: [] for k in KINDS})
    trunks, beside = [], shapely.distance(spots, lanes)
    for p, h, n, f, w, u, g, road in zip(t, z, near, far, wet, paved, gap, beside):
        kind = choose(p, w, u, rng)
        # Conifers have boughs down to the ground, about as far out as half their width, which mustn't cover the pavement.
        room = (road - 1.9) * 2
        if n and kind == "conifer" and room < p[2] * .3:
            kind = "lime" if p[2] > 6 else "birch"
        width = np.clip(p[3] * 2, p[2] * .45, p[2] * 1.05) * SLIM.get(kind, 1)
        if n and kind == "conifer":
            width = min(width, room)
        if n:
            # Nor may a trunk stand in the road.
            width = min(width, (road - .35) * .7 / TRUNK[kind])
            if g < SOLID_WITHIN:
                trunks.append((round(float(p[0]), 1), round(float(p[1]), 1), round(float(width / .7 * TRUNK[kind]), 2)))
        if n or f:
            out["near" if n else "far"][kind].append([round(float(v), 1) for v in (*p[:2], h, p[2], width)])
    (assets / "trees.json").write_text(json.dumps(out, separators=(",", ":")))
    print("trees", {k: {kind: len(v) for kind, v in kinds.items()} for k, kinds in out.items()})
    return trunks


if __name__ == "__main__":
    leaf_texture("/tmp/leaves.webp")
    image = Image.open("/tmp/leaves.webp")
    Image.alpha_composite(Image.new("RGBA", image.size, (170, 190, 215, 255)), image).convert("RGB").save("/tmp/leaves.png")
