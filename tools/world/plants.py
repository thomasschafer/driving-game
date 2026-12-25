"""Hedges, shrubs, flowers, grass and reeds, built from flat cards that carry painted leaves."""
import numpy as np

from sprites import CUTOUT, corners

UP = np.array([0, 0, 1.0])


def card(batch, sprite, foot, across, up, wide, tall, normal, tint=(1, 1, 1), flip=False):
    """A picture standing on the point `foot`."""
    a, b = np.asarray(across) * wide / 2, np.asarray(up) * tall
    foot = np.asarray(foot, float)
    batch.add("cutout", [foot - a, foot + a, foot + a + b, foot - a + b], [normal] * 4, corners(CUTOUT, sprite, flip), [[0, 1, 2], [0, 2, 3]], tint, 1.0)


def bearing(a):
    return np.array([np.cos(a), np.sin(a), 0])


def leafy(batch, sprite, centre, out, size, rng, tint=(1, 1, 1)):
    """A clump of leaves facing roughly `out`, spun at random."""
    out = np.asarray(out, float) + np.array([rng.gauss(0, .35), rng.gauss(0, .35), rng.gauss(0, .25)])
    out /= max(np.linalg.norm(out), 1e-6)
    x = np.cross(out, UP if abs(out[2]) < .9 else [1.0, 0, 0])
    x /= np.linalg.norm(x)
    y, t = np.cross(out, x), rng.uniform(0, 6.283)
    u, v = x * np.cos(t) + y * np.sin(t), y * np.cos(t) - x * np.sin(t)
    soft = out * .7 + UP * .5
    card(batch, sprite, np.asarray(centre) - v * size / 2, u, v, size, size, soft / np.linalg.norm(soft), tint, rng.random() < .5)


def shrub(batch, sprite, at, z, wide, tall, rng, tint=(1, 1, 1), cards=None):
    """A rounded bush."""
    for k in range(cards or max(6, int(5 + 4 * wide))):
        a, h = k * 2.4 + rng.uniform(-.3, .3), rng.uniform(.28, .8)
        out = bearing(a) * .8 + UP * (h - .25)
        reach = wide * .24 * np.sqrt(max(0, 1 - (h - .35) ** 2 * 2))
        shade = .72 + .4 * h
        leafy(batch, sprite, [at[0] + np.cos(a) * reach, at[1] + np.sin(a) * reach, z + tall * h], out, min(wide, tall * 1.1) * rng.uniform(.62, .85), rng, np.array(tint) * shade)


def tuft(batch, sprite, at, z, wide, tall, rng, tint=(.74, .74, .70), cards=1, turn=None):
    """A clump of blades standing up, lit like the ground it grows from."""
    for k in range(cards):
        a = (rng.uniform(0, np.pi) if turn is None else turn + rng.gauss(0, .25)) + k * np.pi / cards
        lean = UP + bearing(rng.uniform(0, 6.283)) * .16
        card(batch, sprite, [at[0], at[1], z - .02], bearing(a), lean, wide * rng.uniform(.8, 1.2), tall * rng.uniform(.75, 1.2), UP, tint, rng.random() < .5)


# What hedges are of: box or hawthorn, dark yew and laurel, yellower privet, beech, and copper beech.
HEDGES = (((1, 1, .95), .34), ((.72, .84, .74), .26), ((1.14, 1.12, .72), .20), ((.96, 1.08, .80), .16), ((1.10, .62, .56), .04))
ROUNDED = .75                 # Metres over which a hedge rounds off at each end.


def thinned(points, ground, stray=.05):
    """Fewer points along a hedge where it runs straight and level."""
    line = np.column_stack([points, ground])
    keep, start = [0], 0
    for end in range(2, len(line)):
        chord = line[end] - line[start]
        long = np.linalg.norm(chord)
        between = line[start + 1:end] - line[start]
        off = np.linalg.norm(between - np.outer(between @ chord, chord) / max(long ** 2, 1e-9), axis=1).max()
        if off > stray or long > 3.2:
            keep.append(end - 1)
            start = end - 1
    keep.append(len(line) - 1)
    return points[keep], ground[keep]


def capped(points, ground, reach):
    """Extra points near both ends of a line, and how full the hedge is at each point: 1 along its length, less towards its ends."""
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    reach = min(reach, along[-1] * .4)
    near = reach * np.array([0, .06, .22, .5, 1])
    stops = np.unique(np.concatenate([near, along[(along > reach * 1.2) & (along < along[-1] - reach * 1.2)], along[-1] - near]))
    gap = np.clip(np.minimum(stops, along[-1] - stops) / max(reach, 1e-6), 0, 1)
    return np.column_stack([np.interp(stops, along, points[:, k]) for k in (0, 1)]), np.interp(stops, along, ground), np.maximum(np.sqrt(1 - (1 - gap) ** 2), .22)


def hedge(batch, points, ground, tall, rng, deep=.36, sprite="hedge", tone=1.0):
    """A clipped hedge along a line: a rounded body that wavers and rounds off at its ends, with loose leaves breaking its outline."""
    if not batch.fine:
        points, ground = thinned(np.asarray(points, float), np.asarray(ground, float))
    points, ground, size = capped(np.asarray(points, float), np.asarray(ground, float), min(ROUNDED, tall * .7))
    d = np.gradient(points, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    n = np.column_stack([-d[:, 1], d[:, 0]])
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    phase = rng.uniform(0, 50)
    wave = np.array([np.sin(s * .55 + phase) * .55 + np.sin(s * 1.3 + phase * 2) * .3 + rng.gauss(0, .25) for s in along])
    # Nobody clips a long hedge quite level.
    swell = np.array([np.sin(s * .21 + phase * 3) * .05 + np.sin(s * .47 + phase) * .03 for s in along])
    outline = [(-.95, -.12), (-1.04, .45), (-1.0, .80), (-.78, .95), (0, 1.03), (.78, .95), (1.0, .80), (1.04, .45), (.95, -.12)]
    if not batch.fine:
        outline = [outline[k] for k in (0, 2, 3, 5, 6, 8)]
    rows = []
    for i, p in enumerate(points):
        w, h = deep * (1 + .10 * wave[i]) * size[i], tall * (1 + .035 * wave[i] + swell[i]) * (.55 + .45 * size[i])
        rows.append([[*(p + n[i] * u * w * (1 + rng.gauss(0, .03))), ground[i] + (v * h if v > 0 else v)] for u, v in outline])
    rows, m = np.array(rows), len(outline)
    # Rounded normals make the flat faces read as one soft mass.
    normal = np.array([[*(n[i] * u), max(v - .35, 0) * 1.5] for i in range(len(points)) for u, v in outline])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    girth = np.concatenate([[0], np.cumsum(np.hypot(*(np.diff(outline, axis=0) * [deep, tall]).T))])
    uv = np.array([[s, g] for s in along for g in girth])
    index = [[a, b, c] for i in range(len(points) - 1) for j in range(m - 1) for a, b, c in ((i * m + j, i * m + j + 1, i * m + m + j + 1), (i * m + j, i * m + m + j + 1, i * m + m + j))]
    index = np.array(index)
    flat = rows.reshape(-1, 3)
    face = np.cross(flat[index[:, 1]] - flat[index[:, 0]], flat[index[:, 2]] - flat[index[:, 0]])
    wrong = (face * normal[index[:, 0]]).sum(1) < 0
    index[wrong] = index[wrong][:, [0, 2, 1]]
    shade, leaf = tone * rng.uniform(.85, 1.1), np.array(rng.choices([c for c, _ in HEDGES], [w for _, w in HEDGES])[0])
    batch.add("hedge", flat, normal, uv, index, shade * leaf)
    for end, sign in ((0, -1), (len(points) - 1, 1)):
        fan = np.array([[0, k, k + 1] for k in range(1, m - 1)])
        cap = rows[end]
        if np.cross(cap[fan[0, 1]] - cap[0], cap[fan[0, 2]] - cap[0]) @ np.array([*(d[end] * sign), 0]) < 0:
            fan = fan[:, [0, 2, 1]]
        batch.add("hedge", cap, [[*(d[end] * sign), 0]] * m, np.array(outline) * [deep, tall], fan, shade * leaf)
    for i in range(len(points) - 1):
        length = along[i + 1] - along[i]
        for _ in range(round(length * 2.0 + rng.random() * .5)):
            t, side = rng.random(), rng.choice((-1, 1))
            top = rng.random() < .55
            u, v = (rng.uniform(-.8, .8), .97) if top else (side * .98, rng.uniform(.45, .85))
            full = size[i] * (1 - t) + size[i + 1] * t
            p = points[i] * (1 - t) + points[i + 1] * t + (n[i] * u * deep * full)
            z = ground[i] * (1 - t) + ground[i + 1] * t + v * tall * (.55 + .45 * full)
            out = np.array([*(n[i] * (u * .5 if top else side)), 1.0 if top else .3])
            leafy(batch, sprite, [*p, z], out, rng.uniform(.26, .42), rng, shade * 1.05 * leaf)


def bramble(batch, at, z, wide, tall, rng):
    """A mound of brambles or a leafy sapling: a few big sprays, dark inside and lighter on top."""
    shade = rng.uniform(.52, .82)
    for k in range(int(4 + 1.9 * (wide + tall))):
        a, h = k * 2.4 + rng.uniform(-.4, .4), rng.uniform(.18, .72)
        reach = wide * rng.uniform(.12, .42)
        out = bearing(a) * .9 + UP * h
        leafy(batch, "shrub" if rng.random() < .7 else "hedge", [at[0] + np.cos(a) * reach, at[1] + np.sin(a) * reach, z + tall * h], out, min(max(wide, tall) * .7, 1.2) * rng.uniform(.75, 1.1), rng, np.array([shade * .92, shade, shade * .74]) * (.72 + .45 * h))
