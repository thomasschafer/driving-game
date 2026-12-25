"""Charterhouse, modelled on photos: Bargate stone with pale dressings, steep roofs with gabled dormers, and spired towers. Also other grand houses and old schools with roofs too broad for a single ridge."""
import mapbox_earcut as earcut
import numpy as np
import shapely
from shapely.geometry import Polygon

from kit import Frame, polygons
from landmarks import ASHLAR_TRIM, _gothic_window, _octagonal_prism, _outward_tri
from streets import seeded

STONE, SMALL_STONE = (1.0, .88, .70), (.90, .80, .64)
CLAY, LEAD = (.62, .46, .40), (.50, .53, .56)
# The school's grounds, and its towers as the survey sees them: (where, how high, how wide, whether it has a spire).
GROUNDS = Polygon([(-1190, 1150), (-1010, 1090), (-560, 1085), (-470, 1150), (-520, 1330), (-560, 1460), (-1190, 1500)])
TOWERS = {151308932: ((-752.5, 1227.5, 27, 5.6, True), (-726.5, 1235.5, 19, 4.4, True)), 151308949: ((-695.5, 1200.5, 36, 6.4, True),), 151308939: ((-619.5, 1175.5, 26, 5.4, True),),
          151308948: ((-664.5, 1156.5, 28.5, 5.6, True),), 151308952: ((-718.5, 1149.5, 27, 5.4, True),), 151308935: ((-1052.5, 1437.5, 24, 5.0, False),)}
CHAPEL = 151308945
# Built since the 1990s, in other materials.
MODERN = (1030933016, 1030933070, 1030933071, 1030933072, 1030933075, 151308942, 151308943, 1040187599, 1040187598)


def belongs(bid, poly):
    return GROUNDS.contains(poly.centroid) and bid not in MODERN


def broad_roof(batch, poly, eaves, rise, material, tint, depth=4.6, overhang=.25):
    """A roof that climbs from every wall to a flat top, for outlines of any shape."""
    while depth > 1.2 and poly.buffer(-depth, join_style="mitre").is_empty:
        depth *= .8
    outer = poly.buffer(overhang, join_style="mitre")
    low = eaves - overhang * rise / depth
    height = lambda c: np.minimum(low + (shapely.distance(shapely.points(c), outer.exterior)) * rise / depth, eaves + rise)
    # Cut across at a few levels, so that hips and valleys come out sharp.
    levels = [outer, *(poly.buffer(-depth * k, join_style="mitre") for k in (.33, .66, 1))]
    for big, small in zip(levels[:-1], levels[1:]):
        for g in polygons(big.difference(small)):
            rings = [shapely.get_coordinates(r)[:-1] for r in (g.exterior, *g.interiors)]
            c = np.concatenate(rings)
            t = earcut.triangulate_float64(c, np.cumsum([len(r) for r in rings]).astype("u4")).reshape(-1, 3)
            v = np.column_stack([c, height(c)])
            for tri in t:
                p = v[tri]
                n = np.cross(p[1] - p[0], p[2] - p[0])
                size = np.linalg.norm(n)
                if size < 1e-4:
                    continue
                if n[2] < 0:
                    p, n = p[::-1], -n
                n /= size
                # Tiles run level along the slope.
                u = np.array([-n[1], n[0]])
                u = u / max(np.linalg.norm(u), 1e-6) if abs(n[2]) < .999 else np.array([1.0, 0])
                batch.add(material, p, [n] * 3, np.column_stack([p[:, :2] @ u, p[:, 2] / max(np.sqrt(1 - n[2] ** 2), .2)]), [[0, 1, 2]], tint)
    for g in polygons(levels[-1]):
        c = shapely.get_coordinates(g.exterior)[:-1]
        t = earcut.triangulate_float64(c, np.array([len(c)], "u4")).reshape(-1, 3)
        a, b, d = c[t[:, 0]], c[t[:, 1]], c[t[:, 2]]
        back = (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0]) < 0
        t[back] = t[back][:, [0, 2, 1]]
        batch.add("lead", np.column_stack([c, np.full(len(c), eaves + rise)]), [[0, 0, 1]] * len(c), c, t, (.9, .9, .9))


def mullioned(f, u, v, wide, tall, rng):
    """Leaded lights between stone mullions, in a pale surround."""
    f.rect("ashlar", u - wide / 2 - .16, u + wide / 2 + .16, v - .14, v + tall + .16, .03, ASHLAR_TRIM)
    f.rect("glass", u - wide / 2, u + wide / 2, v, v + tall, .045, (.8, .85, .9), [(0, 0), (1, 0), (1, 1), (0, 1)], rng.choice((.02, .05, .28, .56)))
    lights = max(2, round(wide / .55))
    for k in range(1, lights):
        x = u - wide / 2 + wide * k / lights
        f.rect("ashlar", x - .05, x + .05, v, v + tall, .09, ASHLAR_TRIM)
    if tall > 1.5:
        f.rect("ashlar", u - wide / 2, u + wide / 2, v + tall * .62 - .05, v + tall * .62 + .05, .09, ASHLAR_TRIM)


def gable(batch, f, u, wide, eaves, rise, tint, roof, rng):
    """A gabled dormer flush with the wall, with a window under a pale coping."""
    top = eaves + rise
    f.polygon("stone", [(u - wide / 2, eaves - .1), (u + wide / 2, eaves - .1), (u, top)], .04, tint)
    for a, b in (((u - wide / 2 - .1, eaves - .15), (u, top + .1)), ((u, top + .1), (u + wide / 2 + .1, eaves - .15))):
        f.quad("ashlar", [(*a, .10), (*b, .10), (b[0], b[1] + .24, .10), (a[0], a[1] + .24, .10)], ASHLAR_TRIM)
    reach = rise * 1.05
    for side in (-1, 1):
        corners = [f.at(u + side * (wide / 2 + .12), eaves - .12, .12), f.at(u, top + .06, .12), f.at(u, top + .06, -reach)]
        long = float(np.hypot(wide / 2, rise))
        _outward_tri(batch, roof, corners, f.u * side + f.v, CLAY, [(0, 0), (0, long), (reach, long)])
    mullioned(f, u, eaves - .5, wide * .36, min(1.5, rise * .52), rng)


def tower(batch, at, ground, tall, wide, spire, turn):
    """A square tower with paired belfry lights, and a steep pyramid of tiles with a pinnacle at each corner."""
    d = np.array([np.cos(turn), np.sin(turn)])
    n = np.array([-d[1], d[0]])
    body = tall * (.66 if spire else 1)
    for way, out in ((d, -n), (n, d), (-d, n), (-n, -d)):
        f = Frame(batch, np.array(at) + out * wide / 2 - way * wide / 2, way, ground)
        f.rect("stone", 0, wide, -.6, body, 0, STONE)
        for u in (0, wide - .5):
            f.rect("ashlar", u, u + .5, -.4, body, .03, ASHLAR_TRIM)
        for v in (body * .36, body * .68, body - .35):
            f.box("ashlar", -.05, wide + .05, v, v + .28, 0, .14, ASHLAR_TRIM, "ftb")
        for u in (wide * .33, wide * .67):
            _gothic_window(f, u, body * .74, wide * .22, body * .17, 1)
        _gothic_window(f, wide * .5, body * .45, wide * .24, body * .16, 1)
        if spire:
            f.quad("tiles", [(-.3, body - .1, .3), (wide + .3, body - .1, .3), (wide / 2, tall - 1.2, -wide / 2), (wide / 2, tall - 1.2, -wide / 2)], CLAY)
    if spire:
        _octagonal_prism(batch, np.array(at), ground + tall - 1.4, ground + tall, .10, .02, "lead", LEAD, sides=6)
        for a in (1, -1):
            for b in (1, -1):
                c = np.array(at) + (d * a + n * b) * (wide / 2 - .2)
                _octagonal_prism(batch, c, ground + body, ground + body + 1.6, .34, .30, "ashlar", ASHLAR_TRIM, sides=6), _octagonal_prism(batch, c, ground + body + 1.6, ground + body + 3.6, .36, .02, "ashlar", ASHLAR_TRIM, sides=6)


def chapel(batch, poly, ground, eaves, ridge):
    """Giles Gilbert Scott's memorial chapel: a tall narrow nave with a lancet in each bay, and a gabled west front between turrets."""
    box = poly.minimum_rotated_rectangle
    c = np.array(shapely.orient_polygons(box).exterior.coords)[:-1]
    if np.linalg.norm(c[1] - c[0]) < np.linalg.norm(c[2] - c[1]):
        c = np.roll(c, -1, 0)
    inset = max(np.linalg.norm(c[2] - c[1]) * .2, 1.5)
    side = (c[2] - c[1]) / np.linalg.norm(c[2] - c[1])
    c = np.array([c[0] + side * inset, c[1] + side * inset, c[2] - side * inset, c[3] - side * inset])
    wide, tall, peak = np.linalg.norm(c[2] - c[1]), eaves - ground, ridge - ground
    for k, (p, q) in enumerate(zip(c, np.roll(c, -1, 0))):
        f, w = Frame(batch, p, q - p, ground), float(np.linalg.norm(q - p))
        if k % 2 == 0:
            f.rect("stone", 0, w, -.6, tall, 0, STONE)
            n = max(3, round(w / 5.2))
            for i in range(n):
                u = w * (i + .5) / n
                _gothic_window(f, u, tall * .22, 1.5, tall * .62, 2)
                if i:
                    f.box("stone", w * i / n - .55, w * i / n + .55, -.6, tall * .97, 0, 1.0, SMALL_STONE, "flrt")
            f.box("ashlar", 0, w, tall - .4, tall, 0, .12, ASHLAR_TRIM, "ftb")
            f.quad("tiles", [(0, tall, .2), (w, tall, .2), (w, peak, -wide / 2), (0, peak, -wide / 2)], CLAY, [(0, 0), (w, 0), (w, wide * .7), (0, wide * .7)])
        else:
            f.polygon("stone", [(0, -.6), (w, -.6), (w, tall), (w / 2, peak + .4), (0, tall)], 0, STONE)
            for i, u in enumerate((w * .36, w * .5, w * .64)):
                _gothic_window(f, u, tall * .30, w * .10, tall * (.56 if i == 1 else .48), 1)
            f.box("ashlar", 0, w, tall * .2, tall * .2 + .3, 0, .14, ASHLAR_TRIM, "ftb")
            for u in (0, w):
                _octagonal_prism(batch, f.at(u, 0)[:2], ground - .6, ground + tall + 2.6, 1.15, 1.05, "stone", STONE), _octagonal_prism(batch, f.at(u, 0)[:2], ground + tall + 2.6, ground + tall + 4.6, 1.2, .05, "ashlar", ASHLAR_TRIM)
    low = polygons(poly.difference(Polygon(c).buffer(.3)))
    for g in low:
        if g.area > 6:
            for p, q in zip(g.exterior.coords[:-1], g.exterior.coords[1:]) if g.exterior.is_ccw else zip(g.exterior.coords[::-1][:-1], g.exterior.coords[::-1][1:]):
                p, q = np.array(p), np.array(q)
                if np.linalg.norm(q - p) > .1:
                    Frame(batch, p, q - p, ground).rect("stone", 0, float(np.linalg.norm(q - p)), -.6, 3.4, 0, SMALL_STONE)
            broad_roof(batch, Polygon(g.exterior), ground + 3.4, 1.6, "tiles", CLAY, 2.2)


def build(batch, bid, poly, pts, ground, eaves, ridge, angle, stone=True):
    """A range of the school, or with stone=False a grand brick house or an old village school."""
    rng = seeded("college", bid)
    if bid == CHAPEL:
        chapel(batch, poly, ground, max(eaves, ground + 16), max(ridge, ground + 25))
        return
    tall = float(np.clip(eaves - ground, 3.4, 11.5))
    # Towers and chimneys reach far above the roof itself.
    climb = float(np.clip(ridge - eaves, 2.4, 6.0 if bid in TOWERS or poly.area > 600 else 5.2))
    wall, tint, roof = ("stone", STONE, "tiles") if stone else (rng.choice(("brick_red", "brick_red", "brick_old")), (.96, .78, .68), rng.choice(("tiles", "tiles", "slate")))
    broad_roof(batch, poly, ground + tall, climb, roof, CLAY if roof == "tiles" else (.9, .92, .96))
    storeys = max(1, round(tall / 3.5))
    for p, q in zip(pts, np.roll(pts, -1, 0)):
        w = float(np.linalg.norm(q - p))
        if w < .08:
            continue
        f = Frame(batch, p, q - p, ground)
        f.rect(wall, 0, w, -.6, tall, 0, tint)
        if w < 1.6:
            continue
        trim = "ashlar"
        f.box(trim, 0, w, .55, .70, 0, .07, ASHLAR_TRIM, "ft"), f.box(trim, 0, w, tall - .3, tall, 0, .14, ASHLAR_TRIM, "ftb")
        for u in (0, w - .34):
            f.rect(trim, u, u + .34, -.3, tall - .3, .025, ASHLAR_TRIM)
        n = max(1, int(w / 3.7))
        for level in range(storeys):
            v = level * tall / storeys + (1.05 if level == 0 else .85)
            high = min(tall / storeys - 1.45, 2.3)
            if high < .8 or w < 2.6:
                continue
            for i in range(n):
                mullioned(f, w * (i + .5) / n, v, min(1.9, w / n - 1.0), high, rng)
        if climb > 3 and w > 7:
            m = max(1, round(w / 9))
            for i in range(m):
                gable(batch, f, w * (i + .5) / m, min(4.0, w / m * .55), tall, min(climb * .85, 3.9), tint if stone else STONE, "tiles", rng)
    # Chimneys, standing in from the walls.
    line = poly.buffer(-3.0, join_style="mitre")
    for g in polygons(line):
        for s in np.arange(rng.uniform(3, 9), g.exterior.length, 17):
            at = np.array(g.exterior.interpolate(s).coords[0])
            f = Frame(batch, at, np.array([np.cos(angle), np.sin(angle)]), ground + tall)
            for way in (0, 1):
                k = f.turned(1) if way else f
                for sign in (1, -1):
                    e = Frame(batch, f.at(0, 0)[:2] + (k.w * sign * (.45 if way == 0 else .75))[:2] - (k.u * sign * (.75 if way == 0 else .45))[:2], (k.u * sign)[:2], ground + tall)
                    wide = 1.5 if way == 0 else .9
                    e.rect(wall, 0, wide, 0, climb + 1.7, 0, tint), e.box(trim, -.06, wide + .06, climb + 1.7, climb + 1.95, -.4, .07, ASHLAR_TRIM, "ft")
    for x, y, high, wide, spire in TOWERS.get(bid, ()):
        tower(batch, (x, y), ground, high, wide, spire, angle)
