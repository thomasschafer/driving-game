"""Things that stand in the street: lamp posts, bollards, bins, benches, planters and road markings."""
import random

import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import substring

from kit import Frame, flat_polygon

IRON, WOOD = (.014, .015, .016), (.24, .13, .07)


def spin(batch, material, at, z, profile, tint, sides=12):
    """A turned shape from (radius, height) points."""
    a = np.linspace(0, 2 * np.pi, sides + 1)
    ring = np.column_stack([np.cos(a), np.sin(a)])
    for (r0, h0), (r1, h1) in zip(profile[:-1], profile[1:]):
        n = np.array([h1 - h0, r0 - r1])
        n = n / max(np.linalg.norm(n), 1e-9)
        p = np.concatenate([np.column_stack([at + ring * r0, np.full(sides + 1, z + h0)]), np.column_stack([at + ring * r1, np.full(sides + 1, z + h1)])])
        normal = np.tile(np.column_stack([ring * n[0], np.full(sides + 1, n[1])]), (2, 1))
        i = np.arange(sides)
        t = np.concatenate([np.column_stack([i, i + 1, i + sides + 2]), np.column_stack([i, i + sides + 2, i + sides + 1])])
        batch.add(material, p, normal, np.zeros((len(p), 2)), t, tint)


def lamp_post(batch, at, z, along):
    spin(batch, "metal", at, z, [(.17, 0), (.17, .10), (.13, .16), (.12, .75), (.14, .80), (.075, .92), (.055, 1.4), (.045, 3.6), (.07, 3.66), (.04, 3.74), (.04, 3.95)], IRON)
    spin(batch, "metal", at, z, [(.05, 3.93), (.13, 3.99), (.13, 4.02)], IRON, 6)
    spin(batch, "lantern", at, z, [(.12, 4.02), (.20, 4.44)], (.9, .9, .85), 6)
    spin(batch, "metal", at, z, [(.23, 4.43), (.23, 4.47), (.10, 4.66), (.05, 4.70), (.03, 4.82), (.0, 4.86)], IRON, 6)
    f = Frame(batch, at - along * .35, along, z)
    f.box("metal", 0, .7, 3.50, 3.54, -.015, .015, IRON, "flrtb")


def bollard(batch, at, z):
    spin(batch, "metal", at, z, [(.095, 0), (.095, .08), (.070, .12), (.060, .70), (.085, .74), (.085, .80), (.055, .84), (.075, .92), (.05, .99), (.0, 1.01)], IRON, 10)
    spin(batch, "plain", at, z, [(.0635, .60), (.0625, .68)], (.8, .8, .78), 10)


def bin_(batch, at, z):
    spin(batch, "metal", at, z, [(.24, 0), (.26, .06), (.26, .86), (.28, .90), (.28, .96)], IRON, 14)
    spin(batch, "metal", at, z, [(.28, 1.16), (.27, 1.24), (.16, 1.33), (.0, 1.36)], IRON, 14)
    spin(batch, "metal", at, z, [(.05, .9), (.05, 1.2)], IRON, 6)
    spin(batch, "plain", at, z, [(.262, .70), (.262, .74)], (.55, .42, .12), 14)


def bench(batch, at, z, along):
    f = Frame(batch, at - along * .85, along, z)
    for u in (.05, .82, 1.6):
        f.box("metal", u, u + .05, 0, .42, -.25, .22, IRON, "flrt"), f.box("metal", u, u + .05, .4, .86, -.30, -.25, IRON, "flrt")
    for i in range(4):
        f.box("wood", 0, 1.7, .42, .455, -.22 + i * .115, -.13 + i * .115, WOOD, "flrtb")
    for i in range(3):
        f.box("wood", 0, 1.7, .54 + i * .12, .63 + i * .12, -.29, -.255, WOOD, "flrtb")


def planter(batch, at, z, along, rng):
    f = Frame(batch, at - along * .6, along, z)
    f.box("wood", 0, 1.2, 0, .5, -.28, .28, (.07, .06, .05), "flrtb")
    back = Frame(batch, at + along * .6, -along, z)
    back.rect("wood", 0, 1.2, 0, .5, .28, (.07, .06, .05))
    for _ in range(70):
        u, w, h = rng.uniform(.04, 1.16), rng.uniform(-.25, .25), rng.uniform(.5, .82)
        s = rng.uniform(.03, .06)
        tint = rng.choice(((.10, .20, .05), (.08, .17, .05), (.12, .24, .07), (.55, .05, .09), (.65, .38, .48), (.6, .57, .5)))
        f.quad("plain", [(u - s, h - s, w + s), (u + s, h - s, w), (u + s, h + s, w - s), (u - s, h + s, w)], tint)


def furnish(batch, line, lanes, walk, solid, height, kerb, bays):
    """Place everything along the route, only where there's pavement for it. Returns collision circles as (x, y, radius)."""
    rng, blocks = random.Random(7), []
    if not any(batch.near(p, 80) for p in line.segmentize(20).coords):
        return blocks
    free = walk.difference(solid.buffer(.55)).difference(lanes.buffer(.22))

    def spot(s, side, off):
        s = min(s, line.length - .5)
        p, q = line.interpolate(s), line.interpolate(s + .5)
        d = np.array([q.x - p.x, q.y - p.y])
        d = d / np.linalg.norm(d)
        n = np.array([-d[1], d[0]]) * side
        for extra in np.arange(0, 1.8, .15):
            at = np.array([p.x, p.y]) + n * (off + extra)
            if free.contains(Point(at)):
                return at, float(height(at)[0]) + kerb, d
        return None

    def place(s, side, off, make, radius, *args):
        found = spot(s, side, off)
        if found is None or any(np.hypot(*(found[0] - b[:2])) < radius + b[2] + .5 for b in map(np.array, blocks)):
            return
        at, z, d = found
        make(batch, at, z, *(d * (side if a == "face" else 1) for a in args if a in ("along", "face")), *(a for a in args if a not in ("along", "face")))
        blocks.append((round(float(at[0]), 2), round(float(at[1]), 2), radius))

    for i, s in enumerate(np.arange(14, line.length - 5, 27)):
        place(s, 1 if i % 2 else -1, 3.05, lamp_post, .15, "along")
    for s in np.arange(208, line.length - 6, 2.4):
        for side in (1, -1):
            if (int(s / 17) + (side > 0)) % 3 == 0:
                place(s, side, 2.98, bollard, .09)
    for s in np.arange(222, line.length, 58):
        place(s, rng.choice((1, -1)), 3.3, bin_, .28)
        place(s + 21, -1, 3.7, bench, .8, "face")
    for s in np.arange(236, line.length, 34):
        place(s, rng.choice((1, -1)), 3.5, planter, .6, "along", random.Random(int(s)))

    # Double yellow lines beside the kerbs, except along parking bays.
    for inset in (.38, .56):
        edge = lanes.buffer(-inset).boundary.intersection(line.buffer(6.5)).difference(bays)
        for g in getattr(edge, "geoms", [edge]):
            if g.length > 2:
                flat_polygon(batch, "marking", g.segmentize(1.0).buffer(.032, cap_style="flat"), lambda p: height(p) + .006, (.62, .43, .06))
    return blocks
