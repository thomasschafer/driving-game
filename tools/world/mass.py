"""Plain buildings: everything off the main route, and the backs of the buildings on it."""
import random

import mapbox_earcut as earcut
import numpy as np
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import split

from kit import Frame


def mass(batch, poly, ground, eaves, ridge, angle, wall, roof, tint, skip=lambda p, q: False, windows=False, seed=0):
    """A plain building: walls, with a ridged roof along `angle` whose slopes follow any footprint."""
    rng = random.Random(seed)
    poly = poly if poly.exterior.is_ccw else Polygon(poly.exterior.coords[::-1])
    axis = np.array([np.cos(angle), np.sin(angle)])
    across = np.array([-axis[1], axis[0]])
    pts = np.array(poly.exterior.coords)[:-1]
    offset = pts @ across
    middle, half = (offset.min() + offset.max()) / 2, max((offset.max() - offset.min()) / 2, .5)
    rise = min(ridge - eaves, half * 1.1)
    z = lambda p: eaves + rise * (1 - np.abs(np.atleast_2d(p) @ across - middle) / half)
    c = np.array(poly.centroid.coords[0])
    c = c + across * (middle - c @ across)
    halves = split(poly, LineString([c - axis * 200, c + axis * 200])) if rise > .4 else MultiPolygon([poly])
    k = rng.uniform(.8, 1.05)
    slope = np.hypot(1, rise / half)
    for g in halves.geoms:
        p = np.array(g.exterior.coords)[:-1]
        side = np.sign(np.array(g.centroid.coords[0]) @ across - middle) or 1
        n = np.array([*(across * side * rise / half), 1.0])
        n /= np.linalg.norm(n)
        t = earcut.triangulate_float64(p, np.array([len(p)], "u4")).reshape(-1, 3)
        v = np.column_stack([p, z(p)])
        face = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        t[face[:, 2] < 0] = t[face[:, 2] < 0][:, [0, 2, 1]]
        batch.add(roof if rise > .4 else "lead", v, [n] * len(p), np.column_stack([p @ axis, (middle + half * side - p @ across) * side * slope]), t, (k, k * .97, k * .93))
    for p, q in zip(pts, np.roll(pts, -1, 0)):
        if np.linalg.norm(q - p) < .05 or skip(p, q):
            continue
        f = Frame(batch, p, q - p, ground - .6)
        w = np.linalg.norm(q - p)
        tops = [(0, z(p)[0] - ground + .6), (w, z(q)[0] - ground + .6)]
        dp, dq = p @ across - middle, q @ across - middle
        if dp * dq < 0:
            tops.insert(1, (w * dp / (dp - dq), eaves + rise - ground + .6))
        f.polygon(wall, [(0, 0), (w, 0), *tops[::-1]], 0, tint)
        if windows and w > 2.6:
            for level in range(max(1, int((eaves - ground) / 2.7))):
                for i in range(max(1, int(w / 3.0))):
                    u, v = w * (i + .5) / max(1, int(w / 3.0)), .6 + level * 2.7 + .95
                    if v + 1.3 > eaves - ground + .5:
                        continue
                    f.box("plain", u - .56, u + .56, v - .06, v + 1.36, 0, .02, (.84, .83, .79), "flrtb")
                    f.rect("glass", u - .5, u + .5, v, v + 1.3, .024, (1, 1, 1), [(0, 0), (1, 0), (1, 1), (0, 1)], rng.random())
                    f.box("plain", u - .02, u + .02, v, v + 1.3, .024, .04, (.84, .83, .79), "flr")
                    f.box("plain", u - .5, u + .5, v + .62, v + .67, .024, .04, (.84, .83, .79), "ftb")
