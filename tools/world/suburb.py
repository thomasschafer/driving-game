"""What lines the roads outside the town centre: street lights, road markings, hedges, garden walls and parked cars."""
import random

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from furniture import spin
from ground import PAVEMENT, road_width
from kit import Frame, flat_polygon
from parking import PAINTS, SIZES, frame_at

STEEL = (.20, .215, .22)


def turn(a, b):
    """Sine of the angle between two directions."""
    return abs(a[0] * b[1] - a[1] * b[0])


def street_light(batch, at, z, towards):
    spin(batch, "metal", at, z, [(.095, 0), (.095, 1.1), (.06, 1.2), (.045, 7.4)], STEEL, 8)
    f = Frame(batch, at, towards, z + 7.35)
    f.box("metal", 0, 1.15, 0, .05, -.025, .025, STEEL, "ftb"), f.box("metal", .75, 1.35, -.03, .07, -.10, .10, STEEL, "flrtb")
    back = Frame(batch, at + np.array(towards) * 1.35, -np.array(towards), z + 7.35)
    back.rect("metal", 0, .6, -.03, .07, .10, STEEL)


def width_at(world):
    """The width of the road under a point on its centre line."""
    roads = [(LineString(r["pts"]), road_width(r), r["tags"]) for r in world["roads"] if r["tags"]["highway"] in ("primary", "tertiary", "unclassified", "residential")]
    tree = shapely.STRtree([r[0] for r in roads])
    return lambda p: roads[tree.nearest(Point(p))]


def markings(batch, world, layout, height):
    """Broken centre lines on two-way roads, and zebra or signal crossings where the map has them."""
    find, white = width_at(world), (.60, .60, .57)
    level = lambda q: height(q) + .006
    paths = [LineString(r["pts"]) for r in world["roads"] if r["tags"]["highway"] in ("primary", "tertiary", "unclassified", "residential")]
    crossings = [np.array(p["p"]) for p in world["points"] if p["tags"].get("highway") == "crossing"]
    for name, line in layout.lines.items():
        if name == "town":
            continue
        for s in np.arange(6, line.length - 6, 6.0):
            p, d, n = frame_at(line, s)
            _, width, tags = find(p)
            turning = turn(d, frame_at(line, min(s + 5, line.length - 1))[1]) > .5
            junction = sum(path.distance(Point(p)) < 6.5 for path in paths) > 3
            if width < 5.5 or tags.get("oneway") == "yes" or turning or junction or any(np.hypot(*(p - c)) < 5 for c in crossings):
                continue
            flat_polygon(batch, "marking", LineString([p - d * 1.0, p + d * 1.0]).buffer(.05, cap_style="flat"), level, white)
        for c in crossings:
            s = line.project(Point(c))
            if line.distance(Point(c)) > 3 or not 4 < s < line.length - 4:
                continue
            p, d, n = frame_at(line, s)
            half = find(p)[1] / 2
            for k in np.arange(-half + .3, half - .2, 1.1):
                flat_polygon(batch, "marking", LineString([p + n * k - d * 1.2, p + n * k + d * 1.2]).buffer(.27, cap_style="flat"), level, white)


def edges(batch, world, layout, height, rng):
    """Hedges and low walls along the backs of the pavements, with gaps for drives."""
    near = layout.everything.difference(layout.town.buffer(25)).buffer(26)
    back = layout.lanes.buffer(PAVEMENT + .25).boundary.intersection(near).difference(unary_union([layout.solid.buffer(1.2), layout.decks.buffer(1), layout.water.buffer(1)]))
    blocked = unary_union([layout.lanes.buffer(PAVEMENT + .1), layout.town.buffer(26)])
    walls = []
    for path in getattr(back, "geoms", [back]):
        if path.geom_type != "LineString" or path.length < 3:
            continue
        s = rng.uniform(0, 2)
        while s < path.length - 2:
            length = min(rng.uniform(5, 13), path.length - s)
            pts = np.array([path.interpolate(d).coords[0] for d in np.linspace(s, s + length, max(2, int(length / 2)))])
            s += length + rng.uniform(2.6, 4.2)
            kind = rng.choices(("hedge", "wall", "fence", "open"), (.42, .27, .11, .20))[0]
            if kind == "open" or LineString(pts).intersects(blocked):
                continue
            tall = {"hedge": rng.uniform(.9, 1.9), "wall": rng.uniform(.55, 1.0), "fence": 1.0}[kind]
            for p, q in zip(pts[:-1], pts[1:]):
                w = float(np.linalg.norm(q - p))
                z = float(height([(p + q) / 2])[0])
                for a, b in ((p, q), (q, p)):
                    f = Frame(batch, a, b - a, z)
                    if kind == "hedge":
                        k = rng.uniform(.8, 1.1)
                        f.quad("hedge", [(-.05, -.1, .36), (w + .05, -.1, .36), (w + .05, tall - .1, .30), (-.05, tall - .1, .30)], (k, k, k), [(0, 0), (w, 0), (w, tall), (0, tall)])
                        f.quad("hedge", [(-.05, tall - .1, .30), (w + .05, tall - .1, .30), (w + .05, tall, 0), (-.05, tall, 0)], (k, k, k), [(0, 0), (w, 0), (w, .4), (0, .4)])
                    elif kind == "wall":
                        f.box("brick_old", 0, w, -.2, tall, 0, .11, (.95, .9, .86), "f")
                        f.box("concrete", 0, w, tall, tall + .06, 0, .15, (.7, .66, .6), "ftb")
                    else:
                        f.box("plain", 0, w, .30, .38, 0, .02, (.75, .74, .70), "ftb"), f.box("plain", 0, w, .78, .86, 0, .02, (.75, .74, .70), "ftb")
                        for u in np.arange(.06, w, .14):
                            f.rect("plain", u, u + .075, .05, tall, .035, (.78, .77, .73))
                if kind == "hedge":
                    for a, b in ((pts[0], pts[1]), (pts[-1], pts[-2])):
                        d = (b - a) / np.linalg.norm(b - a)
                        f = Frame(batch, a + np.array([-d[1], d[0]]) * .33, np.array([d[1], -d[0]]), z)
                        f.rect("hedge", 0, .66, -.1, tall - .05, .05)
            walls.append(LineString(pts))
    return walls


def lights(batch, layout, height, kerb):
    posts, free = [], layout.walk.difference(layout.solid.buffer(.4))
    for name, line in layout.lines.items():
        if name == "town":
            continue
        for i, s in enumerate(np.arange(16, line.length - 8, 31)):
            side = 1 if i % 2 else -1
            p, d, n = frame_at(line, s)
            for out in np.arange(2.6, 5.4, .2):
                at = p + n * side * out
                if free.contains(Point(at)) and layout.lanes.distance(Point(at)) > .4:
                    street_light(batch, at, float(height(at)[0]) + kerb, -n * side)
                    posts.append((round(float(at[0]), 2), round(float(at[1]), 2), .11))
                    break
    return posts


def parked(world, layout, height):
    """Cars left along residential roads, on one side at a time, clear of junctions."""
    rng, find, cars = random.Random(5), width_at(world), []
    others = [LineString(r["pts"]) for r in world["roads"] if r["tags"]["highway"] in ("primary", "tertiary", "unclassified", "residential", "service")]
    tree = shapely.STRtree(others)
    for name, line in layout.lines.items():
        if name == "town":
            continue
        s, side = 20.0, 1
        while s < line.length - 20:
            run = rng.randint(2, 6)
            for _ in range(run):
                s += rng.uniform(5.6, 7.2)
                if s > line.length - 20:
                    break
                p, d, n = frame_at(line, s)
                _, width, tags = find(p)
                spot = Point(p + n * side * (width / 2 + 1))
                clear = all(turn(d, np.subtract(others[i].coords[-1], others[i].coords[0]) / max(others[i].length, 1)) < .35 for i in tree.query(spot.buffer(8), predicate="intersects"))
                bend = max(turn(frame_at(line, np.clip(s + a, 1, line.length - 1))[1], d) for a in (-14, -8, 8, 14))
                if bend > .22 or tags["highway"] == "primary" or width < 5 or not clear or layout.decks.distance(Point(p)) < 12 or rng.random() < .2:
                    continue
                kind = rng.choices(list(SIZES), (.34, .16, .28, .16, .06))[0]
                at = p + n * side * (width / 2 - SIZES[kind][1] / 2 - rng.uniform(.08, .22))
                heading = np.arctan2(d[1], d[0]) + rng.choice((0, 0, np.pi)) + rng.gauss(0, .015)
                ahead = np.array([np.cos(heading), np.sin(heading)])
                h = [float(height(at + ahead * a)[0]) for a in (1.4, -1.4)]
                cars.append(dict(type=kind, x=round(float(at[0]), 3), y=round(float(at[1]), 3), z=round(sum(h) / 2, 3), heading=round(float(heading), 4), pitch=round(float(np.arctan2(h[0] - h[1], 2.8)), 4),
                                 colour=rng.choices([c for c, _ in PAINTS], [w for _, w in PAINTS])[0]))
            s += rng.uniform(12, 45)
            side = -side if rng.random() < .5 else side
    return cars
