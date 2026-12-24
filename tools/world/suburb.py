"""Street lights and parked cars outside the town centre."""
import random

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from furniture import spin
from ground import road_width
from kit import Frame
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
