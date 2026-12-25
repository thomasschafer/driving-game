"""Street lights and parked cars outside the town centre."""
import random

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from furniture import spin
from ground import KERB, road_width
from kit import Frame
from parking import HOME_PLATES, HOMES, SIZES, Fleet, frame_at, outline

STEEL = (.20, .215, .22)
# Oncoming traffic needs somewhere to pull in: this many metres of road with nobody parked on either side, and how often.
PASSING_PLACE, PASSING_EVERY = 15.0, 55.0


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


def parked(world, layout, height, clearway):
    """Cars left along residential roads, on one side at a time, with passing places, clear of junctions and of `clearway`."""
    rng, find, cars = random.Random(5), width_at(world), []
    fleet = Fleet(rng, HOMES, HOME_PLATES)
    others = [LineString(r["pts"]) for r in world["roads"] if r["tags"]["highway"] in ("primary", "tertiary", "unclassified", "residential", "service")]
    tree = shapely.STRtree(others)
    shapely.prepare(clearway)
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
                if bend > .22 or tags["highway"] == "primary" or width < 5 or not clear or layout.decks.distance(Point(p)) < 12 or rng.random() < .1:
                    continue
                kind = fleet.kind()
                length, wide, _ = SIZES[kind]
                if abs(s % PASSING_EVERY - PASSING_EVERY / 2) < (PASSING_PLACE + length) / 2:
                    continue
                heading = np.arctan2(d[1], d[0]) + rng.gauss(0, .035 if rng.random() < .15 else .012)
                # Most people stop facing the way they were driving, on the left.
                facing = side if rng.random() < .75 else -side
                heading += 0 if facing > 0 else np.pi
                # Some leave two wheels on the pavement, though not where a street light may stand.
                over = rng.uniform(.32, .50)
                beside = [Point(p + d * k + n * side * (width / 2 + over)) for k in (-length / 2, 0, length / 2)]
                up = rng.random() < .2 and abs((s - 16 + 15.5) % 31 - 15.5) > length / 2 + .5 and all(layout.walk.contains(q) for q in beside)
                at = p + n * side * (width / 2 - wide / 2 + (over if up else -rng.uniform(.06, .24)))
                car = fleet.car(kind, at, heading, height, KERB if up else 0, side * facing)
                if not clearway.intersects(Polygon(outline(car))):
                    cars.append(car)
            s += rng.uniform(8, 30)
            if rng.random() < .5:
                # Room for drivers to cross from one side of the road to the other between the parked cars.
                side, s = -side, s + 16
    return cars
