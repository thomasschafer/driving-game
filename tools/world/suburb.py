"""Street lights and parked cars outside the town centre."""
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from furniture import spin
from ground import KERB, polylines
from kit import Frame
from parking import HOME_PLATES, HOMES, SIZES, Fleet, outline
from roads import unit
from streets import WIDTHS, frame_at, seeded

STEEL = (.20, .215, .22)
# Oncoming traffic needs somewhere to pull in: this many metres of road with nobody parked on either side, and how often.
ROOM, STEEPEST_PARKED = 2.9, .135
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


def lights(batch, layout, height, kerb):
    """A lamp post every 31 m or so along streets with homes on them, on alternate sides. Lanes have none."""
    posts, free = [], layout.walk.difference(layout.solid.buffer(.4))
    shapely.prepare(free)
    for road in layout.streets:
        line, driven = road.line, layout.driven.buffer(1).contains(road.line.interpolate(.5, normalized=True))
        # Closes have a post further apart than through roads do.
        step = 31 if road.rank >= 4 or driven else 38
        for i, s in enumerate(np.arange(16 if line.length > 40 else line.length / 2, line.length - 8, step)):
            p, d, n = frame_at(line, s)
            if not batch.near(p) or layout.town.distance(Point(p)) < 6 or not (driven or road.at(road.built, s) >= 3.5):
                continue
            side = 1 if i % 2 else -1
            for out in np.arange(road.width / 2 - .3, road.width / 2 + 2.6, .2):
                at = p + n * side * out
                if free.contains(Point(at)) and layout.lanes.distance(Point(at)) > .4:
                    street_light(batch, at, float(height(at)[0]) + kerb, -n * side)
                    posts.append((round(float(at[0]), 2), round(float(at[1]), 2), .11))
                    break
    return posts


@dataclass
class Space:
    """Somewhere along a street that a car might be parked."""
    s: float
    side: int
    kind: str
    plate: tuple


def spaces(road):
    """
    Where cars may be left along a street, on one side at a time, with room for drivers to cross over between them. They
    depend on nothing but the street, so every tile that it passes through agrees on them.
    """
    rng, out = road.rng("parked"), []
    fleet = Fleet(rng, HOMES, HOME_PLATES)
    s, side = 14.0, rng.choice((1, -1))
    while s < road.line.length - 14:
        for _ in range(rng.randint(2, 6)):
            s += rng.uniform(5.6, 7.2)
            out.append(Space(s, side, fleet.kind(), (rng.random(), rng.random())))
        s += rng.uniform(8, 30)
        if rng.random() < .5:
            side, s = -side, s + 16
    return [space for space in out if space.s < road.line.length - 14]


def parked(batch, world, layout, height, clearway):
    """Cars left along residential roads, with passing places, clear of junctions, drives and `clearway`."""
    cars = []
    others = [LineString(r["pts"]) for r in world["roads"] if r["tags"]["highway"] in WIDTHS]
    tree = shapely.STRtree(others)
    drives = shapely.STRtree([d[0] for d in layout.drives])
    shapely.prepare(clearway)
    for road in layout.streets:
        line, width = road.line, road.width
        if road.rank != 3 and not (road.rank == 4 and layout.driven.distance(line) < 1) or width < 5:
            continue
        for space in spaces(road):
            s, side, kind = space.s, space.side, space.kind
            p, d, n = frame_at(line, s)
            if not batch.near(p, 12) or layout.town.distance(Point(p)) < 25 or road.at(road.built, s) < 4:
                continue
            rng = road.rng("car", round(s, 1))
            spot = Point(p + n * side * (width / 2 + 1))
            clear = all(turn(d, np.subtract(others[i].coords[-1], others[i].coords[0]) / max(others[i].length, 1)) < .35 for i in tree.query(spot.buffer(8), predicate="intersects"))
            bend = max(turn(frame_at(line, np.clip(s + a, 1, line.length - 1))[1], d) for a in (-14, -8, 8, 14))
            if bend > .22 or not clear or layout.decks.distance(Point(p)) < 12 or rng.random() < .1:
                continue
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
            up = rng.random() < .2 and all(abs((s - 16 + k / 2) % k - k / 2) > length / 2 + .5 for k in (31, 38)) and all(layout.walk.contains(q) for q in beside)
            at = p + n * side * (width / 2 - wide / 2 + (over if up else -rng.uniform(.06, .24)))
            car = Fleet(rng, HOMES, HOME_PLATES).car(kind, at, heading, height, KERB if up else 0, side * facing, space.plate)
            shape = Polygon(outline(car))
            # Nobody blocks a drive, another road or the way past.
            if abs(car["pitch"]) < STEEPEST_PARKED and not clearway.intersects(shape) and not len(drives.query(shape.buffer(1.2), predicate="intersects")) and passable(layout, road, s, shape) and not across(others, tree, line, shape):
                cars.append(car)
    return cars


def passable(layout, road, s, shape):
    """Whether there's room to drive past something beside a street."""
    for e in (-2, 0, 2):
        p, _, n = frame_at(road.line, float(np.clip(s + e, 1, road.line.length - 1)))
        free = LineString([p - n * 6, p + n * 6]).intersection(layout.lanes).difference(shape)
        if max((g.length for g in polylines(free) if g.distance(Point(p)) < 2.5), default=0) < ROOM:
            return False
    return True


def across(others, tree, line, shape):
    """Whether something is in the way of a road that isn't the one it's beside."""
    return any(others[i].distance(shape) < 1.6 and not line.buffer(.1).contains(others[i]) for i in tree.query(shape.buffer(1.6), predicate="intersects"))


def on_drives(batch, layout, plots, height):
    """Cars at home on their owners' drives, nose in or backed in."""
    cars = []
    for plot in plots:
        if plot.drive is None:
            continue
        s, half, stop = plot.drive
        middle = plot.at(s, stop / 2)
        rng = seeded("drive", *np.round(middle, 1).tolist())
        if not batch.near(middle, 12) or stop < 5 or rng.random() > .42:
            continue
        kind = Fleet(rng, HOMES, HOME_PLATES).kind()
        length, wide, _ = SIZES[kind]
        if stop < length + .7 or half < wide / 2 + .15:
            continue
        inward = unit(plot.at(s, 1.0) - plot.at(s, 0.0))
        at = plot.at(s, length / 2 + rng.uniform(.4, max(.41, stop - length - .3)))
        heading = np.arctan2(inward[1], inward[0]) + (np.pi if rng.random() < .3 else 0) + rng.gauss(0, .02)
        car = Fleet(rng, HOMES, HOME_PLATES).car(kind, at, heading, height, plate=(rng.random(), rng.random()))
        # Nobody could leave a car on a steeper slope than this.
        if max(abs(car["pitch"]), abs(car["roll"])) < STEEPEST_PARKED and layout.solid.distance(shape := Polygon(outline(car))) > .25 and not layout.lanes.intersects(shape):
            cars.append(car)
    return cars
