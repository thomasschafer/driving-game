"""The railway: its track and fences, the bridges that carry it over roads, and the one road that passes over another."""
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from ground import polylines
from kit import Frame
from roads import along, left, level_crossings, unit

STEEL, BRICK, STONE = (.20, .215, .22), (.70, .60, .54), (.72, .68, .60)
HEADROOM, DEEP, PARAPET = 4.6, .95, 1.25


@dataclass
class Crossing:
    """Where the railway passes over a road: a deck `long` metres long and `wide` wide, whose top is at height z."""
    middle: np.ndarray
    ahead: np.ndarray         # Along the rails.
    long: float
    wide: float
    z: float
    road: float               # The road's own height.


def crossings(layout, height):
    """The railway bridges over roads, one for each road however many tracks there are."""
    out, flat = [], level_crossings(layout)
    paved = unary_union([layout.lanes, layout.walk.intersection(layout.lanes.buffer(2.5))]).buffer(.35)
    for street in [s.line for s in layout.streets]:
        hits = [(p, rail) for rail in layout.rails for p in getattr(rail.intersection(street), "geoms", [rail.intersection(street)]) if p.geom_type == "Point"]
        hits = [(p, rail) for p, rail in hits if not layout.decks.intersects(p.buffer(2)) and all(p.distance(q) > 3 for q in flat)]
        while hits:
            first = hits[0][0]
            group = [h for h in hits if h[0].distance(first) < 14]
            hits = [h for h in hits if h[0].distance(first) >= 14]
            middle = np.mean([h[0].coords[0] for h in group], 0)
            d = along(group[0][1], group[0][1].project(group[0][0]), 6)[1]
            across = [(np.array(p.coords[0]) - middle) @ left(d) for p, _ in group]
            chord = LineString([middle - d * 30, middle + d * 30]).intersection(paved)
            chord = min(polylines(chord), key=lambda g: g.distance(Point(middle)), default=None)
            if chord is None:
                continue
            a, b = sorted(float((np.array(c) - middle) @ d) for c in chord.coords)[::len(chord.coords) - 1]
            road = float(height([middle])[0])
            banks = [float(np.max(height.low([middle + d * (e + k * s)  for s in (8, 12, 16)]))) for e, k in ((a, -1), (b, 1))]
            out.append(Crossing(middle + d * (a + b) / 2, d, b - a, max(across) - min(across) + 5.0, max(road + HEADROOM + DEEP, float(np.mean(banks))), road))
    return out


class Level:
    """How high a railway line is along its length: level with the ground, and straight across bridges and the dips beside them."""

    def __init__(self, rail, height, crossings):
        self.rail, self.s = rail, np.arange(0, rail.length + 2, 2)
        self.z = height.low(shapely.get_coordinates(shapely.line_interpolate_point(rail, np.minimum(self.s, rail.length))))
        for c in crossings:
            at = rail.project(Point(c.middle))
            if rail.distance(Point(c.middle)) > c.wide:
                continue
            gap, half = np.abs(self.s - at), c.long / 2 + 6
            share = np.clip((half + 45 - gap) / 45, 0, 1)
            self.z = np.where(gap < half, c.z, self.z + (np.maximum(c.z, self.z) - self.z) * share * share * (3 - 2 * share))

    def __call__(self, p):
        return float(np.interp(self.rail.project(Point(p)), self.s, self.z))


ARCHED = 11.5                 # Spans up to this are brick arches. Longer ones are steel.


def arch(batch, c):
    """A brick arch through the embankment, with wing walls. Returns the lines of its sides."""
    n, reach, wing = left(c.ahead), c.long / 2, 7.0
    spring, crown = c.road + 2.3, min(c.z - .9, c.road + 5.4)
    curve = [(np.cos(t) * reach, spring + np.sin(t) * (crown - spring)) for t in np.linspace(np.pi, 0, 15)]
    top = c.z + PARAPET - .2
    for way, out in ((c.ahead, -n), (-c.ahead, n)):
        f = Frame(batch, c.middle + out * c.wide / 2, way, 0)
        for (a, za), (b, zb) in zip(curve[:-1], curve[1:]):
            f.quad("brick_dark", [(a, za, 0), (b, zb, 0), (b, top, 0), (a, top, 0)], BRICK, [(a, za), (b, zb), (b, top), (a, top)])
            # A ring of bricks on edge, standing a little proud.
            k = 1.10
            f.quad("brick_red", [(a, za, .04), (b, zb, .04), (b * k, spring + (zb - spring) * k + .05, .04), (a * k, spring + (za - spring) * k + .05, .04)], (.70, .56, .50))
        for u0, u1 in ((-reach - wing, -reach), (reach, reach + wing)):
            f.rect("brick_dark", u0, u1, c.road - .6, top, 0, BRICK)
        f.box("concrete", -reach - wing - .1, reach + wing + .1, top, top + .22, -.42, .12, STONE, "flrtb"), f.box("brick_dark", -reach - wing, reach + wing, c.z - .15, c.z + .05, 0, .09, BRICK, "ftb")
        back = Frame(batch, c.middle + out * (c.wide / 2 - .36), -way, 0)
        back.rect("brick_dark", -reach - wing, reach + wing, c.z - .4, top, 0, BRICK)
    # The barrel, seen from inside, and the walls that it springs from.
    f = Frame(batch, c.middle, c.ahead, 0)
    half = c.wide / 2
    for (a, za), (b, zb) in zip(curve[:-1], curve[1:]):
        f.quad("brick_dark", [(b, zb, -half), (b, zb, half), (a, za, half), (a, za, -half)], (.52, .45, .42), [(0, zb * 2), (c.wide, zb * 2), (c.wide, za * 2), (0, za * 2)])
    for sign in (1, -1):
        g = Frame(batch, c.middle + c.ahead * sign * reach + n * sign * half, -n * sign, c.road)
        g.rect("brick_dark", 0, c.wide, -.6, spring - c.road, 0, (.58, .50, .46))
    f.box("concrete", -reach - 3, reach + 3, c.z - .06, c.z, -half + .3, half - .3, (.35, .33, .30), "t")
    side = n * (half + .1)
    ends = [LineString([c.middle + c.ahead * k * reach - side, c.middle + c.ahead * k * reach + side]) for k in (1, -1)]
    return ends + [LineString([c.middle + n * s * half + c.ahead * k * reach, c.middle + n * s * half + c.ahead * k * (reach + wing)]) for s in (1, -1) for k in (1, -1)]


def girders(batch, c):
    """A plate girder deck on brick abutments. Returns the abutments' lines."""
    n = left(c.ahead)
    soffit, reach = c.z - DEEP, c.long / 2
    for way, out in ((c.ahead, -n), (-c.ahead, n)):
        # The outside of each girder, its parapet, and the inside that trains see.
        f = Frame(batch, c.middle + out * c.wide / 2 - way * (reach + 5), way, soffit)
        wide = 2 * reach + 10
        f.rect("metal", 5, wide - 5, 0, DEEP + PARAPET, .12, (.10, .16, .13)), f.box("metal", 5, wide - 5, 0, .12, 0, .26, (.09, .14, .12), "ftb"), f.box("metal", 4.7, wide - 4.7, DEEP + PARAPET, DEEP + PARAPET + .10, -.12, .26, (.09, .14, .12), "flrtb")
        for u in np.arange(6, wide - 5, 1.5):
            f.box("metal", u - .05, u + .05, .12, DEEP + PARAPET, .12, .22, (.09, .14, .12), "flr")
        for u0, u1 in ((0, 5), (wide - 5, wide)):
            f.rect("brick_dark", u0, u1, -(soffit - c.road) - .5, DEEP + PARAPET, .10, BRICK), f.box("concrete", u0, u1, DEEP + PARAPET, DEEP + PARAPET + .14, -.3, .18, STONE, "flrtb")
        back = Frame(batch, c.middle + out * (c.wide / 2 - .12) + way * (reach + 5), -way, soffit)
        back.rect("metal", 0, wide, DEEP - .1, DEEP + PARAPET, 0, (.10, .16, .13))
    under = Frame(batch, c.middle - c.ahead * reach, c.ahead, soffit)
    under.box("plain", 0, 2 * reach, 0, .01, -c.wide / 2, c.wide / 2, (.10, .10, .10), "b"), under.box("concrete", -5, 2 * reach + 5, DEEP - .06, DEEP, -c.wide / 2, c.wide / 2, (.35, .33, .30), "t")
    for k in np.arange(-c.wide / 2 + .8, c.wide / 2, 1.3):
        under.box("metal", 0, 2 * reach, -.0, .3, k - .1, k + .1, (.08, .12, .10), "fb")
    for sign in (1, -1):
        # The abutments, facing the road from either side.
        f = Frame(batch, c.middle + c.ahead * sign * reach + n * sign * c.wide / 2, -n * sign, c.road)
        f.rect("brick_dark", 0, c.wide, -.5, soffit - c.road, 0, BRICK), f.box("concrete", 0, c.wide, soffit - c.road - .35, soffit - c.road, 0, .15, STONE, "flrtb")
    side = n * c.wide / 2
    return [LineString([c.middle + c.ahead * k * reach - side, c.middle + c.ahead * k * reach + side]) for k in (1, -1)]


def flyover(batch, layout, height, road):
    """A footbridge-like deck that carries a private road over a public one. Nobody can drive on to it."""
    line = road.path
    ends = height(np.array([line.coords[0], line.coords[-1]]))
    pts = np.array([line.interpolate(s, normalized=True).coords[0] for s in np.linspace(0, 1, max(3, round(line.length / 4)))])
    t = np.linspace(0, 1, len(pts))
    under = max(float(np.max(height(pts[np.abs(t - .5) < .35]))) + 4.9, 0)
    z = ends[0] + (ends[1] - ends[0]) * t
    z = np.maximum(z, under - np.abs(t - .5) * 2 * max(under - max(ends), 0))
    half = road.width / 2 + .4
    for p, q, a, b in zip(pts[:-1], pts[1:], z[:-1], z[1:]):
        wide = float(np.linalg.norm(q - p))
        for x, y, lo, hi in ((p, q, a, b), (q, p, b, a)):
            out = -left(unit(y - x))
            f = Frame(batch, x + out * half, y - x, lo)
            f.u = np.array([*(y - x), hi - lo]) / wide
            f.rect("concrete", 0, wide, -.8, .1, 0, STONE), f.box("concrete", 0, wide, .95, 1.10, -.2, .05, STONE, "ftb"), f.rect("brick_old", 0, wide, .1, .95, -.02, (.92, .86, .80)), f.shifted(w=-.2).rect("brick_old", 0, wide, 0, .95, 0, (.92, .86, .80))
        f = Frame(batch, p, q - p, a)
        f.u = np.array([*(q - p), b - a]) / wide
        f.box("concrete", 0, wide, -.01, 0, -half, half, (.28, .28, .29), "t"), f.box("concrete", 0, wide, -.8, -.79, -half, half, (.5, .48, .45), "b")


def track(batch, layout, height, crossings):
    """Rails, conductor rails and sleepers."""
    street_ = unary_union([layout.lanes, layout.walk])
    shapely.prepare(street_)
    for rail in layout.rails:
        stops = np.linspace(0, rail.length, int(rail.length / 4) + 2)
        spots, level = [along(rail, s) for s in stops], Level(rail, height, crossings)
        for (p, d), (q, e) in zip(spots[:-1], spots[1:]):
            if not batch.near(p):
                continue
            crossing = street_.distance(Point((p + q) / 2)) < 1.4 and not layout.decks.intersects(Point((p + q) / 2).buffer(1))
            shine = (.16, .15, .14) if crossing else (.42, .38, .34)
            zp, zq = (float(height([a])[0]) + .014 if crossing else level(a) + .20 for a in (p, q))
            for off, wide, tint in ((.7525, .036, shine), (-.7525, .036, shine), *(() if crossing else ((1.18, .045, (.30, .20, .14)),))):
                a, b = p + left(d) * off, q + left(e) * off
                for k in ((1, -1) if not crossing else ()):
                    x, y = a + left(d) * k * wide, b + left(e) * k * wide
                    n = np.array([*(left(d) * k), 0])
                    quad = np.array([[*x, zp - .15], [*y, zq - .15], [*y, zq], [*x, zp]])
                    batch.add("metal", quad, [n] * 4, np.zeros((4, 2)), [[0, 2, 1], [0, 3, 2]] if k > 0 else [[0, 1, 2], [0, 2, 3]], (.10, .055, .035))
                quad = np.array([[*(a - left(d) * wide), zp], [*(b - left(e) * wide), zq], [*(b + left(e) * wide), zq], [*(a + left(d) * wide), zp]])
                batch.add("metal", quad, [[0, 0, 1]] * 4, np.zeros((4, 2)), [[0, 1, 2], [0, 2, 3]], tint)
        for s in np.arange(.3, rail.length, .74):
            p, d = along(rail, s)
            if batch.near(p, 0) and (not street_.intersects(Point(p).buffer(1.3)) or layout.decks.intersects(Point(p).buffer(1))):
                f = Frame(batch, p - left(d) * 1.25, left(d), level(p) + .05)
                f.box("plain", 0, 2.5, -.02, .06, -.12, .12, (.30, .28, .25), "ft")


def fence(batch, layout, height):
    """Steel palings along both sides of the railway, wherever nothing else keeps people off it. Returns the lines they stand on."""
    if layout.ballast.is_empty:
        return []
    line = layout.ballast.buffer(2.6).boundary.difference(unary_union([layout.lanes.buffer(3.0), layout.walk.buffer(.6), layout.solid.buffer(.6), layout.decks.buffer(1), layout.water, layout.region.boundary.buffer(.5)]))
    lines, seen = [], layout.everything.buffer(45)
    shapely.prepare(seen)
    for path in polylines(shapely.line_merge(line)):
        if path.length < 3:
            continue
        path = path.simplify(.1)
        lines.append(path)
        pts = np.array([path.interpolate(s).coords[0] for s in np.linspace(0, path.length, max(2, round(path.length / 2.75) + 1))])
        z = height(pts)
        for p, q, a, b in zip(pts[:-1], pts[1:], z[:-1], z[1:]):
            if not batch.near(p):
                continue
            wide = float(np.linalg.norm(q - p))
            for x, y, lo, hi in ((p, q, a, b), (q, p, b, a)):
                f = Frame(batch, x, y - x, lo)
                f.u = np.array([*(y - x), hi - lo]) / wide
                for v in (.45, 1.45):
                    f.rect("metal", 0, wide, v, v + .06, .012, STEEL)
                if x is p:
                    f.rect("metal", -.05, .05, -.2, 1.85, .02, STEEL)
                    for u in np.arange(.2, wide, .2 if seen.intersects(Point(p)) else .55):
                        f.rect("metal", u - .036, u + .036, .06, 1.8, .025, STEEL)
    return lines


def build(batch, layout, height):
    """Everything to do with the railway in one tile. Returns the lines that cars can't cross."""
    for road in layout.flyovers:
        flyover(batch, layout, height, road)
    if not layout.rails:
        return []
    over, lines = crossings(layout, height), []
    for c in over:
        with batch.whole(c.middle):
            lines += (arch if c.long < ARCHED else girders)(batch, c)
    track(batch, layout, height, over)
    return lines + fence(batch, layout, height)
