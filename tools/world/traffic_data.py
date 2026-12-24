"""
Lanes for the moving traffic: public/assets/traffic.json. Run it after build_street.py, as the lanes go round the parked cars.

traffic_data.py [--plot OUT.png] also draws the lanes.

A path is what the middle of a car's rear axle follows. "Roads" run between junctions and "turns" cross them. Each is a uniform
cubic B-spline whose last three control points are the first three of whatever follows it, which keeps the steering smooth from
one to the next. Two paths that can't both be used at once share a "zone", given as how far along each a car is in the other's way.
"""
import base64
import heapq
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import rasterio
import shapely
from rasterio.features import rasterize
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve
from shapely import STRtree
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box
from shapely.ops import linemerge, unary_union

from ground import Layout, Terrain, add_bridges, road_width
from parking import outline

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from frontage import load
from routes import everything, lines

ASSETS = __import__("pathlib").Path(__file__).resolve().parents[2] / "public" / "assets"
SPACING = 2.0
# The widest car, measured from its rear axle, and what it leaves to a car coming the other way.
FRONT, REAR, HALF = 3.96, 1.12, .985
MARGIN = .12
OUT_TO = 222.0                # Metres from the driven roads that other roads are followed, just short of where they stop being drawn.
SPEEDS = {"primary": 13.0, "tertiary": 12.2, "unclassified": 11.0, "residential": 10.5}
TOWN_SPEED = 7.2
SIDEWAYS = 1.9                # m/s² in bends.
FLOW = {"primary": 5, "tertiary": 3, "unclassified": 2, "residential": 1.5}
ALSO = ("The Burys", "Bridge Street", "High Street", "Wharf Street")
WITHOUT = ("Station Approach", "Borough Road", "Westbrook Road", "Farncombe Hill", "Charterhouse Road", "Deanery Place")
# OpenStreetMap has parts of these open to both directions, but traffic goes one way.
ONE_WAY_NAMES = ("High Street",)
# Roundabouts: a point in the middle, and how far out their approaches divide.
ROUNDABOUTS = {"bridge": ((299, 191), 31), "chalk": ((400, 483), 36), "ockford": ((-292, -143), 45), "woolsack": ((473, 143), 22)}
# Other places that are too close to a roundabout to be worth separating from it, as a line and the width of road round it.
ALSO_JOINS = {"bridge": ([(267.1, 170.6), (268, 170.6)], 10), "ockford": ([(-274.4, -84.6), (-299, -119)], 10), "chalk": ([(347, 491.5), (385, 487)], 7)}
SHARPEST = 118                # Degrees that anyone turns through in one go.
# Which roads give way at ordinary junctions, by a point near each.
JUNCTION = 19.0
WIDER = {(569, 1185): 20.0, (358, 112): 26.0, (286, 504): 22.0, (447, 1170): 21.0}
GIVES_WAY = {(358, 110): "Woolsack Way", (285, 503): "Nightingale Road", (600, 610): "Llanaway Road", (447, 1170): "Station Road",
             (316, 1199): "Nightingale Road", (217, -22): "Wharf Street", (585, 1185): "Farncombe Street"}


@dataclass
class Leg:
    """A stretch of road between junctions."""
    points: np.ndarray
    width: np.ndarray         # By segment.
    oneway: bool
    kind: str
    name: str
    town: bool
    ends: list = field(default_factory=lambda: [None, None])


@dataclass
class Path:
    control: np.ndarray
    kind: str                 # "road" or "turn"
    speed: float
    leg: int = -1
    then: list = field(default_factory=list)
    turn: str = "ahead"
    weight: float = 1.0
    junction: int = -1
    gives_way: bool = False
    prefer: np.ndarray | None = None


# ---- Splines

def basis(u):
    return np.stack([(1 - u) ** 3, 3 * u ** 3 - 6 * u ** 2 + 4, -3 * u ** 3 + 3 * u ** 2 + 3 * u + 1, u ** 3], -1) / 6


def spline(control, per=16):
    """Points along a spline and the distance to each."""
    u = np.arange(per) / per
    spans = np.stack([control[i:len(control) - 3 + i] for i in range(4)], 1)
    p = np.einsum("uk,skc->suc", basis(u), spans).reshape(-1, 2)
    p = np.concatenate([p, (basis(np.array([1.0]))[0] @ spans[-1])[None]])
    return p, np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


def sampled(control, step=.5):
    """Position, direction and curvature at even distances."""
    p, s = spline(control)
    at = np.arange(0, s[-1], step)
    q = np.stack([np.interp(at, s, p[:, k]) for k in (0, 1)], 1)
    d = np.gradient(p, axis=0)
    angle = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    bend = np.gradient(angle, s)
    return q, np.interp(at, s, angle), np.interp(at, s, bend), at, s[-1]


def rectangles(q, angle, grow=0.0):
    c, n = np.cos(angle), np.sin(angle)
    front, rear, half = FRONT + grow, REAR + grow, HALF + grow
    corners = [(front, half), (-rear, half), (-rear, -half), (front, -half)]
    return shapely.polygons(np.stack([np.stack([q[:, 0] + a * c - b * n, q[:, 1] + a * n + b * c], 1) for a, b in corners], 1))


# ---- The network

def chosen(world, ways, layout):
    """Road segments that traffic uses, as (a, b, tags, width), pointing the way traffic goes if that's one-way."""
    driven = set()
    for line in ways.values():
        c = [tuple(np.round(p, 2)) for p in line.coords]
        driven |= {frozenset(e) for e in zip(c[:-1], c[1:])}
    region = layout.everything.buffer(OUT_TO)
    out = []
    for road in world["roads"]:
        tags = road["tags"]
        kind, name = tags["highway"], tags.get("name")
        if kind not in SPEEDS or name in WITHOUT:
            continue
        # Only the roundabouts have no name, and one of them doesn't say that it's one-way.
        oneway = tags.get("oneway") == "yes" or name in ONE_WAY_NAMES or name is None
        for a, b in zip(road["pts"][:-1], road["pts"][1:]):
            a, b = tuple(a), tuple(b)
            on = frozenset((tuple(np.round(a, 2)), tuple(np.round(b, 2)))) in driven
            extends = name == "Station Road" and kind == "unclassified"
            if not (on or extends or kind in ("primary", "tertiary") or name in ALSO):
                continue
            part = LineString([a, b]).intersection(region)
            if part.is_empty or part.geom_type != "LineString" or part.length < .2:
                continue
            p, q = part.coords[0], part.coords[-1]
            out.append((tuple(np.round(p, 3)), tuple(np.round(q, 3)), dict(tags, oneway=oneway), road_width(road)))
    # Keep what's joined to the High Street.
    links = defaultdict(list)
    for i, (a, b, *_) in enumerate(out):
        links[a].append(i), links[b].append(i)
    start = min(links, key=lambda p: np.hypot(p[0] - 52, p[1] - 2))
    seen, queue, kept = {start}, [start], set()
    while queue:
        for i in links[queue.pop()]:
            kept.add(i)
            for p in out[i][:2]:
                if p not in seen:
                    seen.add(p), queue.append(p)
    return [out[i] for i in sorted(kept)]


def junctions(segments):
    """[(name, area, whether it's a roundabout, centre)]"""
    found, used = [], unary_union([])
    for name, (centre, reach) in ROUNDABOUTS.items():
        inside = [LineString([a, b]) for a, b, tags, _ in segments if tags["oneway"] and max(np.hypot(p[0] - centre[0], p[1] - centre[1]) for p in (a, b)) < reach and tags.get("name") != "High Street"]
        line, wide = ALSO_JOINS.get(name, ([centre, (centre[0] + 1, centre[1])], 1))
        area = unary_union([*[s.buffer(8) for s in inside], LineString(line).buffer(wide)])
        area = Polygon(unary_union([area, area.convex_hull.buffer(-6)]).buffer(1).exterior)
        found.append((name, area, True, np.array(centre, float)))
        used = used.union(area)
    count = defaultdict(int)
    for a, b, *_ in segments:
        count[a] += 1
        count[b] += 1
    for p, n in count.items():
        if n > 2 and not used.contains(Point(p)):
            found.append((f"{p[0]:.0f},{p[1]:.0f}", Point(p).buffer(next((r for q, r in WIDER.items() if np.hypot(p[0] - q[0], p[1] - q[1]) < 4), JUNCTION)), False, np.array(p)))
    return found


def split(segments, joints):
    """Legs outside the junctions, and for each junction its own little network of directed segments."""
    area = unary_union([j[1] for j in joints])
    outer, inner = [], [[] for _ in joints]
    for a, b, tags, width in segments:
        line = LineString([a, b])
        rest = line.difference(area)
        for part in getattr(rest, "geoms", [rest]):
            if part.length > .05:
                outer.append((part, tags, width))
        for i, (_, shape, *_) in enumerate(joints):
            part = line.intersection(shape)
            for g in getattr(part, "geoms", [part]):
                if g.geom_type == "LineString" and g.length > 1e-6:
                    inner[i].append((tuple(np.round(g.coords[0], 2)), tuple(np.round(g.coords[-1], 2)), tags, width))
    key = lambda p: tuple(np.round(p, 2))
    ends = defaultdict(list)
    for i, (part, *_) in enumerate(outer):
        ends[key(part.coords[0])].append(i), ends[key(part.coords[-1])].append(i)
    legs, used = [], set()
    for first in range(len(outer)):
        if first in used:
            continue
        # Walk back to one end and then collect everything to the other.
        def onward(i, p):
            others = [j for j in ends[p] if j != i]
            return others[0] if len(others) == 1 else None

        def far(i, p):
            c = outer[i][0].coords
            return key(c[-1]) if key(c[0]) == p else key(c[0])
        i, p = first, key(outer[first][0].coords[0])
        while (j := onward(i, p)) is not None and j != first:
            i, p = j, far(j, p)
        points, widths, tags = [p], [], []
        while i is not None:
            used.add(i)
            forward = key(outer[i][0].coords[0]) == p
            p = far(i, p)
            points.append(p), widths.append(outer[i][2]), tags.append((outer[i][1], forward))
            i = onward(i, p)
        ways = {forward for t, forward in tags if t["oneway"]}
        if len(ways) > 1:
            raise ValueError(f"traffic meets head on in a one-way street near {points[0]}")
        if ways == {False}:
            points, widths, tags = points[::-1], widths[::-1], tags[::-1]
        main = max(tags, key=lambda t: 0)[0]
        names = [t["name"] for t, _ in tags if t.get("name")]
        legs.append(Leg(np.array(points), np.array(widths), bool(ways), main["highway"], max(set(names), key=names.count) if names else "", False))
    return legs, inner


# ---- Shaping a path

class Room:
    """How far points are from the kerb and from parked cars, negative inside them."""
    CELL = .15

    def __init__(self, area, lanes, cars):
        x0, y0, x1, y1 = area.bounds
        self.x0, self.y0 = x0 - 9, y0 - 9
        shape = int((y1 - y0 + 18) / self.CELL) + 1, int((x1 - x0 + 18) / self.CELL) + 1
        grid = rasterio.Affine(self.CELL, 0, self.x0 - self.CELL / 2, 0, self.CELL, self.y0 - self.CELL / 2)
        window = box(self.x0, self.y0, x1 + 9, y1 + 9)
        inside = rasterize([lanes.intersection(window)], out_shape=shape, transform=grid, fill=0, default_value=1).astype(bool)
        near = [c for c in cars if c.intersects(window)]
        blocked = rasterize(near, out_shape=shape, transform=grid, fill=0, default_value=1).astype(bool) if near else np.zeros(shape, bool)
        signed = lambda free: ((ndimage.distance_transform_edt(free) - ndimage.distance_transform_edt(~free)) * self.CELL).astype("f4") if not free.all() else np.full(shape, 99, "f4")
        self.fields = signed(inside), signed(~blocked)

    def __call__(self, which, p):
        f = self.fields[which]
        at = lambda dx, dy: ndimage.map_coordinates(f, [(p[:, 1] + dy - self.y0) / self.CELL, (p[:, 0] + dx - self.x0) / self.CELL], order=1, mode="nearest")
        e = .1
        return at(0, 0), np.stack([at(e, 0) - at(-e, 0), at(0, e) - at(0, -e)], 1) / (2 * e)


# Discs that cover the car: how far ahead of the rear axle and to the left each is, and its radius.
MIDDLE = (-.25, .9, 2.0, 2.95)
DISCS = [*((a, 0, HALF) for a in MIDDLE), *((a, side * (HALF - .3), .3) for a in (FRONT - .3, .3 - REAR) for side in (1, -1))]
KERB_GAP, CAR_GAP = .20, .40
# As tightly as anyone turns the wheel in ordinary driving, 1/m.
TIGHTEST, FULL_LOCK = .165, .225


def shaped(reference, room, start=None, end=None, stiff=45.0, hold=1.0, rounds=120):
    """
    A smooth spline near `reference` (one point for each control point) that keeps off the kerb and parked cars. `start` and `end`
    are control points that it has to begin and finish with.
    """
    n = len(reference)
    x = reference.copy()
    fixed = np.zeros(n, bool)
    for part, at in ((start, slice(0, 3)), (end, slice(n - 3, n))):
        if part is not None:
            x[at], fixed[at] = part, True
    free = np.flatnonzero(~fixed)
    third = sparse.diags([-1.0, 3.0, -3.0, 1.0], [0, 1, 2, 3], shape=(n - 3, n)) * stiff
    second = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n)) * (stiff * .05)
    smooth = sparse.kron(sparse.vstack([third, second]), sparse.eye(2)).tocsr()
    along = np.gradient(reference, axis=0)
    along /= np.linalg.norm(along, axis=1)[:, None]
    across = np.stack([-along[:, 1], along[:, 0]], 1)
    rows = np.repeat(np.arange(n), 2)
    cols = np.arange(2 * n)
    pull = sparse.vstack([sparse.csr_matrix(((across * hold).ravel(), (rows, cols)), (n, 2 * n)), sparse.csr_matrix(((along * hold * .5).ravel(), (rows, cols)), (n, 2 * n))])
    keep = np.stack([2 * free, 2 * free + 1], 1).ravel()
    for step in range(rounds):
        t = np.gradient(x, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1), 1e-6)[:, None]
        # Held close at first, so that it goes round the right side of everything.
        held = pull * max(1.0, (1.0 / hold) * (1 - step / 40))
        blocks, wrong = [smooth, held], [smooth @ x.ravel(), held @ (x - reference).ravel()]
        bend = x[2:] - 2 * x[1:-1] + x[:-2]
        size, step_sq = np.linalg.norm(bend, axis=1), (np.linalg.norm(x[2:] - x[:-2], axis=1) / 2) ** 2
        over = np.flatnonzero(size > TIGHTEST * step_sq)
        if len(over):
            w, k = 120.0, bend[over] / size[over][:, None]
            r = np.repeat(np.arange(len(over)), 6)
            c = np.stack([2 * over, 2 * over + 1, 2 * over + 2, 2 * over + 3, 2 * over + 4, 2 * over + 5], 1).ravel()
            blocks.append(sparse.csr_matrix((np.concatenate([k, -2 * k, k], 1).ravel() * w, (r, c)), (len(over), 2 * n)))
            wrong.append((size - TIGHTEST * step_sq)[over] * w)
        left = np.stack([-t[:, 1], t[:, 0]], 1)
        for ahead, side, radius in DISCS:
            for which, gap in ((0, KERB_GAP if side == 0 else .06), (1, CAR_GAP)):
                d, g = room(which, x + t * ahead + left * side)
                short = radius + gap - d
                on = np.flatnonzero(short > 0)
                if len(on) == 0:
                    continue
                w = 60.0 if step < 40 else 150.0
                r = np.repeat(np.arange(len(on)), 2)
                c = np.stack([2 * on, 2 * on + 1], 1).ravel()
                blocks.append(sparse.csr_matrix(((-g[on] * w).ravel(), (r, c)), (len(on), 2 * n)))
                wrong.append(short[on] * w)
        a, b = sparse.vstack(blocks).tocsr()[:, keep], np.concatenate(wrong)
        move = spsolve((a.T @ a + sparse.eye(len(keep)) * .5).tocsc(), -a.T @ b).reshape(-1, 2)
        size = np.linalg.norm(move, axis=1).max()
        x[free] += move * min(1, .6 / max(size, 1e-6)) * (.7 if step > 20 else 1)
        if size < .002:
            break
    return x


class Judge:
    """What's wrong with a path: it has to clear the kerbs and everything solid, within what a car's steering can do."""

    def __init__(self, layout):
        walls = np.array(json.loads((ASSETS / "ground.json").read_text())["walls"])
        self.solid, self.road = STRtree(shapely.linestrings(walls.reshape(-1, 2, 2))), layout.lanes.buffer(.12)
        shapely.prepare(self.road)

    def __call__(self, control):
        q, angle, bend, *_ = sampled(control)
        found = {
            "hits something": np.unique(self.solid.query(rectangles(q, angle, .05), predicate="intersects")[0]),
            "leaves the road": np.flatnonzero(~shapely.contains(self.road, rectangles(q, angle, -.08))),
            "turns too sharply": np.flatnonzero(np.abs(bend) > FULL_LOCK),
        }
        return {what: (len(at), tuple(np.round(q[at[len(at) // 2]], 1).tolist())) for what, at in found.items() if len(at)}


def best(judge, tries, part=slice(None)):
    """The first attempt with nothing wrong with it, or else the least bad."""
    least = None
    for control in tries:
        wrong = sum(count for count, _ in judge(control[part]).values())
        if least is None or wrong < least[0]:
            least = wrong, control[part]
        if wrong == 0:
            break
    return least[1]


def spaced(points, spacing=SPACING):
    """Evenly spaced points along a line, with one more beyond each end, as a spline starts at its second control point."""
    line = LineString(points)
    count = max(6, round(line.length / spacing))
    at = np.linspace(0, line.length, count + 1)
    p = shapely.get_coordinates(shapely.line_interpolate_point(line, at))
    return np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])


def offset(points, widths, oneway):
    """The middle of the left-hand lane."""
    line = LineString(points)
    if oneway:
        return points
    at = np.arange(0, line.length + .5, 1.0)
    at[-1] = line.length
    length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    wide = np.asarray(widths)[np.clip(np.searchsorted(length, at, "right") - 1, 0, len(widths) - 1)]
    wide = ndimage.gaussian_filter1d(wide.astype(float), 6, mode="nearest")
    p = shapely.get_coordinates(shapely.line_interpolate_point(line, at))
    p = ndimage.gaussian_filter1d(p, 1.5, axis=0, mode="nearest")
    d = np.gradient(p, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    p = p + np.stack([-d[:, 1], d[:, 0]], 1) * (wide / 4)[:, None]
    # Drop the loops that this makes on the inside of sharp corners.
    keep, last = [0], p[0]
    for i in range(1, len(p)):
        if (p[i] - last) @ d[i] > .25:
            keep.append(i)
            last = p[i]
    return p[keep]


def turned(a, b, c):
    """The angle between two segments."""
    u, v = b - a, c - b
    return abs(np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v))


RUN_UP = 14.0


def run_up(segments, points, widths, reach=RUN_UP):
    """Carries a road on past its first point, straight across the junction, so that it's shaped as part of what it joins."""
    points, widths, left = list(points), list(widths), reach
    while left > .5:
        here = tuple(np.round(points[0], 2))
        onward = [(np.array(q), w) for a, b, _, w in segments for p, q in ((a, b), (b, a)) if p == here and turned(np.array(q), points[0], points[1]) < .9]
        if not onward:
            break
        q, w = min(onward, key=lambda o: turned(o[0], points[0], points[1]))
        size = np.linalg.norm(q - points[0])
        points.insert(0, q if size <= left else points[0] + (q - points[0]) * left / size)
        widths.insert(0, w)
        left -= size
    return np.array(points), np.array(widths), reach - max(left, 0)


def shortest(network, start, goal):
    links = defaultdict(list)
    for a, b, tags, width in network:
        d = float(np.hypot(a[0] - b[0], a[1] - b[1]))
        links[a].append((b, d, tags["oneway"], width))
        if not tags["oneway"]:
            links[b].append((a, d, False, width))
    best, came, queue = {start: 0.0}, {}, [(0.0, start)]
    while queue:
        d, u = heapq.heappop(queue)
        if u == goal:
            break
        for v, length, oneway, width in links[u]:
            if d + length < best.get(v, np.inf):
                best[v], came[v] = d + length, (u, oneway, width)
                heapq.heappush(queue, (d + length, v))
    if goal not in best:
        return None
    nodes, sides = [goal], []
    while nodes[-1] != start:
        u, oneway, width = came[nodes[-1]]
        nodes.append(u), sides.append(0 if oneway else width / 4)
    return np.array(nodes[::-1]), sides[::-1]


def network():
    world, height = load(), Terrain()
    ways = lines(world)
    add_bridges(world, everything(ways), height)
    layout = Layout(world, ways, height)
    cars = [Polygon(outline(c)) for c in json.loads((ASSETS / "parked.json").read_text())]
    segments = chosen(world, ways, layout)
    joints = junctions(segments)
    legs, inner = split(segments, joints)
    town = ways["town"].buffer(1)
    paths, arriving, leaving = [], defaultdict(list), defaultdict(list)
    key = lambda p: tuple(np.round(p, 2))
    judge = Judge(layout)
    crossings = [s for part, joint in zip(inner, joints) if not joint[2] for s in part]
    for i, leg in enumerate(legs):
        length = LineString(leg.points).length
        if length < 7:
            raise ValueError(f"{leg.name} is only {length:.1f} m long between junctions near {leg.points[0]}")
        leg.town = town.contains(LineString(leg.points))
        for reverse in (False,) if leg.oneway else (False, True):
            points, widths = (leg.points[::-1], leg.width[::-1]) if reverse else (leg.points, leg.width)
            if leg.town:
                widths = np.full(len(widths), 5.3)
            whole, wide, reaches = points, widths, []
            for end in (0, 1):
                whole, wide, reach = run_up(crossings, whole, wide)
                whole, wide = whole[::-1], wide[::-1]
                reaches.append(round(reach / SPACING))
            middle = spaced(offset(whole, wide, leg.oneway))
            part, around = slice(reaches[0], len(middle) - reaches[1]), Room(LineString(whole), layout.lanes, cars)
            control = best(judge, (shaped(middle, around, stiff=stiff) for stiff in (45, 70, 30, 100, 20)), part)
            path = Path(control, "road", TOWN_SPEED if leg.town else SPEEDS[leg.kind], leg=i, weight=FLOW[leg.kind], prefer=middle[part])
            leaving[key(points[0])].append(len(paths)), arriving[key(points[-1])].append(len(paths))
            paths.append(path)
    for j, (name, area, roundabout, centre) in enumerate(joints):
        ends = {p for a, b, *_ in inner[j] for p in (a, b)}
        room = Room(area, layout.lanes, cars)
        minor = next((v for p, v in GIVES_WAY.items() if not roundabout and np.hypot(*(centre - p)) < 12), None)
        for come in [p for e in ends for p in arriving[e]]:
            for go in [p for e in ends for p in leaving[e]]:
                a, b = paths[come], paths[go]
                if a.leg == b.leg:
                    continue
                ends_at, starts_at = a.control[-2], b.control[1]
                enter, leave = key(legs[a.leg].points[-1] if paths[come] is first_way(paths, a.leg) else legs[a.leg].points[0]), key(legs[b.leg].points[0] if paths[go] is first_way(paths, b.leg) else legs[b.leg].points[-1])
                route = shortest(inner[j], enter, leave)
                if route is None:
                    continue
                nodes, sides = route
                d_in, d_out = a.control[-1] - a.control[-3], b.control[2] - b.control[0]
                d_in, d_out = d_in / np.linalg.norm(d_in), d_out / np.linalg.norm(d_out)
                swing = np.degrees(np.arctan2(d_in[0] * d_out[1] - d_in[1] * d_out[0], d_in @ d_out))
                if abs(swing) > SHARPEST and not roundabout:
                    continue
                turn = "left" if swing > 35 else "right" if swing < -35 else "ahead"
                middle = []
                for k, (p, q, side) in enumerate(zip(nodes[:-1], nodes[1:], sides)):
                    size = np.linalg.norm(q - p)
                    d = (q - p) / size
                    corner = lambda k: 0 < k < len(nodes) - 1 and turned(nodes[k - 1], nodes[k], nodes[k + 1]) > .6
                    for along in np.arange(.5, size, 1.0):
                        if (along > 5 or not corner(k)) and (size - along > 5 or not corner(k + 1)):
                            middle.append(p + d * along + np.array([-d[1], d[0]]) * side)
                line = [ends_at, *[p for p in middle if min(np.linalg.norm(p - ends_at), np.linalg.norm(p - starts_at)) > 4], starts_at]
                hold, stiff = (.30, 25.0) if roundabout else (.12, 25.0)
                middle = spaced(np.array(line), 1.7)
                control = best(judge, (shaped(middle, room, a.control[-3:], b.control[:3], stiff * k, hold * h) for h in (1, .3, 3) for k in (1, 2, .5, .25)))
                gives = roundabout or legs[a.leg].name == minor
                a.then.append(len(paths))
                paths.append(Path(control, "turn", min(a.speed, b.speed), then=[go], turn=turn, weight=b.weight, junction=j, gives_way=gives, prefer=middle))
    return world, height, layout, cars, legs, joints, paths, judge


def first_way(paths, leg):
    return next(p for p in paths if p.kind == "road" and p.leg == leg)


# ---- What gets in the way of what

def zones(paths, joints):
    data = [sampled(p.control) for p in paths]
    shapes = [rectangles(q, a, MARGIN / 2) for q, a, *_ in data]
    swept = [unary_union(list(s)) for s in shapes]
    for s in swept:
        shapely.prepare(s)
    tree, out = STRtree(swept), []
    for i, path in enumerate(paths):
        for j in tree.query(swept[i], predicate="intersects"):
            j = int(j)
            if j <= i or j in path.then or i in paths[j].then:
                continue
            siblings = path.kind == paths[j].kind == "turn" and any(i in p.then and j in p.then for p in paths)
            hit_i, hit_j = shapely.intersects(swept[j], shapes[i]), shapely.intersects(swept[i], shapes[j])
            # Pair up the runs of each that touch.
            for a0, a1 in runs(hit_i):
                part = unary_union(list(shapes[i][a0:a1 + 1]))
                shapely.prepare(part)
                for b0, b1 in runs(hit_j & shapely.intersects(part, shapes[j])):
                    if siblings and a0 == 0 and b0 == 0:
                        out.append((i, 0, a1 * .5, j, 0, b1 * .5, "split"))
                        continue
                    ends = [data[k][4] if m >= len(data[k][3]) - 2 else m * .5 for k, m in ((i, a1), (j, b1))]
                    out.append((i, a0 * .5, ends[0], j, b0 * .5, ends[1], rule(paths, joints, data, i, a0, a1, j, b0, b1)))
    return out, data


def runs(hit, bridge=3):
    at = np.flatnonzero(hit)
    if len(at) == 0:
        return []
    cuts = np.flatnonzero(np.diff(at) > bridge)
    return list(zip(at[np.r_[0, cuts + 1]], at[np.r_[cuts, len(at) - 1]]))


def rule(paths, joints, data, i, a0, a1, j, b0, b1):
    """Who gives way: "first" and "second" are the path that does, and "either" means whoever gets there last."""
    a, b = paths[i], paths[j]
    if a.kind != b.kind:
        return "either"
    if a.kind == "road":
        def moved(p, d, lo, hi):
            q = d[0][lo:hi + 1]
            return float(np.mean(shapely.distance(shapely.points(q), LineString(p.prefer))))
        extra = moved(a, data[i], a0, a1) - moved(b, data[j], b0, b1)
        return "first" if extra > .4 else "second" if extra < -.4 else "either"
    if a.junction == b.junction and joints[a.junction][2]:
        # On a roundabout, whoever is only just joining.
        return "first" if a0 < b0 - 4 else "second" if b0 < a0 - 4 else "either"
    rank = lambda p: 0 if p.gives_way else 1 if p.turn == "right" else 2
    return "first" if rank(a) < rank(b) else "second" if rank(a) > rank(b) else "either"


def speeds(path, data, room):
    """A comfortable speed at each control point's part of the path, slower where it's tight."""
    q, angle, bend, at, length = data
    gap = np.full(len(q), 9.0)
    t = np.stack([np.cos(angle), np.sin(angle)], 1)
    for ahead in MIDDLE:
        gap = np.minimum(gap, room(1, q + t * ahead)[0] - HALF)
    v = np.minimum(path.speed, np.sqrt(SIDEWAYS / np.maximum(np.abs(bend), 1e-4)))
    v = np.minimum(v, np.interp(gap, [.2, .5, 1.0, 1.6], [4.5, 6.2, 9.0, 13.5]))
    v = -ndimage.maximum_filter1d(-v, 5)
    where = np.linspace(0, length, len(path.control))
    return np.interp(where, at, v)


# ---- What can be seen from where

SEEN_TO, POST = 520.0, 8.0


def sight(world, height, data):
    """Posts every few metres along the roads, and which of them can be seen from which, looking past buildings and hills."""
    posts = []
    for q, *_ in data:
        for p in q[::4]:
            if not posts or min(np.hypot(*(np.array(posts[-400:]) - p).T)) > POST and min(np.hypot(*(np.array(posts) - p).T)) > POST:
                posts.append(p)
    posts = np.array(posts)
    x0, y0 = posts.min(0) - 20
    cols, rows = (np.ptp(posts, axis=0) + 40).astype(int)
    gx, gy = np.meshgrid(x0 + np.arange(cols), y0 + np.arange(rows))
    ground = height(np.column_stack([gx.ravel(), gy.ravel()])).reshape(rows, cols).astype("f4")
    tall = [(Polygon(b["poly"]).buffer(-.7), b["eaves"]) for b in world["buildings"] if Polygon(b["poly"]).is_valid]
    top = rasterize([(p, z) for p, z in tall if not p.is_empty], out_shape=(rows, cols), transform=rasterio.Affine(1, 0, x0 - .5, 0, 1, y0 - .5), fill=0, dtype="f4")
    solid = np.maximum(ground, top)
    level = height(posts)
    a, b = np.triu_indices(len(posts), 1)
    near = np.hypot(*(posts[a] - posts[b]).T)
    a, b, near = (v[near < SEEN_TO] for v in (a, b, near))
    clear = near < 25
    nudges = [(0, 0), (5, 0), (-5, 0), (0, 5), (0, -5)]
    for da in nudges:
        for db in nudges:
            left = np.flatnonzero(~clear)
            for some in np.array_split(left, max(1, len(left) // 20000)):
                p, q = posts[a[some]] + da, posts[b[some]] + db
                steps = np.arange(3, int(near[some].max()) + 1)[None, :] / near[some][:, None]
                inside = steps < 1 - 3 / near[some][:, None]
                x = p[:, :1] + (q - p)[:, :1] * steps
                y = p[:, 1:] + (q - p)[:, 1:] * steps
                z = level[a[some]][:, None] + 2.6 + (level[b[some]] - level[a[some]])[:, None] * steps
                at = np.clip((y - y0 + .5).astype(int), 0, rows - 1), np.clip((x - x0 + .5).astype(int), 0, cols - 1)
                clear[some] |= ~((solid[at] > z) & inside).any(1)
    seen = np.eye(len(posts), dtype=bool)
    seen[a, b] = seen[b, a] = clear
    return posts, seen


def draw(out, layout, cars, paths, data, found, windows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from kit import polygons
    fig, axes = plt.subplots(3, 4, figsize=(32, 24))
    for ax, (x, y, h) in zip(axes.flat, windows):
        for g in polygons(layout.lanes):
            ax.fill(*np.array(g.exterior.coords).T, color=".85", zorder=0)
            for hole in g.interiors:
                ax.fill(*np.array(hole.coords).T, color="#cfc", zorder=0)
        for c in cars:
            ax.fill(*np.array(c.exterior.coords).T, color="k", zorder=3)
        for i, (p, (q, angle, *_)) in enumerate(zip(paths, data)):
            inside = (abs(q[:, 0] - x) < h) & (abs(q[:, 1] - y) < h)
            if inside.any():
                ax.plot(*q.T, lw=1.2 if p.kind == "road" else .7, c="C%d" % (i % 10), zorder=4)
                m = np.flatnonzero(inside)[inside.sum() // 2]
                ax.annotate(str(i), q[m], fontsize=8, zorder=5)
                ax.annotate("", q[m] + 2 * np.array([np.cos(angle[m]), np.sin(angle[m])]), q[m], arrowprops=dict(arrowstyle="->"), zorder=5)
        for i, a0, a1, j, b0, b1, how in found:
            if paths[i].kind == paths[j].kind == "road":
                for k, lo, hi in ((i, a0, a1), (j, b0, b1)):
                    ax.plot(*data[k][0][int(lo * 2):int(hi * 2) + 1].T, lw=4, alpha=.35, c="r", zorder=2)
        ax.set_xlim(x - h, x + h), ax.set_ylim(y - h, y + h), ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(out, dpi=60)


def main():
    world, height, layout, cars, legs, joints, paths, judge = network()
    found, data = zones(paths, joints)
    if "--zones" in sys.argv:
        for i, a0, a1, j, b0, b1, how in found:
            if paths[i].kind == paths[j].kind == "road":
                print(f"{legs[paths[i].leg].name} {i} {a0:.0f}-{a1:.0f} of {data[i][4]:.0f}, {j} {b0:.0f}-{b1:.0f} {how}")
    print(len(legs), "legs", len(joints), "junctions", len(paths), "paths", len(found), "zones", round(sum(d[4] for d in data)), "m")
    for i, p in enumerate(paths):
        if "--list" in sys.argv:
            print(i, p.kind, legs[p.leg].name if p.leg >= 0 else joints[p.junction][0], p.turn, p.then, round(data[i][4]), "minor" if p.gives_way else "")
    if "--plot" in sys.argv:
        windows = [(300, 188, 45), (400, 483, 45), (-292, -130, 55), (217, -10, 60), (-260, -90, 35), (180, 50, 60), (447, 1175, 60), (585, 1185, 60), (473, 143, 50), (240, 760, 80), (300, 1150, 90), (590, 1050, 80)]
        draw(sys.argv[sys.argv.index("--plot") + 1], layout, cars, paths, data, found, windows)
    problems = [(i, p.kind, wrong) for i, p in enumerate(paths) if (wrong := judge(p.control))]
    for p in problems:
        print("problem:", p)
    if problems:
        raise SystemExit("traffic.json was not written")
    x0, y0, x1, y1 = [np.floor(v) for v in layout.everything.buffer(90).bounds]
    known = box(x0, y0, x1, y1).buffer(-6)

    def levels(q):
        """Heights along paths that go beyond the game's own map of them."""
        return {} if known.contains(LineString(q)) else {"z": [round(float(z), 2) for z in height(q[np.linspace(0, len(q) - 1, len(q) // 8).round().astype(int)])]}

    posts, seen = sight(world, height, data)
    print(len(posts), "posts;", f"{seen.mean():.1%} of pairs in sight")
    out = dict(
        paths=[dict(kind=p.kind, turn=p.turn, then=p.then, weight=p.weight, town=bool(p.leg >= 0 and legs[p.leg].town), length=round(float(d[4]), 2), control=[[round(float(c), 3) for c in q] for q in p.control],
                    speed=[round(float(v), 1) for v in speeds(p, d, Room(LineString(d[0]), layout.lanes, cars))], **levels(d[0])) for p, d in zip(paths, data)],
        zones=[[i, *[round(float(v), 1) for v in (a0, a1)], j, *[round(float(v), 1) for v in (b0, b1)], how] for i, a0, a1, j, b0, b1, how in found],
        posts=[[round(float(c), 1) for c in p] for p in posts], seen=base64.b64encode(np.packbits(seen, axis=1).tobytes()).decode(),
    )
    (ASSETS / "traffic.json").write_text(json.dumps(out, separators=(",", ":")))
    print(f"{(ASSETS / 'traffic.json').stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
