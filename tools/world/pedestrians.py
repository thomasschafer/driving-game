"""Where people walk, stand and chat: lanes along the pavements, shop windows, bus stops, and pairs who have stopped to talk."""
import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon

from roads import nearest_street

SHOPS = ("cafe", "restaurant", "pub", "bank", "pharmacy", "post_office", "fast_food")
STEP = 2.2
# How busy the pavements are, by how much the street matters.
BUSY = {5: .45, 4: .45, 3: .22, 2: .15}


class Ground:
    """What a person needs around them: pavement underfoot, and room."""

    def __init__(self, layout, walls, trunks):
        self.walk, self.kerb = layout.walk, layout.lanes
        shapely.prepare(self.walk)
        self.walls = STRtree(shapely.linestrings(np.array(walls, float).reshape(-1, 2, 2))) if walls else None
        self.trunks = trunks

    def gap(self, points):
        """Metres to the nearest solid thing."""
        out = np.full(len(points), 99.0)
        if self.walls is not None and len(points):
            (who, _), far = self.walls.query_nearest(points, max_distance=5, all_matches=False, return_distance=True)
            out[who] = far
        return out

    def fits(self, p, wall=.45, kerb=.4):
        point = Point(p)
        return shapely.contains(self.walk, point) and self.kerb.distance(point) >= kerb and self.gap(np.array([point]))[0] >= wall


def lanes(layout, ground, tile):
    out = []
    town, farncombe = layout.town, layout.lines["farncombe"]
    for road in layout.streets:
        line = road.line
        stops = np.arange(3.0, line.length - 3, STEP)
        if len(stops) < 4:
            continue
        middle, before, after = (shapely.get_coordinates(shapely.line_interpolate_point(line, np.clip(stops + e, 0, line.length))) for e in (0, -.5, .5))
        inside = shapely.contains_xy(tile, *middle.T)
        if inside.sum() < 3:
            continue
        d = after - before
        n = np.column_stack([-d[:, 1], d[:, 0]]) / np.linalg.norm(d, axis=1, keepdims=True)
        central, village = town.distance(line.interpolate(.5, normalized=True)) < 3, farncombe.distance(line.interpolate(.5, normalized=True)) < 3
        for side in (1, -1):
            run = []
            for k in np.flatnonzero(inside):
                offs = np.arange(1.6, 9.5, .25)
                q = middle[k] + n[k] * side * offs[:, None]
                on = shapely.contains_xy(ground.walk, *q.T)
                first = int(np.argmax(on)) if on.any() else 0
                last = first + int(np.argmin(np.append(on[first:], False)))
                chosen = None
                if last - first >= 3:
                    # Nearer the houses than the kerb, but clear of whatever stands there.
                    order = first + 2 + np.argsort(np.abs(np.arange(first + 2, last) - (first + (last - first) * .68)))
                    free = ground.gap(shapely.points(q[order])) >= .42
                    if free.any():
                        chosen = q[order[np.argmax(free)]]
                if chosen is None or run and np.hypot(*(chosen - run[-1][:2])) > 4.2:
                    close(out, run, road)
                    run = []
                if chosen is not None:
                    s = town.project(Point(chosen)) if central else 0
                    run.append((*chosen, (4.5 if 170 <= s <= 600 else 2.2) if central else 1.6 if village else BUSY[max(road.rank, 2)]))
            close(out, run, road)
    return out


def close(out, run, road):
    if len(run) >= 4:
        points = LineString([p[:2] for p in run]).simplify(.18).coords
        out.append(dict(route=road.name, density=round(float(np.mean([p[2] for p in run])), 2), points=[[round(x, 2), round(y, 2)] for x, y in points]))


def windows(world, layout, ground, tile, tags):
    """In front of shop windows, facing in."""
    out = []
    for b in world["buildings"]:
        kind, poly = tags.get(b["id"], b["tags"]), Polygon(b["poly"])
        if not poly.is_valid or not poly.intersects(tile):
            continue
        central = poly.distance(layout.town) < 12
        if not (central or kind.get("shop") or kind.get("amenity") in SHOPS) or layout.everything.distance(poly) > 14:
            continue
        best = None
        for a, c in zip(poly.exterior.coords[:-1], poly.exterior.coords[1:]):
            a, c = np.array(a), np.array(c)
            wide = np.linalg.norm(c - a)
            if wide < 2.5:
                continue
            out_ = np.array([c[1] - a[1], a[0] - c[0]]) / wide * (1 if poly.exterior.is_ccw else -1)
            spot = (a + c) / 2 + out_ * .85
            far = layout.everything.distance(Point(spot))
            if tile.contains(Point(spot)) and far < 11 and (best is None or far < best[0]) and ground.fits(spot):
                best = far, spot, float(np.arctan2(-out_[1], -out_[0]))
        if best and all(np.hypot(best[1][0] - s["x"], best[1][1] - s["y"]) > 3 for s in out):
            out.append(dict(x=round(float(best[1][0]), 2), y=round(float(best[1][1]), 2), heading=round(best[2], 3), kind="shop", weight=3.5 if central else 1.5))
    return out


def stops(world, layout, ground, tile):
    out = []
    for point in world["points"]:
        at = np.array(point["p"])
        if point["tags"].get("highway") != "bus_stop" or not tile.contains(Point(at)) or layout.everything.distance(Point(at)) > 14:
            continue
        line = nearest_street(layout, Point(at)).line
        road = np.array(line.interpolate(line.project(Point(at))).coords[0])
        spot = next((q for r in (0, .6, 1.2, 1.8, 2.5) for a in np.arange(8) * np.pi / 4 if ground.fits(q := at + r * np.array([np.cos(a), np.sin(a)]))), None)
        if spot is not None:
            out.append(dict(x=round(float(spot[0]), 2), y=round(float(spot[1]), 2), heading=round(float(np.arctan2(*(road - spot)[::-1])), 3), kind="bus", weight=2.5))
    return out


def chats(found, ground):
    out, used = [], []
    for lane in found:
        if lane["density"] < 1.5:
            continue
        for a, b in list(zip(map(np.array, lane["points"][2:-3]), map(np.array, lane["points"][3:-2])))[::5]:
            u = (b - a) / max(np.linalg.norm(b - a), 1e-6)
            one, two = a - u * .42, a + u * .42
            if any(np.hypot(*(a - c)) < 11 for c in used) or not (ground.fits(one, .48, .5) and ground.fits(two, .48, .5)):
                continue
            used.append(a)
            facing = float(np.arctan2(u[1], u[0]))
            out.append(dict(a=[round(float(one[0]), 2), round(float(one[1]), 2), round(facing, 3)], b=[round(float(two[0]), 2), round(float(two[1]), 2), round(float(np.arctan2(-u[1], -u[0])), 3)], weight=lane["density"]))
    return out


def place(world, layout, walls, trunks, tile, tags):
    ground = Ground(layout, walls, trunks)
    found = lanes(layout, ground, tile)
    near = layout.walk.buffer(3)
    shapely.prepare(near)
    return dict(lanes=found, spots=windows(world, layout, ground, tile, tags) + stops(world, layout, ground, tile), chats=chats(found, ground),
                trees=[[x, y, round(float(np.clip(r, .18, .45)), 2)] for x, y, r in trunks if near.contains(Point(x, y))])
