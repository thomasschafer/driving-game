"""Roads, pavements, water and open ground, laid over the LIDAR terrain, with the bridges it's missing put back."""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import shapely
from rasterio.features import rasterize
from scipy import ndimage
from shapely import STRtree
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box
from shapely.ops import linemerge, substring, unary_union

from kit import Frame, polygons
from streets import PAVEMENT, STEP, WIDTHS, public, road_width
from tin import Tin

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

TILE, CELL = 256.0, 2.0       # The side of a tile, and of a cell of the ground that the car drives on.
KERB = .085
STONE = .17                   # How far back from the road the pavement stays level with a dropped kerb.
DROPPED = .02                 # Kerb height at driveways and crossings.
CROWN = .045                  # How much higher the middle of a road is than its edges.
SETTS_FROM = 205.0            # Block paving starts where the High Street does.
BRICKS_FROM = 72.0            # Brick covers everything from here to the shopfronts. Before it, the pavement keeps to the kerb, with lawns behind.
SETTS_REACH = 9.0             # It covers the road this far either side of the centre line.
HOLD, BANK = 1.6, 6.0         # A bridge's height carries on this far past its sides, and then gives way to the ground's by here.
CIRCLE, PASSING = 6.2, 75.0    # The radius of a turning circle, and how often narrow lanes have a passing place.
OPEN_SIDED = ("roof", "carport")     # Buildings with nothing below the roof but posts.
ISLAND = 420.0                # Square metres below which ground with road all round it is a traffic island.
GREEN_USES = ("grass", "recreation_ground", "village_green", "cemetery", "meadow", "churchyard")
# How far the ground's triangles may stray from the survey, by metres from the middle of the nearest road.
ALLOWED = ((0, .010), (8, .018), (14, .05), (45, .09), (120, .15))


class Bridge:
    """A road deck between two banks."""

    def __init__(self, path, width, terrain, approach=9.0):
        d0 = np.subtract(path.coords[0], path.coords[1])
        d1 = np.subtract(path.coords[-1], path.coords[-2])
        a = np.array(path.coords[0]) + d0 / np.linalg.norm(d0) * approach
        b = np.array(path.coords[-1]) + d1 / np.linalg.norm(d1) * approach
        self.path = LineString([a, *path.coords, b])
        self.road, self.name = path, None
        self.half = width / 2 + PAVEMENT + .15
        self.shape = self.path.buffer(self.half, cap_style="flat")
        z0, z1 = terrain.bare([a])[0], terrain.bare([b])[0]
        # Straight from bank to bank with a slight hump, but never below the embankments that lead up to it.
        self.along = np.linspace(0, self.path.length, 60)
        t = self.along / self.path.length
        deck = z0 + (z1 - z0) * t + .22 * np.sin(np.pi * t)
        banks = terrain.bare([self.path.interpolate(s).coords[0] for s in self.along])
        self.level = ndimage.gaussian_filter1d(np.maximum(deck, banks), 1.5, mode="nearest")
        self.level[[0, -1]] = z0, z1

    def height(self, p):
        return np.interp(shapely.line_locate_point(self.path, shapely.points(p)), self.along, self.level)

    def beside(self, offset):
        """Points along the deck, `offset` metres to its left."""
        out = []
        for s in np.linspace(0, self.path.length, max(3, int(self.path.length / 2))):
            a, b = (np.array(self.path.interpolate(np.clip(s + e, 0, self.path.length)).coords[0]) for e in (-1.5, 1.5))
            d = (b - a) / np.linalg.norm(b - a)
            out.append(np.array(self.path.interpolate(s).coords[0]) + np.array([-d[1], d[0]]) * offset)
        return np.array(out)

    def build(self, batch, lift, lanes):
        """Parapets along both sides, except across the mouths of side roads. Returns the lines they stand on."""
        rails = []
        for side in (1, -1):
            edge = self.beside(side * (self.half - .16))
            if side < 0:
                edge = edge[::-1]
            for p, q in zip(edge[:-1], edge[1:]):
                # Each length of parapet has an inner and an outer face, a coping, and masonry down to the water.
                width = float(np.linalg.norm(q - p))
                if width < .05 or lanes.distance(LineString([p, q])) < 1.2:
                    continue
                rails.append(LineString([p, q]))
                zp, zq = self.height(np.array([p, q])) + lift
                for a, b, za, zb, low in ((q, p, zq, zp, -.3), (p, q, zp, zq, -4.5)):
                    f, rise = Frame(batch, a, b - a, za), zb - za
                    def band(material, v0, v1, w0, w1, tint):
                        f.quad(material, [(0, v0, w0), (width, v0 + rise, w0), (width, v1 + rise, w1), (0, v1, w1)], tint, [(0, v0), (width, v0), (width, v1 + abs(w0 - w1)), (0, v1 + abs(w0 - w1))])
                    band("brick_old", low, 1.02, .16, .16, (.95, .9, .86)), band("concrete", 1.02, 1.14, .21, .21, (.75, .72, .66)), band("concrete", 1.14, 1.16, .21, 0, (.75, .72, .66)), band("concrete", 1.02, 1.02, .16, .21, (.75, .72, .66))
        return rails


class Terrain:
    """The survey's own grid, a cell to the metre, which everything that shapes the land works on before it's turned into triangles."""

    def __init__(self, streets):
        data = np.load(ROOT / "data" / "terrain.npz")
        z, self.x0, self.y1 = data["z"] / 100.0, float(data["x0"]), float(data["y1"])
        # Fields are smoothed more than what's beside a road, where banks and steps matter.
        gap = self.gap_from([s.line for s in streets])
        share = np.clip((gap - 10) / 18, 0, 1)
        self.z = ndimage.gaussian_filter(z, 1.5) * (1 - share) + ndimage.gaussian_filter(z, 3.5) * share
        self.bridges, self.flyovers, self.roads, self.waters, self.cuts = [], [], None, [], []
        self.level = np.zeros(z.shape, "f4")

    @property
    def grid(self):
        return rasterio.Affine(1, 0, self.x0, 0, -1, self.y1)

    def gap_from(self, lines):
        """Metres from the nearest of some lines, for every cell."""
        shape = np.load(ROOT / "data" / "terrain.npz")["z"].shape
        on = rasterize(lines, out_shape=shape, transform=self.grid, all_touched=True)
        return ndimage.distance_transform_edt(on == 0).astype("f4")

    def level_across(self, streets, bridges):
        """
        Make every road and its pavements level from side to side, as they're cut into the hills they cross. The ground returns to
        its own slope beyond them. Bridges are left alone, as the ground there is a river bed.
        """
        total, weight, most = (np.zeros(self.z.shape, "f4") for _ in range(3))
        ashore_of = unary_union(bridges)
        for street in streets:
            line = street.line
            stops = np.arange(0, line.length + .5, .5)
            profile = ndimage.gaussian_filter1d(self.bare(shapely.get_coordinates(shapely.line_interpolate_point(line, stops))), 5, mode="nearest")
            paved = street.left.any() or street.right.any()
            flat = street.width / 2 + (PAVEMENT + .7 if paved else .5)
            back = flat + (5.8 if paved else 3.0)
            for start in np.arange(0, line.length, 80):
                part = substring(line, max(0, start - 1), min(line.length, start + 81))
                x0, y0, x1, y1 = part.buffer(back).bounds
                rows, cols = (np.arange(max(0, int(a)), min(int(b) + 2, most_)) for a, b, most_ in ((self.y1 - y1, self.y1 - y0, self.z.shape[0]), (x0 - self.x0, x1 - self.x0, self.z.shape[1])))
                if not len(rows) or not len(cols):
                    continue
                r, c = (v.ravel() for v in np.meshgrid(rows, cols, indexing="ij"))
                points = shapely.points(self.x0 + c + .5, self.y1 - r - .5)
                gap = shapely.distance(points, part)
                near = gap < back
                r, c, points, gap = r[near], c[near], points[near], gap[near]
                s = shapely.line_locate_point(line, points)
                # Each cell belongs to one length of road, so that none counts twice.
                mine = (s >= start) & (s < start + 80) | (start + 80 >= line.length) & (s >= start)
                r, c, points, gap, s = r[mine], c[mine], points[mine], gap[mine], s[mine]
                # Ends underneath the approach to a bridge, which covers the change.
                ashore = np.clip((shapely.distance(points, ashore_of) - 4) / 8, 0, 1)
                t = np.clip((back - gap) / (back - flat), 0, 1)
                w = t * t * (3 - 2 * t) * ashore
                total[r, c] += w * np.interp(s, stops, profile)
                weight[r, c] += w
                most[r, c] = np.maximum(most[r, c], w)
        self.z = np.where(weight > 0, self.z * (1 - most) + most * total / np.maximum(weight, 1e-9), self.z)

    def crown_roads(self, world):
        """Raise the middle of every road a little, so that rain would run to the kerbs."""
        near = [r for r in world["roads"] if r["tags"]["highway"] in WIDTHS]
        self.halves = np.array([road_width(r) / 2 for r in near])
        self.roads = STRtree([LineString(r["pts"]) for r in near])

    def carve(self, rivers, streams):
        """Cut river beds below the water, which the LIDAR sees as flat ground, and work out how high the water stands."""
        wet = np.zeros(self.z.shape, bool)
        for shapes, spread, slope, deepest in ((rivers, 12, .4, 1.1), (streams, 4, .3, .3)):
            inside = rasterize(shapes, out_shape=self.z.shape, transform=self.grid).astype(bool) if shapes else wet
            # What the water's level is nearby, carried a little way on to the banks.
            weight = ndimage.gaussian_filter(inside.astype("f4"), spread)
            level = ndimage.gaussian_filter(np.where(inside, self.z, 0).astype("f4"), spread) / np.maximum(weight, 1e-6) + .03
            self.level = np.where((weight > 1e-3) & ~wet, level, self.level)
            deep = ndimage.distance_transform_edt(inside)
            self.z = np.where(inside & ~wet, np.minimum(self.z, level - .12 - np.minimum(deep * slope, deepest)), self.z)
            wet |= inside
        self.waters = [*rivers, *streams]
        self.shore = ndimage.binary_dilation(wet, iterations=4)

    def bare(self, p):
        """The ground itself, underneath any bridges."""
        return self.sample(self.z, p)

    def sample(self, grid, p, order=1):
        p = np.atleast_2d(np.asarray(p, float))
        return ndimage.map_coordinates(grid, [self.y1 - p[:, 1] - .5, p[:, 0] - self.x0 - .5], order=order, mode="nearest")

    def __call__(self, p):
        p = np.atleast_2d(np.asarray(p, float))
        z, points = self.bare(p), shapely.points(p)
        if self.bridges:
            who, which = STRtree([b.shape for b in self.bridges]).query(points, predicate="dwithin", distance=BANK)
            for k in np.unique(which):
                on, bridge = who[which == k], self.bridges[k]
                share = np.clip((BANK - shapely.distance(bridge.shape, points[on])) / (BANK - HOLD), 0, 1)
                z[on] += (bridge.height(p[on]) - z[on]) * share * share * (3 - 2 * share)
        if self.roads is not None:
            who, road = self.roads.query(points, predicate="dwithin", distance=self.halves.max())
            across = np.clip(shapely.distance(points[who], self.roads.geometries[road]) / self.halves[road], 0, 1)
            rise = np.zeros(len(p))
            np.maximum.at(rise, who, CROWN * (1 - across ** 2) ** 2)
            z += rise
        return z


class Surface:
    """
    The finished ground: what's drawn, what the car drives on, and what everything stands on. Heights are at the corners of 2 m
    cells, in whole millimetres, and in between them they're worked out as the game does.
    """

    def __init__(self, x0, y0, z, low, level, tin=None):
        self.x0, self.y0, self.z, self.under, self.level, self.tin = x0, y0, z, low, level, tin
        self.waters, self.bridges = [], []

    @classmethod
    def of(cls, terrain, tiles):
        """Turn the land in a rectangle of tiles (west, south, east, north), the last two not included, into triangles."""
        west, south, east, north = tiles
        cells = int(TILE / CELL)
        cols, rows = (east - west) * cells + 1, (north - south) * cells + 1
        x, y = west * TILE + np.arange(cols) * CELL, south * TILE + np.arange(rows) * CELL
        gx, gy = np.meshgrid(x, y)
        points = np.column_stack([gx.ravel(), gy.ravel()])
        raw = terrain(points).reshape(rows, cols)
        # Level ground dug into the banks for people to park on.
        dug = np.zeros((rows, cols), bool)
        for shape, level in terrain.cuts:
            a, b, c, d = shape.bounds
            c0, r0, c1, r1 = (int(np.floor((a - x[0]) / CELL)), int(np.floor((b - y[0]) / CELL)), int(np.ceil((c - x[0]) / CELL)) + 1, int(np.ceil((d - y[0]) / CELL)) + 1)
            if c0 < 0 or r0 < 0 or c1 > cols or r1 > rows:
                continue
            part = np.s_[r0:r1, c0:c1]
            inside = shapely.dwithin(shape, shapely.points(gx[part], gy[part]), .75)
            raw[part] = np.where(inside, level, raw[part])
            dug[part] |= inside
        gap = np.full((rows, cols), 999.0)
        near, far = terrain.roads.query_nearest(shapely.points(points), all_matches=False, return_distance=True)
        gap.ravel()[near[0]] = far
        shore = terrain.sample(terrain.shore, points, 0).reshape(rows, cols) > 0
        allowed = np.interp(gap, *zip(*ALLOWED))
        allowed = np.where(shore, np.minimum(allowed, .05), allowed)
        allowed = np.where(ndimage.binary_dilation(dug, iterations=2), .005, allowed)
        tin = Tin(raw, allowed)
        low = np.where(dug, raw, terrain.bare(points).reshape(rows, cols))
        z = np.round(tin.z * 1000) / 1000
        apart = np.abs(raw - low) > CROWN + .02
        out = cls(float(x[0]), float(y[0]), z, np.where(apart, np.minimum(low, z), z), terrain.sample(terrain.level, points).reshape(rows, cols), tin)
        out.waters, out.bridges = terrain.waters, terrain.bridges
        return out

    def window(self, bounds):
        """A copy of one part, with all that's needed there."""
        x0, y0, x1, y1 = bounds
        c0, r0 = max(int((x0 - self.x0) // CELL), 0), max(int((y0 - self.y0) // CELL), 0)
        c1, r1 = int(np.ceil((x1 - self.x0) / CELL)) + 1, int(np.ceil((y1 - self.y0) / CELL)) + 1
        out = Surface(self.x0 + c0 * CELL, self.y0 + r0 * CELL, *(g[r0:r1, c0:c1].copy() for g in (self.z, self.under, self.level)))
        area = box(*bounds)
        out.waters = [p for shape in self.waters for p in polygons(shape.intersection(area))]
        out.bridges = [b for b in self.bridges if b.shape.intersects(area)]
        return out

    def sample(self, grid, p):
        p = np.atleast_2d(np.asarray(p, float))
        return ndimage.map_coordinates(grid, [(p[:, 1] - self.y0) / CELL, (p[:, 0] - self.x0) / CELL], order=1, mode="nearest")

    def __call__(self, p):
        return self.sample(self.z, p)

    def low(self, p):
        """The ground underneath the bridges: river beds and railway cuttings."""
        return self.sample(self.under, p)

    def water(self, p):
        """How high the water stands, on it and beside it."""
        return self.sample(self.level, p)

    def normals(self, p):
        """Which way the ground faces, smoothly from one triangle to the next."""
        if not hasattr(self, "slopes"):
            self.slopes = [ndimage.gaussian_filter(g, .6) / CELL for g in np.gradient(self.z)]
        gy, gx = (self.sample(g, p) for g in self.slopes)
        n = np.column_stack([-gx, -gy, np.ones(len(gx))])
        return n / np.linalg.norm(n, axis=1, keepdims=True)


def tapered(line, tree, roads, least=0.0):
    """The surface of a road, whose width changes gradually from one stretch to the next and is never below `least`."""
    stops = np.linspace(0, line.length, int(line.length / 1.5) + 2)
    points = shapely.line_interpolate_point(line, stops)
    # The road under a point halfway to the next stop, as at a junction several are equally close.
    under = shapely.line_interpolate_point(line, np.minimum(stops + .5, line.length - min(.01, line.length / 9)))
    which, on = tree.query(under, predicate="dwithin", distance=.05)
    here = shapely.distance(tree.geometries[on], points[which]) < .8
    wide = np.full(len(stops), np.inf)
    np.minimum.at(wide, which[here], roads[on[here]])
    if not np.isfinite(wide).all():
        raise ValueError(f"no road under a street at {under[~np.isfinite(wide)][0]}")
    wide = ndimage.gaussian_filter1d(np.maximum(wide, least), 3.4, mode="nearest")
    discs = shapely.buffer(points, wide / 2, quad_segs=12)
    return shapely.union_all(shapely.convex_hull(shapely.union(discs[:-1], discs[1:])))


def rounded(lanes):
    """
    Kerbs curve round the corners of junctions and the insides of bends, and don't bulge into the road where one shape meets another.
    Islands and the gaps between roads stay as they are.
    """
    islands = unary_union([Polygon(r) for g in polygons(lanes) for r in g.interiors if Polygon(r).area < ISLAND]).buffer(-.05)
    for radius, most in ((7.5, 100.0), (18.0, 7.0)):
        corners = polygons(lanes.buffer(radius).buffer(-radius).difference(lanes))
        lanes = unary_union([lanes, *(c.buffer(.01) for c in corners if c.area < most and not c.intersects(islands))])
    return lanes


def measured(line):
    """A line's corners, and how far along it each one is."""
    corners = shapely.get_coordinates(line)
    return corners, np.concatenate([[0], np.cumsum(np.hypot(*np.diff(corners, axis=0).T))])


def walked(corners, along, stops):
    """The points at the given distances along a measured line."""
    return np.column_stack([np.interp(stops, along, corners[:, k]) for k in (0, 1)])


def flowing(lanes, spread=3.5, step=.5):
    """
    Kerb lines as smooth as real ones: mapped roads turn at sharp points a few metres apart, and lean on the corners of
    buildings. Traffic islands stay as they are.
    """
    def smooth(ring):
        if ring.length < 40 or Polygon(ring).area < ISLAND:
            return ring
        corners, along = measured(ring)
        points = walked(corners, along, np.linspace(0, along[-1], int(along[-1] / step), endpoint=False))
        blur = lambda p: ndimage.gaussian_filter1d(p, spread / step, axis=0, mode="wrap")
        # Blurring what the first blur took away as well keeps bends from shrinking.
        once = blur(points)
        return Polygon(once + blur(points - once)).exterior
    return unary_union([Polygon(smooth(g.exterior), [smooth(r) for r in g.interiors]).buffer(0) for g in polygons(lanes)])


def ragged(lanes, kerbed, most=.11, step=.6):
    """Roads without kerbs crumble and get grown over, so their edges wander by up to `most` metres. `kerbed` is where there are kerbs."""
    near = STRtree(kerbed)
    def wander(ring):
        if ring.length < 12:
            return ring
        points = shapely.get_coordinates(shapely.segmentize(ring, step))[:-1]
        close = near.query_nearest(shapely.points(points), max_distance=2.5, all_matches=False, return_distance=True)
        share = np.ones(len(points))
        share[close[0][0]] = np.clip((close[1] - .8) / 1.7, 0, 1)
        if not share.any():
            return ring
        ahead = np.roll(points, -1, 0) - np.roll(points, 1, 0)
        out = np.column_stack([ahead[:, 1], -ahead[:, 0]]) / np.maximum(np.linalg.norm(ahead, axis=1), 1e-6)[:, None]
        x, y = points.T
        rough = .45 * np.sin(x * .9 + y * .7) + .35 * np.sin(x * .7 - y * 1.7 + 1.7) + .20 * np.sin(x * 2.4 + y * 2.1)
        return Polygon(points + out * (rough * most * share)[:, None]).exterior
    return unary_union([Polygon(wander(g.exterior), [wander(r) for r in g.interiors]).buffer(0) for g in polygons(lanes)])


def add_bridges(world, streets, terrain):
    """
    Decks for the roads that cross rivers and railways. A road over another road isn't one, as the ground can only be at one
    height: those are in `flyovers`, and nobody can drive on them.
    """
    ways = [r for r in world["roads"] if r["tags"].get("bridge") == "yes" and r["tags"]["highway"] in WIDTHS]
    lines = {id(r): LineString(r["pts"]) for r in ways}
    crossed = STRtree([s.line for s in streets])
    over = {id(r) for r in ways if any(crossed.geometries[i].crosses(lines[id(r)]) for i in crossed.query(lines[id(r)]))}
    groups = {}
    for r in ways:
        if id(r) not in over:
            groups.setdefault((r["tags"].get("name"), road_width(r)), []).append(lines[id(r)])
    for (name, width), paths in groups.items():
        merged = linemerge(paths) if len(paths) > 1 else paths[0]
        for path in getattr(merged, "geoms", [merged]):
            terrain.bridges.append(Bridge(path, width, terrain))
            terrain.bridges[-1].name = name
    return [Flyover(lines[id(r)], road_width(r)) for r in ways if id(r) in over]


@dataclass
class Flyover:
    path: LineString
    width: float


def waters(world, area):
    """(rivers and ponds, streams), as shapes."""
    rivers = [p for a in world["areas"] if a["tags"].get("natural") == "water" for p in polygons(Polygon(a["pts"]).buffer(0).intersection(area)) if p.area > 20]
    whole = unary_union(rivers)
    streams = [LineString(l["pts"]) for l in world["lines"] if l["tags"].get("waterway") == "stream" and "tunnel" not in l["tags"]]
    return rivers, [p for s in streams for p in polygons(s.buffer(1.3).intersection(area).difference(whole)) if p.area > 8]


def side_of(line, reach):
    """The strip beside a line, on its left, or on its right if reach is negative."""
    return line.buffer(reach, single_sided=True, cap_style="flat", join_style="mitre")


def paved_beside(street):
    """Where there's a pavement beside a street: generous strips, to be cut to size by the kerb."""
    line, reach = street.line, street.width / 2 + PAVEMENT + 3.2
    out = []
    for sign, has in ((1, street.left), (-1, street.right)):
        edges = np.flatnonzero(np.diff(np.concatenate([[False], has, [False]])))
        for a, b in zip(edges[::2], edges[1::2]):
            part = substring(line, a * STEP, line.length if b == len(has) else min(line.length, b * STEP))
            if part.geom_type == "LineString" and part.length > .5:
                out.append(side_of(part.simplify(.05), sign * reach))
                # Round the corner at each end, where another street's pavement carries on.
                out += [Point(end).buffer(reach) for end, there in ((line.coords[0], a == 0), (line.coords[-1], b == len(has))) if there and street.left.any() and street.right.any()]
    return out


def dead_ends(world, streets, area):
    """The ends of streets that lead nowhere else, as (street, point, direction it ends in)."""
    meets = {}
    for r in world["roads"]:
        if r["tags"]["highway"] in WIDTHS:
            for k, p in enumerate(r["pts"]):
                meets[tuple(p)] = meets.get(tuple(p), 0) + (1 if k in (0, len(r["pts"]) - 1) else 2)
    inside = area.buffer(-12)
    for street in streets:
        for end, before in ((0, 1), (-1, -2)):
            p, q = street.line.coords[end], street.line.coords[before]
            if meets.get(tuple(p), 0) == 1 and street.rank <= 3 and inside.contains(Point(p)):
                d = np.subtract(p, q)
                yield street, np.array(p), d / max(np.linalg.norm(d), 1e-6)


def turning_places(world, streets, homes, area):
    """
    Somewhere to turn round: a circle where OpenStreetMap has one, and at the end of every other close whichever of a circle and
    a hammerhead there's room for.
    """
    known = [Point(p["p"]) for p in world["points"] if p["tags"].get("highway") in ("turning_circle", "turning_loop")]
    out = [p.buffer(CIRCLE) for p in known]
    near = STRtree(known)
    room = lambda shape: not len(homes.query(shape.buffer(1.1), predicate="intersects"))
    for street, p, d in dead_ends(world, streets, area):
        if len(near.query(Point(p), predicate="dwithin", distance=12)) or street.line.length < 35:
            continue
        n = np.array([-d[1], d[0]])
        half = max(street.width, 4.6) / 2
        tries = [Point(p + d * back + n * side).buffer(CIRCLE) for back in (0, -4, -8) for side in (0, 2.5, -2.5)]
        # Hammerheads: a bar across the end, or to one side of it.
        tries += [LineString([p + d * back + n * a, p + d * back + n * b]).buffer(half, cap_style="flat") for back in (-half, -half - 4) for a, b in ((-8, 8), (-half, 11), (half, -11))]
        fits = next((shape for shape in tries if room(shape)), None)
        if fits is not None:
            out.append(fits)
    return out


def passing_places(streets, homes):
    """Where narrow lanes widen enough for two cars to pass."""
    out = []
    for street in streets:
        if street.width >= 4.5 or street.oneway or street.line.length < PASSING * 1.2:
            continue
        for s in np.arange(PASSING * .6, street.line.length - 20, PASSING):
            for shift, side in ((0, 1), (0, -1), (12, 1), (12, -1), (-12, 1), (-12, -1)):
                part = substring(street.line, max(s + shift - 12, 0), min(s + shift + 12, street.line.length))
                shape = side_of(part, side * (6.4 - street.width / 2)) if part.length > 20 else None
                if shape is not None and shape.is_valid and not len(homes.query(shape.buffer(1.0), predicate="intersects")):
                    out.append(shape)
                    break
    return out


class Layout:
    """
    Which ground is what. The whole map's roads, pavements and drives are here; `window` works out the rest for one part of it.

    lines and town are the named drives of routes.py, streets is every road a car may use, and everything is all their centre lines.
    """

    def __init__(self, world, lines, streets, terrain, area):
        self.lines, self.town, self.streets, self.region = lines, lines["town"], streets, area
        self.driven = MultiLineString(list(lines.values()))
        self.everything = MultiLineString([s.line for s in streets])
        homes = [Polygon(b["poly"]) for b in world["buildings"]]
        self.solid = unary_union([p for p, b in zip(homes, world["buildings"]) if p.is_valid and p.intersects(area) and b["tags"].get("building") not in OPEN_SIDED])
        self.decks = unary_union([b.shape for b in terrain.bridges])
        ways = [r for r in world["roads"] if r["tags"]["highway"] in WIDTHS]
        paths, widths = np.array([LineString(r["pts"]) for r in ways]), np.array([road_width(r) for r in ways])
        tree = STRtree(paths)
        roads = [tapered(line, tree, widths, 5.3 if name == "town" else 0) for name, line in lines.items()] + [tapered(s.line, tree, widths) for s in streets]
        named = {id(r) for r in ways if public(r) and r["tags"]["highway"] != "service"}
        flown = unary_union([f.path for f in terrain.flyovers]).buffer(.5)
        roads += [path.difference(flown).buffer(w / 2) for path, w, r in zip(paths, widths, ways) if id(r) not in named and path.intersects(area)]
        blocks = STRtree([p for p in homes if p.is_valid and p.area > 12])
        roads += turning_places(world, streets, blocks, area) + passing_places(streets, blocks)
        lanes = rounded(unary_union(roads)).buffer(1.2).buffer(-1.2).difference(self.solid.buffer(.9)).buffer(-.9).buffer(1.8).buffer(-.9)
        lanes = flowing(lanes).difference(self.solid.buffer(.6)).buffer(-1).buffer(1.8).buffer(-.8)
        # However close the buildings are, every road that's open to traffic stays wide enough for a car.
        least = unary_union([path.difference(flown).buffer(min(w / 2, 1.5)) for path, w, r in zip(paths, widths, ways) if public(r) and path.intersects(area)])
        strips = [p for s in streets for p in paved_beside(s)]
        lanes = ragged(lanes.union(least.difference(self.solid.buffer(.12))).simplify(.02), [*strips, self.town.buffer(16), *(b.shape for b in terrain.bridges)])
        self.lanes = lanes = lanes.intersection(area)
        beside = unary_union(strips)
        walk = unary_union([lanes.buffer(PAVEMENT).intersection(beside), self.town.buffer(4.6), self.shops(14), self.decks]).difference(lanes).difference(self.solid.buffer(-.4)).intersection(area)
        # Scraps left by a corner aren't worth a kerb.
        self.walk = unary_union([p for p in polygons(walk) if p.area > 6])
        self.water = unary_union(terrain.waters)
        rails = [LineString(l["pts"]) for l in world["lines"] if l["tags"].get("railway") == "rail"]
        self.rails = [r for r in getattr(linemerge(rails), "geoms", [linemerge(rails)])]
        self.ballast = unary_union([r.buffer(2.7, cap_style="flat") for r in self.rails]).intersection(area).difference(unary_union([lanes, self.walk]))
        shape = lambda a: Polygon(a["pts"]).buffer(0)
        tagged = lambda **kinds: unary_union([shape(a) for a in world["areas"] if any(a["tags"].get(k) in v for k, v in kinds.items())]).intersection(area)
        self.greens = tagged(landuse=GREEN_USES, leisure=("park", "garden", "pitch", "nature_reserve", "golf_course"), natural=("scrub", "wood", "grassland", "heath"))
        # Woods are wherever trees stand close together away from houses, mapped or not.
        mapped = tagged(natural=("wood",), landuse=("forest",))
        crowns = unary_union(shapely.buffer(shapely.points([t[:2] for t in world["trees"] if t[2] > 6]), 5.2, quad_segs=2)).buffer(-3.4).buffer(5).buffer(-2)
        close = unary_union(shapely.buffer(np.array([p for p in homes if p.is_valid and p.area > 38]), 17, quad_segs=2))
        thick = [p for p in polygons(crowns.difference(close).intersection(area).buffer(-3).buffer(3)) if p.area > 700]
        self.woods = unary_union([mapped, *thick]).simplify(.6)
        self.crops = tagged(landuse=("farmland",))
        self.rough = tagged(natural=("scrub", "grassland", "heath"), landuse=("meadow",))
        aisles = [LineString(r["pts"]).buffer(8.5, cap_style="flat") for r in world["roads"] if r["tags"].get("service") == "parking_aisle"]
        self.trade = unary_union([*aisles, tagged(landuse=("retail", "industrial", "commercial"))]).difference(self.greens)
        self.pitches = [(shape(a), a["tags"].get("sport", "")) for a in world["areas"] if a["tags"].get("leisure") == "pitch" and area.contains(shape(a))]
        self.courts = unary_union([p for p, sport in self.pitches if sport in ("tennis", "basketball", "netball", "hockey", "field_hockey")])
        self.ramps, self.drives, self.flyovers = [], [], terrain.flyovers
        # Roundabouts, and the islands that divide the traffic.
        self.islands = unary_union([Polygon(r) for g in polygons(lanes) for r in g.interiors if Polygon(r).area < ISLAND])

    def window(self, bounds):
        """The part inside a rectangle, with the ground that isn't road or pavement sorted into yards and gardens."""
        out = object.__new__(Layout)
        out.region = region = box(*bounds)
        cut = lambda shape: shapely.make_valid(shapely.clip_by_rect(shape, *bounds))
        out.lines, out.town, out.driven = self.lines, self.town, self.driven
        out.streets = [s for s in self.streets if s.line.intersects(region)]
        out.everything = MultiLineString([s.line for s in out.streets]).intersection(region) if out.streets else MultiLineString()
        for name in ("solid", "decks", "lanes", "walk", "water", "ballast", "greens", "woods", "crops", "rough", "trade", "courts", "islands"):
            setattr(out, name, unary_union(polygons(cut(getattr(self, name)))))
        out.rails = [part for r in self.rails for part in getattr(cut(r), "geoms", [cut(r)]) if part.length > .5]
        x0, y0, x1, y1 = bounds
        out.ramps = [r for r in self.ramps if x0 - 5 < r[0][0] < x1 + 5 and y0 - 5 < r[0][1] < y1 + 5]
        out.drives = [d for d in self.drives if d[0].intersects(region)]
        out.pitches = [p for p in self.pitches if p[0].intersects(region)]
        out.flyovers = [f for f in self.flyovers if f.path.intersects(region)]
        rest = region.difference(unary_union([out.lanes, out.walk, out.decks, out.ballast])).difference(out.solid.buffer(-.4))
        # Strips of ground beside a pavement that are too narrow for grass are paved.
        slivers = rest.difference(rest.buffer(-.45).buffer(.5)).intersection(out.walk.buffer(3))
        slivers = unary_union([s.buffer(.01) for s in polygons(slivers) if s.area > .3 and s.distance(out.walk) < .05])
        out.walk = out.walk.union(slivers).difference(out.lanes)
        # Only the areas: cutting leaves stray lines and points behind.
        rest = unary_union(polygons(rest.difference(slivers)))
        lawns = substring(self.town, 0, BRICKS_FROM).buffer(26, cap_style="flat")
        yard = unary_union(polygons(unary_union([self.town.buffer(48).intersection(region).difference(out.greens).difference(lawns), out.trade])))
        out.yard = unary_union(polygons(rest.intersection(yard).difference(out.water)))
        out.gardens = unary_union(polygons(rest.difference(out.yard)))
        return out

    def shops(self, reach):
        """The part of the town that has shops, to `reach` metres either side of the middle of the road and round the junction at the far end."""
        return unary_union([substring(self.town, BRICKS_FROM, self.town.length).buffer(reach, cap_style="flat"), Point(self.town.coords[-1]).buffer(reach)])

    def add_ramp(self, at, half, edges):
        """Drop the kerb nearest to a point, for `half` metres either way along it. `edges` is a tree of the kerbs."""
        i = edges.query_nearest(Point(at), max_distance=3.4, all_matches=False)
        if not len(i):
            return
        path = edges.geometries[i[0]]
        s = path.project(Point(at))
        a, b = max(s - .4, 0), min(s + .4, path.length)
        if b - a < .3:
            return
        p, q = (np.array(path.interpolate(e).coords[0]) for e in (a, b))
        d = (q - p) / np.linalg.norm(q - p)
        # Kerbs run with the road on their right.
        n = np.array([-d[1], d[0]])
        middle = np.array(path.interpolate(s).coords[0])
        cell = tuple((middle // 16).astype(int))
        near = [r for i in (-1, 0, 1) for j in (-1, 0, 1) for r in self.ramp_cells.get((cell[0] + i, cell[1] + j), ())]
        close = [r for r in near if np.hypot(*(middle - r[0])) < half + r[3] + 4]
        # Where drives are close together the kerb stays down from one to the next, if it's straight.
        ends = np.array([p for m, e, _, h in [(middle, d, n, half), *close] for p in (m - e * h, m + e * h)])
        along, out = (ends - middle) @ d, (ends - middle) @ n
        lo, hi = along.min(), along.max()
        if close and np.abs(out).max() < .07 and hi - lo < 15:
            for r in close:
                self.ramps = [other for other in self.ramps if other is not r]
                cells = self.ramp_cells[tuple((r[0] // 16).astype(int))]
                cells[:] = [other for other in cells if other is not r]
            middle, half = middle + d * (lo + hi) / 2, (hi - lo) / 2
            cell = tuple((middle // 16).astype(int))
        elif any(np.hypot(*(middle - r[0])) < half + r[3] + 1.9 for r in close):
            return
        self.ramps.append((middle, d, n, half))
        self.ramp_cells.setdefault(cell, []).append(self.ramps[-1])

    ramp_cells = None

    def kerb_edges(self):
        """The outlines of the road in short lengths, each with the road on its right."""
        self.ramp_cells = {}
        out = []
        for g in polygons(shapely.orient_polygons(self.lanes, exterior_cw=True)):
            for ring in (g.exterior, *g.interiors):
                for s in np.arange(0, ring.length, 40):
                    out.append(substring(ring, s, min(s + 40, ring.length)))
        return STRtree(out)

    def pavement(self, p):
        """How high the pavement stands above the road, allowing for dropped kerbs."""
        p = np.atleast_2d(p)
        if not self.ramps:
            return np.full(len(p), KERB)
        middle, d, n, half = (np.array([r[k] for r in self.ramps]) for k in range(4))
        reach = p[:, None] - middle
        along, out = np.abs((reach * d).sum(2)), (reach * n).sum(2)
        drop = (np.clip((half + .9 - along) / .9, 0, 1) * np.clip((1.1 - out) / (1.1 - STONE), 0, 1) * (out > -.8)).max(1)
        return KERB - drop * (KERB - DROPPED)

    def slopes(self):
        """The pieces of pavement that slope down to dropped kerbs."""
        return [Polygon([middle + d * a + n * lo, middle + d * b + n * lo, middle + d * b + n * hi, middle + d * a + n * hi])
                for middle, d, n, half in self.ramps for a, b in ((-half - .9, -half), (-half, half), (half, half + .9)) for lo, hi in ((-.3, STONE), (STONE, 1.1))]

    def beds(self):
        """The gardens round the drives, and the scraps between drives and pavements that are too small to be planted."""
        rest = polygons(self.gardens.difference(unary_union([d[0] for d in self.drives])))
        return unary_union([b for b in rest if b.area >= 14]), unary_union([b for b in rest if b.area < 14])


def polylines(shape):
    """Every line in a shape, however deeply it's nested in collections."""
    if shape.geom_type in ("LineString", "LinearRing"):
        return [] if shape.is_empty else [shape]
    return [p for g in getattr(shape, "geoms", []) for p in polylines(g)]
