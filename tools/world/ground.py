"""Roads, pavements, water and open ground, laid over the LIDAR terrain, with the bridges it's missing put back."""
import sys
from pathlib import Path

import numpy as np
import rasterio
import shapely
from rasterio.features import rasterize
from scipy import ndimage
from shapely import STRtree, prepare
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import linemerge, substring, unary_union

from kit import Frame, flat_polygon, polygons

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from frontage import load
from routes import lines as route_lines

FAR = 230.0                   # Metres from the driven roads that get proper ground.
FINE, FINEST, STEP, COARSE, TILE = 42.0, 1.5, 3.0, 12.0, 48.0     # TILE is a multiple of all the steps.
KERB = .085
DROPPED = .02                 # Kerb height at driveways and crossings.
CROWN = .055                  # How much higher the middle of a road is than its edges.
SETTS_FROM = 205.0            # Block paving starts where the High Street does.
BRICKS_FROM = 72.0            # Brick covers everything from here to the shopfronts. Before it, the pavement keeps to the kerb, with lawns behind.
SETTS_REACH = 9.0             # It covers the road this far either side of the centre line.
WIDTHS = {"primary": 6.8, "tertiary": 6.0, "unclassified": 5.4, "residential": 5.2, "service": 3.4, "living_street": 4.5}
PAVEMENT = 1.9
BANK = 5.0                    # Metres to either side of a bridge over which its height gives way to the ground's.
ISLAND = 420.0                # Square metres below which ground with road all round it is a traffic island.
GREEN_USES = ("grass", "recreation_ground", "village_green", "cemetery", "meadow", "churchyard")


class Bridge:
    """A road deck between two banks."""

    def __init__(self, path, width, terrain, approach=9.0):
        d0 = np.subtract(path.coords[0], path.coords[1])
        d1 = np.subtract(path.coords[-1], path.coords[-2])
        a = np.array(path.coords[0]) + d0 / np.linalg.norm(d0) * approach
        b = np.array(path.coords[-1]) + d1 / np.linalg.norm(d1) * approach
        self.path = LineString([a, *path.coords, b])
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
    def __init__(self):
        data = np.load(ROOT / "data" / "terrain.npz")
        self.z, self.x0, self.y1 = ndimage.gaussian_filter(data["z"] / 100.0, 1.8), float(data["x0"]), float(data["y1"])
        self.bridges, self.roads, self.waters = [], None, []
        self.level_across(load())

    def level_across(self, world, flat=5.2, back=11.0):
        """
        Make the driven roads and their pavements level from side to side, as they're cut into the hills they cross. The ground returns
        to its own slope between `flat` and `back` metres from the centre line. Bridges are left alone, as the ground there is a river bed.
        """
        total, weight, most = np.zeros_like(self.z), np.zeros_like(self.z), np.zeros_like(self.z)
        bridges = unary_union([LineString(r["pts"]) for r in world["roads"] if r["tags"].get("bridge") == "yes"])
        for line in route_lines(world).values():
            stops = np.arange(0, line.length + .5, .5)
            profile = ndimage.gaussian_filter1d(self.bare(shapely.get_coordinates(shapely.line_interpolate_point(line, stops))), 5, mode="nearest")
            x0, y0, x1, y1 = line.buffer(back).bounds
            rows, cols = (np.arange(max(0, int(a)), int(b) + 2) for a, b in ((self.y1 - y1, self.y1 - y0), (x0 - self.x0, x1 - self.x0)))
            r, c = (v.ravel() for v in np.meshgrid(rows, cols, indexing="ij"))
            points = shapely.points(self.x0 + c + .5, self.y1 - r - .5)
            gap = shapely.distance(points, line)
            # Ends underneath the approach to a bridge, which covers the change.
            ashore = np.clip((shapely.distance(points, bridges) - 4) / 8, 0, 1)
            near = (gap < back) & (ashore > 0)
            r, c, points = r[near], c[near], points[near]
            t = np.clip((back - gap[near]) / (back - flat), 0, 1)
            w = t * t * (3 - 2 * t) * ashore[near]
            total[r, c] += w * np.interp(shapely.line_locate_point(line, points), stops, profile)
            weight[r, c] += w
            most[r, c] = np.maximum(most[r, c], w)
        self.z = np.where(weight > 0, self.z * (1 - most) + most * total / np.maximum(weight, 1e-9), self.z)

    def crown_roads(self, world, everything):
        """Raise the middle of every road a little, so that rain would run to the kerbs."""
        near = [r for r in world["roads"] if r["tags"]["highway"] in WIDTHS and LineString(r["pts"]).distance(everything) < FAR]
        self.halves = np.array([road_width(r) / 2 for r in near])
        self.roads = STRtree([LineString(r["pts"]) for r in near])

    def carve(self, shapes):
        """Cut river beds below the water, which the LIDAR sees as flat ground. Each shape's surface height goes in `waters`."""
        rows, cols = self.z.shape
        grid = rasterio.Affine(1, 0, self.x0, 0, -1, self.y1)
        for shape in shapes:
            inside = rasterize([shape], out_shape=(rows, cols), transform=grid).astype(bool)
            if not inside.any():
                raise ValueError("a stretch of water is too small to carve")
            level = float(np.percentile(self.z[inside], 30)) + .05
            deep = ndimage.distance_transform_edt(np.pad(inside, 1))[1:-1, 1:-1]
            self.z = np.where(inside, np.minimum(self.z, level - .12 - np.minimum(deep * .4, 1.1)), self.z)
            self.waters.append((shape, level))

    def bare(self, p):
        """The ground itself, underneath any bridges."""
        p = np.atleast_2d(np.asarray(p, float))
        return ndimage.map_coordinates(self.z, [self.y1 - p[:, 1] - .5, p[:, 0] - self.x0 - .5], order=1, mode="nearest")

    def __call__(self, p):
        p = np.atleast_2d(np.asarray(p, float))
        z = self.bare(p)
        for bridge in self.bridges:
            # Pavements can be wider than the bridge where it meets the bank, so its height gives way to the bank's gradually.
            gap = shapely.distance(bridge.shape, shapely.points(p))
            on = gap < BANK
            if on.any():
                share = np.clip(1 - (gap[on] - .02) / (BANK - .02), 0, 1)
                z[on] += (bridge.height(p[on]) - z[on]) * share * share * (3 - 2 * share)
        if self.roads is not None:
            points = shapely.points(p)
            who, road = self.roads.query(points, predicate="dwithin", distance=self.halves.max())
            across = shapely.distance(points[who], self.roads.geometries[road]) / self.halves[road]
            rise = np.zeros(len(p))
            np.maximum.at(rise, who, CROWN * np.clip(1 - across ** 2, 0, 1))
            z += rise
        return z


def road_width(road):
    kind, tags = road["tags"]["highway"], road["tags"]
    return WIDTHS[kind] * (.72 if tags.get("oneway") == "yes" and kind != "service" else 1)


def tapered(line, world, least=0.0):
    """The surface of a driven road, whose width changes gradually from one stretch to the next and is never below `least`."""
    roads = [(LineString(r["pts"]), road_width(r)) for r in world["roads"] if r["tags"]["highway"] in WIDTHS]
    tree = STRtree([path for path, _ in roads])
    stops = np.linspace(0, line.length, int(line.length) + 1)
    points = shapely.line_interpolate_point(line, stops)
    # The road under a point halfway to the next stop, as at a junction several are equally close.
    under = shapely.line_interpolate_point(line, np.minimum(stops + .5, line.length - .01))
    wide = np.empty(len(stops))
    for i, p in enumerate(under):
        on = [k for k in tree.query(p, predicate="dwithin", distance=.05) if roads[k][0].distance(points[i]) < .6]
        if not on:
            raise ValueError(f"no road under a driven line at {p}")
        wide[i] = min(roads[k][1] for k in on)
    wide = ndimage.gaussian_filter1d(np.maximum(wide, least), 5, mode="nearest")
    discs = shapely.buffer(points, wide / 2, quad_segs=12)
    return unary_union([a.union(b).convex_hull for a, b in zip(discs[:-1], discs[1:])])


def rounded(lanes):
    """
    Kerbs curve round the corners of junctions and the insides of bends, and don't bulge into the road where one shape meets another.
    Islands and the gaps between roads stay as they are.
    """
    islands = unary_union([Polygon(r) for g in polygons(lanes) for r in g.interiors if Polygon(r).area < ISLAND]).buffer(-.05)
    for radius, most in ((4.5, 55.0), (18.0, 7.0)):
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


def flowing(lanes, near, spread=3.5, step=.5):
    """
    Kerb lines as smooth as real ones: mapped roads turn at sharp points a few metres apart, and lean on the corners of
    buildings. Only outlines close to `near` change, and traffic islands stay as they are.
    """
    def smooth(ring):
        if ring.length < 40 or ring.distance(near) > 16 or Polygon(ring).area < ISLAND:
            return ring
        corners, along = measured(ring)
        points = walked(corners, along, np.linspace(0, along[-1], int(along[-1] / step), endpoint=False))
        blur = lambda p: ndimage.gaussian_filter1d(p, spread / step, axis=0, mode="wrap")
        # Blurring what the first blur took away as well keeps bends from shrinking.
        once = blur(points)
        calm = once + blur(points - once)
        share = np.clip((16 - shapely.distance(shapely.points(points), near)) / 5, 0, 1)[:, None]
        return Polygon(points + (calm - points) * share).exterior
    return unary_union([Polygon(smooth(g.exterior), [smooth(r) for r in g.interiors]).buffer(0) for g in polygons(lanes)])


def add_bridges(world, everything, terrain):
    ways = [r for r in world["roads"] if r["tags"].get("bridge") == "yes" and r["tags"]["highway"] in WIDTHS and LineString(r["pts"]).distance(everything) < 1]
    groups = {}
    for r in ways:
        groups.setdefault((r["tags"].get("name"), road_width(r)), []).append(LineString(r["pts"]))
    for (_, width), paths in groups.items():
        merged = linemerge(paths) if len(paths) > 1 else paths[0]
        for path in getattr(merged, "geoms", [merged]):
            terrain.bridges.append(Bridge(path, width, terrain))
    return terrain.bridges


def waters(world, everything):
    """Rivers and ponds, and the streams that pass under the driven roads."""
    region = everything.buffer(FAR)
    shapes = [Polygon(a["pts"]).buffer(0) for a in world["areas"] if a["tags"].get("natural") == "water"]
    streams = [LineString(l["pts"]) for l in world["lines"] if l["tags"].get("waterway") == "stream" and "tunnel" not in l["tags"]]
    shapes += [s.intersection(everything.buffer(130)).buffer(1.5) for s in streams if s.distance(everything) < 5]
    return [p for s in shapes for p in polygons(s.intersection(region)) if p.area > 20]


class Layout:
    """Which ground is what."""

    def __init__(self, world, lines, terrain):
        self.lines, self.town = lines, lines["town"]
        self.everything = shapely.geometry.MultiLineString(list(lines.values()))
        self.region = region = self.everything.buffer(FAR)
        prepare(region)
        near = [Polygon(b["poly"]) for b in world["buildings"]]
        self.solid = solid = unary_union([p for p in near if p.is_valid and p.distance(self.everything) < FAR])
        self.decks = decks = unary_union([b.shape for b in terrain.bridges])
        driven, roads = self.everything.buffer(.05), [tapered(line, world, 5.3 if name == "town" else 0) for name, line in lines.items()]
        for r in world["roads"]:
            if r["tags"].get("highway") in WIDTHS:
                path = LineString(r["pts"])
                if path.distance(self.everything) < FAR:
                    rest = path.difference(driven)
                    if not rest.is_empty:
                        roads.append(rest.buffer(road_width(r) / 2, cap_style="round", join_style="round"))
        lanes = rounded(unary_union(roads)).buffer(1.2).buffer(-1.2).difference(solid.buffer(.9)).buffer(-.9).buffer(1.8).buffer(-.9)
        self.lanes = lanes = flowing(lanes, self.everything).difference(solid.buffer(.6)).buffer(-1).buffer(1.8).buffer(-.8).simplify(.02).intersection(region)
        self.walk = walk = unary_union([lanes.buffer(PAVEMENT), self.town.buffer(4.6), self.shops(14)]).difference(lanes).difference(solid.buffer(-.4)).intersection(region)
        self.water = unary_union([shape for shape, _ in terrain.waters])
        self.rails = [LineString(l["pts"]).intersection(self.everything.buffer(170)) for l in world["lines"] if l["tags"].get("railway") == "rail" and LineString(l["pts"]).distance(self.everything) < 5]
        self.ballast = unary_union([r.buffer(2.7, cap_style="flat") for r in self.rails]).difference(unary_union([lanes, walk]))
        self.greens = unary_union([Polygon(a["pts"]).buffer(0) for a in world["areas"] if a["tags"].get("landuse") in GREEN_USES
                                   or a["tags"].get("leisure") in ("park", "garden", "pitch", "nature_reserve") or a["tags"].get("natural") in ("scrub", "wood", "grassland")])
        rest = region.difference(unary_union([lanes, walk, decks, self.ballast])).difference(solid.buffer(-.4))
        # Strips of ground too narrow for grass are paved.
        slivers = rest.difference(rest.buffer(-.45).buffer(.5)).intersection(lanes.buffer(PAVEMENT + 4))
        slivers = unary_union([s.buffer(.01) for s in polygons(slivers) if s.area > .3 and s.distance(walk) < .05])
        self.walk = walk = walk.union(slivers).difference(lanes)
        rest = rest.difference(slivers)
        lawns = substring(self.town, 0, BRICKS_FROM).buffer(26, cap_style="flat")
        self.yard = unary_union(polygons(rest.intersection(self.town.buffer(48)).difference(self.greens).difference(lawns)))
        self.gardens = unary_union(polygons(rest.difference(self.yard)))
        self.ramps, self.drives = [], []
        # Roundabouts, and the islands that divide the traffic.
        self.islands = unary_union([Polygon(r) for g in polygons(lanes) for r in g.interiors if Polygon(r).area < ISLAND])

    def shops(self, reach):
        """The part of the town that has shops, to `reach` metres either side of the middle of the road and round the junction at the far end."""
        return unary_union([substring(self.town, BRICKS_FROM, self.town.length).buffer(reach, cap_style="flat"), Point(self.town.coords[-1]).buffer(reach)])

    def add_ramp(self, at, half):
        """Drop the kerb nearest to a point, for `half` metres either way along it."""
        path = min(getattr(self.lanes.boundary, "geoms", [self.lanes.boundary]), key=lambda g: g.distance(Point(at)))
        s = path.project(Point(at))
        p, q = (np.array(path.interpolate((s + e) % path.length).coords[0]) for e in (-.4, .4))
        d = (q - p) / np.linalg.norm(q - p)
        n = np.array([-d[1], d[0]])
        middle = np.array(path.interpolate(s).coords[0])
        if self.lanes.contains(Point(middle + n * .3)):
            n = -n
        if all(np.hypot(*(middle - r[0])) > half + r[3] + 1.6 for r in self.ramps):
            self.ramps.append((middle, d, n, half))

    def pavement(self, p):
        """How high the pavement stands above the road, allowing for dropped kerbs."""
        p = np.atleast_2d(p)
        if not self.ramps:
            return np.full(len(p), KERB)
        middle, d, n, half = (np.array([r[k] for r in self.ramps]) for k in range(4))
        reach = p[:, None] - middle
        along, out = np.abs((reach * d).sum(2)), (reach * n).sum(2)
        drop = (np.clip((half + .75 - along) / .75, 0, 1) * np.clip(1.1 - out, 0, 1) * (out > -.8)).max(1)
        return KERB - drop * (KERB - DROPPED)

    def slopes(self):
        """The pieces of pavement that slope down to dropped kerbs."""
        return [Polygon([middle + d * a + n * -.3, middle + d * b + n * -.3, middle + d * b + n * 1.1, middle + d * a + n * 1.1])
                for middle, d, n, half in self.ramps for a, b in ((-half - .75, -half), (-half, half), (half, half + .75))]

    def beds(self):
        """The gardens round the drives, and the scraps between drives and pavements that are too small to be planted."""
        rest = polygons(self.gardens.difference(unary_union([d[0] for d in self.drives])))
        return unary_union([b for b in rest if b.area >= 14]), unary_union([b for b in rest if b.area < 14])

    def surfaces(self):
        """(shape, material, height above the ground, texture angle, whether it can be on a bridge, tint)."""
        lanes, walk = self.lanes, self.walk
        setts = lanes.intersection(substring(self.town, SETTS_FROM, self.town.length).buffer(SETTS_REACH, cap_style="flat"))
        channel = setts.boundary.intersection(lanes.boundary.buffer(.02)).buffer(.30).intersection(setts)
        # The bricks end square to the kerbs: straight across the street at one end, and in an arc round the junction at the other.
        brick = walk.intersection(self.shops(16))
        # An island is paved in one material all over.
        central = self.town.buffer(60)
        islands = polygons(self.islands)
        slabs = walk.difference(brick).intersection(unary_union([central, *(i for i in islands if i.intersects(central))]))
        course = brick.intersection(slabs.buffer(.22))
        beds, scraps = self.beds()
        slopes = self.slopes()
        level = walk.difference(brick).difference(slabs)
        out = [(setts.difference(channel), "setts", 0, .14, True), (channel, "channel", 0, .14, True), (lanes.difference(setts), "asphalt", 0, 0, True),
               (brick.difference(course), "bricks", KERB, .14, True), (course, "channel", KERB, .14, True), (slabs, "paving", KERB, .14, True), (level.difference(unary_union(slopes).buffer(.001)), "footway", KERB, 0, True),
               (self.yard, "asphalt_old", .02, 0, False), (self.ballast, "ballast", .06, 0, False),
               (beds, "grass", .03, 0, False), (scraps, "tarmac", .04, 0, False)]
        out += [(piece.intersection(shapely.clip_by_rect(level, *piece.bounds)), "footway", self.pavement, 0, True) for piece in slopes]
        return out + [(shape.intersection(shapely.clip_by_rect(self.gardens, *shape.bounds)), material, .045, angle, False) for shape, material, angle in self.drives if not shape.is_empty]


def squares(bounds, step):
    x0, y0, x1, y1 = bounds
    for x in np.arange(np.floor(x0 / step) * step, x1, step):
        for y in np.arange(np.floor(y0 / step) * step, y1, step):
            yield box(x, y, x + step, y + step)


def tiles(shape, size=TILE * 64):
    """Cut a shape up along a grid of TILE squares, halving it again and again, as cutting small pieces out of a big outline is slow."""
    shape = unary_union(polygons(shape))
    if shape.is_empty:
        return
    x0, y0, x1, y1 = shape.bounds
    if max(x1 - x0, y1 - y0) <= TILE or size == TILE:
        yield shape
        return
    for square in squares(shape.bounds, size / 2):
        yield from tiles(shape.intersection(square), size / 2)


LOOKS = {"channel": ("concrete", (.66, .64, .60)), "footway": ("asphalt_old", (.80, .79, .78)), "ballast": ("asphalt_old", (1.05, .88, .72)), "gravel": ("asphalt_old", (1.75, 1.42, 1.02)),
         "bricks": ("pavers", (.80, .72, .68)), "tarmac": ("asphalt_old", (.55, .55, .56)), "slabs": ("asphalt_old", (1.35, 1.28, 1.15)), "blocks": ("pavers", (.95, .92, .90)), "blocks grey": ("pavers", (.62, .78, .92))}


def lowest(terrain, p, reach):
    """The lowest ground around each point, so that a coarse surface at this height stays below the ground where it dips."""
    around = [(0, 0), *((np.cos(a) * reach, np.sin(a) * reach) for a in np.arange(8) * np.pi / 4)]
    return np.min([terrain.bare(np.asarray(p) + d) for d in around], 0)


def lay(batch, layout, terrain):
    """Turn the layout into geometry."""
    cutting = unary_union(layout.rails).buffer(14)
    close = unary_union([c for c in squares(layout.region.bounds, COARSE) if c.distance(layout.everything) < FINE or c.intersects(cutting) or c.distance(layout.water) < 5])
    prepare(close)
    for shape, name, up, angle, bridged in layout.surfaces():
        material, tint = LOOKS.get(name, (name, (1, 1, 1)))
        level = terrain if bridged else terrain.bare
        raised = up if callable(up) else lambda p, up=up: up
        for zone, step in ((shape.intersection(close), FINEST if name == "asphalt" else STEP), (shape.difference(close), COARSE)):
            for part in tiles(zone):
                prepare(part)
                cells = np.array(list(squares(part.bounds, step)))
                cells = cells[shapely.intersects(part, cells)]
                whole = shapely.contains(part, cells)
                cells[~whole] = shapely.intersection(part, cells[~whole])
                for piece in cells[shapely.area(cells) > 1e-3]:
                    flat_polygon(batch, material, piece, lambda p: level(p) + raised(p), tint, angle=angle)
    for shape, surface in terrain.waters:
        flat_polygon(batch, "water", shape.buffer(.6).difference(layout.solid).segmentize(8), lambda p: np.full(len(p), surface))
    # Bare ground just underneath, which hides hairline gaps between surfaces and carries on to the edge of the data.
    for step, inner, outer, material, drop in ((6.0, -1, FINE + 20, "under", .30), (COARSE, FINE + 20, 110, "under", .30), (24.0, FAR - 24, 1e9, "field", .0)):
        hollow = unary_union([cutting, layout.water]) if material == "under" else Polygon()
        for cell in squares((terrain.x0, terrain.y1 - terrain.z.shape[0], terrain.x0 + terrain.z.shape[1] - 1, terrain.y1), step):
            if inner <= cell.centroid.distance(layout.everything) <= outer and not (material == "under" and (cell.intersects(layout.decks) or cell.intersects(hollow))):
                flat_polygon(batch, material, cell, lambda p: lowest(terrain, p, step * .75) - drop if material == "under" else terrain.bare(p) - drop)
    kerbs(batch, layout, terrain)
    rails = []
    for bridge in terrain.bridges:
        rails += bridge.build(batch, KERB, layout.lanes)
    return rails


def kerbs(batch, layout, height):
    """A stone strip along every edge between road and pavement."""
    lanes = layout.lanes
    prepare(lanes)
    edge = lanes.boundary.intersection(layout.walk.buffer(.05)).intersection(layout.everything.buffer(70))
    for path in getattr(edge, "geoms", [edge]):
        if path.geom_type != "LineString" or path.length < .3:
            continue
        close = path.distance(layout.everything) < 14
        path = path.simplify(.012 if close else .05)
        drops = [path.project(Point(middle + d * a)) for middle, d, _, half in layout.ramps if path.distance(Point(middle)) < .5 for a in (-half - .75, -half, half, half + .75)]
        corners, along = measured(path)
        pts = walked(corners, along, np.unique(np.round([*np.linspace(0, along[-1], max(2, int(along[-1] / (1 if close else 4)) + 1)), *along, *drops], 6)))
        z = height(pts)
        stand = layout.pavement(pts) + .012
        for p, q, zp, zq, up, uq in zip(pts[:-1], pts[1:], z[:-1], z[1:], stand[:-1], stand[1:]):
            d = q - p
            size = max(float(np.linalg.norm(d)), 1e-6)
            n = np.array([-d[1], d[0]]) / size
            if lanes.contains(Point((p + q) / 2 + n * .1)):
                p, q, zp, zq, up, uq, n = q, p, zq, zp, uq, up, -n
            at = lambda c, level, off: [*(c + n * off), level]
            top = [at(p, zp + up, 0), at(q, zq + uq, 0), at(q, zq + uq, .14), at(p, zp + up, .14)]
            face = [at(q, zq - .02, 0), at(p, zp - .02, 0), at(p, zp + up, 0), at(q, zq + uq, 0)]
            tone = .8 + .25 * ((int(p[0] * 7) * 31 + int(p[1] * 7)) % 10) / 10
            for quad, normal in ((top, (0, 0, 1)), (face, (*-n, 0))):
                quad = np.array(quad)
                if np.cross(quad[1] - quad[0], quad[3] - quad[0]) @ np.array(normal) < 0:
                    quad = quad[::-1]
                batch.add("concrete", quad, [normal] * 4, [(0, 0), (size, 0), (size, .14), (0, .14)], [[0, 1, 2], [0, 2, 3]], (tone * .95, tone * .92, tone * .86))
