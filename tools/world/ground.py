"""Roads, pavements, water and open ground, laid over the LIDAR terrain, with the bridges it's missing put back."""
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage
from shapely import STRtree, prepare
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import linemerge, substring, unary_union

from kit import Frame, flat_polygon, polygons

ROOT = Path(__file__).resolve().parents[2]
FAR = 230.0                   # Metres from the driven roads that get proper ground.
FINE, STEP, COARSE = 42.0, 3.0, 12.0
KERB = .085
SETTS_FROM = 205.0            # Block paving starts where the High Street does.
WIDTHS = {"primary": 6.8, "tertiary": 6.0, "unclassified": 5.4, "residential": 5.2, "service": 3.4, "living_street": 4.5}
PAVEMENT = 1.9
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
        for s in np.linspace(0, self.path.length, max(3, int(self.path.length / 4))):
            a, b = (np.array(self.path.interpolate(np.clip(s + e, 0, self.path.length)).coords[0]) for e in (-1.5, 1.5))
            d = (b - a) / np.linalg.norm(b - a)
            out.append(np.array(self.path.interpolate(s).coords[0]) + np.array([-d[1], d[0]]) * offset)
        return np.array(out)

    def build(self, batch, lift):
        for side in (1, -1):
            edge = self.beside(side * (self.half - .16))
            if side < 0:
                edge = edge[::-1]
            for p, q in zip(edge[:-1], edge[1:]):
                # Each length of parapet has an inner and an outer face, a coping, and masonry down to the water.
                width = float(np.linalg.norm(q - p))
                if width < .05:
                    continue
                z = float(self.height(np.array([(p + q) / 2]))[0]) + lift
                f = Frame(batch, q, p - q, z)
                f.box("brick_old", 0, width, -.1, 1.02, -.16, .16, (.95, .9, .86), "flr")
                f.box("concrete", 0, width, 1.02, 1.14, -.21, .21, (.75, .72, .66), "flrtb")
                back = Frame(batch, p, q - p, z)
                back.rect("brick_old", 0, width, -4.5, 1.02, .16, (.85, .80, .76))
                back.rect("concrete", 0, width, 1.02, 1.14, .21, (.75, .72, .66))
        return [LineString(self.beside(side * (self.half - .30))) for side in (1, -1)]


class Terrain:
    def __init__(self):
        data = np.load(ROOT / "data" / "terrain.npz")
        self.z, self.x0, self.y1 = ndimage.gaussian_filter(data["z"] / 100.0, 1.8), float(data["x0"]), float(data["y1"])
        self.bridges = []

    def bare(self, p):
        """The ground itself, underneath any bridges."""
        p = np.atleast_2d(np.asarray(p, float))
        return ndimage.map_coordinates(self.z, [self.y1 - p[:, 1] - .5, p[:, 0] - self.x0 - .5], order=1, mode="nearest")

    def __call__(self, p):
        p = np.atleast_2d(np.asarray(p, float))
        z = self.bare(p)
        for bridge in self.bridges:
            on = shapely.dwithin(bridge.shape, shapely.points(p), .02)
            if on.any():
                z[on] = bridge.height(p[on])
        return z


def road_width(road):
    kind, tags = road["tags"]["highway"], road["tags"]
    return WIDTHS[kind] * (.72 if tags.get("oneway") == "yes" and kind != "service" else 1)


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
        roads = []
        for r in world["roads"]:
            if r["tags"].get("highway") in WIDTHS:
                path = LineString(r["pts"])
                if path.distance(self.everything) < FAR:
                    roads.append(path.buffer(road_width(r) / 2, cap_style="round", join_style="round"))
        main = self.town.buffer(2.65, cap_style="flat")
        lanes = unary_union(roads + [main]).buffer(1.2).buffer(-1.2).difference(solid.buffer(.9)).buffer(-.9).buffer(1.8).buffer(-.9).simplify(.03)
        self.lanes = lanes = lanes.intersection(region)
        self.walk = walk = unary_union([lanes.buffer(PAVEMENT), self.town.buffer(14)]).difference(lanes).difference(solid.buffer(-.4)).intersection(region)
        self.water = unary_union([Polygon(a["pts"]).buffer(0) for a in world["areas"] if a["tags"].get("natural") == "water"]).intersection(region)
        paved = self.town.buffer(48)
        setts = lanes.intersection(substring(self.town, SETTS_FROM, self.town.length).buffer(9, cap_style="flat"))
        channel = setts.boundary.intersection(lanes.boundary.buffer(.02)).buffer(.30).intersection(setts)
        brick = walk.intersection(substring(self.town, SETTS_FROM - 30, self.town.length).buffer(16, cap_style="flat"))
        slabs = walk.difference(brick).intersection(self.town.buffer(60))
        greens = unary_union([Polygon(a["pts"]).buffer(0) for a in world["areas"] if a["tags"].get("landuse") in GREEN_USES
                              or a["tags"].get("leisure") in ("park", "garden", "pitch", "nature_reserve") or a["tags"].get("natural") in ("scrub", "wood", "grassland")])
        rest = region.difference(unary_union([lanes, walk, self.water, decks])).difference(solid.buffer(-.4))
        yard = rest.intersection(paved).difference(greens)
        self.gardens = rest.difference(yard)
        # (shape, material, height above the ground, texture angle, whether it can be on a bridge)
        self.surfaces = [
            (setts.difference(channel), "setts", 0, .14, True), (channel, "channel", 0, .14, True), (lanes.difference(setts), "asphalt", 0, 0, True),
            (brick, "pavers", KERB, .14, True), (slabs, "paving", KERB, .14, True), (walk.difference(brick).difference(slabs), "footway", KERB, 0, True),
            (yard, "asphalt_old", .02, 0, False), (self.gardens, "grass", .03, 0, False),
        ]


def squares(bounds, step):
    x0, y0, x1, y1 = bounds
    for x in np.arange(np.floor(x0 / step) * step, x1, step):
        for y in np.arange(np.floor(y0 / step) * step, y1, step):
            yield box(x, y, x + step, y + step)


LOOKS = {"channel": ("concrete", (.66, .64, .60)), "footway": ("asphalt_old", (.80, .79, .78))}


def lay(batch, layout, terrain):
    """Turn the layout into geometry."""
    close = unary_union([c for c in squares(layout.region.bounds, COARSE) if c.distance(layout.everything) < FINE])
    prepare(close)
    for shape, name, up, angle, bridged in layout.surfaces:
        material, tint = LOOKS.get(name, (name, (1, 1, 1)))
        level = terrain if bridged else terrain.bare
        for zone, step in ((shape.intersection(close), STEP), (shape.difference(close), COARSE)):
            shapes = polygons(zone)
            tree = STRtree(shapes)
            for s in shapes:
                prepare(s)
            for cell in squares(zone.bounds, step) if shapes else ():
                for i in tree.query(cell, predicate="intersects"):
                    piece = cell if shapes[i].contains(cell) else shapes[i].intersection(cell)
                    if piece.area > 1e-3:
                        flat_polygon(batch, material, piece, lambda p: level(p) + up, tint, angle=angle)
    for shape in polygons(layout.water):
        inside = np.array([c.centroid.coords[0] for c in squares(shape.bounds, 4) if shape.contains(c.centroid)] or [shape.representative_point().coords[0]])
        surface = float(np.percentile(terrain.bare(inside), 25)) + .06
        flat_polygon(batch, "water", shape.buffer(1.2).segmentize(8), lambda p: np.full(len(p), surface))
    # Bare ground just underneath, which hides hairline gaps between surfaces and carries on to the edge of the data.
    for step, inner, outer, material, drop in ((6.0, -1, FAR + 6, "under", .30), (24.0, FAR - 24, 1e9, "field", .0)):
        for cell in squares((terrain.x0, terrain.y1 - terrain.z.shape[0], terrain.x0 + terrain.z.shape[1] - 1, terrain.y1), step):
            if inner <= cell.centroid.distance(layout.everything) <= outer and not (material == "under" and cell.intersects(layout.decks)):
                flat_polygon(batch, material, cell, lambda p: terrain.bare(p) - drop)
    kerbs(batch, layout, terrain)
    rails = []
    for bridge in terrain.bridges:
        rails += bridge.build(batch, KERB)
    return rails


def kerbs(batch, layout, height):
    """A stone strip along every edge between road and pavement."""
    lanes = layout.lanes
    prepare(lanes)
    edge = lanes.boundary.intersection(layout.walk.buffer(.05)).intersection(layout.everything.buffer(70))
    for path in getattr(edge, "geoms", [edge]):
        if path.geom_type != "LineString" or path.length < .3:
            continue
        pts = np.array(path.segmentize(1.0).coords)
        z = height(pts)
        for p, q, zp, zq in zip(pts[:-1], pts[1:], z[:-1], z[1:]):
            d = q - p
            size = max(float(np.linalg.norm(d)), 1e-6)
            n = np.array([-d[1], d[0]]) / size
            if lanes.contains(Point((p + q) / 2 + n * .1)):
                p, q, zp, zq, n = q, p, zq, zp, -n
            at = lambda c, level, off: [*(c + n * off), level]
            top = [at(p, zp + KERB + .012, 0), at(q, zq + KERB + .012, 0), at(q, zq + KERB + .012, .14), at(p, zp + KERB + .012, .14)]
            face = [at(q, zq - .02, 0), at(p, zp - .02, 0), at(p, zp + KERB + .012, 0), at(q, zq + KERB + .012, 0)]
            tone = .8 + .25 * ((int(p[0] * 7) * 31 + int(p[1] * 7)) % 10) / 10
            for quad, normal in ((top, (0, 0, 1)), (face, (*-n, 0))):
                quad = np.array(quad)
                if np.cross(quad[1] - quad[0], quad[3] - quad[0]) @ np.array(normal) < 0:
                    quad = quad[::-1]
                batch.add("concrete", quad, [normal] * 4, [(0, 0), (size, 0), (size, .14), (0, .14)], [[0, 1, 2], [0, 2, 3]], (tone * .95, tone * .92, tone * .86))
