"""Build the street: public/assets/street.glb, ground.bin, ground.json and textures/signs.webp."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from rasterio.features import rasterize
import rasterio
import shapely
from scipy import ndimage
from shapely import STRtree, prepare
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import split, substring, unary_union

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "world")]
import glb
from bake import bake, subdivide
from facade import front
from furniture import furnish
from frontage import frontages, load, route
from kit import Batch, Frame, flat_polygon, polygons
from landmarks import LANDMARKS
from parking import blockers, outline, park
from signs import atlas
from styles import choose
import trees

ASSETS = ROOT / "public" / "assets"
ORIGIN = (497050.0, 143850.0)
NEAR, FAR = 70.0, 230.0       # Metres from the route that get full ground detail, and any detail.
KERB, CELL = .085, .5
SETTS_FROM = 205.0            # Block paving starts where the High Street does.
WIDTHS = {"primary": 6.8, "tertiary": 6.2, "unclassified": 5.2, "residential": 5.0, "service": 3.4, "living_street": 4.5}


class Terrain:
    def __init__(self):
        data = np.load(ROOT / "data" / "terrain.npz")
        self.z, self.x0, self.y1 = ndimage.gaussian_filter(data["z"] / 100.0, 1.8), float(data["x0"]), float(data["y1"])

    def __call__(self, p):
        p = np.atleast_2d(p)
        return ndimage.map_coordinates(self.z, [self.y1 - p[:, 1] - .5, p[:, 0] - self.x0 - .5], order=1, mode="nearest")


class Roofs:
    """Roof heights from the LIDAR's last returns."""

    def __init__(self):
        with rasterio.open(ROOT / "data" / "lidar" / "dsm_last.tif") as src:
            self.a, t = src.read(1), src.transform
        self.x0, self.y1 = t.c - ORIGIN[0], t.f - ORIGIN[1]

    def __call__(self, p):
        return ndimage.map_coordinates(self.a, [self.y1 - p[..., 1] - .5, p[..., 0] - self.x0 - .5], order=1, mode="nearest")

    def profile(self, a, b, ground):
        """Eaves, ridge and distance back to the ridge for the range behind a street front."""
        a, b = np.array(a), np.array(b)
        width = np.linalg.norm(b - a)
        u = (b - a) / width
        back = np.array([-u[1], u[0]])
        depth = np.arange(.5, 8.1, .5)
        along = np.linspace(min(.8, width / 3), width - min(.8, width / 3), max(3, int(width)))
        h = np.median(self(a + along[:, None, None] * u + depth[None, :, None] * back), 0) - ground
        eaves = float(np.median(h[1:3]))
        k = int(np.argmax(h[:13]))
        return eaves, float(max(h[k], eaves + .3)), float(np.clip(depth[k], 2.2, 5.5))


def ground_surfaces(batch, world, line, height):
    region = line.buffer(FAR)
    solid = unary_union([Polygon(b["poly"]) for b in world["buildings"] if Polygon(b["poly"]).distance(line) < FAR])
    roads = []
    for r in world["roads"]:
        kind, tags = r["tags"].get("highway"), r["tags"]
        if kind not in WIDTHS or tags.get("service") == "parking_aisle" and False:
            continue
        path = LineString(r["pts"])
        if path.distance(line) > FAR:
            continue
        wide = WIDTHS[kind] * (.72 if tags.get("oneway") == "yes" and kind != "service" else 1)
        roads.append(path.buffer(wide / 2, cap_style="round", join_style="round"))
    main = line.buffer(2.65, cap_style="flat")
    lanes = unary_union(roads + [main]).buffer(1.2).buffer(-1.2).difference(solid.buffer(.9)).buffer(-.9).buffer(1.8).buffer(-.9).simplify(.03).intersection(region)
    town = line.buffer(14)
    walk = unary_union([lanes.buffer(1.9), town]).difference(lanes).difference(solid.buffer(-.4)).intersection(region)
    setts = lanes.intersection(substring(line, SETTS_FROM, line.length).buffer(9, cap_style="flat"))
    asphalt = lanes.difference(setts)
    channel = setts.boundary.intersection(lanes.boundary.buffer(.02)).buffer(.30).intersection(setts)
    setts = setts.difference(channel)
    brick = walk.intersection(substring(line, SETTS_FROM - 30, line.length).buffer(16, cap_style="flat"))
    slabs = walk.difference(brick)
    greens = unary_union([Polygon(a["pts"]).buffer(0) for a in world["areas"] if a["tags"].get("landuse") in ("grass", "recreation_ground", "village_green", "cemetery", "meadow", "churchyard")
                          or a["tags"].get("leisure") in ("park", "garden", "pitch", "nature_reserve") or a["tags"].get("natural") in ("scrub", "wood", "grassland")])
    rest = region.difference(lanes).difference(walk).difference(solid.buffer(-.4))
    grass = unary_union([rest.intersection(greens), rest.difference(line.buffer(48))])
    yard = rest.difference(grass)
    lift = lambda z: (lambda p: height(p) + z)
    x0, y0, x1, y1 = region.bounds
    for shape, material, up, angle in ((setts, "setts", 0, .14), (channel, "concrete", 0, .14), (asphalt, "asphalt", 0, 0), (brick, "pavers", KERB, .14), (slabs, "paving", KERB, .14), (yard, "asphalt_old", .02, 0), (grass, "grass", .03, 0)):
        tree_shapes = polygons(shape)
        tree = STRtree(tree_shapes)
        for s in tree_shapes:
            prepare(s)
        step = 3.0
        for x in np.arange(np.floor(x0 / step) * step, x1, step):
            for y in np.arange(np.floor(y0 / step) * step, y1, step):
                cell = box(x, y, x + step, y + step)
                for i in tree.query(cell, predicate="intersects"):
                    piece = cell if tree_shapes[i].contains(cell) else tree_shapes[i].intersection(cell)
                    if piece.area > 1e-3:
                        flat_polygon(batch, material, piece, lift(up), (.66, .64, .60) if material == "concrete" else (1, 1, 1), angle=angle)
    # Bare ground just underneath, which hides hairline gaps between surfaces and carries on to the edge of the data.
    for step, inner, outer, material, drop in ((6.0, -1, FAR + 6, "under", .30), (24.0, FAR - 24, 1e9, "field", .0)):
        for x in np.arange(-640, 1040, step):
            for y in np.arange(-540, 1640, step):
                gap = Point(x + step / 2, y + step / 2).distance(line)
                if inner <= gap <= outer:
                    flat_polygon(batch, material, box(x, y, x + step, y + step), lift(-drop))
    # Kerbs: a stone strip along every edge between road and pavement.
    edge = lanes.boundary.intersection(walk.buffer(.05)).intersection(line.buffer(NEAR + 40))
    for path in getattr(edge, "geoms", [edge]):
        if path.geom_type != "LineString" or path.length < .3:
            continue
        pts = np.array(path.segmentize(1.0).coords)
        for p, q in zip(pts[:-1], pts[1:]):
            d = q - p
            n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-6)
            if lanes.contains(Point((p + q) / 2 + n * .1)):
                p, q, n = q, p, -n
            zp, zq = height(p)[0], height(q)[0]
            o = lambda c, z, off: np.array([*(c + n * off), z])
            top = [o(p, zp + KERB + .012, 0), o(q, zq + KERB + .012, 0), o(q, zq + KERB + .012, .14), o(p, zp + KERB + .012, .14)]
            face = [o(q, zq - .02, 0), o(p, zp - .02, 0), o(p, zp + KERB + .012, 0), o(q, zq + KERB + .012, 0)]
            size, tone = np.linalg.norm(d), .8 + .25 * ((int(p[0] * 7) * 31 + int(p[1] * 7)) % 10) / 10
            for quad, normal in ((top[::-1] if False else top, (0, 0, 1)), (face[::-1], (*-n, 0))):
                quad = np.array(quad)
                cross = np.cross(quad[1] - quad[0], quad[3] - quad[0])
                if cross @ np.array(normal) < 0:
                    quad = quad[::-1]
                batch.add("concrete", quad, [normal] * 4, [(0, 0), (size, 0), (size, .14), (0, .14)], [[0, 1, 2], [0, 2, 3]], (tone * .95, tone * .92, tone * .86))
    return lanes, walk, solid


def mass(batch, poly, ground, eaves, ridge, angle, wall, roof, tint, skip=lambda p, q: False, windows=False, seed=0):
    """A plain building: walls, with a ridged roof along `angle` whose slopes follow any footprint."""
    import random
    rng = random.Random(seed)
    poly = poly if poly.exterior.is_ccw else Polygon(poly.exterior.coords[::-1])
    axis = np.array([np.cos(angle), np.sin(angle)])
    across = np.array([-axis[1], axis[0]])
    pts = np.array(poly.exterior.coords)[:-1]
    offset = pts @ across
    middle, half = (offset.min() + offset.max()) / 2, max((offset.max() - offset.min()) / 2, .5)
    rise = min(ridge - eaves, half * 1.1)
    z = lambda p: eaves + rise * (1 - np.abs(np.atleast_2d(p) @ across - middle) / half)
    c = np.array(poly.centroid.coords[0])
    c = c + across * (middle - c @ across)
    halves = split(poly, LineString([c - axis * 200, c + axis * 200])) if rise > .4 else MultiPolygon([poly])
    k = rng.uniform(.8, 1.05)
    slope = np.hypot(1, rise / half)
    for g in halves.geoms:
        p = np.array(g.exterior.coords)[:-1]
        side = np.sign(np.array(g.centroid.coords[0]) @ across - middle) or 1
        n = np.array([*(across * side * rise / half), 1.0])
        n /= np.linalg.norm(n)
        import mapbox_earcut as earcut
        t = earcut.triangulate_float64(p, np.array([len(p)], "u4")).reshape(-1, 3)
        v = np.column_stack([p, z(p)])
        face = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        t[face[:, 2] < 0] = t[face[:, 2] < 0][:, [0, 2, 1]]
        batch.add(roof if rise > .4 else "lead", v, [n] * len(p), np.column_stack([p @ axis, (middle + half * side - p @ across) * side * slope]), t, (k, k * .97, k * .93))
    for p, q in zip(pts, np.roll(pts, -1, 0)):
        if np.linalg.norm(q - p) < .05 or skip(p, q):
            continue
        f = Frame(batch, p, q - p, ground - .6)
        w = np.linalg.norm(q - p)
        tops = [(0, z(p)[0] - ground + .6), (w, z(q)[0] - ground + .6)]
        dp, dq = p @ across - middle, q @ across - middle
        if dp * dq < 0:
            tops.insert(1, (w * dp / (dp - dq), eaves + rise - ground + .6))
        f.polygon(wall, [(0, 0), (w, 0), *tops[::-1]], 0, tint)
        if windows and w > 2.6:
            for level in range(max(1, int((eaves - ground) / 2.7))):
                for i in range(max(1, int(w / 3.0))):
                    u, v = w * (i + .5) / max(1, int(w / 3.0)), .6 + level * 2.7 + .95
                    if v + 1.3 > eaves - ground + .5:
                        continue
                    f.box("plain", u - .56, u + .56, v - .06, v + 1.36, 0, .02, (.84, .83, .79), "flrtb")
                    f.rect("glass", u - .5, u + .5, v, v + 1.3, .024, (1, 1, 1), [(0, 0), (1, 0), (1, 1), (0, 1)], rng.random())
                    f.box("plain", u - .02, u + .02, v, v + 1.3, .024, .04, (.84, .83, .79), "flr")
                    f.box("plain", u - .5, u + .5, v + .62, v + .67, .024, .04, (.84, .83, .79), "ftb")


# Surfaces that are just a colour: their roughness, and what their tint is multiplied by. They're drawn as one, "solid".
SOLID = {"paint": (.32, (1, 1, 1)), "metal": (.35, (1, 1, 1)), "plain": (.5, (1, 1, 1)), "wood": (.75, (1, 1, 1)), "lead": (.6, (.20, .21, .22)), "clay": (.85, (.36, .13, .065))}


def join_solids(parts):
    joined, base = [], 0
    for name, (rough, colour) in SOLID.items():
        part = parts.pop(name, None)
        if part is None:
            continue
        part["colour"] = np.column_stack([part["colour"][:, :3] * colour, np.full(len(part["colour"]), rough)]).astype("f4")
        part["index"] = part["index"] + base
        base += len(part["position"])
        joined.append(part)
    parts["solid"] = {k: np.concatenate([p[k] for p in joined]) for k in joined[0]}


def blocks(part, line, size=64.0):
    """Split a surface into square blocks, so that the game can skip what's out of view. Everything far away is one block."""
    centre = part["position"][part["index"]].mean(1)[:, :2]
    cell = np.floor(centre / size).astype(int)
    cell[shapely.distance(shapely.points(centre), line) > 150] = 10_000
    for key in np.unique(cell, axis=0):
        used, index = np.unique(part["index"][(cell == key).all(1)], return_inverse=True)
        yield {k: v[used] for k, v in part.items() if k != "index"} | {"index": index.reshape(-1, 3)}


def main():
    world, height, roofs = load(), Terrain(), Roofs()
    line = route(world)
    batch, far = Batch(), Batch()
    lanes, walk, solid = ground_surfaces(batch, world, line, height)
    cars, bays = park(batch, line, height)
    (ASSETS / "parked.json").write_text(json.dumps(cars, separators=(",", ":")))
    posts = furnish(batch, line, lanes, walk, solid, height, KERB, unary_union(bays))
    trees.build(world, line, height, ROOT, unary_union([lanes.buffer(.6), solid]))
    fronts = [f for f in frontages(world) if f["tags"].get("building") != "roof" and f["tags"].get("amenity") != "shelter"]
    for f in fronts:
        base = float(min(height(np.array([f["a"], f["b"]])))) + KERB
        f["ground"] = base
        f["eaves"], f["ridge"], f["deep"] = roofs.profile(f["a"], f["b"], base)
        f["eaves"] = max(f["eaves"], 3.6)
        f["ridge"] = max(f["ridge"], f["eaves"] + .3)
        f["style"] = choose(f)
    names = {f["id"]: (f["tags"]["name"], f["id"] // 7) for f in fronts if f["tags"].get("name")}
    signs = atlas(names, ASSETS / "textures" / "signs.webp")
    slabs, named = {}, set()
    for i, f in enumerate(fronts):
        if f["id"] in LANDMARKS:
            continue
        a, b, s = np.array(f["a"]), np.array(f["b"]), f["style"]
        if f["width"] < 2.4:
            s.shop, s.dormers, s.chimneys, s.top, s.timber = None, 0, 0, "eaves", False
        sign = signs.get(f["id"]) if f["id"] not in named else None
        if f["width"] >= 2.4:
            named.add(f["id"])
        front(batch, a, b, f["ground"], f["eaves"], f["ridge"], f["deep"], s, sign, f["id"] + i)
        u = (b - a) / np.linalg.norm(b - a)
        back = np.array([-u[1], u[0]]) * f["deep"] * 2
        slabs.setdefault(f["id"], []).append(Polygon([a, b, b + back, a + back]))
    built = 0
    for b in world["buildings"]:
        poly = Polygon(b["poly"])
        gap = poly.distance(line)
        if b["id"] in LANDMARKS or not poly.is_valid:
            continue
        ground = float(height(np.array(b["poly"])).min())
        import random
        rng = random.Random(b["id"])
        wall = rng.choices(("brick_old", "brick_red", "render", "stone"), (.4, .35, .2, .05))[0]
        tint = (.93, .90, .82) if wall == "render" else (rng.uniform(.85, 1.05),) * 3
        eaves, ridge = max(b["eaves"], ground + 2.2), max(b["ridge"], ground + 2.6)
        if b["id"] in slabs:
            rest = poly.difference(unary_union(slabs[b["id"]]).buffer(.05))
            for g in getattr(rest, "geoms", [rest]):
                if g.geom_type == "Polygon" and g.area > 4:
                    mass(batch, Polygon(g.exterior).simplify(.05), ground, eaves, ridge, b["ridge_angle"], wall, "slate" if rng.random() < .4 else "tiles", tint, seed=b["id"])
        else:
            mass(batch, poly.simplify(.05), ground, eaves, ridge, b["ridge_angle"], wall, "slate" if rng.random() < .35 else "tiles", tint, windows=gap < 120, seed=b["id"])
        built += 1
    for key, make in LANDMARKS.items():
        b = next(b for b in world["buildings"] if b["id"] == key)
        make(batch, b, float(height(np.array(b["poly"])).min()) + KERB)

    # Drivable surface and collision walls.
    x0, y0, x1, y1 = [np.floor(v) for v in line.buffer(110).bounds]
    cols, rows = int((x1 - x0) / CELL) + 1, int((y1 - y0) / CELL) + 1
    gx, gy = np.meshgrid(x0 + np.arange(cols) * CELL, y0 + np.arange(rows) * CELL)
    z = height(np.column_stack([gx.ravel(), gy.ravel()])).reshape(rows, cols)
    grid = rasterio.Affine(CELL, 0, x0 - CELL / 2, 0, CELL, y0 - CELL / 2)
    z += KERB * rasterize([walk], out_shape=(rows, cols), transform=grid, fill=0, default_value=1)
    low, scale = float(z.min()), .001
    (ASSETS / "ground.bin").write_bytes(((z - low) / scale).round().astype("<u2").tobytes())
    walls = []
    for b in world["buildings"]:
        poly = Polygon(b["poly"])
        if poly.distance(line) < 100:
            c = [*b["poly"], b["poly"][0]]
            walls += [[*map(lambda v: round(v, 2), (*p, *q))] for p, q in zip(c[:-1], c[1:])]
    for x, y, r in posts:
        walls += [[round(v, 2) for v in w] for w in ((x - r, y, x + r, y), (x, y - r, x, y + r))]
    for car in cars:
        c = [[round(float(v), 2) for v in p] for p in outline(car)]
        walls += [[*p, *q] for p, q in zip(c, c[1:] + c[:1])]
    at = line.interpolate(300)
    ahead = line.interpolate(301)
    spawn = dict(x=round(at.x, 2), y=round(at.y, 2), heading=round(float(np.arctan2(ahead.y - at.y, ahead.x - at.x)), 4))
    (ASSETS / "ground.json").write_text(json.dumps(dict(x0=x0, y0=y0, cell=CELL, cols=cols, rows=rows, zMin=low, zScale=scale, walls=walls, spawn=spawn, route=[[round(x, 2), round(y, 2)] for x, y in line.coords]), separators=(",", ":")))

    parts = batch.parts()
    def detail(centres):
        gap = shapely.distance(shapely.points(centres[:, :2]), line)
        return np.select([gap < 13, gap < 40], [1.8, 5.0], 25.0)

    for name, part in parts.items():
        if name not in ("plain", "inside", "lamp", "sign", "glass", "shopglass", "metal", "paint", "marking", "lantern", "under", "field"):
            subdivide(part, detail)
    bake(parts, height, blockers(cars))
    join_solids(parts)
    print(len(fronts), "fronts,", built, "other buildings,", {k: len(v["index"]) for k, v in parts.items()}, "total", sum(len(v["index"]) for v in parts.values()))
    raw = ROOT / "out" / "street_raw.glb"
    raw.parent.mkdir(exist_ok=True)
    glb.write(raw, [dict(name=f"{k}@{i}", parts={k: b}) for k, v in parts.items() for i, b in enumerate(blocks(v, line))], {k: {} for k in parts})
    subprocess.run(["node", ROOT / "tools" / "optimise.mjs", raw, ASSETS / "street.glb"], check=True)


if __name__ == "__main__":
    main()
