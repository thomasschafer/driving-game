"""
Build the world: public/assets/street-*.glb, ground.bin, ground.json, kerb.png, trees.*, parked.json and textures/{signs,cutout,decals,leaves}.webp.

--draft bakes rough, blotchy light in a quarter of the time, for checking shapes.
"""
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import rasterio
import shapely
from PIL import Image
from rasterio.features import rasterize
from scipy import ndimage
from shapely.geometry import LineString, Polygon
from shapely.ops import substring, unary_union

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "world")]
import glb
import houses
import plots
import roads
import sidewalls
import signage
import sprites
import suburb
import trees
from bake import bake, subdivide
from facade import front
from frontage import frontages, load
from furniture import furnish
from ground import FAR, KERB, SETTS_FROM, SETTS_REACH, Layout, Terrain, add_bridges, lay, waters
from kit import BLOCK, Batch, Frame, block_of
from landmarks import LANDMARKS
from mass import flank_window, mass
from parking import blockers, outline, park
from routes import everything, lines
from signs import atlas
from styles import choose

ASSETS = ROOT / "public" / "assets"
ORIGIN = (497050.0, 143850.0)
HEIGHT_CELL, KERB_CELL = 2.0, .5
SUNK = .12                    # How far the pavement may rise above a shop's floor at the uphill end.
# Too small or too plain to need extra vertices for the baked light.
PLAIN = ("plain", "inside", "lamp", "sign", "glass", "shopglass", "metal", "paint", "marking", "lantern", "under", "field", "water", "hedge", "cutout", "decal")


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


# Surfaces drawn together from one stack of textures, in this order. src/world/materials.ts has the same list.
MASONRY = ["brick_old", "brick_red", "brick_dark", "stone", "ashlar", "render", "tiles", "slate", "concrete", "hedge"]


def join_masonry(parts):
    """One "masonry" part, with each vertex's layer in its colour's alpha and its texture coordinates in whole tiles."""
    sizes = json.loads((ASSETS / "textures" / "textures.json").read_text())
    joined, base = [], 0
    for layer, name in enumerate(MASONRY):
        part = parts.pop(name, None)
        if part is None:
            continue
        part["uv"] = part["uv"] / np.array(sizes[name]["size"] if name in sizes else (1, 1), "f4")
        part["colour"] = part["colour"].copy()
        part["colour"][:, 3] = layer / 15
        part["index"] = part["index"] + base
        base += len(part["position"])
        joined.append(part)
    parts["masonry"] = {k: np.concatenate([p[k] for p in joined]) for k in joined[0]}


def blocks(part, ways):
    """
    Split a surface into square blocks, so that the game can skip what's out of view, and sort them into sections by the
    nearest driven road. Everything far away is one block of the "backdrop".
    """
    cell = block_of(part["position"][part["index"]].mean(1))
    names, middle = list(ways), shapely.points((cell + .5) * BLOCK)
    gaps = np.stack([shapely.distance(middle, ways[n]) for n in names])
    section, far = gaps.argmin(0), gaps.min(0) > FAR + BLOCK
    cell[far], section[far] = 10_000, len(names)
    for key in np.unique(np.column_stack([section, cell]), axis=0):
        used, index = np.unique(part["index"][(section == key[0]) & (cell == key[1:]).all(1)], return_inverse=True)
        yield (names + ["backdrop"])[key[0]], {k: v[used] for k, v in part.items() if k != "index"} | {"index": index.reshape(-1, 3)}


def flanks(batch, a, b, f, others):
    """A few plain windows in the side walls that no neighbour covers."""
    u = (b - a) / np.linalg.norm(b - a)
    back, long, rng = np.array([-u[1], u[0]]), f["deep"] * 2, random.Random(f["id"] + 3)
    for corner, along, out in ((a + back * long, -back, -u), (b, back, u)):
        wall = Frame(batch, corner, along, f["ground"])
        for s in (long * .3, long * .7) if long > 6.5 else (long / 2,):
            spot = corner + along * s
            # Nothing may stand near the window, whether it's another house or a wing of this one.
            if len(others.query(LineString([spot + out * .3, spot + out * 3.5]), predicate="intersects")):
                continue
            for v in np.arange(3.9, f["eaves"] - 1.7, 2.7):
                flank_window(wall, s, v, rng)

def shops(batch, world, height):
    """The fronts along the High Street. Returns the ground each one's main range covers, by building."""
    roofs = Roofs()
    fronts = [f for f in frontages(world) if f["tags"].get("building") != "roof" and f["tags"].get("amenity") != "shelter"]
    for f in fronts:
        ends = height(np.array([f["a"], f["b"]])) + KERB
        # On a slope the floor is level with the pavement near its high end, so that the front isn't buried there.
        base = float(max(ends.min(), ends.max() - SUNK))
        f["ground"], f["foot"], f["uphill"] = base, float(base - ends.min()), int(ends.argmax())
        f["eaves"], f["ridge"], f["deep"] = roofs.profile(f["a"], f["b"], base)
        f["eaves"] = max(f["eaves"], 3.6)
        f["ridge"] = max(f["ridge"], f["eaves"] + .3)
        f["style"] = choose(f)
        if f["style"].shop and f["foot"] > .2:
            # The door is where there's no step up to it.
            f["style"].shop = f["style"].shop | {"door": float(f["uphill"])}
    names = {f["id"]: (f["tags"]["name"], f["id"] // 7) for f in fronts if f["tags"].get("name")}
    signs = atlas(names, ASSETS / "textures" / "signs.webp")
    slabs, named = {}, set()
    others = shapely.STRtree([Polygon(b["poly"]) for b in world["buildings"]])
    for i, f in enumerate(fronts):
        if f["id"] in LANDMARKS:
            continue
        a, b, s = np.array(f["a"]), np.array(f["b"]), f["style"]
        if f["width"] < 2.4:
            s.shop, s.dormers, s.chimneys, s.top, s.timber = None, 0, 0, "eaves", False
        # A building with several fronts wears its name on the one its style chooses, or else the first that's wide enough.
        chosen = s.sign_edge if s.sign_edge is not None else f["edge"]
        sign = signs.get(f["id"]) if f["edge"] == chosen and f["id"] not in named else None
        if f["width"] >= 2.4 and f["edge"] == chosen:
            named.add(f["id"])
        front(batch, a, b, f["ground"], f["eaves"], f["ridge"], f["deep"], s, sign, f["id"] + i, foot=f["foot"] + .1 if f["foot"] > .02 else 0)
        u = (b - a) / np.linalg.norm(b - a)
        back = np.array([-u[1], u[0]]) * f["deep"] * 2
        slabs.setdefault(f["id"], []).append(Polygon([a, b, b + back, a + back]))
        flanks(batch, a, b, f, others)
    return slabs


def buildings(batch, world, height, slabs, roads):
    for b in world["buildings"]:
        poly = Polygon(b["poly"])
        if b["id"] in LANDMARKS or not poly.is_valid:
            continue
        ground = float(height(np.array(b["poly"])).min())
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
            mass(batch, poly.simplify(.05), ground, eaves, ridge, b["ridge_angle"], wall, "slate" if rng.random() < .35 else "tiles", tint, windows=poly.distance(roads) < 120, seed=b["id"])
    for key, make in LANDMARKS.items():
        b = next(b for b in world["buildings"] if b["id"] == key)
        make(batch, b, float(height(np.array(b["poly"])).min()) + KERB, height)


def drivable(world, layout, height, posts, cars, rails):
    """What the physics needs: heights, where the pavement is, and everything solid."""
    x0, y0, x1, y1 = [np.floor(v) for v in layout.everything.buffer(FAR).bounds]
    cols, rows = int((x1 - x0) / HEIGHT_CELL) + 1, int((y1 - y0) / HEIGHT_CELL) + 1
    gx, gy = np.meshgrid(x0 + np.arange(cols) * HEIGHT_CELL, y0 + np.arange(rows) * HEIGHT_CELL)
    z = height(np.column_stack([gx.ravel(), gy.ravel()]))
    low, scale = float(z.min()), .001
    (ASSETS / "ground.bin").write_bytes(((z - low) / scale).round().astype("<u2").tobytes())
    wide, tall = int((x1 - x0) / KERB_CELL) + 1, int((y1 - y0) / KERB_CELL) + 1
    grid = rasterio.Affine(KERB_CELL, 0, x0 - KERB_CELL / 2, 0, KERB_CELL, y0 - KERB_CELL / 2)
    Image.fromarray(rasterize([layout.walk], out_shape=(tall, wide), transform=grid, fill=0, default_value=255).astype("u1")).convert("1").save(ASSETS / "kerb.png", optimize=True)

    solid = []
    ring = lambda points: solid.extend([[*map(lambda v: round(float(v), 2), (*p, *q))] for p, q in zip(points[:-1], points[1:])])
    for b in world["buildings"]:
        if Polygon(b["poly"]).distance(layout.everything) < FAR:
            ring([*b["poly"], b["poly"][0]])
    # Nobody can drive off the edge.
    ring([(x0 + 2, y0 + 2), (x1 - 2, y0 + 2), (x1 - 2, y1 - 2), (x0 + 2, y1 - 2), (x0 + 2, y0 + 2)])
    for line in rails:
        ring(list(line.simplify(.05).coords))
    for x, y, r in posts:
        ring([(x - r, y), (x + r, y)]), ring([(x, y - r), (x, y + r)])
    for car in cars:
        c = outline(car)
        ring([*c, c[0]])
    town = layout.town
    at, ahead = town.interpolate(300), town.interpolate(301)
    spawn = dict(x=round(at.x, 2), y=round(at.y, 2), heading=round(float(np.arctan2(ahead.y - at.y, ahead.x - at.x)), 4))
    routes = {name: [[round(x, 2), round(y, 2)] for x, y in line.coords] for name, line in layout.lines.items()}
    near = layout.everything.buffer(200)
    others = [LineString(r["pts"]).simplify(1) for r in world["roads"] if r["tags"]["highway"] in ("primary", "tertiary", "unclassified", "residential")]
    everywhere = [[[round(x, 1), round(y, 1)] for x, y in road.coords] for road in others if road.intersects(near)]
    setts = dict(line=[[round(x, 2), round(y, 2)] for x, y in substring(layout.town, SETTS_FROM, layout.town.length).coords], reach=SETTS_REACH)
    (ASSETS / "ground.json").write_text(json.dumps(dict(x0=x0, y0=y0, cell=HEIGHT_CELL, cols=cols, rows=rows, zMin=low, zScale=scale, kerb=dict(height=KERB, cell=KERB_CELL, cols=wide, rows=tall),
                                                        walls=solid, spawn=spawn, routes=routes, map=everywhere, setts=setts), separators=(",", ":")))


def main():
    world, height, batch = load(), Terrain(), Batch()
    ways = lines(world)
    driven = everything(ways)
    height.carve(waters(world, driven))
    add_bridges(world, driven, height)
    layout = Layout(world, ways, height)
    print("bridges", [round(b.path.length) for b in height.bridges])
    sprites.cutouts(ASSETS / "textures" / "cutout.webp", signage.plates(world, driven))
    sprites.decals(ASSETS / "textures" / "decals.webp")
    rng = random.Random(9)
    height.crown_roads(world, driven)
    buildings(batch, world, height, shops(batch, world, height), driven)
    homes = plots.plan(world, layout, houses.DOORS, rng)
    rails = lay(batch, layout, height)
    cars, bays = park(batch, layout.town, height)
    gives = roads.junctions(world, layout)
    cars += suburb.parked(world, layout, height, roads.keep_clear(world, layout, gives))
    (ASSETS / "parked.json").write_text(json.dumps(cars, separators=(",", ":")))
    posts = furnish(batch, layout.town, layout.lanes, layout.walk, layout.solid, height, KERB, unary_union(bays))
    posts += suburb.lights(batch, layout, height, KERB)
    roads.markings(batch, world, layout, height, gives)
    roads.surface(batch, world, layout, height, gives)
    posts += signage.erect(batch, world, layout, height, KERB, gives, posts, cars)
    rails += plots.dress(batch, world, layout, height, *homes, rng)
    plots.riverside(batch, layout, height, rng)
    trunks = trees.build(world, driven, height.bare, ROOT, layout.lanes, unary_union([layout.lanes.buffer(.6), layout.solid, layout.decks.buffer(5), layout.ballast.buffer(1), layout.water.buffer(-1), *(d[0] for d in layout.drives)]), layout.water, layout.town.buffer(22))
    drivable(world, layout, height, posts + trunks, cars, rails)

    sidewalls.dress(batch, world, height, driven)
    parts = batch.parts()

    def detail(centres):
        gap = shapely.distance(shapely.points(centres[:, :2]), driven)
        return np.select([gap < 13, gap < 40], [1.8, 5.0], 25.0)

    for name, part in parts.items():
        if name not in PLAIN:
            subdivide(part, detail)
    bake(parts, height, blockers(cars))
    join_solids(parts)
    join_masonry(parts)
    sections = {}
    for name, part in parts.items():
        for i, (section, block) in enumerate(blocks(part, ways)):
            sections.setdefault(section, []).append(dict(name=f"{name}@{i}", parts={name: block}))
    (ROOT / "out").mkdir(exist_ok=True)
    for section, nodes in sections.items():
        raw = ROOT / "out" / f"street_{section}_raw.glb"
        used = {next(iter(n["parts"])): {} for n in nodes}
        glb.write(raw, nodes, used)
        subprocess.run(["node", ROOT / "tools" / "optimise.mjs", raw, ASSETS / f"street-{section}.glb"], check=True, stdout=subprocess.DEVNULL)
        print(section, sum(len(p["index"]) for n in nodes for p in n["parts"].values()), "triangles")


if __name__ == "__main__":
    main()
