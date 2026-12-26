"""
One tile, built from the file that plan.py cut for it: I_J.glb, I_J.bin and I_J.json.

Its surroundings are built as well, to the same rules, so that light, shadows and side walls come out right at the edges. What's
in them belongs to other tiles and is thrown away at the end.
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import shapely

from shapely.geometry import Polygon
from shapely.ops import unary_union

import carparks
import glb
import houses
import landmarks_area
import pedestrians
import pitches
import plots
import railway
import roads
import sidewalls
import signage
import suburb
import town
from bake import bake, shade, subdivide
from furniture import furnish
from ground import CELL, KERB, OPEN_SIDED, SETTS_FROM, SETTS_REACH, TILE, polylines
from kit import BLOCK, SIZES, Batch, polygons
from laying import lay
from parking import blockers, outline, park

ROOT = Path(__file__).resolve().parents[2]
KERB_CELL, SCALE = .5, .001
MOST = 300_000                # Triangles in a tile. The busiest have fewer corners for the light to vary between.
# Too small or too plain to need extra vertices for the baked light.
PLAIN = ("plain", "inside", "lamp", "sign", "glass", "shopglass", "metal", "paint", "marking", "lantern", "under", "field", "water", "hedge", "cutout", "decal")
# Surfaces that are just a colour: their roughness, and what their tint is multiplied by. They're drawn as one, "solid".
SOLID = {"paint": (.32, (1, 1, 1)), "metal": (.35, (1, 1, 1)), "plain": (.5, (1, 1, 1)), "wood": (.75, (1, 1, 1)), "lead": (.6, (.20, .21, .22)), "clay": (.85, (.36, .13, .065))}
# Surfaces drawn together from one stack of textures, in this order. src/world/materials.ts has the same list.
MASONRY = ["brick_old", "brick_red", "brick_dark", "stone", "ashlar", "render", "tiles", "slate", "concrete", "hedge"]


def joined(parts, name, changed):
    """Merge some parts into one: `changed` gives each its new arrays."""
    pieces, base = [], 0
    for part in changed:
        pieces.append(part | {"index": part["index"] + base})
        base += len(part["position"])
    if pieces:
        parts[name] = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}


def merge(parts):
    """Turn the builder's materials into the game's, which are few so that there's little to draw."""
    solids = [(parts.pop(name), rough, colour) for name, (rough, colour) in SOLID.items() if name in parts]
    joined(parts, "solid", [p | {"colour": np.column_stack([p["colour"][:, :3] * colour, np.full(len(p["colour"]), rough)]).astype("f4")} for p, rough, colour in solids])
    masonry = []
    for layer, name in enumerate(MASONRY):
        part = parts.pop(name, None)
        if part is not None:
            # Each vertex's layer goes in its colour's alpha, and its texture coordinates count whole pictures.
            colour = part["colour"].copy()
            colour[:, 3] = layer / 15
            masonry.append(part | {"uv": part["uv"] / SIZES.get(name, 1), "colour": colour})
    joined(parts, "masonry", masonry)


def rounded(uv, step):
    """Texture coordinates no finer than they need to be, which halves the room they take once compressed."""
    return (np.round(uv / step) * step).astype("f4")


def blocks(part, tile):
    """Split a surface into the four blocks of a tile, so that the game can skip what's out of view."""
    x0, y0 = tile.bounds[:2]
    cell = np.clip(np.floor((part["position"][part["index"]].mean(1)[:, :2] - (x0, y0)) / BLOCK).astype(int), 0, int(TILE / BLOCK) - 1)
    for key in np.unique(cell, axis=0):
        used, index = np.unique(part["index"][(cell == key).all(1)], return_inverse=True)
        yield {k: v[used] for k, v in part.items() if k != "index"} | {"index": index.reshape(-1, 3)}


def build(window, atlases, signs, out, rays):
    """Build a tile and write its files into `out`. Returns what it holds and what it cost."""
    world, layout, height, (i, j) = window["world"], window["layout"], window["surface"], window["tile"]
    tile = shapely.box(i * TILE, j * TILE, (i + 1) * TILE, (j + 1) * TILE)
    batch = Batch(tile)
    houses.use(window["context"])
    looks = town.buildings(batch, world, height, town.shops(batch, world, window["fronts"], signs))
    rails = lay(batch, layout, height, window["triangles"], tile)
    cars, bays = park(batch, layout.town, height)
    gives = roads.junctions(world, layout)
    cars += suburb.parked(batch, world, layout, height, roads.keep_clear(world, layout, gives))
    cars += carparks.fill(batch, world, layout, height)
    cars += suburb.on_drives(batch, layout, window["plots"], height)
    posts = furnish(batch, layout.town, layout.lanes, layout.walk, layout.solid, height, KERB, unary_union(bays))
    posts += suburb.lights(batch, layout, height, KERB)
    roads.markings(batch, world, layout, height, gives)
    roads.surface(batch, world, layout, height, gives)
    posts += signage.erect(batch, world, layout, height, gives, posts, cars)
    rails += railway.build(batch, layout, height)
    rails += pitches.lay_out(batch, layout, height)
    rails += signage.closures(batch, height, window["ends"])
    rails += plots.dress(batch, layout, height, window["plots"], window["empty"])
    plots.riverside(batch, layout, height)
    rails += landmarks_area.river_features(batch, layout, height, tile)
    trunks = window["trunks"]
    walls = solid(world, layout, posts + trunks, cars, rails, tile)
    people = pedestrians.place(world, layout, walls, trunks, tile, window["context"]["eff_tags"])
    sidewalls.dress(batch, world, height, layout.everything)

    parts = batch.parts()
    loop, streets = layout.driven, layout.everything
    def detail(centres):
        points = shapely.points(centres[:, :2])
        near, busy = shapely.distance(points, streets), shapely.distance(points, loop)
        return np.select([busy < 13, near < 10, busy < 40, near < 30], [2.3, 4.0, 6.0, 10.0], 25.0)
    # Open ground is lit evenly enough to do with fewer.
    ease = {"grass": 2.2, "asphalt_old": 1.4}
    for coarser in (1, 1.35, 1.8, 2.6, 4, 8):
        cut = {name: subdivide(part | {"normal": part["normal"].copy()}, lambda c: detail(c) * coarser * ease.get(name, 1)) if name not in PLAIN else part for name, part in parts.items()}
        if sum(len(part["index"]) for part in cut.values()) < MOST:
            break
    parts = cut
    samples = bake(parts, [*batch.parts(batch.around).items(), *blockers(cars).items()], height, rays, seed=(i + 50) * 1000 + j)
    shade(parts, window["crowns"])
    merge(parts)
    for name, part in parts.items():
        part["uv"] = rounded(part["uv"], 1 / 16384 if name in ("cutout", "decal", "sign") else 1 / 1024 if name == "masonry" else 1 / 512)
    nodes = [dict(name=f"{name}@{k}", parts={name: block}) for name, part in sorted(parts.items()) for k, block in enumerate(blocks(part, tile))]
    raw = ROOT / "out" / "world" / f"{i}_{j}_raw.glb"
    glb.write(raw, nodes, {name: {} for name in sorted(parts)})
    subprocess.run(["node", ROOT / "tools" / "optimise.mjs", raw, out / f"{i}_{j}.glb"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    raw.unlink()
    base = drivable(layout, height, tile, out / f"{i}_{j}.bin")
    mine = [c for c in cars if batch.holds(c["x"], c["y"])]
    (out / f"{i}_{j}.json").write_text(json.dumps(dict(z=base, walls=walls, parked=mine, people=people), separators=(",", ":")))
    return dict(triangles=sum(len(n["parts"][name]["index"]) for n in nodes for name in n["parts"]), draws=len(nodes), samples=samples, walls=len(walls), parked=len(mine), bytes=(out / f"{i}_{j}.glb").stat().st_size,
                looks=looks, by={name: len(part["index"]) for name, part in parts.items()})


def drivable(layout, height, tile, path):
    """What the car drives on: heights, where the pavement is, and where the road is laid in setts. Returns the height that they count from."""
    x0, y0 = tile.bounds[:2]
    n = int(TILE / CELL) + 1
    c, r = round((x0 - height.x0) / CELL), round((y0 - height.y0) / CELL)
    z = height.z[r:r + n, c:c + n]
    base = int(np.floor(z.min()))
    if z.shape != (n, n) or (z.max() - base) / SCALE > 65535:
        raise ValueError(f"heights don't fit in the file for the tile at {x0}, {y0}")
    m = int(TILE / KERB_CELL) + 1
    gx, gy = np.meshgrid(x0 + np.arange(m) * KERB_CELL, y0 + np.arange(m) * KERB_CELL)
    setts = layout.lanes.intersection(shapely.ops.substring(layout.town, SETTS_FROM, layout.town.length).buffer(SETTS_REACH, cap_style="flat"))
    points, on = np.column_stack([gx.ravel(), gy.ravel()]), []
    for shape in (layout.walk, setts):
        shapely.prepare(shape)
        on.append(shapely.intersects_xy(shape, *points.T))
    # Where the kerb is dropped, so is the pavement behind it.
    if layout.ramps:
        dropped = unary_union(layout.slopes())
        shapely.prepare(dropped)
        near = np.flatnonzero(on[0] & shapely.intersects_xy(dropped, *points.T))
        on[0][near] = layout.pavement(points[near]) > KERB * .6
    bits = b"".join(np.packbits(o).tobytes() for o in on)
    path.write_bytes(np.round((z - base) / SCALE).astype("<u2").tobytes() + bits)
    return base


def solid(world, layout, posts, cars, rails, tile):
    """Everything in a tile that stops a car, as lines."""
    found = []
    ring = lambda points: found.extend(zip(points[:-1], points[1:]))
    for b in world["buildings"]:
        if b["tags"].get("building") in OPEN_SIDED:
            posts = posts + [(*p, .14) for p in town.posts_of(Polygon(b["poly"]))]
        else:
            ring([*b["poly"], b["poly"][0]])
    for line in rails:
        ring(list(line.simplify(.05).coords))
    for x, y, r in posts:
        ring([(x - r, y), (x + r, y)]), ring([(x, y - r), (x, y + r)])
    for car in cars:
        c = outline(car)
        ring([*c, c[0]])
    # Rivers and ponds, but not streams, which are only a step deep.
    banks = unary_union([p.boundary for p in polygons(layout.water) if p.area > 150]).difference(unary_union([layout.decks, layout.lanes.buffer(1), layout.region.boundary.buffer(.1)]))
    for path in polylines(banks.simplify(.15)):
        ring(list(path.coords))
    for bridge in layout.flyovers:
        for path in polylines(bridge.path.buffer(bridge.width / 2 + .3, cap_style="flat").exterior.difference(layout.lanes.buffer(.4))):
            ring(list(path.coords))
    if not found:
        return []
    ends = np.round(np.array(found, float).reshape(-1, 4), 2)
    return ends[shapely.intersects(tile, shapely.linestrings(ends.reshape(-1, 2, 2)))].tolist()
