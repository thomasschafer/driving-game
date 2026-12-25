"""
What the whole map has to agree on before any tile is built: which roads there are and how wide, the shape of the ground, where
the kerbs, plots and drives go, what the High Street's fronts look like, and the painted atlases.

It's worked out once, kept in out/world, and cut into one file for each tile with everything that tile needs. A tile only has
to be built again when its own file changes, or the code does.
"""
import hashlib
import multiprocessing as mp
import pickle
import sys
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import substring, unary_union

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "world")]
import houses
import plots
import signage
import signs
import sprites
import town
import trees
from frontage import load as load_world
from ground import CELL, OPEN_SIDED, TILE, Layout, Surface, Terrain, add_bridges, polylines, waters
from kit import Batch, polygons
from landmarks import LANDMARKS
from roads import along
from routes import lines
from streets import Street, public, road_width, streets

ASSETS = ROOT / "public" / "assets"
OUT = ROOT / "out" / "world"
# The map in tiles: the first column and row, and one past the last. The survey reaches a little beyond.
MAP = (-7, -7, 6, 10)
MARGIN = 64.0                 # Metres round a tile that are built with it.
HERE = Path(__file__).resolve().parent
# What decides the plan, and what only matters once a tile is built.
LYING = ("streets", "ground", "tin", "kit")
PLANNING = ("plan", "streets", "ground", "tin", "plots", "eras", "college", "houses", "modern", "town", "styles", "signs", "sprites", "mass", "kit", "trees")


MAPS = ROOT / "data" / "world.json", ROOT / "data" / "terrain.npz"
ROUTES = ROOT / "tools" / "routes.py", ROOT / "tools" / "frontage.py"


def digest(*things):
    h = hashlib.sha256()
    for thing in things:
        h.update(thing if isinstance(thing, bytes) else Path(thing).read_bytes())
    return h.hexdigest()


def tile_box(i, j):
    return box(i * TILE, j * TILE, (i + 1) * TILE, (j + 1) * TILE)


def road_ends(streets, land):
    """Where streets run off the edge of the map, a little inside it: (point, the way out, the road's width)."""
    out = []
    for street in streets:
        for part in polylines(street.line.intersection(land)):
            for start, end in ((0, 1), (-1, -2)):
                p = Point(part.coords[start])
                if part.length > 20 and land.boundary.distance(p) < .01:
                    back = part.length - 7 if start else 7
                    q, d = along(part, back)
                    out.append((q, d if start else -d, street.width))
    return out


class Plan:
    """The whole map's roads, ground and plots."""

    def __init__(self, world, streets, surface, layout, context, fronts, atlases, signs, tiles):
        self.world, self.streets, self.surface, self.layout, self.context, self.fronts = world, streets, surface, layout, context, fronts
        self.atlases, self.signs, self.tiles = atlases, signs, tiles
        self.plots, self.empty, self.trees, self.trunks, self.crowns, self.found, self.ends = [], [], {}, [], [], None, None

    def window(self, i, j):
        """Everything that building one tile needs."""
        tile = tile_box(i, j)
        area = tile.buffer(MARGIN, join_style="mitre")
        wide = area.buffer(60)
        if self.found is None:
            # Where everything is, so that looking for what's near is quick.
            self.found = [shapely.STRtree(s) for s in ([Point(p.at((p.start + p.end) / 2)) for p in self.plots], [Polygon(b["poly"]) for b in self.world["buildings"]], [Point(p["p"]) for p in self.world["points"]],
                                                       [LineString(r["pts"]) for r in self.world["roads"]], [substring(e.path, e.start, e.end) for e in self.empty], [Point(t[:2]) for t in self.trunks], [Point(t[:2]) for t in self.crowns])]
        pick = lambda k, things, shape: [things[n] for n in sorted(self.found[k].query(shape, predicate="intersects"))]
        homes = pick(1, self.world["buildings"], area)
        ids = {b["id"] for b in homes}
        world = dict(buildings=homes, points=pick(2, self.world["points"], area), roads=pick(3, self.world["roads"], wide))
        k = int(TILE / CELL)
        corners = self.surface.tin.triangles((j - MAP[1]) * k, (i - MAP[0]) * k)
        triangles = np.stack([self.surface.x0 + corners[..., 1] * CELL, self.surface.y0 + corners[..., 0] * CELL], -1)
        if self.ends is None:
            self.ends = road_ends(self.layout.streets, unary_union([tile_box(*t) for t in self.tiles]))
        return dict(ends=[e for e in self.ends if tile.contains(Point(e[0]))], tile=(i, j), world=world, surface=self.surface.window(wide.bounds), layout=self.layout.window(area.bounds), triangles=triangles, context=houses.cut(self.context, area.bounds),
                    fronts=[f for f in self.fronts if f["id"] in ids], plots=pick(0, self.plots, area), empty=pick(4, self.empty, area), trunks=pick(5, self.trunks, tile.buffer(1.5)), crowns=pick(6, self.crowns, tile.buffer(12)))


def _doors(job):
    """Where the front doors in one tile are, found by building its houses and throwing them away."""
    world, surface, context, fronts, tile, atlases = job
    houses.use(context), use_atlases(atlases)
    houses.DOORS.clear()
    homes = dict(world, buildings=[b for b in world["buildings"] if tile.contains(Polygon(b["poly"]).centroid) and b["id"] not in LANDMARKS and b["id"] not in context["slabs_ids"]])
    town.buildings(Batch(), homes, surface, {})
    return [tuple(map(float, d)) for d in houses.DOORS]


def use_atlases(atlases):
    for table, values in zip((sprites.CUTOUT, sprites.GLYPHS, sprites.DECAL, signs._REGISTRY), atlases):
        table.clear()
        table.update(values)


def part_for_roads(world):
    """Some streets pass through buildings, under an upper floor. Open the building up there, all the way, so that they can be driven."""
    through = shapely.STRtree([LineString(r["pts"]) for r in world["roads"] if public(r)])
    widths = [road_width(r) for r in world["roads"] if public(r)]
    out = []
    for b in world["buildings"]:
        poly = Polygon(b["poly"])
        hit = [i for i in through.query(poly, predicate="intersects") if through.geometries[i].intersection(poly).length > 2] if poly.is_valid else []
        if not hit or b["tags"].get("building") in OPEN_SIDED:
            out.append(b)
            continue
        rest = [p for p in polygons(poly.difference(unary_union([through.geometries[i].buffer(widths[i] / 2 + 1.1, cap_style="flat") for i in hit]))) if p.area > 14]
        out += [b | dict(id=b["id"] if k == 0 else b["id"] * 10 + k, poly=[list(c) for c in p.exterior.coords[:-1]]) for k, p in enumerate(sorted(rest, key=lambda p: -p.area))]
    world["buildings"] = out


def lie(world, area):
    """The shape of the ground and what covers it: (streets, terrain, surface, layout). This is what takes longest, and changes least."""
    ways, roads = lines(world), streets(world, area)
    say(f"{len(roads)} streets, {sum(s.line.intersection(area).length for s in roads) / 1000:.0f} km")
    terrain = Terrain(roads)
    lesser = [Street(r["id"], LineString(r["pts"]), "", "service", road_width(r), False) for r in world["roads"] if r["tags"]["highway"] == "service" and LineString(r["pts"]).length > 12]
    terrain.level_across([*roads, *lesser], [LineString(r["pts"]) for r in world["roads"] if r["tags"].get("bridge") == "yes" and r["tags"]["highway"] not in ("footway", "path", "steps")])
    terrain.carve(*waters(world, area))
    terrain.flyovers = add_bridges(world, roads, terrain)
    terrain.crown_roads(world)
    surface = Surface.of(terrain, MAP)
    say(f"ground done, with {len(terrain.bridges)} bridges and {len(terrain.flyovers)} flyovers")
    layout = Layout(world, ways, roads, terrain, area)
    say("roads and pavements done")
    return roads, terrain, surface, layout


def kept(name, key, work):
    """What `work` gives, from last time if its key hasn't changed."""
    data, stamp = OUT / f"{name}.pkl", OUT / f"{name}.key"
    if stamp.exists() and stamp.read_text() == key:
        return pickle.loads(data.read_bytes())
    out = work()
    data.write_bytes(pickle.dumps(out, 5))
    stamp.write_text(key)
    return out


def make(jobs):
    world, area = load_world(), box(MAP[0] * TILE, MAP[1] * TILE, MAP[2] * TILE, MAP[3] * TILE)
    part_for_roads(world)
    roads, terrain, surface, layout = kept("lie", digest(*MAPS, *(HERE / f"{n}.py" for n in LYING), *ROUTES), lambda: lie(world, area))
    fronts = town.fronts(world, surface)
    context = houses.prepare(world, roads, layout.driven, {f["id"] for f in fronts})
    houses.use(context)
    names = {f["id"]: (f["tags"]["name"], f["id"] // 7) for f in fronts if f["tags"].get("name")}
    lettering = signs.atlas(names, ASSETS / "textures" / "signs.webp")
    sprites.cutouts(ASSETS / "textures" / "cutout.webp", "".join(signage.spelt(s.name) for s in roads))
    sprites.decals(ASSETS / "textures" / "decals.webp")
    atlases = tuple(dict(t) for t in (sprites.CUTOUT, sprites.GLYPHS, sprites.DECAL, signs._REGISTRY))
    say("atlases painted")
    ways_in = unary_union([s.line for s in roads] + [LineString(r["pts"]) for r in world["roads"] if r["tags"]["highway"] == "service" and public(r)]).buffer(40)
    shapely.prepare(ways_in)
    tiles = [(i, j) for j in range(MAP[1], MAP[3]) for i in range(MAP[0], MAP[2]) if ways_in.intersects(tile_box(i, j))]
    whole = Plan(world, roads, surface, layout, context, fronts, atlases, lettering, tiles)
    def errands():
        for i, j in tiles:
            tile = tile_box(i, j)
            some = dict(buildings=[b for b in world["buildings"] if Polygon(b["poly"]).intersects(tile)])
            bounds = tile.buffer(90, join_style="mitre").bounds
            yield some, surface.window(bounds), houses.cut(context, bounds), [], tile, atlases
    with mp.get_context("spawn").Pool(jobs) as pool:
        doors = [d for found in pool.imap(_doors, errands()) for d in found]
    say(f"{len(doors)} front doors found")
    whole.plots, whole.empty, terrain.cuts = plots.plan(world, layout, doors, surface)
    if terrain.cuts:
        whole.surface = surface = Surface.of(terrain, MAP)
        say(f"{len(terrain.cuts)} parking spaces dug into banks")
    say(f"{len(whole.plots)} plots, {len(layout.drives)} drives and paths")
    inside = lambda p: (p[:, 0] > area.bounds[0]) & (p[:, 1] > area.bounds[1]) & (p[:, 0] < area.bounds[2]) & (p[:, 1] < area.bounds[3])
    whole.trees, whole.trunks = trees.place(world["trees"], layout, lambda p: np.where(inside(p), surface(p), terrain.bare(p)))
    whole.crowns = [t for kind in whole.trees.values() for t in kind]
    say(f"{len(whole.trunks)} trees")
    return whole


def say(text):
    print(text, flush=True)


def load(jobs=8):
    """The plan and its key, worked out again only if the map or the code that makes it has changed."""
    OUT.mkdir(parents=True, exist_ok=True)
    key = digest(*MAPS, *(HERE / f"{n}.py" for n in PLANNING), *ROUTES)
    return kept("plan", key, lambda: make(jobs)), key
