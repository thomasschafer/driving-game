"""The buildings: the fronts along the High Street, everything behind and beyond them, and the landmarks."""

import random
from pathlib import Path

import numpy as np
import rasterio
import shapely
from scipy import ndimage
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from bake import ALBEDO
from facade import front
from frontage import frontages
from furniture import spin
from ground import KERB, OPEN_SIDED
from kit import Batch, Frame, flat_polygon, polygons
import houses
from landmarks import LANDMARKS
from mass import flank_window, mass
from styles import choose

ROOT = Path(__file__).resolve().parents[2]
CLOSE = 15.0                  # Metres from the drives round the town within which buildings get all their detail.
SUNK = .12                    # How far the pavement may rise above a shop's floor at the uphill end.


class Roofs:
    """Roof heights from the LIDAR's last returns."""

    def __init__(self, origin):
        with rasterio.open(ROOT / "data" / "lidar" / "dsm_last.tif") as src:
            self.a, t = src.read(1), src.transform
        self.x0, self.y1 = t.c - origin[0], t.f - origin[1]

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


def fronts(world, height):
    """Every front along the High Street and Bridge Street, in order, with its style. Neighbours are chosen to differ, so it's done for the whole street at once."""
    roofs = Roofs(world["origin"])
    out = [f for f in frontages(world) if f["tags"].get("building") != "roof" and f["tags"].get("amenity") != "shelter"]
    for i, f in enumerate(out):
        ends = height(np.array([f["a"], f["b"]])) + KERB
        # On a slope the floor is level with the pavement near its high end, so that the front isn't buried there.
        base = float(max(ends.min(), ends.max() - SUNK))
        f["ground"], f["foot"], f["uphill"], f["seed"] = base, float(base - ends.min()), int(ends.argmax()), f["id"] + i
        f["eaves"], f["ridge"], f["deep"] = roofs.profile(f["a"], f["b"], base)
        f["eaves"] = max(f["eaves"], 3.6)
        f["ridge"] = max(f["ridge"], f["eaves"] + .3)
        s = f["style"] = choose(f)
        if s.shop and f["foot"] > .2:
            # The door is where there's no step up to it.
            s.shop = s.shop | {"door": float(f["uphill"])}
        if f["width"] < 2.4:
            s.shop, s.dormers, s.chimneys, s.top, s.timber = None, 0, 0, "eaves", False
    named = set()
    for f in out:
        # A building with several fronts wears its name on the one its style chooses, or else the first that's wide enough.
        chosen = f["style"].sign_edge if f["style"].sign_edge is not None else f["edge"]
        f["signed"] = f["edge"] == chosen and f["id"] not in named
        if f["width"] >= 2.4 and f["edge"] == chosen:
            named.add(f["id"])
    return out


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


def shops(batch, world, fronts, signs):
    """Build the fronts. Returns the ground each one's main range covers, by building."""
    slabs, others = {}, shapely.STRtree([Polygon(b["poly"]) for b in world["buildings"]])
    middles = {b["id"]: Polygon(b["poly"]).centroid.coords[0] for b in world["buildings"]}
    for f in fronts:
        if f["id"] in LANDMARKS:
            continue
        a, b = np.array(f["a"]), np.array(f["b"])
        with batch.whole(middles[f["id"]]):
            front(batch, a, b, f["ground"], f["eaves"], f["ridge"], f["deep"], f["style"], signs.get(f["id"]) if f["signed"] else None, f["seed"], foot=f["foot"] + .1 if f["foot"] > .02 else 0)
            u = (b - a) / np.linalg.norm(b - a)
            back = np.array([-u[1], u[0]]) * f["deep"] * 2
            slabs.setdefault(f["id"], []).append(Polygon([a, b, b + back, a + back]))
            if f["style"].arch is not None:
                # The passage behind an archway needs something underfoot, as there's no ground indoors.
                flat_polygon(batch, "asphalt_old", slabs[f["id"]][-1], lambda p, z=f["ground"]: np.full(len(p), z - .015), (.62, .60, .58))
            flanks(batch, a, b, f, others)
    return slabs


WALLING, ROOFING = ("brick_old", "brick_red", "brick_dark", "stone", "render", "ashlar", "metal", "plain"), ("tiles", "slate", "lead", "metal")


def look(batch, before):
    """The average colours of the walls and the roof of the building just added, as [wall, roof], for its stand-in in the distance."""
    sums = {}
    for name, items in batch.data.items():
        for p, n, _, colour, t in items[before.get(name, 0):]:
            areas = np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1).sum() / 2
            kind = 1 if abs(n[0][2]) > .25 else 0
            if name in (ROOFING if kind else WALLING):
                seen = sums.setdefault(kind, [np.zeros(3), 0.0])
                seen[0] += np.array(ALBEDO.get(name, (.8, .8, .8))) * colour[0, :3] * areas
                seen[1] += areas
    mean = lambda kind, otherwise: [round(float(v), 3) for v in sums[kind][0] / sums[kind][1]] if kind in sums and sums[kind][1] > 1 else otherwise
    return [mean(0, [.30, .16, .11]), mean(1, [.21, .10, .065])]


def buildings(batch, world, height, slabs):
    """Everything that isn't a front on the High Street. Returns how those in the tile look from afar, by id."""
    looks, driven = {}, houses.get_context()["driven"]
    for b in world["buildings"]:
        batch.fine = Polygon(b["poly"]).distance(driven) < CLOSE
        before = {name: len(items) for name, items in batch.data.items()}
        building(batch, b, height, slabs)
        if batch.holds(*Polygon(b["poly"]).centroid.coords[0]):
            looks[b["id"]] = look(batch, before)
    batch.fine = True
    return looks


def posts_of(poly):
    """Where the posts of an open-sided building stand."""
    box = poly.minimum_rotated_rectangle.buffer(-.35, join_style="mitre")
    c = np.array(box.exterior.coords)[:-1] if box.geom_type == "Polygon" and not box.is_empty else np.array(poly.exterior.coords)[:-1]
    out = []
    for p, q in zip(c, np.roll(c, -1, 0)):
        n = max(1, round(float(np.linalg.norm(q - p)) / 5.5))
        out += [p + (q - p) * k / n for k in range(n)]
    return out


def canopy(batch, poly, height, top):
    """A flat roof on posts, as over petrol pumps or a car port."""
    c = np.array((poly if poly.exterior.is_ccw else poly.reverse()).exterior.coords)
    for p, q in zip(c[:-1], c[1:]):
        if np.linalg.norm(q - p) > .05:
            f = Frame(batch, p, q - p, top)
            f.rect("paint", 0, float(np.linalg.norm(q - p)), 0, .55, 0, (.74, .74, .72))
    flat_polygon(batch, "lead", poly, lambda p: np.full(len(p), top + .55))
    for piece in [poly]:
        under = Batch()
        flat_polygon(under, "plain", piece, lambda p: np.full(len(p), top), (.70, .70, .68))
        for p, n, uv, _, t in under.data["plain"]:
            batch.add("plain", p, -n, uv, t[:, [0, 2, 1]], (.70, .70, .68))
    for p in posts_of(poly):
        z = float(height([p])[0])
        spin(batch, "metal", p, z, [(.12, -.1), (.12, top - z)], (.55, .55, .53), 8)


def building(batch, b, height, slabs):
    poly = Polygon(b["poly"])
    if not poly.is_valid:
        return
    with batch.whole(poly.centroid.coords[0]):
        if b["id"] in LANDMARKS:
            LANDMARKS[b["id"]](batch, b, float(height(np.array(b["poly"])).min()) + KERB, height)
            return
        ground = float(height(np.array(b["poly"])).min())
        if b["tags"].get("building") in OPEN_SIDED:
            canopy(batch, poly, height, max(b["eaves"], ground + 2.6))
            return
        rng = random.Random(b["id"])
        wall = rng.choices(("brick_old", "brick_red", "render", "stone"), (.4, .35, .2, .05))[0]
        tint = (.93, .90, .82) if wall == "render" else (rng.uniform(.85, 1.05),) * 3
        eaves, ridge = max(b["eaves"], ground + 2.2), max(b["ridge"], ground + 2.6)
        if b["id"] in slabs:
            rest = poly.difference(unary_union(slabs[b["id"]]).buffer(.05))
            for g in polygons(rest):
                if g.area > 4:
                    mass(batch, Polygon(g.exterior).simplify(.05), ground, eaves, ridge, b["ridge_angle"], wall, "slate" if rng.random() < .4 else "tiles", tint, seed=b["id"])
        else:
            mass(batch, poly.simplify(.05), ground, eaves, ridge, b["ridge_angle"], wall, "slate" if rng.random() < .35 else "tiles", tint, windows=True, seed=b["id"])
