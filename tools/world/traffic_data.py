"""
Lanes for the moving traffic: public/assets/traffic.json. Run it after build_street.py, as the lanes go round the parked cars.

traffic_data.py [--plot OUT.png] [--no-cache] [--zones] [--list]

A path is what the middle of a car's rear axle follows. "Roads" run between junctions and "turns" cross them. Each is a uniform
cubic B-spline whose last three control points are the first three of whatever follows it, which keeps the steering smooth from
one to the next. Two paths that can't both be used at once share a "zone", given as how far along each a car is in the other's way.
"""
import base64
import hashlib
import heapq
import json
import math
import os
import pickle
import re
import struct
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path as FilePath

import numpy as np
import rasterio
import shapely
from rasterio.features import rasterize
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box
from shapely.ops import linemerge, unary_union

from ground import Layout, Terrain, WIDTHS, add_bridges, road_width, rounded
from parking import outline

ROOT = FilePath(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from frontage import load
from routes import everything, lines

ASSETS = ROOT / "public" / "assets"
CACHE_DIR = ROOT / "out" / "traffic_cache"
CACHE_VERSION = "v3"
JUNC_CACHE_VERSION = "v4"
TILE_SIZE = 256.0
SPACING = 2.0

# The widest ordinary vehicle (courier van), measured from its rear axle, and what it leaves to a car coming the other way.
FRONT, REAR, HALF = 3.96, 1.12, 0.985
MARGIN = 0.12

# Compact UK single-decker town midi-bus (Optare Solo M710 proportions), measured from its rear axle.
BUS_FRONT, BUS_REAR, BUS_HALF, BUS_LOCK = 5.10, 1.90, 1.08, 0.210

# Drivable road classes, default widths (m), default cruising speeds (m/s), traffic flow weights, and junction priority ranks.
EXTRA_WIDTHS = {"secondary": 6.4, "primary_link": 5.2, "secondary_link": 5.0, "tertiary_link": 4.8}
SPEEDS = {
    "primary": 13.0, "primary_link": 11.5,
    "secondary": 13.0, "secondary_link": 11.5,
    "tertiary": 12.2, "tertiary_link": 10.5,
    "unclassified": 11.0,
    "residential": 8.9,
    "living_street": 6.7,
}
FLOW = {
    "primary": 8.0, "primary_link": 6.0,
    "secondary": 6.0, "secondary_link": 5.0,
    "tertiary": 4.0, "tertiary_link": 3.5,
    "unclassified": 1.8,
    "residential": 0.9,
    "living_street": 0.2,
}
RANK = {
    "primary": 5, "primary_link": 5,
    "secondary": 5, "secondary_link": 5,
    "tertiary": 4, "tertiary_link": 4,
    "unclassified": 3,
    "residential": 3,
    "living_street": 2,
}
BUS_KINDS = {"primary", "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link"}
BUS_EXTRA_NAMES = {"Bridge Street", "High Street", "Wharf Street", "The Burys"}

TOWN_SPEED = 7.2
NARROW_SPEED = 9.5
SIDEWAYS = 1.9                # m/s^2 in bends.
ONE_WAY_NAMES = ("High Street",)
SHARPEST = 122                # Degrees that anyone turns through in one go at an ordinary junction.
MIN_LEG = 7.5                 # Shortest road leg allowed between junctions.
PASSING_EVERY = 75.0          # Metres between passing places on narrow country lanes.
PASSING_LEN = 24.0            # Length of each passing place.
PASSING_WIDTH = 6.4           # Road width at a passing place on a country lane.
TURNING_CIRCLE_R = 6.2        # Radius of an OSM turning_circle node where buildings allow.

# Known junction radii and give-way overrides along the existing 4 km loop.
WIDER = {(569, 1185): 20.0, (358, 112): 26.0, (286, 504): 22.0, (447, 1170): 21.0}
GIVES_WAY = {
    (358, 110): "Woolsack Way", (285, 503): "Nightingale Road", (600, 610): "Llanaway Road",
    (447, 1170): "Station Road", (316, 1199): "Nightingale Road", (217, -22): "Wharf Street",
    (585, 1185): "Farncombe Street",
}

# Discs that cover the car: how far ahead of the rear axle and to the left each is, and its radius.
MIDDLE = (-0.25, 0.9, 2.0, 2.95)
DISCS = [*((a, 0, HALF) for a in MIDDLE), *((a, side * (HALF - 0.3), 0.3) for a in (FRONT - 0.3, 0.3 - REAR) for side in (1, -1))]
KERB_GAP, CAR_GAP = 0.20, 0.40
TIGHTEST, FULL_LOCK = 0.165, 0.225
RUN_UP = 14.0
SEEN_TO, POST = 520.0, 10.0


# ---- Single interface to ground.py / Layout and built tile assets

def effective_width(road):
    """Drivable road width in metres, honouring explicit OSM widths and narrow country lanes."""
    tags = road["tags"]
    kind = tags["highway"]
    base = road_width(road) if kind in WIDTHS else EXTRA_WIDTHS[kind] * (0.72 if tags.get("oneway") == "yes" else 1.0)
    raw = tags.get("width")
    if raw:
        m = re.match(r"^\s*(\d+(?:\.\d+)?)", str(raw))
        if m:
            w = float(m.group(1))
            if 2.4 <= w <= 14.0:
                return max(w, 3.3)
    if tags.get("oneway") != "yes" and tags.get("junction") != "roundabout":
        if tags.get("lanes") == "1":
            return min(base, 3.6)
        if kind == "unclassified" and tags.get("lane_markings") == "no" and tags.get("name") not in ("High Street", "Bridge Street", "Great George Street", "Stuart Court"):
            return min(base, 3.8)
    return base


class WorldSurface:
    """
    Everything traffic_data.py needs from ground.py's Layout and the built world assets:
      - road tarmac polygons (lanes) per area
      - solid wall segments (buildings, walls, fences, posts, bridge parapets, parked cars) per area
      - parked car polygons per area
      - ground/bridge heights
    Uses Layout from ground.py wherever it covers the map (today's 4 km loop, and the whole town once Layout is tiled),
    and builds matching per-area tarmac and building walls directly from world.json everywhere else.
    """

    def __init__(self, world, ways, terrain, extra_widenings=()):
        self.world = world
        self.terrain = terrain
        self.extra_widenings = list(extra_widenings)
        # Bridge all roads over rivers/rail across the whole town.
        all_lines = MultiLineString([LineString(r["pts"]) for r in world["roads"] if r["tags"].get("highway") in SPEEDS])
        add_bridges(world, all_lines, terrain)
        self.layout = Layout(world, ways, terrain)
        self.layout_region = self.layout.region
        shapely.prepare(self.layout_region)

        # Load walls and parked cars from tiled assets (public/assets/world) if present, else ground.json & parked.json.
        self.tiled = (ASSETS / "world" / "world.json").exists()
        self._tile_walls = defaultdict(list)
        self._tile_parked = defaultdict(list)
        if self.tiled:
            meta = json.loads((ASSETS / "world" / "world.json").read_text())
            for ti, tj in meta["tiles"]:
                tf = ASSETS / "world" / f"{ti}_{tj}.json"
                if not tf.exists():
                    continue
                td = json.loads(tf.read_text())
                if td.get("walls"):
                    self._tile_walls[(ti, tj)] = td["walls"]
                if td.get("parked"):
                    self._tile_parked[(ti, tj)] = [Polygon(outline(c)) for c in td["parked"]]
            self.legacy_box = Polygon()
            self.legacy_walls = np.empty((0, 4), float)
            self.legacy_cars = []
        else:
            gdata = json.loads((ASSETS / "ground.json").read_text())
            self.legacy_box = box(gdata["x0"], gdata["y0"], gdata["x0"] + gdata["cols"] * gdata["cell"], gdata["y0"] + gdata["rows"] * gdata["cell"])
            raw_walls = np.array(gdata["walls"], float) if gdata.get("walls") else np.empty((0, 4), float)
            # Exclude the 4 synthetic outer perimeter edges that ground.json placed around the old 4 km loop.
            if len(raw_walls):
                wlen = np.hypot(raw_walls[:, 2] - raw_walls[:, 0], raw_walls[:, 3] - raw_walls[:, 1])
                raw_walls = raw_walls[wlen < 400.0]
            self.legacy_walls = raw_walls
            self.legacy_cars = [Polygon(outline(c)) for c in json.loads((ASSETS / "parked.json").read_text())] if (ASSETS / "parked.json").exists() else []

        # Spatial indexes for fast per-area fallback geometry outside Layout.region.
        self._all_roads = []
        for r in world["roads"]:
            hw = r["tags"].get("highway")
            if hw in SPEEDS or hw in WIDTHS:
                line = LineString(r["pts"])
                if line.length > 0.1:
                    w = effective_width(r) if hw in SPEEDS else road_width(r)
                    self._all_roads.append((line, w, hw))
        self._road_tree = STRtree([r[0] for r in self._all_roads])

        self._buildings = [Polygon(b["poly"]) for b in world["buildings"] if Polygon(b["poly"]).is_valid and Polygon(b["poly"]).area > 1.0]
        self._bldg_tree = STRtree(self._buildings)
        self._bldg_walls = []
        for poly in self._buildings:
            coords = list(poly.exterior.coords)
            for a, b in zip(coords[:-1], coords[1:]):
                self._bldg_walls.append((a[0], a[1], b[0], b[1]))
        self._bldg_walls = np.array(self._bldg_walls, float) if self._bldg_walls else np.empty((0, 4), float)
        self._bldg_wall_tree = STRtree(shapely.linestrings(self._bldg_walls.reshape(-1, 2, 2))) if len(self._bldg_walls) else None
        self._legacy_wall_tree = STRtree(shapely.linestrings(self.legacy_walls.reshape(-1, 2, 2))) if len(self.legacy_walls) else None
        self._legacy_car_tree = STRtree(self.legacy_cars) if self.legacy_cars else None
        self._extra_tree = STRtree(self.extra_widenings) if self.extra_widenings else None

        # Turning circle nodes from OSM.
        self._turning_circles = [Point(p["p"]) for p in world["points"] if p["tags"].get("highway") in ("turning_circle", "turning_loop")]
        self._tc_tree = STRtree(self._turning_circles) if self._turning_circles else None

    def set_widenings(self, shapes):
        self.extra_widenings = [s for s in shapes if not s.is_empty]
        self._extra_tree = STRtree(self.extra_widenings) if self.extra_widenings else None

    def height(self, pts):
        return self.terrain(pts)

    def area(self, bounds, pad=45.0):
        """Return (lanes_geom, walls_array [N,4], parked_polys) for a padded bounding box."""
        x0, y0, x1, y1 = bounds
        win = box(x0 - pad, y0 - pad, x1 + pad, y1 + pad)
        outer = win.buffer(22.0)

        # 1. Lanes polygon: use Layout.lanes inside Layout.region, fallback builder outside.
        in_layout = self.layout_region.contains(win)
        if in_layout:
            lanes = self.layout.lanes.intersection(outer)
        else:
            road_idxs = self._road_tree.query(outer, predicate="intersects")
            bldg_idxs = self._bldg_tree.query(outer, predicate="intersects")
            solid = unary_union([self._buildings[int(i)] for i in bldg_idxs]) if len(bldg_idxs) else Polygon()
            pieces = [self._all_roads[int(i)][0].intersection(outer.buffer(10)).buffer(self._all_roads[int(i)][1] / 2.0, cap_style="round", join_style="round") for i in road_idxs]
            if self._tc_tree is not None:
                for ti in self._tc_tree.query(outer, predicate="intersects"):
                    pieces.append(self._turning_circles[int(ti)].buffer(TURNING_CIRCLE_R))
            if self._extra_tree is not None:
                for ei in self._extra_tree.query(outer, predicate="intersects"):
                    pieces.append(self.extra_widenings[int(ei)])
            fallback = unary_union(pieces) if pieces else Polygon()
            if not fallback.is_empty:
                fallback = rounded(fallback).buffer(1.2).buffer(-1.2)
                if not solid.is_empty:
                    fallback = fallback.difference(solid.buffer(0.6))
                fallback = fallback.buffer(-0.4).buffer(0.4).simplify(0.03).intersection(outer)
            if self.layout_region.intersects(outer):
                kept_layout = self.layout.lanes.intersection(outer)
                lanes = unary_union([kept_layout, fallback.difference(self.layout_region)])
            else:
                lanes = fallback

        # 2. Walls and parked cars.
        walls_parts = []
        parked = []
        if self.tiled:
            ti0, tj0 = int(math.floor((x0 - pad) / TILE_SIZE)), int(math.floor((y0 - pad) / TILE_SIZE))
            ti1, tj1 = int(math.floor((x1 + pad) / TILE_SIZE)), int(math.floor((y1 + pad) / TILE_SIZE))
            for ti in range(ti0, ti1 + 1):
                for tj in range(tj0, tj1 + 1):
                    if self._tile_walls[(ti, tj)]:
                        walls_parts.append(np.asarray(self._tile_walls[(ti, tj)], float))
                    parked.extend(self._tile_parked[(ti, tj)])
            if not walls_parts and self._bldg_wall_tree is not None:
                idxs = self._bldg_wall_tree.query(outer, predicate="intersects")
                if len(idxs):
                    walls_parts.append(self._bldg_walls[idxs])
        else:
            if self._legacy_wall_tree is not None and self.legacy_box.intersects(outer):
                idxs = self._legacy_wall_tree.query(outer, predicate="intersects")
                if len(idxs):
                    walls_parts.append(self.legacy_walls[idxs])
            if self._bldg_wall_tree is not None and not self.legacy_box.contains(outer):
                idxs = self._bldg_wall_tree.query(outer, predicate="intersects")
                if len(idxs):
                    bw = self._bldg_walls[idxs]
                    # Avoid duplicating walls already inside legacy_box.
                    if self.legacy_box.intersects(outer):
                        lx0, ly0, lx1, ly1 = self.legacy_box.bounds
                        mx, my = (bw[:, 0] + bw[:, 2]) * 0.5, (bw[:, 1] + bw[:, 3]) * 0.5
                        outside = (mx < lx0) | (mx > lx1) | (my < ly0) | (my > ly1)
                        bw = bw[outside]
                    if len(bw):
                        walls_parts.append(bw)
            if self._legacy_car_tree is not None and self.legacy_box.intersects(outer):
                idxs = self._legacy_car_tree.query(outer, predicate="intersects")
                parked = [self.legacy_cars[int(i)] for i in idxs]

        walls = np.concatenate(walls_parts, axis=0) if walls_parts else np.empty((0, 4), float)
        return lanes, walls, parked


# ---- Data structures

@dataclass
class Leg:
    """A stretch of road between junctions."""
    points: np.ndarray
    width: np.ndarray         # By segment.
    oneway: bool
    kind: str
    name: str
    town: bool
    speed_limit: float
    narrow: bool = False
    passing: list = field(default_factory=list)   # [(s0, s1), ...] passing places along leg.
    map_edge: list = field(default_factory=lambda: [False, False])  # Whether start/end touches terrain boundary.
    dead_end: list = field(default_factory=lambda: [False, False])  # Whether start/end is an interior dead end.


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
    bus: bool = False
    map_exit: bool = False
    map_entry: bool = False
    reverse_leg: bool = False  # True if this road path runs from leg end -> start.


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


def sampled(control, step=0.5):
    """Position, direction and curvature at even distances."""
    p, s = spline(control)
    total = float(s[-1])
    if total < 1e-6:
        return p[:1], np.zeros(1), np.zeros(1), np.zeros(1), 0.0
    at = np.arange(0, total, step)
    q = np.stack([np.interp(at, s, p[:, k]) for k in (0, 1)], 1)
    d = np.gradient(p, axis=0)
    angle = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    ds = np.maximum(np.gradient(s), 1e-6)
    bend = np.gradient(angle) / ds
    return q, np.interp(at, s, angle), np.interp(at, s, bend), at, total


def rectangles(q, angle, grow=0.0, front=FRONT, rear=REAR, half=HALF):
    c, n = np.cos(angle), np.sin(angle)
    f, r, h = front + grow, rear + grow, half + grow
    corners = [(f, h), (-r, h), (-r, -h), (f, -h)]
    return shapely.polygons(np.stack([np.stack([q[:, 0] + a * c - b * n, q[:, 1] + a * n + b * c], 1) for a, b in corners], 1))


# ---- Speed limits

def parse_maxspeed(tags, kind, narrow):
    raw = tags.get("maxspeed")
    base = SPEEDS[kind]
    if raw:
        m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(mph|km/h)?", str(raw), re.I)
        if m:
            val = float(m.group(1))
            unit = (m.group(2) or "mph").lower()
            mps = val * (0.44704 if unit == "mph" else 1.0 / 3.6)
            # Keep rural 60 mph limits realistic for narrow Surrey lanes.
            if mps > 18.0:
                mps = 15.5 if not narrow else NARROW_SPEED
            elif mps > 13.5:
                mps = min(mps, 17.0)
            else:
                # 30 mph -> 13.41 m/s; keep suburban residential/tertiary realistic.
                mps = min(mps, 13.4 if kind in ("primary", "secondary") else 12.6 if kind == "tertiary" else 11.6)
            return min(mps, NARROW_SPEED) if narrow else mps
    return min(base, NARROW_SPEED) if narrow else base


# ---- The network

def chosen(world, terrain_box):
    """Road segments that cars may use inside `terrain_box`, pointing the way traffic goes if one-way."""
    out = []
    omitted_access = Counter()
    for road in world["roads"]:
        tags = road["tags"]
        kind = tags.get("highway")
        if kind not in SPEEDS:
            continue
        if tags.get("access") in ("private", "no") or tags.get("motor_vehicle") in ("private", "no"):
            omitted_access[tags.get("name") or kind] += 1
            continue
        name = tags.get("name")
        ow_tag = tags.get("oneway")
        oneway = ow_tag in ("yes", "-1") or tags.get("junction") == "roundabout" or name in ONE_WAY_NAMES
        pts = road["pts"][::-1] if ow_tag == "-1" else road["pts"]
        width = effective_width(road)
        for a, b in zip(pts[:-1], pts[1:]):
            part = LineString([a, b]).intersection(terrain_box)
            for g in getattr(part, "geoms", [part]):
                if g.is_empty or g.geom_type != "LineString" or g.length < 0.2:
                    continue
                p, q = tuple(np.round(g.coords[0], 3)), tuple(np.round(g.coords[-1], 3))
                if p != q:
                    out.append((p, q, dict(tags, oneway=oneway), width))

    # Keep the connected component containing Godalming High Street.
    links = defaultdict(list)
    for i, (a, b, *_) in enumerate(out):
        links[a].append(i)
        links[b].append(i)
    start = min(links, key=lambda p: np.hypot(p[0] - 52, p[1] - 2))
    seen, queue, kept = {start}, [start], set()
    while queue:
        for i in links[queue.pop()]:
            kept.add(i)
            for p in out[i][:2]:
                if p not in seen:
                    seen.add(p)
                    queue.append(p)
    dropped_comp = len(out) - len(kept)
    return [out[i] for i in sorted(kept)], dict(access_private=dict(omitted_access), disconnected_segments=dropped_comp)


def find_oneway_cycles(segments):
    """Find compact one-way cycles not tagged junction=roundabout (e.g. Ockford gyratory, Meadrow, Old Station Way loops)."""
    adj = defaultdict(list)
    for a, b, tags, _ in segments:
        if tags["oneway"] and tags.get("junction") != "roundabout" and tags.get("name") != "High Street":
            adj[a].append(b)
    idx, stack, on_stack, low, num, cycles = 0, [], set(), {}, {}, []
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 25000))
    for root in list(adj):
        if root in num:
            continue
        # Iterative Tarjan to avoid recursion overhead.
        call = [(root, 0)]
        num[root] = low[root] = idx
        idx += 1
        stack.append(root)
        on_stack.add(root)
        while call:
            u, pos = call[-1]
            nbrs = adj.get(u, ())
            if pos < len(nbrs):
                call[-1] = (u, pos + 1)
                v = nbrs[pos]
                if v not in num:
                    num[v] = low[v] = idx
                    idx += 1
                    stack.append(v)
                    on_stack.add(v)
                    call.append((v, 0))
                elif v in on_stack:
                    low[u] = min(low[u], num[v])
            else:
                call.pop()
                if call:
                    parent = call[-1][0]
                    low[parent] = min(low[parent], low[u])
                if low[u] == num[u]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == u:
                            break
                    if len(comp) > 1:
                        pts = np.array(comp)
                        diam = float(np.hypot(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
                        if diam < 105.0:
                            cycles.append(set(comp))
    return cycles


def junctions(segments, world):
    """
    Build junction areas as [(name, area, kind, centre)], where kind is "roundabout", "mini", or "ordinary".
    Overlapping or closely spaced junctions are merged automatically so no road leg between them is too short.
    """
    # 1. Explicit roundabouts from OSM junction=roundabout.
    rb_segs = [(a, b, tags) for a, b, tags, _ in segments if tags.get("junction") == "roundabout"]
    clusters = []
    if rb_segs:
        merged = unary_union([LineString([a, b]).buffer(14.0) for a, b, _ in rb_segs])
        for g in getattr(merged, "geoms", [merged]):
            lines_in = [LineString([a, b]) for a, b, _ in rb_segs if LineString([a, b]).intersects(g)]
            if not lines_in:
                continue
            area = unary_union([l.buffer(8.0) for l in lines_in])
            area = Polygon(unary_union([area, area.convex_hull.buffer(-5.0)]).buffer(1.0).exterior)
            c = np.array([area.centroid.x, area.centroid.y])
            names = [t.get("name") for a, b, t in rb_segs if LineString([a, b]).intersects(g) and t.get("name")]
            label = f"rb:{names[0]}" if names else f"rb:{c[0]:.0f},{c[1]:.0f}"
            clusters.append([label, area, "roundabout", c])

    # 2. Compact one-way cycles (Ockford, Meadrow, Old Station Way loops).
    for cycle_nodes in find_oneway_cycles(segments):
        lines_in = [LineString([a, b]) for a, b, tags, _ in segments if tags["oneway"] and a in cycle_nodes and b in cycle_nodes]
        if not lines_in:
            continue
        area = unary_union([l.buffer(8.0) for l in lines_in])
        area = Polygon(unary_union([area, area.convex_hull.buffer(-5.0)]).buffer(1.0).exterior)
        c = np.array([area.centroid.x, area.centroid.y])
        clusters.append([f"gyr:{c[0]:.0f},{c[1]:.0f}", area, "roundabout", c])

    # 3. Mini-roundabouts from OSM points.
    mini_pts = [np.array(p["p"], float) for p in world["points"] if p["tags"].get("highway") == "mini_roundabout"]

    # 4. Degree >= 3 nodes and their highest road rank.
    count = Counter()
    node_rank = defaultdict(int)
    for a, b, tags, _ in segments:
        count[a] += 1
        count[b] += 1
        r = RANK[tags["highway"]]
        node_rank[a] = max(node_rank[a], r)
        node_rank[b] = max(node_rank[b], r)

    used_rb = unary_union([c[1] for c in clusters]) if clusters else Polygon()
    for p, n in count.items():
        if n <= 2:
            continue
        pt = Point(p)
        if not used_rb.is_empty and used_rb.contains(pt):
            continue
        # Pull in junctions very close to a roundabout (replaces manual ALSO_JOINS).
        attached = False
        for cl in clusters:
            if cl[2] == "roundabout" and cl[1].distance(pt) < 14.0:
                cl[1] = unary_union([cl[1], pt.buffer(11.0)])
                attached = True
                break
        if attached:
            used_rb = unary_union([c[1] for c in clusters])
            continue
        is_mini = any(np.hypot(p[0] - mp[0], p[1] - mp[1]) < 6.0 for mp in mini_pts)
        override = next((rad for q, rad in WIDER.items() if np.hypot(p[0] - q[0], p[1] - q[1]) < 4.0), None)
        if override is not None:
            rad = override
        elif is_mini:
            rad = 17.0
        elif node_rank[p] >= 5:
            rad = 18.0
        elif node_rank[p] == 4:
            rad = 16.5
        else:
            rad = 15.0
        kind = "mini" if is_mini else "ordinary"
        clusters.append([f"{'mini:' if is_mini else ''}{p[0]:.0f},{p[1]:.0f}", pt.buffer(rad), kind, np.array(p, float)])

    # 5. Merge overlapping junctions or junctions separated by a segment shorter than MIN_LEG + 2 m.
    # Use Union-Find over cluster indices.
    parent = list(range(len(clusters)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    # Merge any two clusters whose polygons intersect or come within 8.5 m along a connecting road.
    shapes = [c[1] for c in clusters]
    tree = STRtree(shapes)
    for i, s in enumerate(shapes):
        for j in tree.query(s.buffer(4.0), predicate="intersects"):
            j = int(j)
            if j > i:
                # Only merge if polygons actually overlap or nearly touch (distance < 4 m).
                if s.distance(shapes[j]) < 4.0:
                    union(i, j)

    # Also merge pairs linked by a short road leg (< MIN_LEG + 1.5 m) between their boundaries.
    groups = defaultdict(list)
    for i in range(len(clusters)):
        groups[find(i)].append(i)
    merged_list = []
    for members in groups.values():
        area = unary_union([clusters[m][1] for m in members])
        if area.geom_type == "MultiPolygon":
            area = area.buffer(2.5).buffer(-2.5)
        kind = "roundabout" if any(clusters[m][2] == "roundabout" for m in members) else "mini" if any(clusters[m][2] == "mini" for m in members) else "ordinary"
        centre = np.mean([clusters[m][3] for m in members], axis=0)
        merged_list.append([clusters[members[0]][0], area, kind, centre])

    # Check if any remaining outer road piece between two junctions is < MIN_LEG; if so, merge those two junctions.
    for _ in range(3):
        all_area = unary_union([j[1] for j in merged_list])
        jtree = STRtree([j[1] for j in merged_list])
        outer_parts = []
        for a, b, tags, width in segments:
            rest = LineString([a, b]).difference(all_area)
            for part in getattr(rest, "geoms", [rest]):
                if part.geom_type == "LineString" and part.length > 0.05:
                    outer_parts.append(part)
        # Chain outer_parts into connected polylines to measure real leg lengths.
        key = lambda p: tuple(np.round(p, 2))
        ends = defaultdict(list)
        for idx_p, part in enumerate(outer_parts):
            ends[key(part.coords[0])].append(idx_p)
            ends[key(part.coords[-1])].append(idx_p)
        visited = set()
        short_bridges = []
        for idx_p in range(len(outer_parts)):
            if idx_p in visited:
                continue
            # Walk full chain.
            chain = [idx_p]
            visited.add(idx_p)
            for side in (0, -1):
                cur = idx_p
                pt = key(outer_parts[cur].coords[side])
                while True:
                    others = [k for k in ends[pt] if k not in visited]
                    if len(others) != 1:
                        break
                    nxt = others[0]
                    visited.add(nxt)
                    chain.append(nxt)
                    c = outer_parts[nxt].coords
                    pt = key(c[-1]) if key(c[0]) == pt else key(c[0])
            total_len = sum(outer_parts[k].length for k in chain)
            if total_len < MIN_LEG + 1.0:
                geom = unary_union([outer_parts[k] for k in chain])
                hits = [int(h) for h in jtree.query(geom.buffer(0.3), predicate="intersects")]
                if len(hits) >= 2:
                    short_bridges.append((hits, geom))
        if not short_bridges:
            break
        p_uf = list(range(len(merged_list)))

        def f2(i):
            while p_uf[i] != i:
                p_uf[i] = p_uf[p_uf[i]]
                i = p_uf[i]
            return i

        extra_geoms = defaultdict(list)
        for hits, geom in short_bridges:
            r0 = f2(hits[0])
            for h in hits[1:]:
                rh = f2(h)
                if rh != r0:
                    p_uf[rh] = r0
            extra_geoms[r0].append(geom.buffer(7.0))
        new_groups = defaultdict(list)
        for i in range(len(merged_list)):
            new_groups[f2(i)].append(i)
        next_list = []
        for root_i, members in new_groups.items():
            extras = [g for m in members for g in extra_geoms.get(m, ())]
            area = unary_union([*[merged_list[m][1] for m in members], *extras])
            kind = "roundabout" if any(merged_list[m][2] == "roundabout" for m in members) else "mini" if any(merged_list[m][2] == "mini" for m in members) else "ordinary"
            centre = np.mean([merged_list[m][3] for m in members], axis=0)
            next_list.append([merged_list[members[0]][0], area, kind, centre])
        merged_list = next_list

    return [tuple(j) for j in merged_list]


def split(segments, joints, terrain_box):
    """Legs outside the junctions, and for each junction its own little network of directed segments."""
    area = unary_union([j[1] for j in joints])
    jtree = STRtree([j[1] for j in joints])
    outer, inner = [], [[] for _ in joints]
    for a, b, tags, width in segments:
        line = LineString([a, b])
        rest = line.difference(area)
        for part in getattr(rest, "geoms", [rest]):
            if part.geom_type == "LineString" and part.length > 0.05:
                outer.append((part, tags, width))
        for i in jtree.query(line, predicate="intersects"):
            i = int(i)
            part = line.intersection(joints[i][1])
            for g in getattr(part, "geoms", [part]):
                if g.geom_type == "LineString" and g.length > 1e-5:
                    inner[i].append((tuple(np.round(g.coords[0], 2)), tuple(np.round(g.coords[-1], 2)), tags, width))

    key = lambda p: tuple(np.round(p, 2))
    ends = defaultdict(list)
    for i, (part, *_) in enumerate(outer):
        ends[key(part.coords[0])].append(i)
        ends[key(part.coords[-1])].append(i)

    # Which boundary points touch a junction vs terrain boundary.
    j_pts = {p for part in inner for a, b, *_ in part for p in (a, b)}
    tbdy = terrain_box.boundary

    legs, used = [], set()
    short_dead_stubs = []
    for first in range(len(outer)):
        if first in used:
            continue

        def onward(i, p):
            others = [j for j in ends[p] if j != i]
            return others[0] if len(others) == 1 else None

        def far(i, p):
            c = outer[i][0].coords
            return key(c[-1]) if key(c[0]) == p else key(c[0])

        i, p = first, key(outer[first][0].coords[0])
        steps = 0
        while (j := onward(i, p)) is not None and j != first and steps < len(outer):
            i, p = j, far(j, p)
            steps += 1
        points, widths, tags = [p], [], []
        while i is not None and i not in used:
            used.add(i)
            forward = key(outer[i][0].coords[0]) == p
            p = far(i, p)
            points.append(p)
            widths.append(outer[i][2])
            tags.append((outer[i][1], forward))
            i = onward(i, p)
        if len(points) < 2:
            continue
        ways = {forward for t, forward in tags if t["oneway"]}
        if len(ways) > 1:
            # Rare OSM tagging quirk where two one-way segments meet head-on: treat as two-way.
            ways = set()
        if ways == {False}:
            points, widths, tags = points[::-1], widths[::-1], tags[::-1]
        pts_arr = np.array(points, float)
        length = float(LineString(pts_arr).length)
        names = [t["name"] for t, _ in tags if t.get("name")]
        name = max(set(names), key=names.count) if names else ""
        if length < MIN_LEG:
            short_dead_stubs.append((name or "unnamed", round(length, 1), tuple(np.round(pts_arr[0], 1).tolist())))
            continue
        main = max(tags, key=lambda t: RANK[t[0]["highway"]])[0]
        w_arr = np.array(widths, float)
        narrow = (not bool(ways)) and float(np.median(w_arr)) < 4.4
        spd = min(parse_maxspeed(t, t["highway"], narrow) for t, _ in tags)
        leg = Leg(pts_arr, w_arr, bool(ways), main["highway"], name, False, spd, narrow=narrow)
        for end_idx, pt in ((0, points[0]), (1, points[-1])):
            if pt not in j_pts:
                if tbdy.distance(Point(pt)) < 2.5:
                    leg.map_edge[end_idx] = True
                else:
                    leg.dead_end[end_idx] = True
        legs.append(leg)
    return legs, inner, short_dead_stubs


def plan_passing_places(legs, world, layout_region):
    """For narrow country lanes outside today's Layout.region, choose passing places clear of buildings."""
    bpolys = [Polygon(b["poly"]) for b in world["buildings"] if Polygon(b["poly"]).is_valid]
    btree = STRtree(bpolys)
    widenings = []
    for leg in legs:
        if not leg.narrow:
            continue
        line = LineString(leg.points)
        if line.length < 55.0:
            continue
        # Only synthetically widen outside Layout.region (inside Layout.region we strictly follow kerb.png).
        if layout_region.intersects(line):
            continue
        s = PASSING_EVERY * 0.65
        while s < line.length - 30.0:
            best_s = None
            for shift in (0.0, 8.0, -8.0, 16.0, -16.0):
                cand = s + shift
                if cand < 22.0 or cand > line.length - 22.0:
                    continue
                sub = shapely.ops.substring(line, cand - PASSING_LEN / 2, cand + PASSING_LEN / 2)
                bulb = sub.buffer(PASSING_WIDTH / 2.0, cap_style="round")
                hits = btree.query(bulb.buffer(0.8), predicate="intersects")
                if len(hits) == 0:
                    best_s = cand
                    widenings.append(bulb)
                    break
            if best_s is not None:
                leg.passing.append((best_s - PASSING_LEN / 2, best_s + PASSING_LEN / 2))
                s = best_s + PASSING_EVERY
            else:
                s += PASSING_EVERY * 0.5
    return widenings


# ---- Shaping a path

class Room:
    """How far points are from the kerb and from parked cars/walls, negative inside them."""
    CELL = 0.15

    def __init__(self, area, lanes, cars, walls=None):
        x0, y0, x1, y1 = area.bounds
        self.x0, self.y0 = x0 - 9.0, y0 - 9.0
        shape = int((y1 - y0 + 18.0) / self.CELL) + 1, int((x1 - x0 + 18.0) / self.CELL) + 1
        self.shape = shape
        grid = rasterio.Affine(self.CELL, 0, self.x0 - self.CELL / 2, 0, self.CELL, self.y0 - self.CELL / 2)
        window = box(self.x0, self.y0, x1 + 9.0, y1 + 9.0)
        part_lanes = lanes.intersection(window)
        inside = rasterize([part_lanes], out_shape=shape, transform=grid, fill=0, default_value=1).astype(bool) if not part_lanes.is_empty else np.zeros(shape, bool)
        near = [c for c in cars if c.intersects(window)]
        blocked = rasterize(near, out_shape=shape, transform=grid, fill=0, default_value=1).astype(bool) if near else np.zeros(shape, bool)
        if walls is not None and len(walls):
            # Include any solid walls that intrude near the road (e.g., bridge parapets, bollards, tight shopfronts).
            wx0, wy0, wx1, wy1 = window.bounds
            hit_w = (np.maximum(walls[:, 0], walls[:, 2]) >= wx0) & (np.minimum(walls[:, 0], walls[:, 2]) <= wx1) & (np.maximum(walls[:, 1], walls[:, 3]) >= wy0) & (np.minimum(walls[:, 1], walls[:, 3]) <= wy1)
            w_sub = walls[hit_w]
            if len(w_sub):
                w_lines = [LineString([(a, b), (c, d)]).buffer(0.08) for a, b, c, d in w_sub]
                w_mask = rasterize(w_lines, out_shape=shape, transform=grid, fill=0, default_value=1).astype(bool)
                inside = inside & ~w_mask
        signed = lambda free: ((ndimage.distance_transform_edt(free) - ndimage.distance_transform_edt(~free)) * self.CELL).astype("f4") if not free.all() else np.full(shape, 99.0, "f4")
        self.fields = signed(inside), signed(~blocked)

    def __call__(self, which, p):
        f = self.fields[which]
        at = lambda dx, dy: ndimage.map_coordinates(f, [(p[:, 1] + dy - self.y0) / self.CELL, (p[:, 0] + dx - self.x0) / self.CELL], order=1, mode="nearest")
        e = 0.1
        return at(0, 0), np.stack([at(e, 0) - at(-e, 0), at(0, e) - at(0, -e)], 1) / (2 * e)

    def clearance_route(self, start_xy, end_xy):
        """Clearance-maximizing Dijkstra path through the room grid, as a fallback homotopy when direct fitting fails."""
        clearance = np.minimum(self.fields[0], self.fields[1] - 0.15)
        rows, cols = self.shape
        # Downsample 2x (0.30 m cells) for speed.
        c2 = clearance[::2, ::2]
        r2, k2 = c2.shape
        step = self.CELL * 2
        to_cell = lambda xy: (int(np.clip(round((xy[1] - self.y0) / step), 0, r2 - 1)), int(np.clip(round((xy[0] - self.x0) / step), 0, k2 - 1)))
        s = to_cell(start_xy)
        g = to_cell(end_xy)
        if s == g:
            return None
        # Cost strongly penalizes cells with clearance < HALF + 0.15.
        penalty = np.where(c2 > HALF + 0.25, 1.0, np.where(c2 > HALF - 0.1, 1.0 + 30.0 * (HALF + 0.25 - c2) ** 2, 120.0 + 200.0 * np.maximum(0.0, HALF - c2)))
        dist = np.full((r2, k2), np.inf, "f4")
        dist[s] = 0.0
        came = {}
        pq = [(0.0, s[0], s[1])]
        nbrs = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414))
        while pq:
            d, r, c = heapq.heappop(pq)
            if d > dist[r, c] + 1e-5:
                continue
            if (r, c) == g:
                break
            for dr, dc, mult in nbrs:
                nr, nc = r + dr, c + dc
                if 0 <= nr < r2 and 0 <= nc < k2:
                    nd = d + mult * float(penalty[nr, nc])
                    if nd < dist[nr, nc]:
                        dist[nr, nc] = nd
                        came[(nr, nc)] = (r, c)
                        heapq.heappush(pq, (nd, nr, nc))
        if g not in came:
            return None
        path = [g]
        while path[-1] != s:
            path.append(came[path[-1]])
        path.reverse()
        pts = np.array([[self.x0 + c * step, self.y0 + r * step] for r, c in path], float)
        pts[0], pts[-1] = start_xy, end_xy
        return pts


def shaped(reference, room, start=None, end=None, stiff=45.0, hold=1.0, rounds=120, tightest=TIGHTEST, kerb_gap=KERB_GAP, car_gap=CAR_GAP):
    """
    A smooth spline near `reference` (one point for each control point) that keeps off the kerb and parked cars.
    `start` and `end` are control points that it has to begin and finish with.
    """
    n = len(reference)
    if n < 4:
        return reference.copy()
    x = reference.copy()
    fixed = np.zeros(n, bool)
    for part, at in ((start, slice(0, 3)), (end, slice(n - 3, n))):
        if part is not None:
            x[at], fixed[at] = part, True
    free = np.flatnonzero(~fixed)
    if len(free) == 0:
        return x
    third = sparse.diags([-1.0, 3.0, -3.0, 1.0], [0, 1, 2, 3], shape=(n - 3, n)) * stiff
    second = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n)) * (stiff * 0.05)
    smooth = sparse.kron(sparse.vstack([third, second]), sparse.eye(2)).tocsr()
    along = np.gradient(reference, axis=0)
    along /= np.maximum(np.linalg.norm(along, axis=1), 1e-6)[:, None]
    across = np.stack([-along[:, 1], along[:, 0]], 1)
    rows = np.repeat(np.arange(n), 2)
    cols = np.arange(2 * n)
    pull = sparse.vstack([
        sparse.csr_matrix(((across * hold).ravel(), (rows, cols)), (n, 2 * n)),
        sparse.csr_matrix(((along * hold * 0.5).ravel(), (rows, cols)), (n, 2 * n)),
    ])
    keep = np.stack([2 * free, 2 * free + 1], 1).ravel()
    for step in range(rounds):
        t = np.gradient(x, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1), 1e-6)[:, None]
        held = pull * max(1.0, (1.0 / max(hold, 0.02)) * (1 - step / 40))
        blocks, wrong = [smooth, held], [smooth @ x.ravel(), held @ (x - reference).ravel()]
        bend = x[2:] - 2 * x[1:-1] + x[:-2]
        size, step_sq = np.linalg.norm(bend, axis=1), (np.linalg.norm(x[2:] - x[:-2], axis=1) / 2) ** 2
        over = np.flatnonzero(size > tightest * step_sq)
        if len(over):
            w, k = 120.0, bend[over] / np.maximum(size[over], 1e-6)[:, None]
            r = np.repeat(np.arange(len(over)), 6)
            c = np.stack([2 * over, 2 * over + 1, 2 * over + 2, 2 * over + 3, 2 * over + 4, 2 * over + 5], 1).ravel()
            blocks.append(sparse.csr_matrix((np.concatenate([k, -2 * k, k], 1).ravel() * w, (r, c)), (len(over), 2 * n)))
            wrong.append((size - tightest * step_sq)[over] * w)
        left = np.stack([-t[:, 1], t[:, 0]], 1)
        for ahead, side, radius in DISCS:
            for which, gap in ((0, kerb_gap if side == 0 else 0.06), (1, car_gap)):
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
        move = spsolve((a.T @ a + sparse.eye(len(keep)) * 0.5).tocsc(), -a.T @ b).reshape(-1, 2)
        mag = float(np.linalg.norm(move, axis=1).max())
        x[free] += move * min(1.0, 0.6 / max(mag, 1e-6)) * (0.7 if step > 20 else 1.0)
        if mag < 0.002:
            break
    return x


class Judge:
    """Checks that a path clears kerbs and everything solid, within steering lock."""

    def __init__(self, lanes, walls, front=FRONT, rear=REAR, half=HALF, lock=FULL_LOCK):
        self.solid = STRtree(shapely.linestrings(walls.reshape(-1, 2, 2))) if len(walls) else None
        self.road = lanes.buffer(0.06)
        shapely.prepare(self.road)
        self.front, self.rear, self.half, self.lock = front, rear, half, lock

    def __call__(self, control):
        q, angle, bend, *_ = sampled(control)
        if len(q) < 2:
            return {"too short": (1, (0.0, 0.0))}
        found = {}
        if self.solid is not None:
            hits = np.unique(self.solid.query(rectangles(q, angle, 0.05, self.front, self.rear, self.half), predicate="intersects")[0])
            if len(hits):
                found["hits something"] = hits
        off = np.flatnonzero(~shapely.contains(self.road, rectangles(q, angle, -0.05, self.front, self.rear, self.half)))
        if len(off):
            found["leaves the road"] = off
        sharp = np.flatnonzero(np.abs(bend) > self.lock)
        if len(sharp):
            found["turns too sharply"] = sharp
        if len(q) > 24:
            # Reject self-intersecting loops where two parts of the same path >= 12 m apart overlap.
            q2 = q[::2]
            d2 = np.hypot(q2[:, None, 0] - q2[None, :, 0], q2[:, None, 1] - q2[None, :, 1])
            idx = np.arange(len(q2))
            self_hit = np.flatnonzero((d2 < 2.2) & (np.abs(idx[:, None] - idx[None, :]) >= 12))
            if len(self_hit):
                found["self-intersects"] = np.array([int(self_hit[0] // len(q2)) * 2])
        return {what: (len(at), tuple(np.round(q[at[len(at) // 2]], 1).tolist())) for what, at in found.items()}


def best(judge, tries, part=slice(None)):
    """The first attempt with nothing wrong with it, or else the least bad, along with its problem count."""
    least = None
    for control in tries:
        sub = control[part]
        if len(sub) < 4:
            continue
        wrong = sum(count for count, _ in judge(sub).values())
        if least is None or wrong < least[0]:
            least = wrong, sub
        if wrong == 0:
            break
    return least


def spaced(points, spacing=SPACING):
    """Evenly spaced points along a line, with one more beyond each end, as a spline starts at its second control point."""
    line = LineString(points)
    count = max(6, round(line.length / spacing))
    at = np.linspace(0, line.length, count + 1)
    p = shapely.get_coordinates(shapely.line_interpolate_point(line, at))
    return np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])


def offset(points, widths, oneway, passing=(), reverse=False, scale=1.0):
    """The middle of the left-hand lane, or centre on narrow country lanes except at passing places."""
    line = LineString(points)
    if oneway or scale == 0.0:
        return points
    at = np.arange(0, line.length + 0.5, 1.0)
    at[-1] = line.length
    length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    wide = np.asarray(widths)[np.clip(np.searchsorted(length, at, "right") - 1, 0, len(widths) - 1)].astype(float)
    shift = wide / 4.0 * scale
    # On narrow country lanes, stay near the middle except inside passing places where both sides pull left.
    if float(np.median(wide)) < 4.4:
        shift = np.zeros_like(at)
        for s0, s1 in passing:
            a, b = (line.length - s1, line.length - s0) if reverse else (s0, s1)
            mask = (at >= a) & (at <= b)
            shift[mask] = 1.65 * scale
        shift = ndimage.gaussian_filter1d(shift, 3.0, mode="nearest")
    else:
        shift = ndimage.gaussian_filter1d(shift, 5.0, mode="nearest")
    p = shapely.get_coordinates(shapely.line_interpolate_point(line, at))
    p = ndimage.gaussian_filter1d(p, 1.5, axis=0, mode="nearest")
    d = np.gradient(p, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1), 1e-6)[:, None]
    p = p + np.stack([-d[:, 1], d[:, 0]], 1) * shift[:, None]
    keep, last = [0], p[0]
    for i in range(1, len(p)):
        if (p[i] - last) @ d[i] > 0.25:
            keep.append(i)
            last = p[i]
    if len(keep) < 2:
        return points
    return p[keep]


def turned(a, b, c):
    """The angle between two segments."""
    u, v = b - a, c - b
    return abs(np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v))


def run_up(segments, points, widths, reach=RUN_UP):
    """Carries a road on past its first point, straight across the junction, so that it's shaped as part of what it joins."""
    points, widths, left = list(points), list(widths), reach
    while left > 0.5:
        here = tuple(np.round(points[0], 2))
        onward = [(np.array(q), w) for a, b, _, w in segments for p, q in ((a, b), (b, a)) if p == here and turned(np.array(q), points[0], points[1]) < 0.9]
        if not onward:
            break
        q, w = min(onward, key=lambda o: turned(o[0], points[0], points[1]))
        size = float(np.linalg.norm(q - points[0]))
        if size < 1e-6:
            break
        points.insert(0, q if size <= left else points[0] + (q - points[0]) * left / size)
        widths.insert(0, w)
        left -= size
    return np.array(points), np.array(widths), reach - max(left, 0.0)


def shortest(network, start, goal):
    links = defaultdict(list)
    for a, b, tags, width in network:
        d = float(np.hypot(a[0] - b[0], a[1] - b[1]))
        links[a].append((b, d, tags["oneway"], width))
        if not tags["oneway"]:
            links[b].append((a, d, False, width))
    best_d, came, queue = {start: 0.0}, {}, [(0.0, start)]
    while queue:
        d, u = heapq.heappop(queue)
        if u == goal:
            break
        if d > best_d.get(u, np.inf) + 1e-9:
            continue
        for v, length, oneway, width in links[u]:
            if d + length < best_d.get(v, np.inf):
                best_d[v], came[v] = d + length, (u, oneway, width)
                heapq.heappush(queue, (d + length, v))
    if goal not in best_d:
        return None
    nodes, sides = [goal], []
    while nodes[-1] != start:
        u, oneway, width = came[nodes[-1]]
        nodes.append(u)
        sides.append(0.0 if oneway else width / 4.0)
    return np.array(nodes[::-1]), sides[::-1]


# ---- Parallel area workers (top-level for pickling)

def fit_leg_task(task):
    """Fit all road legs in a single tile, with escalating strategies on tight/obstructed streets."""
    tile_key, leg_specs, lanes_wkb, walls, parked_wkbs = task
    lanes = shapely.from_wkb(lanes_wkb)
    cars = [shapely.from_wkb(b) for b in parked_wkbs]
    judge = Judge(lanes, walls)
    results = []
    for spec in leg_specs:
        leg_idx, reverse, whole, wide, reaches, oneway, passing = spec
        middle = spaced(offset(whole, wide, oneway, passing, reverse, scale=1.0))
        part = slice(reaches[0], len(middle) - reaches[1])
        around = Room(LineString(whole), lanes, cars, walls)

        def candidates():
            # Tier 1: standard left-hand lane.
            for stiff in (45.0, 70.0, 30.0, 100.0, 20.0):
                yield shaped(middle, around, stiff=stiff)
            # Tier 2: use the other half of the road / centreline, as real drivers do round parked cars or tight bends.
            for scale in (0.5, 0.0):
                alt = spaced(offset(whole, wide, oneway, passing, reverse, scale=scale))
                if len(alt) == len(middle):
                    for stiff, hold in ((35.0, 0.35), (20.0, 0.20), (60.0, 0.50)):
                        yield shaped(alt, around, stiff=stiff, hold=hold, rounds=150, tightest=0.195)
            # Tier 3: clearance-maximizing grid Dijkstra homotopy through Room.
            route = around.clearance_route(whole[0], whole[-1])
            if route is not None and len(route) >= 3:
                alt = spaced(route)
                # Keep proportional trim for run-up ends.
                p_start = min(reaches[0], max(0, len(alt) - 5))
                p_end = max(p_start + 4, len(alt) - reaches[1])
                res = shaped(alt, around, stiff=30.0, hold=0.25, rounds=160, tightest=0.205)
                if len(res) == len(middle):
                    yield res
                else:
                    # Resample to match expected slice indexing cleanly.
                    sub_line = LineString(res[p_start:p_end])
                    yield spaced(np.array(sub_line.coords), SPACING)

        # Evaluate candidates, also checking 3 control points into the run-up at each end so fixed join points clear parked cars.
        ext = slice(max(0, part.start - 3), min(len(middle), part.stop + 3))
        best_ctrl, best_wrong = None, 10 ** 9
        for ctrl in candidates():
            if len(ctrl) == len(middle):
                sub = ctrl[part]
                check = ctrl[ext]
            else:
                sub = check = ctrl
            if len(sub) < 4:
                continue
            w = sum(c for c, _ in judge(check).values())
            if w < best_wrong:
                best_wrong, best_ctrl = w, sub
            if w == 0:
                break
        problems = judge(best_ctrl) if best_ctrl is not None else {"failed": (1, (0.0, 0.0))}
        prefer = middle[part] if len(middle[part]) >= 2 else middle
        # Compute comfortable speeds along this fitted path right here while Room is hot!
        spd_profile = None
        if not problems:
            d = sampled(best_ctrl)
            spd_profile = compute_speed_gaps(d, around)
        results.append((leg_idx, reverse, best_ctrl, prefer, problems, spd_profile))
    return tile_key, results


def compute_speed_gaps(data, room):
    """Minimum distance to parked cars and kerbs along sampled points, for realistic speed profiles."""
    q, angle, *_ = data
    t = np.stack([np.cos(angle), np.sin(angle)], 1)
    car_gap = np.full(len(q), 9.0, "f4")
    kerb_gap = np.full(len(q), 9.0, "f4")
    for ahead in MIDDLE:
        pts = q + t * ahead
        car_gap = np.minimum(car_gap, room(1, pts)[0] - HALF)
        kerb_gap = np.minimum(kerb_gap, room(0, pts)[0] - HALF)
    return car_gap, kerb_gap


def build_turn_candidates(room, a_end, b_start, nodes, sides, jkind, centre, swing):
    """Generate escalating initial references and solver settings for a turn."""
    ends_at, starts_at = a_end[1], b_start[1]
    d_in = a_end[2] - a_end[0]
    d_in /= max(float(np.linalg.norm(d_in)), 1e-6)
    d_out = b_start[2] - b_start[0]
    d_out /= max(float(np.linalg.norm(d_out)), 1e-6)

    # Standard reference along junction segments.
    middle = []
    for k, (p, q, side) in enumerate(zip(nodes[:-1], nodes[1:], sides)):
        size = float(np.linalg.norm(q - p))
        if size < 1e-6:
            continue
        d = (q - p) / size
        corner = lambda idx: 0 < idx < len(nodes) - 1 and turned(nodes[idx - 1], nodes[idx], nodes[idx + 1]) > 0.6
        for along in np.arange(0.5, size, 1.0):
            if (along > 5 or not corner(k)) and (size - along > 5 or not corner(k + 1)):
                middle.append(p + d * along + np.array([-d[1], d[0]]) * side)
    line = [ends_at, *[p for p in middle if min(np.linalg.norm(p - ends_at), np.linalg.norm(p - starts_at)) > 4.0], starts_at]
    ref_std = spaced(np.array(line), 1.7)
    hold0, stiff0 = (0.30, 25.0) if jkind == "roundabout" else (0.12, 25.0)

    # Tier 0: for straight-through turns, try a direct spline first so parked cars right beside fixed endpoints aren't over-pushed into an S-wiggle.
    if jkind == "ordinary" and abs(swing) < 30.0:
        direct = spaced(np.array([ends_at, starts_at]), 2.0)
        if len(direct) >= 6:
            raw_direct = direct.copy()
            raw_direct[:3], raw_direct[-3:] = a_end, b_start
            yield raw_direct, direct
            yield shaped(direct, room, a_end, b_start, 60.0, 1.2, rounds=90, kerb_gap=0.10, car_gap=0.18), direct
            yield shaped(direct, room, a_end, b_start, 80.0, 1.5, rounds=110, kerb_gap=0.08, car_gap=0.12), direct

    # Tier 1: standard solver grid (lean ordering from best-performing settings first).
    for h, k in ((1.0, 1.0), (1.0, 2.0), (0.3, 0.5), (3.0, 0.5), (0.3, 1.0), (1.0, 0.25)):
        yield shaped(ref_std, room, a_end, b_start, stiff0 * k, hold0 * h, rounds=95), ref_std
    # Tighter-gap retry for narrow streets with parked cars near junction mouths.
    yield shaped(ref_std, room, a_end, b_start, stiff0, hold0 * 0.5, rounds=100, tightest=0.20, kerb_gap=0.10, car_gap=0.18), ref_std

    # Tier 2: three-point approach around a mini-roundabout (or small roundabout).
    if jkind in ("mini", "roundabout"):
        a_in = math.atan2(ends_at[1] - centre[1], ends_at[0] - centre[0])
        a_out = math.atan2(starts_at[1] - centre[1], starts_at[0] - centre[0])
        # Clockwise sweep (decreasing angle) in UK.
        sweep = (a_in - a_out) % (2 * math.pi)
        if sweep < 0.25:
            sweep += 2 * math.pi
        for rad, stiff, hold in ((3.0, 20.0, 0.14), (1.8, 12.0, 0.06), (4.6, 22.0, 0.18), (0.5, 14.0, 0.06)):
            ang = np.linspace(a_in - sweep * 0.25, a_in - sweep * 0.75, 3)
            waypoints = [centre + rad * np.array([math.cos(t), math.sin(t)]) for t in ang]
            ref_mini = spaced(np.array([ends_at, *waypoints, starts_at]), 1.6)
            yield shaped(ref_mini, room, a_end, b_start, stiff, hold, rounds=110, tightest=0.205), ref_mini

    # Tier 3: wider swing / using the other half of the road on tight corners.
    mid_pt = 0.5 * (ends_at + starts_at)
    left_in = np.array([-d_in[1], d_in[0]])
    left_out = np.array([-d_out[1], d_out[0]])
    for sw, stiff, hold in ((1.5, 16.0, 0.08), (-1.5, 16.0, 0.08), (2.4, 12.0, 0.04), (-2.4, 12.0, 0.04)):
        w1 = ends_at + d_in * 4.5 + left_in * sw
        w2 = starts_at - d_out * 4.5 + left_out * sw
        ref_wide = spaced(np.array([ends_at, w1, mid_pt + (left_in + left_out) * (sw * 0.35), w2, starts_at]), 1.6)
        yield shaped(ref_wide, room, a_end, b_start, stiff, hold, rounds=115, tightest=0.210), ref_wide

    # Tier 4: clearance-maximizing grid Dijkstra homotopy through Room.
    route = room.clearance_route(ends_at, starts_at)
    if route is not None and len(route) >= 3:
        ref_dij = spaced(route, 1.6)
        for stiff, hold in ((16.0, 0.08), (10.0, 0.04)):
            yield shaped(ref_dij, room, a_end, b_start, stiff, hold, rounds=125, tightest=0.212), ref_dij


def fit_junction_task(task):
    """Fit all turns and dead-end U-turns in a single tile."""
    tile_key, junc_specs, uturn_specs, lanes_wkb, walls, parked_wkbs = task
    lanes = shapely.from_wkb(lanes_wkb)
    cars = [shapely.from_wkb(b) for b in parked_wkbs]
    judge = Judge(lanes, walls)
    turn_results = []

    for j_idx, area_wkb, jkind, centre, turn_reqs in junc_specs:
        area = shapely.from_wkb(area_wkb)
        room = Room(area, lanes, cars, walls)
        for req in turn_reqs:
            come, go, a_end, b_start, nodes, sides, swing = req
            best_ctrl, best_pref, best_wrong = None, None, 10 ** 9
            for ctrl, pref in build_turn_candidates(room, a_end, b_start, nodes, sides, jkind, centre, swing):
                if len(ctrl) < 4:
                    continue
                w = sum(c for c, _ in judge(ctrl).values())
                if w < best_wrong:
                    best_wrong, best_ctrl, best_pref = w, ctrl, pref
                if w == 0:
                    break
            problems = judge(best_ctrl) if best_ctrl is not None else {"failed": (1, (0.0, 0.0))}
            spd_profile = compute_speed_gaps(sampled(best_ctrl), room) if not problems else None
            turn_results.append(("turn", j_idx, come, go, best_ctrl, best_pref, problems, spd_profile))

    # Dead-end U-turns (fitted wherever lanes has a turning circle, loop, or wide head).
    for req in uturn_specs:
        come, go, a_end, b_start, tip = req
        area = Point(tip).buffer(14.0)
        # Fast geometric pre-check: a forward U-turn needs at least ~9.5 m of clear tarmac width (radius >= 4.4 m).
        local_lanes = lanes.intersection(Point(tip).buffer(12.0))
        if local_lanes.is_empty or local_lanes.buffer(-4.1).is_empty:
            turn_results.append(("uturn", -1, come, go, None, None, {"no turning room": (1, tuple(np.round(tip, 1).tolist()))}, None))
            continue
        room = Room(area, lanes, cars, walls)
        ends_at, starts_at = a_end[1], b_start[1]
        d_in = a_end[2] - a_end[0]
        d_in /= max(float(np.linalg.norm(d_in)), 1e-6)
        left_in = np.array([-d_in[1], d_in[0]])
        best_ctrl, best_pref, best_wrong = None, None, 10 ** 9
        # Try right-hand (clockwise) and left-hand (anticlockwise) U-turn loops of various radii.
        for side, rad, stiff, hold in ((-1.0, 4.8, 16.0, 0.08), (-1.0, 5.6, 12.0, 0.05), (1.0, 4.8, 16.0, 0.08), (1.0, 5.6, 12.0, 0.05)):
            c_pt = tip + d_in * (rad * 0.5) + left_in * (side * rad * 0.25)
            w1 = ends_at + d_in * (rad * 0.85) + left_in * (side * rad * 0.35)
            w2 = c_pt + d_in * (rad * 0.75)
            w3 = starts_at + d_in * (rad * 0.85) - left_in * (side * rad * 0.35)
            ref = spaced(np.array([ends_at, w1, w2, w3, starts_at]), 1.5)
            ctrl = shaped(ref, room, a_end, b_start, stiff, hold, rounds=110, tightest=0.215)
            w = sum(c for c, _ in judge(ctrl).values())
            if w < best_wrong:
                best_wrong, best_ctrl, best_pref = w, ctrl, ref
            if w == 0:
                break
        problems = judge(best_ctrl) if best_ctrl is not None else {"no turning room": (1, tuple(np.round(tip, 1).tolist()))}
        spd_profile = compute_speed_gaps(sampled(best_ctrl), room) if not problems else None
        turn_results.append(("uturn", -1, come, go, best_ctrl, best_pref, problems, spd_profile))

    return tile_key, turn_results


def tile_of(x, y):
    return int(math.floor(x / TILE_SIZE)), int(math.floor(y / TILE_SIZE))


def cache_hash(*blobs):
    h = hashlib.sha256()
    h.update(CACHE_VERSION.encode())
    for b in blobs:
        h.update(b)
    return h.hexdigest()[:16]


def load_cache(path):
    if path.exists():
        try:
            return pickle.loads(path.read_bytes())
        except Exception:
            return None
    return None


def save_cache(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))
    tmp.replace(path)


# ---- Main network builder

def determine_major_arms(joint_inner, joint_centre, gives_way_pts):
    """Determine which road names give way at an ordinary junction (matching tools/world/roads.py logic)."""
    # First check explicit loop overrides.
    override = next((v for p, v in GIVES_WAY.items() if np.hypot(*(joint_centre - p)) < 12.0), None)
    if override is not None:
        return {override}, True

    # Build arm summary around junction boundary.
    arms = []
    # Find boundary nodes of inner network (degree 1 inside inner).
    deg = Counter()
    adj = defaultdict(list)
    for a, b, tags, w in joint_inner:
        deg[a] += 1
        deg[b] += 1
        adj[a].append((b, tags))
        adj[b].append((a, tags))
    for node, d in deg.items():
        if d == 1:
            nbr, tags = adj[node][0]
            vec = np.array(node) - np.array(nbr)
            nrm = float(np.linalg.norm(vec))
            if nrm > 1e-6:
                arms.append((node, vec / nrm, tags))
    if len(arms) < 3:
        return set(), False

    def claim(i, j):
        a, b = arms[i][2], arms[j][2]
        same = a.get("name") is not None and a.get("name") == b.get("name")
        return min(RANK[a["highway"]], RANK[b["highway"]]) + 1.5 * same - 1.6 * float(arms[i][1] @ arms[j][1])

    mi, mj = max(((i, j) for i in range(len(arms)) for j in range(i)), key=lambda pair: claim(*pair))
    minor_nodes = {arms[k][0] for k in range(len(arms)) if k not in (mi, mj)}
    # Also honour OSM highway=give_way points near an arm.
    for node, _, _ in arms:
        if any(np.hypot(node[0] - gp[0], node[1] - gp[1]) < 10.0 for gp in gives_way_pts):
            minor_nodes.add(node)
    return minor_nodes, False


def build_network(use_cache=True):
    t0 = time.perf_counter()
    world, terrain = load(), Terrain()
    ways = lines(world)
    rows, cols = terrain.z.shape
    terrain_box = box(terrain.x0 + 4.0, terrain.y1 - rows + 4.0, terrain.x0 + cols - 4.0, terrain.y1 - 4.0)

    segments, chosen_report = chosen(world, terrain_box)
    joints = junctions(segments, world)
    legs, inner, short_stubs = split(segments, joints, terrain_box)

    surface = WorldSurface(world, ways, terrain)
    widenings = plan_passing_places(legs, world, surface.layout_region)
    surface.set_widenings(widenings)

    town = ways["town"].buffer(1.0)
    crossings = [s for part, joint in zip(inner, joints) if joint[2] != "roundabout" for s in part]
    key = lambda p: tuple(np.round(p, 2))
    gives_way_pts = [np.array(p["p"], float) for p in world["points"] if p["tags"].get("highway") == "give_way"]

    # ---- Phase 1: Fit road legs per 256 m tile (cached + parallel)
    tile_legs = defaultdict(list)
    for i, leg in enumerate(legs):
        leg.town = town.contains(LineString(leg.points))
        mid = leg.points[len(leg.points) // 2]
        tk = tile_of(mid[0], mid[1])
        for reverse in (False,) if leg.oneway else (False, True):
            points, widths = (leg.points[::-1], leg.width[::-1]) if reverse else (leg.points, leg.width)
            if leg.town:
                widths = np.full(len(widths), 5.3)
            whole, wide, reaches = points, widths, []
            for _ in (0, 1):
                whole, wide, reach = run_up(crossings, whole, wide)
                whole, wide = whole[::-1], wide[::-1]
                reaches.append(round(reach / SPACING))
            tile_legs[tk].append((i, reverse, whole, wide, reaches, leg.oneway, tuple(leg.passing)))

    leg_fitted = {}
    todo_leg_tasks = []
    cache_hits_legs = 0
    for tk, specs in sorted(tile_legs.items()):
        all_pts = np.concatenate([s[2] for s in specs], axis=0)
        bounds = (float(all_pts[:, 0].min()), float(all_pts[:, 1].min()), float(all_pts[:, 0].max()), float(all_pts[:, 1].max()))
        lanes, walls, parked = surface.area(bounds, pad=20.0)
        lanes_wkb = shapely.to_wkb(lanes)
        parked_wkbs = [shapely.to_wkb(c) for c in parked]
        h = cache_hash(pickle.dumps(specs), lanes_wkb, walls.tobytes(), b"".join(parked_wkbs))
        cpath = CACHE_DIR / f"legs_{tk[0]}_{tk[1]}_{h}.pkl"
        cached = load_cache(cpath) if use_cache else None
        if cached is not None:
            cache_hits_legs += 1
            for item in cached:
                leg_fitted[(item[0], item[1])] = item[2:]
        else:
            todo_leg_tasks.append((cpath, (tk, specs, lanes_wkb, walls, parked_wkbs)))

    workers = max(1, min(os.cpu_count() or 4, 8))
    if todo_leg_tasks:
        with ProcessPoolExecutor(max_workers=min(workers, len(todo_leg_tasks))) as pool:
            for (cpath, _), (_, res) in zip(todo_leg_tasks, pool.map(fit_leg_task, [t[1] for t in todo_leg_tasks])):
                if use_cache:
                    save_cache(cpath, res)
                for item in res:
                    leg_fitted[(item[0], item[1])] = item[2:]

    t_legs = time.perf_counter()
    print(f"Legs fitted in {t_legs - t0:.1f}s ({len(tile_legs)} tiles, {cache_hits_legs} cached, {len(todo_leg_tasks)} computed)")

    # Assemble valid road paths.
    paths = []
    arriving, leaving = defaultdict(list), defaultdict(list)
    leg_paths = {}  # (leg_idx, reverse) -> path_idx
    omitted_legs = []
    speed_gaps = []  # parallel to `paths`
    for i, leg in enumerate(legs):
        for reverse in (False,) if leg.oneway else (False, True):
            ctrl, prefer, problems, gaps = leg_fitted[(i, reverse)]
            if problems:
                omitted_legs.append((leg.name or leg.kind, "rev" if reverse else "fwd", problems))
                continue
            points = leg.points[::-1] if reverse else leg.points
            is_close = leg.kind == "residential" and (leg.dead_end[0] or leg.dead_end[1])
            weight = 0.25 if is_close else FLOW[leg.kind]
            speed = TOWN_SPEED if leg.town else leg.speed_limit
            p = Path(
                ctrl, "road", speed, leg=i, weight=weight, prefer=prefer,
                map_entry=leg.map_edge[1 if reverse else 0],
                map_exit=leg.map_edge[0 if reverse else 1],
                reverse_leg=reverse,
            )
            pid = len(paths)
            paths.append(p)
            speed_gaps.append(gaps)
            leg_paths[(i, reverse)] = pid
            leaving[key(points[0])].append(pid)
            arriving[key(points[-1])].append(pid)

    # ---- Phase 2: Fit junction turns + dead-end U-turns per 256 m tile (cached + parallel)
    tile_juncs = defaultdict(list)
    tile_uturns = defaultdict(list)
    junc_meta = {}  # j_idx -> (minor_set, by_name)

    for j, (name, area, jkind, centre) in enumerate(joints):
        ends = {p for a, b, *_ in inner[j] for p in (a, b)}
        minor_info = determine_major_arms(inner[j], centre, gives_way_pts)
        junc_meta[j] = minor_info
        unique_legs = {paths[pid].leg for e in ends for pid in (*arriving[e], *leaving[e])}
        turning_loop = jkind == "roundabout" and len(unique_legs) == 1
        reqs = []
        for come in [pid for e in ends for pid in arriving[e]]:
            for go in [pid for e in ends for pid in leaving[e]]:
                if come == go:
                    continue
                a, b = paths[come], paths[go]
                if a.leg == b.leg and not turning_loop:
                    continue
                enter = key(legs[a.leg].points[0] if a.reverse_leg else legs[a.leg].points[-1])
                leave = key(legs[b.leg].points[-1] if b.reverse_leg else legs[b.leg].points[0])
                route = shortest(inner[j], enter, leave)
                if route is None:
                    continue
                nodes, sides = route
                d_in, d_out = a.control[-1] - a.control[-3], b.control[2] - b.control[0]
                d_in /= max(float(np.linalg.norm(d_in)), 1e-6)
                d_out /= max(float(np.linalg.norm(d_out)), 1e-6)
                swing = float(np.degrees(np.arctan2(d_in[0] * d_out[1] - d_in[1] * d_out[0], d_in @ d_out)))
                if abs(swing) > SHARPEST and jkind == "ordinary":
                    continue
                reqs.append((come, go, a.control[-3:].copy(), b.control[:3].copy(), nodes, sides, swing))
        if reqs:
            tk = tile_of(centre[0], centre[1])
            tile_juncs[tk].append((j, shapely.to_wkb(area), jkind, centre, reqs))

    # Dead-end U-turn requests (for interior dead ends where a turning circle / wide end might allow turning round).
    for i, leg in enumerate(legs):
        if leg.oneway:
            continue
        for end_idx in (0, 1):
            if not leg.dead_end[end_idx]:
                continue
            # end_idx == 1: fwd arrives at tip, rev leaves from tip; end_idx == 0: rev arrives at tip, fwd leaves from tip.
            come = leg_paths.get((i, end_idx == 0))
            go = leg_paths.get((i, end_idx == 1))
            if come is None or go is None:
                continue
            tip = leg.points[-1] if end_idx == 1 else leg.points[0]
            tk = tile_of(tip[0], tip[1])
            tile_uturns[tk].append((come, go, paths[come].control[-3:].copy(), paths[go].control[:3].copy(), tip.copy()))

    all_j_tiles = sorted(set(tile_juncs) | set(tile_uturns))
    todo_j_tasks = []
    turn_fitted = []
    cache_hits_j = 0
    for tk in all_j_tiles:
        jspecs = tile_juncs.get(tk, [])
        uspecs = tile_uturns.get(tk, [])
        boxes = [shapely.from_wkb(s[1]).bounds for s in jspecs] + [(u[4][0] - 15, u[4][1] - 15, u[4][0] + 15, u[4][1] + 15) for u in uspecs]
        bounds = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
        lanes, walls, parked = surface.area(bounds, pad=22.0)
        lanes_wkb = shapely.to_wkb(lanes)
        parked_wkbs = [shapely.to_wkb(c) for c in parked]
        h = cache_hash(JUNC_CACHE_VERSION.encode(), pickle.dumps((jspecs, uspecs)), lanes_wkb, walls.tobytes(), b"".join(parked_wkbs))
        cpath = CACHE_DIR / f"junc_{tk[0]}_{tk[1]}_{h}.pkl"
        cached = load_cache(cpath) if use_cache else None
        if cached is not None:
            cache_hits_j += 1
            turn_fitted.extend(cached)
        else:
            todo_j_tasks.append((cpath, (tk, jspecs, uspecs, lanes_wkb, walls, parked_wkbs)))

    if todo_j_tasks:
        with ProcessPoolExecutor(max_workers=min(workers, len(todo_j_tasks))) as pool:
            for (cpath, _), (_, res) in zip(todo_j_tasks, pool.map(fit_junction_task, [t[1] for t in todo_j_tasks])):
                if use_cache:
                    save_cache(cpath, res)
                turn_fitted.extend(res)

    t_turns = time.perf_counter()
    print(f"Turns fitted in {t_turns - t_legs:.1f}s ({len(all_j_tiles)} tiles, {cache_hits_j} cached, {len(todo_j_tasks)} computed)")

    omitted_turns = []
    omitted_uturns = []
    for kind_tag, j_idx, come, go, ctrl, pref, problems, gaps in turn_fitted:
        a, b = paths[come], paths[go]
        if problems:
            if kind_tag == "uturn":
                omitted_uturns.append((legs[a.leg].name or legs[a.leg].kind, problems))
            else:
                omitted_turns.append((joints[j_idx][0], legs[a.leg].name or legs[a.leg].kind, legs[b.leg].name or legs[b.leg].kind, problems))
            continue
        if kind_tag == "uturn":
            turn = "right"
            gives = False
        else:
            d_in, d_out = a.control[-1] - a.control[-3], b.control[2] - b.control[0]
            d_in /= max(float(np.linalg.norm(d_in)), 1e-6)
            d_out /= max(float(np.linalg.norm(d_out)), 1e-6)
            swing = float(np.degrees(np.arctan2(d_in[0] * d_out[1] - d_in[1] * d_out[0], d_in @ d_out)))
            turn = "left" if swing > 35 else "right" if swing < -35 else "ahead"
            jkind = joints[j_idx][2]
            minor_set, by_name = junc_meta[j_idx]
            enter = key(legs[a.leg].points[0] if a.reverse_leg else legs[a.leg].points[-1])
            gives = jkind in ("roundabout", "mini") or (legs[a.leg].name in minor_set if by_name else enter in minor_set)
        pid = len(paths)
        a.then.append(pid)
        paths.append(Path(ctrl, "turn", min(a.speed, b.speed), then=[go], turn=turn, weight=b.weight, junction=j_idx, gives_way=gives, prefer=pref))
        speed_gaps.append(gaps)

    # ---- Phase 3: Connectivity check & pruning (no traps, no unreachable islands)
    paths, speed_gaps, pruned_report = ensure_connected(paths, speed_gaps, legs)
    print(f"After connectivity check: {len(paths)} paths ({sum(1 for p in paths if p.kind == 'road')} roads, {sum(1 for p in paths if p.kind == 'turn')} turns)")

    # ---- Phase 4: Check which main-road paths fit a bus, and keep a closed/exitable bus subgraph
    mark_bus_paths(paths, legs, surface)

    report = dict(
        chosen=chosen_report,
        short_stubs=short_stubs,
        omitted_legs=omitted_legs,
        omitted_turns=omitted_turns,
        omitted_uturns=len(omitted_uturns),
        pruned=pruned_report,
    )
    return world, terrain, surface, legs, joints, paths, speed_gaps, report


def largest_scc(alive, paths):
    """Find the largest strongly connected component among `alive` paths using iterative Tarjan."""
    idx, stack, on_stack, low, num = 0, [], set(), {}, {}
    best_comp = []
    for root in alive:
        if root in num:
            continue
        call = [(root, 0)]
        num[root] = low[root] = idx
        idx += 1
        stack.append(root)
        on_stack.add(root)
        while call:
            u, pos = call[-1]
            nbrs = paths[u].then
            if pos < len(nbrs):
                call[-1] = (u, pos + 1)
                v = nbrs[pos]
                if v not in alive:
                    continue
                if v not in num:
                    num[v] = low[v] = idx
                    idx += 1
                    stack.append(v)
                    on_stack.add(v)
                    call.append((v, 0))
                elif v in on_stack:
                    low[u] = min(low[u], num[v])
            else:
                call.pop()
                if call:
                    parent = call[-1][0]
                    low[parent] = min(low[parent], low[u])
                if low[u] == num[u]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == u:
                            break
                    if len(comp) > len(best_comp):
                        best_comp = comp
    return set(best_comp)


def ensure_connected(paths, speed_gaps, legs):
    """
    Keep only paths that stay connected with the main town network:
      - Every interior road must be strongly connected to the main component (reachable from every other interior road,
        and able to reach every other interior road).
      - Roads leading off the map edge only need to be reachable from the main component; roads entering from the map edge
        only need to reach the main component.
      - No path may ever lead into an interior dead end without a way to turn round or leave the map unseen.
    """
    n = len(paths)

    def reachable(starts, adj):
        seen = set(starts)
        q = list(starts)
        while q:
            u = q.pop()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        return seen

    alive = set(range(n))
    pruned_dead = []
    pruned_unreach = []

    while True:
        before = len(alive)
        main_scc = largest_scc(alive, paths)
        if not main_scc:
            raise RuntimeError("No strongly connected road network remains")
        seed = next((i for i in main_scc if paths[i].kind == "road" and legs[paths[i].leg].town), next(iter(main_scc)))

        fwd = {i: [j for j in paths[i].then if j in alive] for i in alive}
        rev = defaultdict(list)
        for i, nxt in fwd.items():
            for j in nxt:
                rev[j].append(i)

        # 1. Remove any path that cannot reach the main SCC OR a map-edge exit (dead-end trap).
        good_exits = main_scc | {i for i in alive if paths[i].map_exit}
        can_escape = reachable(good_exits, rev)
        dead = alive - can_escape
        for i in dead:
            if paths[i].kind == "road":
                pruned_dead.append(legs[paths[i].leg].name or legs[paths[i].leg].kind)
        alive -= dead

        # 2. Remove any path unreachable from the main SCC AND unreachable from any map-edge entry.
        fwd = {i: [j for j in paths[i].then if j in alive] for i in alive}
        good_entries = main_scc | {i for i in alive if paths[i].map_entry}
        can_enter = reachable(good_entries, fwd)
        unreach = alive - can_enter
        for i in unreach:
            if paths[i].kind == "road":
                pruned_unreach.append(legs[paths[i].leg].name or legs[paths[i].leg].kind)
        alive -= unreach

        # 3. Every path must connect to the main SCC in at least one direction (rejecting isolated edge-to-edge corridors).
        fwd = {i: [j for j in paths[i].then if j in alive] for i in alive}
        rev = defaultdict(list)
        for i, nxt in fwd.items():
            for j in nxt:
                rev[j].append(i)
        from_seed = reachable({seed}, fwd)
        to_seed = reachable({seed}, rev)
        non_scc = {
            i for i in alive
            if i not in from_seed and i not in to_seed
        }
        for i in non_scc:
            if paths[i].kind == "road":
                pruned_unreach.append(legs[paths[i].leg].name or legs[paths[i].leg].kind)
        alive -= non_scc

        # 4. Any turn whose exit or entry disappeared is removed.
        rev_alive = {j for i in alive for j in paths[i].then if j in alive}
        dangling_turns = {i for i in alive if paths[i].kind == "turn" and (not any(j in alive for j in paths[i].then) or i not in rev_alive)}
        alive -= dangling_turns

        if len(alive) == before:
            break

    # Remap indices compactly.
    kept = sorted(alive)
    remap = {old: new for new, old in enumerate(kept)}
    new_paths, new_gaps = [], []
    for old in kept:
        p = paths[old]
        p.then = [remap[j] for j in p.then if j in remap]
        new_paths.append(p)
        new_gaps.append(speed_gaps[old])

    # Verify zero non-map-exit sinks!
    bad_sinks = [i for i, p in enumerate(new_paths) if not p.then and not p.map_exit]
    if bad_sinks:
        raise RuntimeError(f"Connectivity invariant violated: {len(bad_sinks)} interior dead-end paths remain: {bad_sinks[:10]}")

    return new_paths, new_gaps, dict(dead_end_roads=Counter(pruned_dead), unreachable_roads=Counter(pruned_unreach))


def _bus_check_tile(task):
    tile_key, items, lanes_wkb, walls = task
    lanes = shapely.from_wkb(lanes_wkb)
    judge = Judge(lanes, walls, front=BUS_FRONT, rear=BUS_REAR, half=BUS_HALF, lock=BUS_LOCK)
    ok = []
    for pid, control in items:
        if not judge(control):
            ok.append(pid)
    return ok


def mark_bus_paths(paths, legs, surface):
    """Mark main-road paths and turns that a compact single-decker bus safely clears, pruned to a closed/exitable bus subgraph."""
    tile_items = defaultdict(list)
    for i, p in enumerate(paths):
        eligible = False
        if p.kind == "road":
            leg = legs[p.leg]
            eligible = (leg.kind in BUS_KINDS or leg.name in BUS_EXTRA_NAMES) and not leg.narrow
        elif p.kind == "turn" and p.then:
            # Check turn eligibility after checking roads; include turns between bus-eligible road classes.
            nxt = paths[p.then[0]]
            if nxt.kind == "road" and (legs[nxt.leg].kind in BUS_KINDS or legs[nxt.leg].name in BUS_EXTRA_NAMES):
                eligible = True
        if eligible:
            mid = p.control[len(p.control) // 2]
            tile_items[tile_of(mid[0], mid[1])].append((i, p.control))

    tasks = []
    for tk, items in tile_items.items():
        pts = np.concatenate([c for _, c in items], axis=0)
        bounds = (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max()))
        lanes, walls, _ = surface.area(bounds, pad=16.0)
        tasks.append((tk, items, shapely.to_wkb(lanes), walls))

    bus_ok = set()
    if tasks:
        workers = max(1, min(os.cpu_count() or 4, 8))
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            for ok_ids in pool.map(_bus_check_tile, tasks):
                bus_ok.update(ok_ids)

    # Keep only bus paths that can always continue onto another bus path or leave the map edge.
    changed = True
    while changed:
        changed = False
        for i in list(bus_ok):
            p = paths[i]
            if not p.map_exit and not any(j in bus_ok for j in p.then):
                bus_ok.remove(i)
                changed = True
            elif p.kind == "turn" and not any(i in paths[k].then for k in bus_ok):
                bus_ok.remove(i)
                changed = True
    for i in bus_ok:
        paths[i].bus = True
    print(f"Bus-safe paths: {len(bus_ok)} ({sum(1 for i in bus_ok if paths[i].kind == 'road')} roads, {sum(1 for i in bus_ok if paths[i].kind == 'turn')} turns)")


# ---- What gets in the way of what (zones)

def _swept_chunk(items):
    out = []
    for ctrl, is_bus in items:
        d = sampled(ctrl)
        if is_bus:
            shapes = rectangles(d[0], d[1], MARGIN / 2, front=BUS_FRONT, rear=BUS_REAR, half=BUS_HALF)
        else:
            shapes = rectangles(d[0], d[1], MARGIN / 2)
        swept = unary_union(list(shapes))
        out.append((d, shapely.to_wkb(swept), [shapely.to_wkb(s) for s in shapes]))
    return out


def compute_zones(paths, joints):
    t0 = time.perf_counter()
    workers = max(1, min(os.cpu_count() or 4, 8))
    items = [(p.control, p.bus) for p in paths]
    chunks = [items[i:i + 150] for i in range(0, len(items), 150)]
    data, swept, shapes = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_swept_chunk, chunks):
            for d, sw_wkb, sh_wkbs in res:
                data.append(d)
                sw = shapely.from_wkb(sw_wkb)
                shapely.prepare(sw)
                swept.append(sw)
                shapes.append(np.array([shapely.from_wkb(b) for b in sh_wkbs], dtype=object))

    # Build sibling map once (O(N)) instead of O(N^2) scanning paths inside the loop.
    parents = defaultdict(set)
    for pid, p in enumerate(paths):
        for nxt in p.then:
            parents[nxt].add(pid)

    tree, out = STRtree(swept), []
    for i, path in enumerate(paths):
        then_i = set(path.then)
        for j in tree.query(swept[i], predicate="intersects"):
            j = int(j)
            if j <= i or j in then_i or i in paths[j].then:
                continue
            siblings = path.kind == paths[j].kind == "turn" and bool(parents[i] & parents[j])
            hit_i = shapely.intersects(swept[j], shapes[i])
            hit_j = shapely.intersects(swept[i], shapes[j])
            for a0, a1 in runs(hit_i):
                part = unary_union(list(shapes[i][a0:a1 + 1]))
                shapely.prepare(part)
                for b0, b1 in runs(hit_j & shapely.intersects(part, shapes[j])):
                    if siblings and a0 == 0 and b0 == 0:
                        out.append((i, 0.0, min(data[i][4], a1 * 0.5 + 0.5), j, 0.0, min(data[j][4], b1 * 0.5 + 0.5), "split"))
                        continue
                    starts = [max(0.0, m * 0.5 - 0.5) for m in (a0, b0)]
                    ends = [data[k][4] if m >= len(data[k][3]) - 2 else min(data[k][4], m * 0.5 + 0.5) for k, m in ((i, a1), (j, b1))]
                    out.append((i, starts[0], ends[0], j, starts[1], ends[1], rule(paths, joints, data, i, a0, a1, j, b0, b1)))
    print(f"Zones computed in {time.perf_counter() - t0:.1f}s ({len(out)} zones)")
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
        return "first" if extra > 0.4 else "second" if extra < -0.4 else "either"
    if a.junction >= 0 and a.junction == b.junction and joints[a.junction][2] in ("roundabout", "mini"):
        return "first" if a0 < b0 - 4 else "second" if b0 < a0 - 4 else "either"
    rank = lambda p: 0 if p.gives_way else 1 if p.turn == "right" else 2
    return "first" if rank(a) < rank(b) else "second" if rank(a) > rank(b) else "either"


def path_speeds(path, data, gaps):
    """A comfortable speed at each control point's part of the path, slower on tight bends, parked cars, and narrow lanes."""
    q, angle, bend, at, length = data
    car_gap, kerb_gap = gaps
    v = np.minimum(path.speed, np.sqrt(SIDEWAYS / np.maximum(np.abs(bend), 1e-4)))
    v = np.minimum(v, np.interp(car_gap, [0.2, 0.5, 1.0, 1.6], [4.5, 6.2, 9.0, 13.5]))
    # Narrow country lanes & tight kerbs slow cars down smoothly.
    v = np.minimum(v, np.interp(kerb_gap, [0.15, 0.45, 0.85, 1.4], [6.5, 8.8, 11.2, 16.0]))
    v = -ndimage.maximum_filter1d(-v, 5)
    where = np.linspace(0, length, len(path.control))
    return np.interp(where, at, v)


# ---- What can be seen from where (parallel raycasting + Morton-sorted sparse encoding)

def morton_order(pts):
    """Sort 2D points by Z-order (Morton code) so nearby posts have nearby indices for compact delta encoding."""
    x0, y0 = pts.min(axis=0)
    span = np.maximum(np.ptp(pts, axis=0), 1.0)
    ix = np.clip(((pts[:, 0] - x0) / span[0] * 65535).astype(np.uint32), 0, 65535)
    iy = np.clip(((pts[:, 1] - y0) / span[1] * 65535).astype(np.uint32), 0, 65535)

    def spread(v):
        v = (v | (v << 8)) & 0x00FF00FF
        v = (v | (v << 4)) & 0x0F0F0F0F
        v = (v | (v << 2)) & 0x33333333
        v = (v | (v << 1)) & 0x55555555
        return v

    codes = spread(ix) | (spread(iy) << 1)
    return np.argsort(codes, kind="stable")


_SIGHT_SHARED = {}


def _sight_worker(pair_chunk):
    posts = _SIGHT_SHARED["posts"]
    level = _SIGHT_SHARED["level"]
    solid = _SIGHT_SHARED["solid"]
    x0, y0, cell = _SIGHT_SHARED["origin"]
    rows, cols = solid.shape
    a = pair_chunk[:, 0]
    b = pair_chunk[:, 1]
    near = np.hypot(posts[a, 0] - posts[b, 0], posts[a, 1] - posts[b, 1])
    clear = near < 25.0
    # Conservative 5x5 nudges (matching original traffic_data.py so cars never pop into view).
    nudges = [(0.0, 0.0), (5.0, 0.0), (-5.0, 0.0), (0.0, 5.0), (0.0, -5.0)]
    for da in nudges:
        for db in nudges:
            left = np.flatnonzero(~clear)
            if len(left) == 0:
                break
            for some in np.array_split(left, max(1, len(left) // 16000)):
                p = posts[a[some]] + da
                q = posts[b[some]] + db
                dist = near[some]
                # 2 m step along the 2 m height grid is exact and 2x faster.
                n_steps = max(1, int(dist.max() / cell))
                steps = (np.arange(1, n_steps + 1, dtype="f4")[None, :] * cell) / dist[:, None]
                inside = (steps > 3.0 / dist[:, None]) & (steps < 1.0 - 3.0 / dist[:, None])
                x = p[:, :1] + (q - p)[:, :1] * steps
                y = p[:, 1:] + (q - p)[:, 1:] * steps
                z = level[a[some]][:, None] + 2.6 + (level[b[some]] - level[a[some]])[:, None] * steps
                ry = np.clip(((y - y0) / cell + 0.5).astype(np.int32), 0, rows - 1)
                cx = np.clip(((x - x0) / cell + 0.5).astype(np.int32), 0, cols - 1)
                clear[some] |= ~((solid[ry, cx] > z) & inside).any(axis=1)
    return pair_chunk[clear]


def sight(world, terrain, data, use_cache=True):
    """Posts every POST metres along the roads, and sparse visibility lists looking past buildings and hills."""
    t0 = time.perf_counter()
    # Collect posts cleanly using a spatial grid (O(N), not O(N^2)).
    cell_grid = defaultdict(list)
    posts = []
    p2 = POST * POST
    for q, *_ in data:
        for p in q[::4]:
            cx, cy = int(math.floor(p[0] / POST)), int(math.floor(p[1] / POST))
            close = False
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for ox, oy in cell_grid.get((cx + dx, cy + dy), ()):
                        if (ox - p[0]) ** 2 + (oy - p[1]) ** 2 <= p2:
                            close = True
                            break
                    if close:
                        break
                if close:
                    break
            if not close:
                posts.append((float(p[0]), float(p[1])))
                cell_grid[(cx, cy)].append((float(p[0]), float(p[1])))

    posts = np.array(posts, "f4")
    posts = posts[morton_order(posts)]

    # Cache sight result by posts + buildings fingerprint!
    b_sig = hashlib.sha256(posts.tobytes() + str(len(world["buildings"])).encode()).hexdigest()[:16]
    cpath = CACHE_DIR / f"sight_{CACHE_VERSION}_{b_sig}.pkl"
    if use_cache:
        cached = load_cache(cpath)
        if cached is not None:
            print(f"Sight loaded from cache in {time.perf_counter() - t0:.2f}s ({len(posts)} posts)")
            return cached

    # Rasterize terrain + buildings on a 2 m grid (handles 4 km x 4.5 km in ~4 MB instead of 16 MB).
    cell = 2.0
    x0, y0 = float(posts[:, 0].min() - 24.0), float(posts[:, 1].min() - 24.0)
    cols = int(math.ceil((float(posts[:, 0].max()) + 24.0 - x0) / cell)) + 1
    rows = int(math.ceil((float(posts[:, 1].max()) + 24.0 - y0) / cell)) + 1
    gx, gy = np.meshgrid(x0 + np.arange(cols) * cell, y0 + np.arange(rows) * cell)
    ground = terrain.bare(np.column_stack([gx.ravel(), gy.ravel()])).reshape(rows, cols).astype("f4")
    tall = []
    for b in world["buildings"]:
        poly = Polygon(b["poly"])
        if poly.is_valid:
            shrunk = poly.buffer(-0.7)
            if not shrunk.is_empty:
                tall.append((shrunk, float(b["eaves"])))
    top = rasterize(tall, out_shape=(rows, cols), transform=rasterio.Affine(cell, 0, x0 - cell / 2, 0, cell, y0 - cell / 2), fill=0.0, dtype="f4") if tall else np.zeros((rows, cols), "f4")
    solid = np.maximum(ground, top)
    level = terrain(posts).astype("f4")

    tree = cKDTree(posts)
    pairs = tree.query_pairs(SEEN_TO, output_type="ndarray").astype(np.int32)
    print(f"Sight: {len(posts)} posts, {len(pairs)} pairs within {SEEN_TO:.0f} m...")

    _SIGHT_SHARED["posts"] = posts
    _SIGHT_SHARED["level"] = level
    _SIGHT_SHARED["solid"] = solid
    _SIGHT_SHARED["origin"] = (x0, y0, cell)

    workers = max(1, min(os.cpu_count() or 4, 8))
    chunks = np.array_split(pairs, max(1, workers * 4))
    visible_pairs = []
    if len(pairs):
        # Fork on macOS / Linux? On macOS Python 3.8+ default is spawn; use fork context explicitly if available so _SIGHT_SHARED shares memory!
        import multiprocessing
        ctx = multiprocessing.get_context("fork") if "fork" in multiprocessing.get_all_start_methods() else multiprocessing.get_context()
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            for kept in pool.map(_sight_worker, chunks):
                if len(kept):
                    visible_pairs.append(kept)
    _SIGHT_SHARED.clear()

    adj = [[i] for i in range(len(posts))]
    total_pairs = len(posts)
    if visible_pairs:
        vp = np.concatenate(visible_pairs, axis=0)
        for u, v in vp:
            iu, iv = int(u), int(v)
            adj[iu].append(iv)
            adj[iv].append(iu)
        total_pairs += len(vp) * 2
    for row in adj:
        row.sort()

    avg_vis = total_pairs / max(len(posts), 1)
    print(f"Sight computed in {time.perf_counter() - t0:.1f}s ({len(posts)} posts, avg {avg_vis:.1f} visible/post)")
    result = (posts, adj)
    if use_cache:
        save_cache(cpath, result)
    return result


# ---- Compact v2 encoding

def encode_varint(out, val):
    while val >= 0x80:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    out.append(val)


def pack_traffic_v2(paths, legs, data, speed_gaps, found_zones, posts, seen_adj, surface, terrain):
    """
    Pack the entire 103 km traffic network into a single compact JSON (< 4 MB uncompressed, < 100 ms load on phone):
      - `control`: base64 binary stream, per path: int32 x0 (cm), int32 y0 (cm), then (n-1) int16 (dx, dy) cm deltas
      - `speed`: base64 uint8 stream (0.1 m/s units), one byte per control point
      - `posts`: base64 int16 pairs (0.1 m units, ±3276.7 m)
      - `seen`: base64 varint stream: for each post, count followed by sorted delta indices
    """
    ctrl_buf = bytearray()
    speed_buf = bytearray()
    path_meta = []

    legacy_known = surface.legacy_box.buffer(-6.0) if not surface.tiled else None

    for p, d, gaps in zip(paths, data, speed_gaps):
        c_mm = np.round(p.control * 1000.0).astype(np.int32)
        x0, y0 = int(c_mm[0, 0]), int(c_mm[0, 1])
        deltas = np.diff(c_mm, axis=0)
        if np.abs(deltas).max() > 32760:
            raise ValueError(f"Control point delta exceeds int16 mm range: {np.abs(deltas).max()}")
        ctrl_buf.extend(struct.pack("<ii", x0, y0))
        ctrl_buf.extend(deltas.astype("<i2").tobytes())

        spds = path_speeds(p, d, gaps)
        speed_buf.extend(np.clip(np.round(spds * 10.0), 1, 255).astype(np.uint8).tobytes())

        q = d[0]
        bbox = [round(float(q[:, 0].min()), 1), round(float(q[:, 1].min()), 1), round(float(q[:, 0].max()), 1), round(float(q[:, 1].max()), 1)]
        entry = dict(
            kind=p.kind,
            turn=p.turn,
            then=p.then,
            weight=round(float(p.weight), 2),
            town=bool(p.leg >= 0 and legs[p.leg].town),
            length=round(float(d[4]), 2),
            n=len(p.control),
            box=bbox,
        )
        if p.bus:
            entry["bus"] = True
        if legacy_known is not None and not legacy_known.contains(LineString(q)):
            samples = max(2, min(len(q), int(math.ceil(d[4] / 8.0)) + 1))
            z_pts = q[np.linspace(0, len(q) - 1, samples).round().astype(int)]
            entry["z"] = [round(float(z), 2) for z in terrain(z_pts)]
        path_meta.append(entry)

    posts_dm = np.round(posts * 10.0)
    if np.abs(posts_dm).max() > 32760:
        raise ValueError("Post coordinate exceeds int16 decimetre range")
    posts_b64 = base64.b64encode(posts_dm.astype("<i2").tobytes()).decode("ascii")

    seen_buf = bytearray()
    for row in seen_adj:
        encode_varint(seen_buf, len(row))
        prev = 0
        for idx in row:
            encode_varint(seen_buf, idx - prev)
            prev = idx
    seen_b64 = base64.b64encode(seen_buf).decode("ascii")

    out = dict(
        version=2,
        paths=path_meta,
        control=base64.b64encode(ctrl_buf).decode("ascii"),
        speed=base64.b64encode(speed_buf).decode("ascii"),
        zones=[[i, round(float(a0), 1), round(float(a1), 1), j, round(float(b0), 1), round(float(b1), 1), how] for i, a0, a1, j, b0, b1, how in found_zones],
        posts=posts_b64,
        seen=seen_b64,
    )
    return out


# ---- Plotting

def draw_overview(out_path, surface, paths, data, found_zones, legs):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "out" / "mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from kit import polygons

    # 1. Whole-town overview + 12 zoomed inspection panels across both towns.
    fig, ax = plt.subplots(figsize=(20, 24))
    for p, (q, *_) in zip(paths, data):
        if p.kind == "road":
            c = "#1f77b4" if p.bus else "#e67e22" if legs[p.leg].narrow else "#2ca02c" if p.weight >= 4 else "#7f8c8d"
            lw = 1.4 if p.weight >= 6 else 1.0 if p.weight >= 4 else 0.55
            ax.plot(q[:, 0], q[:, 1], color=c, lw=lw, zorder=2)
    for i, a0, a1, j, b0, b1, how in found_zones:
        if paths[i].kind == paths[j].kind == "road":
            q = data[i][0][int(a0 * 2):int(a1 * 2) + 1]
            if len(q) > 1:
                ax.plot(q[:, 0], q[:, 1], color="red", lw=1.8, alpha=0.45, zorder=3)
    ax.set_aspect("equal")
    ax.set_title(f"Godalming & Farncombe traffic network: {len(paths)} paths ({sum(d[4] for d in data) / 1000:.1f} km), {len(found_zones)} zones\nBlue=bus-safe main, Green=tertiary, Grey=residential, Orange=narrow lane, Red=give-way zone")
    plt.tight_layout()
    overview = str(out_path).replace(".png", "_overview.png") if str(out_path).endswith(".png") else str(out_path) + "_overview.png"
    plt.savefig(overview, dpi=110)
    plt.close(fig)

    # 2. 12 detailed panels spread across both towns (roundabouts, mini-roundabouts, narrow country lanes, loop, Farncombe, Charterhouse, Ockford).
    narrow_legs = sorted([l for l in legs if l.narrow and l.passing], key=lambda l: LineString(l.points).length, reverse=True)
    extra_narrow = []
    for nl in narrow_legs[:2]:
        mid = nl.points[len(nl.points) // 2]
        extra_narrow.append((f"{nl.name or 'Narrow lane'} (passing)", float(mid[0]), float(mid[1]), 110))
    while len(extra_narrow) < 2:
        extra_narrow.append(("Binscombe / Charterhouse", 100, 1700, 120))
    windows = [
        ("Bridge Rd RB", 300, 188, 50),
        ("Chalk Rd RB", 400, 483, 55),
        ("Ockford Gyratory", -292, -135, 65),
        ("Portsmouth Rd RB", -696, -539, 60),
        ("Mini-RB Hurtmore", -563, 1431, 55),
        ("Mini-RB Catteshall", 576, -11, 55),
        ("Mini-RB Northbourne", 855, 2062, 60),
        ("Farncombe Stn", 490, 1210, 75),
        ("High St / Wharf", 195, -5, 65),
        ("Shackstead RB", -360, -802, 55),
        *extra_narrow,
    ]
    fig, axes = plt.subplots(3, 4, figsize=(32, 24))
    for ax, (title, x, y, h) in zip(axes.flat, windows):
        lanes, _, cars = surface.area((x - h, y - h, x + h, y + h), pad=10.0)
        for g in polygons(lanes):
            ax.fill(*np.array(g.exterior.coords).T, color=".86", zorder=0)
            for hole in g.interiors:
                ax.fill(*np.array(hole.coords).T, color="#cfc", zorder=0)
        for c in cars:
            ax.fill(*np.array(c.exterior.coords).T, color="k", zorder=3)
        for i, (p, (q, angle, *_)) in enumerate(zip(paths, data)):
            inside = (abs(q[:, 0] - x) < h) & (abs(q[:, 1] - y) < h)
            if inside.any():
                ax.plot(*q.T, lw=1.4 if p.kind == "road" else 0.75, c="C%d" % (i % 10), zorder=4)
                m = np.flatnonzero(inside)[inside.sum() // 2]
                ax.annotate("", q[m] + 2.2 * np.array([np.cos(angle[m]), np.sin(angle[m])]), q[m], arrowprops=dict(arrowstyle="->", lw=0.7), zorder=5)
        for i, a0, a1, j, b0, b1, how in found_zones:
            if paths[i].kind == paths[j].kind == "road":
                for k, lo, hi in ((i, a0, a1), (j, b0, b1)):
                    seg = data[k][0][int(lo * 2):int(hi * 2) + 1]
                    if len(seg) > 1 and ((abs(seg[:, 0] - x) < h) & (abs(seg[:, 1] - y) < h)).any():
                        ax.plot(*seg.T, lw=4, alpha=0.35, c="r", zorder=2)
        ax.set_title(title, fontsize=11)
        ax.set_xlim(x - h, x + h)
        ax.set_ylim(y - h, y + h)
        ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(out_path, dpi=80)
    plt.close(fig)
    print(f"Plots written: {out_path} and {overview}")


def main():
    t_start = time.perf_counter()
    use_cache = "--no-cache" not in sys.argv
    world, terrain, surface, legs, joints, paths, speed_gaps, report = build_network(use_cache=use_cache)
    found, data = compute_zones(paths, joints)

    if "--zones" in sys.argv:
        for i, a0, a1, j, b0, b1, how in found:
            if paths[i].kind == paths[j].kind == "road":
                print(f"{legs[paths[i].leg].name} {i} {a0:.0f}-{a1:.0f} of {data[i][4]:.0f}, {j} {b0:.0f}-{b1:.0f} {how}")
    if "--list" in sys.argv:
        for i, p in enumerate(paths):
            print(i, p.kind, legs[p.leg].name if p.leg >= 0 else joints[p.junction][0], p.turn, p.then, round(data[i][4]), "bus" if p.bus else "", "minor" if p.gives_way else "")

    n_roads = sum(1 for p in paths if p.kind == "road")
    n_turns = sum(1 for p in paths if p.kind == "turn")
    n_narrow = sum(1 for p in paths if p.kind == "road" and legs[p.leg].narrow)
    n_passing = sum(len(leg.passing) for leg in legs)
    road_km = sum(d[4] for p, d in zip(paths, data) if p.kind == "road") / 1000.0
    total_km = sum(d[4] for d in data) / 1000.0
    print(f"\n=== Traffic network summary ===")
    print(f"Legs: {len(legs)}, Junctions: {len(joints)}, Paths: {len(paths)} ({n_roads} roads, {n_turns} turns), Zones: {len(found)}")
    print(f"Length: {road_km:.1f} lane-km of roads ({total_km:.1f} lane-km incl. turns); narrow lane paths: {n_narrow}, passing places: {n_passing}")
    print(f"Omitted: {len(report['omitted_legs'])} legs, {len(report['omitted_turns'])} turns, {report['omitted_uturns']} dead-end U-turns (no turning head), {len(report['short_stubs'])} short stubs (<{MIN_LEG}m)")
    if report["omitted_legs"]:
        print("  Omitted legs:", report["omitted_legs"][:15])
    if report["omitted_turns"]:
        print("  Omitted turns (sample):", report["omitted_turns"][:15])
    print("  Pruned for connectivity:", {k: sum(v.values()) for k, v in report["pruned"].items()})
    print("  Excluded private/disconnected:", len(report["chosen"]["access_private"]), "private roads,", report["chosen"]["disconnected_segments"], "disconnected segments")

    if "--plot" in sys.argv:
        draw_overview(sys.argv[sys.argv.index("--plot") + 1], surface, paths, data, found, legs)

    posts, seen_adj = sight(world, terrain, data, use_cache=use_cache)
    out = pack_traffic_v2(paths, legs, data, speed_gaps, found, posts, seen_adj, surface, terrain)
    text = json.dumps(out, separators=(",", ":"))
    (ASSETS / "traffic.json").write_text(text)
    size_mb = len(text.encode()) / (1024 * 1024)
    print(f"Wrote public/assets/traffic.json: {size_mb:.2f} MB uncompressed (total {time.perf_counter() - t_start:.1f}s)")
    if size_mb > 4.0:
        raise SystemExit(f"traffic.json is {size_mb:.2f} MB, over the 4 MB limit")


if __name__ == "__main__":
    main()
