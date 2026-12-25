"""Every road a car may use, sorted out: how wide it is, who may drive on it, where its pavements are, and how much it matters."""
import random
import zlib
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import LineString, Polygon
from shapely.ops import linemerge

WIDTHS = {"primary": 6.8, "secondary": 6.6, "tertiary": 6.0, "unclassified": 5.4, "residential": 5.2, "service": 3.4, "living_street": 4.5, "primary_link": 5.4, "secondary_link": 5.4, "tertiary_link": 5.2}
RANK = {"primary": 5, "secondary": 5, "primary_link": 4, "secondary_link": 4, "tertiary": 4, "tertiary_link": 4, "unclassified": 3, "residential": 3, "living_street": 2, "service": 1}
STREETS = tuple(k for k in WIDTHS if k != "service")
PAVEMENT = 1.9
STEP = 12.0                   # Metres between the places along a road where its surroundings are looked at.
# Narrow country lanes, some of them sunk between banks, with room for two cars to pass only here and there.
LANES = {"Alldens Lane": 4.4, "Munstead Heath Road": 4.9, "Hambledon Road": 5.0, "Eashing Lane": 4.9, "Wood Farm Lane": 3.9, "Tuesley Lane": 5.0, "Halfway Lane": 3.8, "Summers Lane": 4.2, "North Munstead Lane": 4.0, "Sandy Lane": 4.0,
         "Stakes Corner Road": 4.8, "Furze Lane": 4.8, "Westbrook Road": 4.8, "Peperharow Road": 5.0, "Scizdons Climb": 4.4, "Quarry Hill": 4.4, "Priors Hatch Lane": 4.6, "Home Farm Road": 4.6, "Ashstead Lane": 4.6, "Holloway Hill": 5.2,
         "Moss Lane": 4.0, "Shadyhanger": 4.6, "Busbridge Lane": 5.0, "Mill Lane": 4.2, "Knoll Road": 5.0, "Hurtmore Chase": 4.6, "Off Upper Manor Road": 4.0, "Church Street": 4.2, "Mint Street": 4.4, "Pound Lane": 4.8}
PAVED_LANES = ("Holloway Hill", "Peperharow Road", "Busbridge Lane", "Church Street", "Mint Street", "Pound Lane", "Knoll Road")


def seeded(*things):
    """Random numbers that depend only on what they're for, such as an id or a position, and never on what was built before."""
    return random.Random(zlib.crc32(repr(things).encode()))


def road_width(road):
    kind, tags = road["tags"]["highway"], road["tags"]
    if "width" in road:
        return road["width"]
    if tags.get("service") == "parking_aisle":
        return 5.4
    width = LANES.get(tags.get("name"), WIDTHS[kind])
    return width * (.72 if tags.get("oneway") == "yes" and kind != "service" else 1)


def public(road):
    tags = road["tags"]
    return tags["highway"] in WIDTHS and tags.get("access") not in ("private", "no") and tags.get("service") != "driveway"


@dataclass
class Street:
    """A run of road with one name and one class, from end to end. Places along it are given in metres from its start."""
    id: int                   # The lowest OpenStreetMap id of its ways, which seeds everything random about it.
    line: LineString
    name: str
    kind: str                 # As OpenStreetMap's "highway".
    width: float
    oneway: bool
    # For each STEP: homes and shops alongside per 100 m, and whether there's a pavement on the left and the right.
    built: np.ndarray = field(default_factory=lambda: np.zeros(1))
    left: np.ndarray = field(default_factory=lambda: np.zeros(1, bool))
    right: np.ndarray = field(default_factory=lambda: np.zeros(1, bool))

    @property
    def rank(self):
        return RANK[self.kind]

    def at(self, values, s):
        return values[int(np.clip(s / STEP, 0, len(values) - 1))]

    def rng(self, *what):
        return seeded(self.id, *what)


def frame_at(line, s):
    p, q = np.array(line.interpolate(s - .5).coords[0]), np.array(line.interpolate(s + .5).coords[0])
    d = (q - p) / np.linalg.norm(q - p)
    return (p + q) / 2, d, np.array([-d[1], d[0]])


def runs_of(values, least):
    """Fill gaps and drop scraps shorter than `least` steps, so that a pavement doesn't come and go."""
    values = values.copy()
    for wanted in (True, False):
        start = 0
        for i in range(1, len(values) + 1):
            if i == len(values) or values[i] != values[start]:
                if values[start] != wanted and i - start < least and start > 0 and i < len(values):
                    values[start:i] = wanted
                start = i
    return values


def tagged_sides(tags):
    """What OpenStreetMap says of the pavements on the left and the right: True, False or None where it says nothing."""
    whole = tags.get("sidewalk") or tags.get("sidewalk:both")
    if whole in ("both", "left", "right", "no", "none", "yes"):
        return whole in ("both", "left", "yes"), whole in ("both", "right", "yes")
    return tuple({"yes": True, "separate": True, "no": False}.get(tags.get(f"sidewalk:{side}")) for side in ("left", "right"))


def streets(world, inside):
    """
    Every road in `inside` as a list of Street, longest ways joined up. A pavement follows homes: along main roads wherever
    there are any, and along lesser ones where there are enough of them. Lanes and drives have none.
    """
    homes = [Polygon(b["poly"]) for b in world["buildings"]]
    homes = STRtree([p.centroid for p in homes if p.area > 38])
    groups = {}
    for r in world["roads"]:
        if r["tags"]["highway"] in STREETS and public(r):
            groups.setdefault((r["tags"].get("name") or r["tags"].get("ref") or f"way {r['id']}", r["tags"]["highway"], r["tags"].get("oneway") == "yes", r["tags"].get("junction") == "roundabout"), []).append(r)
    out = []
    for (name, kind, oneway, _), ways in groups.items():
        by_line = [(LineString(r["pts"]), r) for r in ways]
        merged = linemerge([l for l, _ in by_line]) if len(by_line) > 1 else by_line[0][0]
        for line in getattr(merged, "geoms", [merged]):
            mine = [r for l, r in by_line if line.distance(l.interpolate(.5, normalized=True)) < .01]
            if not line.intersects(inside) or line.length < 1:
                continue
            forward = {np.sign(line.project(shapely.Point(r["pts"][1])) - line.project(shapely.Point(r["pts"][0]))) for r in mine if r["tags"].get("oneway") == "yes"}
            if forward == {-1.0}:
                line = line.reverse()
            street = Street(min(r["id"] for r in mine), line, "" if name.startswith("way ") else name, kind, float(np.median([road_width(r) for r in mine])), oneway)
            stops = np.arange(STEP / 2, max(line.length, STEP), STEP)
            points = shapely.line_interpolate_point(line, np.minimum(stops, line.length))
            street.built = np.array([len(homes.query(p, predicate="dwithin", distance=33)) / .66 for p in points])
            left, right = sides(street, mine, line, points, homes)
            street.left, street.right = left, right
            out.append(street)
    return sorted(out, key=lambda s: s.id)


def sides(street, ways, line, points, homes):
    count = len(points)
    lane = street.name in LANES and street.name not in PAVED_LANES
    needed = 99 if lane else {5: 1.0, 4: 2.4}.get(street.rank, 3.2)
    found = []
    for side in (1, -1):
        strip = []
        for p, s in zip(points, np.arange(STEP / 2, max(line.length, STEP), STEP)):
            q, d, n = frame_at(line, float(np.clip(s, .6, max(line.length - .6, .6))))
            beside = len(homes.query(shapely.Point(q + n * side * 17), predicate="dwithin", distance=27)) / .54
            strip.append(beside >= needed or (street.rank >= 3 and street.at(street.built, s) >= needed * 2.2))
        found.append(runs_of(np.array(strip), 6))
    for r in ways:
        told = tagged_sides(r["tags"])
        path = LineString(r["pts"])
        same = line.project(shapely.Point(path.coords[-1])) > line.project(shapely.Point(path.coords[0]))
        on = shapely.distance(points, path) < .6
        for k, said in enumerate(told if same else told[::-1]):
            if said is not None:
                found[k][on] = said
    if street.oneway and count < 6:
        # Slip roads and the arms of roundabouts.
        found = [np.full(count, f.any()) for f in found]
    return found
