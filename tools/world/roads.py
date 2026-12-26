"""What's on the road itself: who gives way to whom, painted markings, and the wear, patches, covers and gullies of the surface."""
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import linemerge, substring, unary_union

from ground import SETTS_FROM, polylines
from kit import flat_polygon
from sprites import DECAL, corners
from streets import RANK, WIDTHS, road_width, seeded

WHITE, YELLOW = (.60, .60, .57), (.62, .43, .06)


@dataclass
class GiveWay:
    """A line where one arm of a junction has to wait. `out` points back along the arm, away from the junction."""
    node: np.ndarray
    line: LineString
    out: np.ndarray
    at: np.ndarray            # Where the arm's centre meets the line.
    arm: LineString           # The arm, leading away from the junction.
    width: float
    road: dict
    major: dict
    roundabout: bool
    one_way: bool

    @property
    def painted(self):
        return self.road["tags"]["highway"] != "service"


def unit(v):
    return np.asarray(v, float) / max(float(np.linalg.norm(v)), 1e-9)


def left(v):
    return np.array([-v[1], v[0]])


def along(line, s, reach=.5):
    """A point on a line, and its direction there."""
    s = float(np.clip(s, 0, line.length))
    p, q = (np.array(line.interpolate(np.clip(s + e, 0, line.length)).coords[0]) for e in (-reach, reach))
    return np.array(line.interpolate(s).coords[0]), unit(q - p)


def arms_by_node(world, layout):
    """Every way to leave each point on the roads: {point: [(road, 1 if along its direction or -1, line leading away)]}."""
    meets = {}
    for r in world["roads"]:
        if r["tags"]["highway"] not in WIDTHS or not LineString(r["pts"]).intersects(layout.region):
            continue
        for i, p in enumerate(r["pts"]):
            for sign in (1, -1):
                path = r["pts"][i:] if sign > 0 else r["pts"][i::-1]
                if len(path) > 1:
                    meets.setdefault(tuple(p), []).append((r, sign, LineString(path)))
    return meets


@dataclass
class Stop:
    """A line where traffic heading `forward` waits at a red light."""
    at: np.ndarray
    forward: np.ndarray
    line: LineString


def stops(world, layout):
    """Stop lines at the traffic lights, and at light-controlled crossings on the driven roads."""
    meets, found = arms_by_node(world, layout), []
    def add(at, forward, road):
        side, half = left(forward), road_width(road) / 2 + .8
        line = LineString([at - side * (half if road["tags"].get("oneway") == "yes" else -.05), at + side * half]).intersection(layout.lanes)
        if line.geom_type == "LineString" and line.length > 1.5 and all(np.hypot(*(at - s.at)) > 14 or s.forward @ forward < .5 for s in found):
            found.append(Stop(at, forward, line))
    for p in world["points"]:
        if p["tags"].get("highway") != "traffic_signals" or not layout.region.contains(Point(p["p"])):
            continue
        node = np.array(p["p"])
        for road, sign, path in meets.get(tuple(p["p"]), ()):
            one_way = road["tags"].get("oneway") == "yes"
            if p["tags"].get("traffic_signals:direction") == "forward":
                if sign > 0:
                    add(node, along(path, 0)[1], road)
            elif not (one_way and sign > 0) and path.length > 11:
                at, out = along(path, 10)
                add(at, -out, road)
    for at, d, chord in signal_crossings(world, layout):
        road = min((r for r in world["roads"] if r["tags"]["highway"] in WIDTHS and RANK[r["tags"]["highway"]] > 1), key=lambda r: LineString(r["pts"]).distance(Point(at)))
        for sign in (1, -1) if road["tags"].get("oneway") != "yes" else (1,):
            add(at - d * sign * 3.0, d * sign, road)
    return found


def nearest_street(layout, at):
    """The street that passes a point."""
    return min(layout.streets, key=lambda s: s.line.distance(at))


def signal_crossings(world, layout):
    """Crossings with lights, as (middle, direction of the road, line from kerb to kerb)."""
    out = []
    for p in world["points"]:
        tags, at = p["tags"], Point(p["p"])
        if tags.get("highway") != "crossing" or not (tags.get("crossing") == "traffic_signals" or tags.get("crossing:signals") == "yes") or not layout.region.contains(at):
            continue
        line = nearest_street(layout, at).line
        if line.distance(at) > 1:
            continue
        middle, d = along(line, line.project(at), 2)
        chord = LineString([middle - left(d) * 12, middle + left(d) * 12]).intersection(layout.lanes)
        if chord.length > 2:
            out.append((middle, d, min(polylines(chord), key=lambda g: g.distance(Point(middle)))))
    return out


def junctions(world, layout):
    """Every place near the driven roads where one road gives way to another."""
    found = []
    lights = [np.array(p["p"]) for p in world["points"] if p["tags"].get("highway") == "traffic_signals"]
    for node, arms in arms_by_node(world, layout).items():
        node = np.array(node)
        gaps = [*sorted(np.hypot(*(node - p)) for p in lights), 999, 999]
        if len(arms) < 3 or gaps[0] < 3 or gaps[1] < 48 or not layout.region.contains(Point(node)):
            continue
        way = [unit(np.array(path.interpolate(min(7, path.length)).coords[0]) - node) for _, _, path in arms]
        ring = [r["tags"].get("junction") == "roundabout" for r, *_ in arms]
        def claim(i, j):
            """How likely two arms are to be the road that carries straight on."""
            a, b = arms[i][0]["tags"], arms[j][0]["tags"]
            return 3 * (ring[i] and ring[j]) + min(RANK[a["highway"]], RANK[b["highway"]]) + 1.5 * (a.get("name") is not None and a.get("name") == b.get("name")) - 1.6 * float(way[i] @ way[j])
        i, j = max(((i, j) for i in range(len(arms)) for j in range(i)), key=lambda k: claim(*k))
        major = LineString([*arms[i][2].coords[::-1], *arms[j][2].coords[1:]])
        half = max(road_width(arms[i][0]), road_width(arms[j][0])) / 2
        for k, (r, sign, path) in enumerate(arms):
            one_way = r["tags"].get("oneway") == "yes"
            if k in (i, j) or (one_way and sign > 0) or ring[k]:
                continue
            # Where a road divides around an island, nobody gives way.
            if one_way and any(arms[m][0]["tags"].get("oneway") == "yes" and way[m] @ way[k] > .5 and not ring[m] for m in (i, j)):
                continue
            width = road_width(r)
            inward = LineString(path.coords[::-1])
            strip = path.buffer(width / 2 + 1.4, cap_style="flat") if one_way else inward.buffer(width / 2 + 1.4, single_sided=True)
            edge = major.buffer(half + .18, cap_style="flat").boundary.intersection(strip).intersection(layout.lanes)
            if not edge.is_empty and edge.geom_type != "LineString":
                merged = linemerge([g for g in getattr(edge, "geoms", [edge]) if g.geom_type == "LineString"]) if any(g.geom_type == "LineString" for g in edge.geoms) else edge
                edge = max((g for g in getattr(merged, "geoms", [merged]) if g.geom_type == "LineString"), key=lambda g: g.length, default=None)
            if edge is None or edge.is_empty or edge.geom_type != "LineString" or edge.length < 1.2:
                continue
            s = path.project(edge.interpolate(.5, normalized=True))
            at, out = along(path, s)
            found.append(GiveWay(node, edge, out, at, path, width, r, arms[i][0], ring[i] and ring[j], one_way))
    return found


class Paint:
    def __init__(self, batch, height, layout):
        self.batch, self.layout = batch, layout
        self.level = lambda p: height(p) + .006

    def bar(self, line, width, colour=WHITE, step=2.1):
        if line.length > .05:
            flat_polygon(self.batch, "marking", line.segmentize(step).buffer(width / 2, cap_style="flat"), self.level, colour)

    def dashes(self, line, mark, gap, width, colour=WHITE):
        count = max(1, round((line.length + gap) / (mark + gap)))
        for i in range(count):
            s = i * (mark + gap) * line.length / max(count * (mark + gap) - gap, .1)
            self.bar(substring(line, s, min(line.length, s + mark * line.length / max(count * (mark + gap) - gap, .1))), width, colour)

    def words(self, at, forward, rows, tall=1.6):
        """Lettering to be read by somebody driving `forward`, the first word nearest to them."""
        side = -left(forward)
        for r, word in enumerate(rows):
            wide, gap = .37, .17
            x0 = -(len(word) * (wide + gap) - gap) / 2
            for i, letter in enumerate(word):
                if letter == " ":
                    continue
                for stroke in LETTERS[letter]:
                    pts = [at + side * (x0 + i * (wide + gap) + u * wide) + forward * (r * (tall + .9) + v * tall) for u, v in stroke]
                    flat_polygon(self.batch, "marking", LineString(pts).buffer(.062, cap_style="flat", join_style="mitre").intersection(self.layout.lanes), self.level, WHITE)


LETTERS = {
    "S": [[(1, .85), (.75, 1), (.25, 1), (0, .85), (0, .62), (.25, .5), (.75, .5), (1, .38), (1, .15), (.75, 0), (.25, 0), (0, .15)]], "L": [[(0, 1), (0, 0), (1, 0)]],
    "O": [[(.3, 0), (0, .15), (0, .85), (.3, 1), (.7, 1), (1, .85), (1, .15), (.7, 0), (.3, 0)]], "W": [[(0, 1), (.22, 0), (.5, .7), (.78, 0), (1, 1)]],
    "K": [[(0, 0), (0, 1)], [(1, 1), (0, .45)], [(.3, .6), (1, 0)]], "E": [[(1, 1), (0, 1), (0, 0), (1, 0)], [(0, .52), (.8, .52)]], "P": [[(0, 0), (0, 1), (.75, 1), (1, .88), (1, .6), (.75, .48), (0, .48)]],
    "C": [[(1, .82), (.75, 1), (.25, 1), (0, .85), (0, .15), (.25, 0), (.75, 0), (1, .18)]], "A": [[(0, 0), (.5, 1), (1, 0)], [(.2, .36), (.8, .36)]],
    "R": [[(0, 0), (0, 1), (.75, 1), (1, .88), (1, .62), (.75, .5), (0, .5)], [(.5, .5), (1, 0)]], "B": [[(0, 0), (0, 1), (.7, 1), (.95, .88), (.95, .64), (.7, .52), (0, .52)], [(.7, .52), (1, .4), (1, .12), (.7, 0), (0, 0)]],
    "U": [[(0, 1), (0, .15), (.25, 0), (.75, 0), (1, .15), (1, 1)]], "T": [[(0, 1), (1, 1)], [(.5, 1), (.5, 0)]], "3": [[(0, .85), (.25, 1), (.75, 1), (1, .85), (1, .65), (.75, .52), (.4, .52)], [(.75, .52), (1, .38), (1, .15), (.75, 0), (.25, 0), (0, .15)]],
    "0": [[(.3, 0), (0, .15), (0, .85), (.3, 1), (.7, 1), (1, .85), (1, .15), (.7, 0), (.3, 0)]],
}


def lined(road):
    """Whether a road is important enough for a painted centre line."""
    tags = road["tags"]
    return tags.get("lane_markings") != "no" and tags.get("oneway") != "yes" and tags.get("junction") is None and road_width(road) >= 5 and (RANK[tags["highway"]] >= 4 or tags.get("lanes") == "2")


def spans(road, gives):
    """A road's centre line without its mouths at junctions where it gives way, and how far along it each junction is."""
    line = LineString(road["pts"])
    start, end = 0.0, line.length
    for g in gives:
        if g.road is road:
            s = line.project(Point(g.at))
            if s < line.length / 2:
                start = max(start, s + .5)
            else:
                end = min(end, s - .5)
    near = [line.project(Point(g.node)) for g in gives if g.painted and line.distance(Point(g.node)) < .5]
    return line, start, end, near


def markings(batch, world, layout, height, gives):
    """Give-way lines, centre lines that lengthen near junctions, crossings, words and yellow lines."""
    paint = Paint(batch, height, layout)
    crossings, waits = signal_crossings(world, layout), stops(world, layout)
    clear = unary_union([Point(at).buffer(19) for at, *_ in crossings] + [c.buffer(9) for c in level_crossings(layout)])
    region = layout.region
    for g in gives:
        if not g.painted:
            continue
        paint.dashes(g.line, .6, .3, .2)
        if not g.roundabout:
            paint.dashes(LineString([np.array(c) + g.out * .42 for c in g.line.coords]), .6, .3, .2)
        if RANK[g.major["tags"]["highway"]] >= 4 or g.roundabout:
            # The warning triangle points at the driver who has to stop.
            into = -g.out
            middle = g.at + g.out * 2.6 + (0 if g.one_way else 1) * left(into) * g.width / 4
            tip, base = middle + g.out * 3.75, [middle + left(into) * .62 * k for k in (1, -1)]
            ring = Polygon([tip, *base])
            flat_polygon(batch, "marking", ring.exterior.buffer(.10, join_style="mitre").intersection(ring.buffer(.02)).intersection(layout.lanes), paint.level, WHITE)
        if not g.one_way and not lined(g.road) and g.arm.length > 9:
            start = g.arm.project(Point(g.at)) + .6
            for i in range(3):
                paint.bar(substring(g.arm, start + i * 6, start + i * 6 + 4), .1)
    for road in world["roads"]:
        if road["tags"]["highway"] not in WIDTHS or not lined(road) or not LineString(road["pts"]).intersects(region):
            continue
        line, start, end, near = spans(road, gives)
        s = start + .4
        while s < end - 1:
            warn = any(abs(s + 2 - k) < 24 for k in near)
            mark = substring(line, s, min(end, s + (4 if warn else 2)))
            if mark.intersects(region) and not mark.intersects(clear):
                paint.bar(mark, .1)
            s += 6
    for wait in waits:
        paint.bar(wait.line, .2)
    for at, d, chord in crossings:
        rainbow = any(p["tags"].get("surface:colour") == "rainbow" and np.hypot(*(at - p["p"])) < 2 for p in world["points"])
        crossing(paint, layout, at, d, chord, waits, rainbow)
    corner_lines(paint, layout, gives)
    lettering(paint, layout)


RAINBOW = ((.52, .02, .03), (.62, .20, .02), (.62, .48, .03), (.03, .28, .07), (.02, .08, .40), (.20, .03, .28))


def crossing(paint, layout, at, d, chord, waits, rainbow):
    """Rows of studs from kerb to kerb, with zigzags on the way in and out."""
    for sign in (1, -1):
        paint.dashes(LineString([np.array(c) + d * sign * 1.5 for c in chord.coords]), .12, .32, .12)
    if rainbow:
        for i, colour in enumerate(RAINBOW):
            paint.bar(LineString([np.array(c) + d * (i - 2.5) * .42 for c in chord.coords]), .42, colour)
    line = nearest_street(layout, Point(at)).line
    s, half = line.project(Point(at)), chord.length / 2
    for sign in (1, -1):
        if any(3.5 < abs((w.at - at) @ d) < 30 and np.hypot(*(w.at - at)) < 30 for w in waits):
            continue
        for off in (half - .55, 0, -half + .55):
            pts = []
            for k in range(8):
                p, e = along(line, s + sign * (3.6 + k * 2), 1)
                pts.append(p + left(e) * (off + (.13 if k % 2 else -.13)))
            zigzag = LineString(pts)
            if layout.lanes.contains(zigzag):
                paint.bar(zigzag, .1)


def no_waiting(layout, gives):
    """Where the kerbs have double yellow lines outside the town: along the busiest roads near it, and round the corners of junctions with main roads."""
    central = layout.driven.buffer(40)
    bends = [Point(g.node).buffer(13) for g in gives if g.painted and RANK[g.major["tags"]["highway"]] >= (3 if central.contains(Point(g.node)) else 4)]
    busy = [layout.lines[n].buffer(9) for n in ("wey", "flambard", "link")]
    return unary_union([*bends, *busy]).intersection(layout.region).difference(layout.town.buffer(8)).difference(layout.islands.buffer(1))


def corner_lines(paint, layout, gives):
    """Double yellow lines."""
    zone = no_waiting(layout, gives)
    for inset in (.30, .48):
        edge = layout.lanes.buffer(-inset).boundary.intersection(zone)
        for g in polylines(shapely.line_merge(edge)):
            for s in np.arange(0, g.length, 12) if g.length > 3 else ():
                paint.bar(substring(g, s, min(g.length, s + 12)), .06, YELLOW, 3)


LEVEL_CROSSINGS = ("Bourne Road", "Farncombe Street", "Station Lane")


def level_crossings(layout):
    """Where rails cross a road at the same level."""
    decks = unary_union([layout.decks])
    out = []
    for name in LEVEL_CROSSINGS:
        for street in layout.streets:
            for rail in layout.rails if street.name == name else ():
                hit = rail.intersection(street.line)
                out += [p for p in getattr(hit, "geoms", [hit]) if p.geom_type == "Point" and not decks.intersects(p.buffer(1)) and layout.region.contains(p)]
    return out


def keep_clear(world, layout, gives):
    """Where nobody may park: on yellow lines, where turning traffic swings out by junctions, on the railway, by crossings with lights, and at stop lines."""
    return unary_union([no_waiting(layout, gives)] + [Point(g.node).buffer(24) for g in gives if g.painted] + [p.buffer(16) for p in level_crossings(layout)] + [Point(at).buffer(19) for at, *_ in signal_crossings(world, layout)] + [s.line.buffer(12) for s in stops(world, layout)])


def lettering(paint, layout):
    """SLOW before sharp bends and the railway, a 30 after the roundabouts, and room for the fire engines."""
    placed = []
    # The drives round the loop, and every main road that isn't on it.
    lines = layout.lines | {street.id: street.line for street in layout.streets if street.rank >= 4 and layout.driven.buffer(1).intersection(street.line).length < 20}
    def lane(name, s, sign):
        """The middle of the lane for somebody going one way along a road."""
        line = lines[name]
        p, d = along(line, s, 3)
        return p + left(d * sign) * (layout.lanes.boundary.distance(Point(p)) / 2 - .08), d * sign
    def put(name, s, sign, rows):
        line = lines[name]
        if 8 < s < line.length - 8 and layout.region.contains(line.interpolate(s)):
            at, forward = lane(name, s, sign)
            if layout.region.contains(Point(at)) and all(np.hypot(*(at - q)) > 24 for q in placed) and layout.lanes.contains(Point(at).buffer(1.0)) and road_at(layout, line, s):
                placed.append(at), paint.words(at, forward, rows)
    for name, line in lines.items():
        if name == "town":
            continue
        for s in np.arange(30, line.length - 30, 4):
            if not layout.region.contains(line.interpolate(s)):
                continue
            a, b = along(line, s - 9)[1], along(line, s + 9)[1]
            if abs(a[0] * b[1] - a[1] * b[0]) > .55:
                put(name, s - 38, 1, ["SLOW"]), put(name, s + 40, -1, ["SLOW"])
        for p in level_crossings(layout):
            if line.distance(p) < .5:
                put(name, line.project(p) - 42, 1, ["SLOW"]), put(name, line.project(p) + 30, -1, ["SLOW"])
    for name, s, sign in (("wey", 78, 1), ("wey", 300, -1), ("wey", 420, 1), ("nightingale", 830, -1)):
        if not layout.region.contains(lines[name].interpolate(s)):
            continue
        at, forward = lane(name, s, sign)
        ring = Point(0, 0).buffer(1.0)
        oval = Polygon([at - left(forward) * x * .72 + forward * (y * 1.6 + .8) for x, y in ring.exterior.coords])
        flat_polygon(paint.batch, "marking", oval.exterior.buffer(.07), paint.level, WHITE), paint.words(at, forward, ["30"], 1.5)
    for sign in (1, -1) if layout.region.contains(lines["wey"].interpolate(199)) else ():
        at, forward = lane("wey", 199 - sign * 2.2, sign)
        paint.words(at, forward, ["KEEP", "CLEAR"])


def road_at(layout, line, s):
    """Whether a stretch of road is clear of the railway and of block paving."""
    here = line.interpolate(s)
    return layout.town.distance(here) > 12 and all(p.distance(here) > 14 for p in level_crossings(layout))


class Wear:
    """Lays decals on the ground, bending each one to follow it."""

    def __init__(self, batch, height):
        self.batch, self.height = batch, height

    def lay(self, name, at, d, long, wide, strength=1.0, tint=(1, 1, 1), lift=.008, flip=False, up=0.0):
        nu, nv = max(1, int(np.ceil(long / 3.3))), max(1, int(np.ceil(wide / 1.6)))
        u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
        u, v = u.ravel(), v.ravel()
        p = np.asarray(at) + np.outer((u - .5) * long, d) + np.outer((v - .5) * wide, left(d))
        c = np.array(corners(DECAL, name, flip))
        uv = np.column_stack([c[0, 0] + (c[1, 0] - c[0, 0]) * u, c[0, 1] + (c[2, 1] - c[0, 1]) * v])
        i = (np.arange(nv)[:, None] * (nu + 1) + np.arange(nu)).ravel()
        t = np.concatenate([np.column_stack([i, i + 1, i + nu + 2]), np.column_stack([i, i + nu + 2, i + nu + 1])])
        self.batch.add("decal", np.column_stack([p, self.height(p) + lift + (up(p) if callable(up) else up)]), np.tile([0, 0, 1.], (len(p), 1)), uv, t, tint, strength)


def surface(batch, world, layout, height, gives):
    """Years of traffic, weather and utility companies."""
    wear = Wear(batch, height)
    paved = layout.lanes.difference(substring(layout.town, SETTS_FROM, layout.town.length).buffer(14, cap_style="flat")).buffer(-.05)
    shapely.prepare(paved)
    fits = lambda at, d, long, wide: paved.contains(Polygon([at + d * a * long / 2 + left(d) * b * wide / 2 for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))]))
    loop = layout.driven.buffer(3)
    shapely.prepare(loop)
    for road in world["roads"]:
        line = LineString(road["pts"])
        if road["tags"]["highway"] not in WIDTHS or RANK[road["tags"]["highway"]] < 3 or not line.intersects(layout.region):
            continue
        line, start, end, _ = spans(road, gives)
        width, busy = road_width(road), RANK[road["tags"]["highway"]] >= 4
        lanes = (0,) if road["tags"].get("oneway") == "yes" or width < 4.7 else (width / 4, -width / 4)
        # Quiet roads have fewer tracks, drawn in longer pieces.
        step = 3.2 if busy or loop.contains(line) else 6.4
        for i, s in enumerate(np.arange(start, end, step)):
            long = min(step, end - s)
            p, d = along(line, s + long / 2)
            if not batch.near(p):
                continue
            for lane in lanes:
                for wheel in (.76, -.76):
                    at = p + left(d) * (lane + wheel)
                    if paved.contains(Point(at)) and (step < 4 or fits(at, d, long, .9)):
                        wear.lay("track", at, d, long + .02, .95, .95 if busy else .62, flip=bool(i % 2))
        places = seeded("wear", road["id"])
        s = places.uniform(0, 14)
        while s < line.length:
            repair(wear, fits, line, s, width, seeded("repair", road["id"], round(s, 2)), batch)
            s += places.uniform(3.5, 13)
        for s in np.arange(places.uniform(8, 20), line.length, 31):
            p, d = along(line, s)
            rng = seeded("cover", road["id"], round(float(s), 2))
            at = p + left(d) * rng.choice((0, width / 4, -width / 4)) + left(d) * rng.uniform(-.2, .2)
            if batch.near(p) and fits(at, d, .8, .8):
                wear.lay("patch grey", at, d, 1.05, 1.05, .8), wear.lay(rng.choice(("cover round", "cover round", "cover square")), at, d, .66, .66, lift=.010)
    kerb_side(wear, layout, paved)
    tactiles(wear, world, layout)


def repair(wear, fits, line, s, width, rng, batch):
    """A patch, a trench or a crack."""
    p, d = along(line, s)
    if not batch.near(p):
        return
    at = p + left(d) * rng.uniform(-width / 2 + .7, width / 2 - .7)
    kind = rng.random()
    if kind < .34:
        long, wide = rng.uniform(1.2, 6), rng.uniform(.8, 1.9)
        if fits(at, d, long, wide):
            wear.lay(rng.choice(("patch dark", "patch dark", "patch grey")), at, d, long, wide, rng.uniform(.75, 1), flip=rng.random() < .5)
    elif kind < .46:
        # A trench dug across the road for a pipe, or along it for a cable.
        if rng.random() < .5:
            if fits(p, left(d), width * .9, .6):
                wear.lay("trench", p, left(d), width * .93, rng.uniform(.5, .75), .95)
        else:
            side = left(d) * (width / 2 - .75) * rng.choice((1, -1))
            for k in range(rng.randint(1, 3)):
                q, e = along(line, s + 6 * k + 3)
                if fits(q + side, e, 6.2, .6):
                    wear.lay("trench", q + side, e, 6.1, .6, .95)
    else:
        turn = d if rng.random() < .62 else unit(left(d) + d * rng.uniform(-.4, .4))
        long = rng.uniform(2.4, 6)
        if fits(at, turn, long * .9, .5):
            wear.lay(f"crack{rng.randrange(4)}", at, turn, long, long * .19, rng.uniform(.75, 1), flip=rng.random() < .5)


def kerb_side(wear, layout, paved):
    """Grit along the edges of the road, with gullies to drain them where there are kerbs, and stopcocks and cable covers in the pavement."""
    edge = layout.lanes.boundary.intersection(layout.everything.buffer(24)).difference(layout.region.boundary.buffer(.1))
    kerbed = layout.walk.buffer(.05)
    shapely.prepare(kerbed)
    for path in polylines(shapely.line_merge(edge)):
        if path.length < 4:
            continue
        rng = seeded("kerb", *np.round(path.interpolate(.5, normalized=True).coords[0], 1).tolist())
        inside = 1 if layout.lanes.contains(Point(along(path, path.length / 2)[0] + left(along(path, path.length / 2)[1]) * .3)) else -1
        next_gully = rng.uniform(4, 18)
        for i, s in enumerate(np.arange(0, path.length, 3.2)):
            long = min(3.2, path.length - s)
            p, d = along(path, s + long / 2)
            if not wear.batch.near(p):
                continue
            stone = kerbed.contains(Point(p))
            d, n = d * -inside, left(d) * inside
            if not stone and paved.contains(Point(p + n * .9)):
                worn_edge(wear, p, d, n, long, rng, layout)
            elif paved.contains(Point(p + n * .4)):
                wear.lay("grime", p + n * .36, d, long + .05, .72, rng.uniform(.55, 1), flip=bool(i % 2))
            if stone and s > next_gully:
                next_gully = s + rng.uniform(24, 36)
                if paved.contains(Point(p + n * .3)):
                    wear.lay("stain", p + n * .45, d, 1.9, 1.0, .8), wear.lay("grate", p + n * .27, d, .46, .44, lift=.012)
            if rng.random() < .14:
                q = p - n * rng.uniform(.45, 1.5)
                if layout.walk.contains(Point(q).buffer(.4)) and all(np.hypot(*(q - r[0])) > r[3] + 1.6 for r in layout.ramps):
                    kind, size = rng.choice((("cover square", .22), ("cover round", .18), ("cover square", .58), ("cover square", .62)))
                    wear.lay(kind, q, d, size * rng.choice((1, 1.4)), size, up=layout.pavement)


MUD, LEAVES = (.50, .37, .24), (.34, .27, .17)


def worn_edge(wear, p, d, n, long, rng, layout):
    """The edge of a road with no kerb: soil and leaves washed on to it, tarmac broken away in places, and mud by gateways."""
    shaded = layout.woods.distance(Point(p)) < 6
    wear.lay("grime", p + n * .30, d, long + .05, rng.uniform(.8, 1.5), rng.uniform(.7, 1), LEAVES if shaded else MUD, flip=rng.random() < .5)
    chance = rng.random()
    if chance < .10:
        wear.lay("patch dark", p + n * rng.uniform(.4, .7), d, rng.uniform(1.2, 3.0), rng.uniform(.5, .9), rng.uniform(.7, 1), lift=.010)
    elif chance < .20:
        wear.lay(f"crack{rng.randrange(4)}", p + n * rng.uniform(.3, .6), d, long, long * .19, .9)
    elif chance < .26 or shaded and chance < .40:
        wear.lay("stain", p + n * rng.uniform(.5, 1.3), d, rng.uniform(1.6, 3.2), rng.uniform(1.0, 1.8), rng.uniform(.6, 1), LEAVES if shaded else MUD, lift=.009)


def tactiles(wear, world, layout):
    """Blistered paving where people cross."""
    laid = set()
    for p in world["points"]:
        at = np.array(p["p"])
        if p["tags"].get("highway") != "crossing" or p["tags"].get("tactile_paving") != "yes" or not layout.region.contains(Point(at)):
            continue
        for i, (middle, d, n, half) in enumerate(layout.ramps):
            if np.hypot(*(middle - at)) < 7 and i not in laid:
                laid.add(i)
                wide = min(half, 1.6)
                wear.lay("tactile", middle + d * np.clip((at - middle) @ d, wide - half, half - wide) + n * .75, d, wide * 2, .8, lift=.012, up=layout.pavement)
