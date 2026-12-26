"""The ground between the pavement and the houses: who owns what, how each plot is fenced, and what's laid and grown in it."""
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from eras import FRONTS, era_of
from furniture import spin
from ground import polylines
from kit import Frame, polygons
from plants import bramble, hedge, shrub, tuft
from roads import along, left, unit
from streets import seeded

# Metres to the property line from the back of the pavement, and from the edge of the road where there's none.
BACK, VERGE = .22, .9
BRICKS = {"brick_old": (.95, .90, .86), "brick_red": (.92, .88, .86), "stone": (1.0, .96, .88), "render": (.90, .88, .82)}
COPING, TIMBER, IRON, PICKET = (.70, .67, .61), (.21, .145, .09), (.016, .017, .018), (.74, .73, .69)
SHRUBS = ("shrub", "shrub", "hedge", "hedge", "pink", "white", "red", "blue")


# Places the public walk into, which stand open to the pavement.
OPEN = {"amenity": ("cafe", "restaurant", "pub", "bar", "fast_food", "pharmacy", "post_office", "place_of_worship", "bank", "dentist", "doctors", "veterinary", "townhall", "library", "community_centre", "social_club"),
        "building": ("retail", "church", "chapel", "train_station", "shop")}


def welcomes(tags):
    return "shop" in tags or any(tags.get(k) in values for k, values in OPEN.items())


@dataclass
class Plot:
    path: LineString
    start: float
    end: float
    out: int                  # +1 if the house is to the left of the path.
    deep: float               # Metres from the property line to the house.
    home: Polygon
    grand: bool               # Flats and other big buildings.
    public: bool = False      # A shop, a church or the like.
    era: str = "interwar"     # When the street was built, as in eras.py.
    dug: tuple | None = None  # A parking space cut into the bank: (middle, half its width, depth, height), as for drives.
    steps: tuple | None = None    # A path with steps: (place along the plot, from and to, going in).
    gaps: list = field(default_factory=list)
    drive: tuple | None = None

    def at(self, s, out=0.0):
        p, d = along(self.path, s)
        return p + left(d) * self.out * out


@dataclass
class Edge:
    """A stretch of property line with no house behind it."""
    path: LineString
    start: float
    end: float
    out: int


def lines_of(layout):
    """The property lines along every street outside the town centre, cut at bridges, buildings and water."""
    line = unary_union([layout.walk.buffer(BACK, join_style="round"), layout.lanes.buffer(VERGE, join_style="round")]).boundary
    near = layout.everything.difference(layout.town.buffer(25)).buffer(24)
    keep = line.intersection(near).difference(unary_union([layout.solid.buffer(.35), layout.decks.buffer(1), layout.water.buffer(1), layout.ballast.buffer(1.5), layout.town.buffer(26), layout.islands]))
    for path in polylines(shapely.line_merge(keep)):
        if path.length >= 2.5:
            yield path


def survey(world, layout):
    """Divide the frontage outside the town centre into plots, one for each house, and the stretches with none."""
    homes = [Polygon(b["poly"]) for b in world["buildings"]]
    big = {i for i, b in enumerate(world["buildings"]) if b["tags"].get("amenity") or b["tags"].get("building") in ("apartments", "commercial", "industrial", "office", "hospital", "school")}
    tree = shapely.STRtree(homes)
    public = {i for i, b in enumerate(world["buildings"]) if welcomes(b["tags"])} | {int(i) for p in world["points"] if welcomes(p["tags"]) for i in tree.query(Point(p["p"]), predicate="dwithin", distance=1)}
    plots, empty, forecourts = [], [], []
    passing = shapely.STRtree([s.line for s in layout.streets])
    for path in lines_of(layout):
        p, d = along(path, path.length / 2)
        close = shapely.clip_by_rect(layout.lanes, *Point(p).buffer(12).bounds)
        out = -1 if close.distance(Point(p + left(d) * .5)) < close.distance(Point(p - left(d) * .5)) else 1
        found = []
        for i in tree.query(path.buffer(17), predicate="intersects"):
            g = homes[i]
            gap = g.distance(path)
            if g.area < 34 or gap > 16:
                continue
            here, there = shapely.ops.nearest_points(path, g)
            # Stop short of the wall, because the nearest corner is often one shared with next door.
            sight = LineString([here, shapely.line_interpolate_point(LineString([here, there]), max(gap - .5, 0))])
            if gap > .6 and any(homes[j].area > 15 for j in tree.query(sight, predicate="intersects") if j != i):
                continue
            corners = shapely.points(shapely.get_coordinates(shapely.segmentize(g.exterior, 1.5)))
            s = shapely.line_locate_point(path, corners[shapely.distance(corners, path) < gap + 5])
            if max(s) - min(s) > 1.5:
                found.append((float(min(s)), float(max(s)), gap, int(i)))
                if i in public and gap < 9:
                    edge = [(p + left(d) * out * r) for r, stops in ((-.4, np.arange(min(s), max(s) + 1, 1)), (gap + 1.5, np.arange(max(s) + 1, min(s), -1))) for p, d in (along(path, min(k, max(s))) for k in stops)]
                    forecourts.append(Polygon(edge).buffer(0).union(LineString(edge).buffer(.4)))
        found.sort()
        cursor = 0.0
        for k, (a, b, gap, i) in enumerate(found):
            following = found[k + 1][0] if k + 1 < len(found) else path.length + 9
            start = max(cursor, a - 3.2) if a - cursor > 6.4 else cursor
            stop = min(path.length, b + 3.2 if following - b > 6.4 else (b + following) / 2)
            if stop - start < 2.4:
                continue
            if start - cursor > 3:
                empty.append(Edge(path, cursor, start, out))
            count = 1 if i in big or i in public or homes[i].area > 260 else max(1, round((stop - start) / 7.5)) if homes[i].area > 110 or stop - start > 15 else 1
            for n in range(count):
                x0, x1 = (start + (stop - start) * (n + e) / count for e in (0, 1))
                street = layout.streets[passing.nearest(path.interpolate((x0 + x1) / 2))]
                plots.append(Plot(path, x0, x1, out, gap, homes[i], i in big or homes[i].area > 260, i in public, era_of(street.name, street.kind)))
            cursor = stop
        if path.length - cursor > 3:
            empty.append(Edge(path, cursor, path.length, out))
    return plots, empty, forecourts


STEEPEST = .13                # The most that a drive rises or falls, in metres per metre.
SPACE = 5.4                   # How deep a parking space is.


def steepness(height, plot, s, half, deep):
    """How steep the ground is along a drive and across it, whichever is more."""
    ins = np.arange(0, deep + .1, 1.0)
    left_, right_ = (height([plot.at(s + e, i) for i in ins]) for e in (-half, half))
    middle = (left_ + right_) / 2
    along_ = np.abs(middle[2:] - middle[:-2]).max(initial=0) / 2 if len(ins) > 2 else 0
    return max(float(along_), float(np.abs(left_ - right_).max()) / (2 * half))


def plan(world, layout, doors, height):
    """
    Decide where drives, gates and the paths to people's front doors go, and drop the kerbs. Has to come before the ground is laid.
    Returns the plots, the stretches with none, and the spaces to be dug into banks as (shape, height).
    """
    cuts = []
    plots, empty, forecourts = survey(world, layout)
    entrances, walls = shapely.STRtree([Point(d) for d in doors]), shapely.STRtree(polygons(layout.solid))
    lanes, kerbs = shapely.STRtree([layout.lanes.boundary] if layout.lanes.boundary.geom_type == "LineString" else list(layout.lanes.boundary.geoms)), layout.kerb_edges()
    paved = layout.walk.buffer(.05)
    shapely.prepare(paved)
    laid = [(court, "slabs" if court.area < 160 else "tarmac", 0.0) for court in polygons(unary_union(forecourts))]
    def cut(at, half):
        if paved.intersects(Point(at).buffer(BACK + .3)):
            layout.add_ramp(at, half, kerbs)
    for plot in plots:
        rng = seeded("plan", *np.round(plot.at((plot.start + plot.end) / 2), 1).tolist())
        wide = plot.end - plot.start
        def depth(s):
            """How far in from the property line you can go before reaching a wall."""
            here = Point(plot.at(s, .1))
            ray = LineString([here, plot.at(s, 15)])
            return min((here.distance(ray.intersection(walls.geometries[i])) for i in walls.query(ray, predicate="intersects")), default=15.0)
        # How far along the plot its front door is, and how far in.
        found = [(plot.path.project(p), p.distance(plot.path)) for p in entrances.geometries[entrances.query(plot.home, predicate="dwithin", distance=.4)]]
        door = min(((s, far) for s, far in found if plot.start + .6 < s < plot.end - .6 and far < plot.deep + 4), key=lambda f: f[1], default=None)
        if plot.public:
            continue
        if plot.grand:
            if wide > 9 and rng.random() < .6:
                plot.gaps.append((plot.start + wide / 2 - 1.6, plot.start + wide / 2 + 1.6))
            continue
        half, kind = 1.4, rng.choices(("tarmac", "blocks", "blocks grey", "gravel", "slabs"), (.28, .26, .14, .24, .08))[0]
        sides = [(min(depth(s + e) for e in (-1.1, 0, 1.1)), s) for s in (plot.start + 1.8, plot.end - 1.8)]
        room, s = max(sides)
        if wide > 6.6 and room > 5.2 and rng.random() < .78:
            pass
        elif plot.deep > 4.6 and wide > 4.8:
            # Not enough room beside the house, so the front garden has been given over to parking.
            half, s, room = min(wide / 2 - .7, rng.uniform(1.6, 2.6)), (plot.start + plot.end) / 2, plot.deep - .1
        else:
            half = 0
        if half and steepness(height, plot, s, half, min(room, max(plot.deep, 2) + 5)) > STEEPEST:
            # Too steep to drive up. If it's a bank above the road, there's a level space dug into it.
            inner, outer = float(height([plot.at(s, SPACE + .6)])[0]), float(height([plot.at(s, -.2)])[0])
            half = min(max(half, 1.6), wide / 2 - .5, 2.7)
            space = Polygon([plot.at(s - half - .4, .1), plot.at(s + half + .4, .1), plot.at(s + half + .4, SPACE + .4), plot.at(s - half - .4, SPACE + .4)])
            # Its walls mustn't reach into another road, such as an alley beside the plot.
            clear = space.is_valid and not len(lanes.query(space, predicate="intersects"))
            if clear and SPACE < room and .25 < inner - outer < 2.6 and half >= 1.5 and plot.start + half < s < plot.end - half:
                level = outer + .06
                plot.dug = s, half, SPACE, level
                cuts.append((Polygon([plot.at(s - half, -.2), plot.at(s + half, -.2), plot.at(s + half, SPACE), plot.at(s - half, SPACE)]), level))
                room = SPACE - .1
            else:
                half = 0
        if not half:
            s = door[0] if door else plot.start + wide * rng.choice((.3, .5, .7))
            plot.gaps.append((s - .5, s + .5))
            stop = min(depth(s), 7) + .1
            if stop > 1.5 and steepness(height, plot, s, .45, stop) > .16:
                plot.steps = s, 0.0, stop
            laid.append((Polygon([plot.at(s - .48, -.05), plot.at(s + .48, -.05), plot.at(s + .48, stop), plot.at(s - .48, stop)]).buffer(0), rng.choice(("slabs", "blocks", "tarmac", "slabs")), rng.uniform(0, 3)))
            continue
        # The kerb, or where the drive meets the edge of a road that has none.
        mouth = Point(plot.at(s))
        edge = lanes.geometries[lanes.nearest(mouth)]
        reach = edge.distance(mouth)
        if reach > 4:
            continue
        kerb = np.array(edge.interpolate(edge.project(mouth)).coords[0])
        plot.gaps.append((s - half - .1, s + half + .1))
        stop = (SPACE if plot.dug else min(room, max(plot.deep, 2) + 5)) + .1
        lip = -reach - .5 if not paved.intersects(mouth.buffer(BACK + .3)) else -.05
        shape = Polygon([plot.at(s - half, lip), plot.at(s + half, lip), plot.at(s + half, stop), plot.at(s - half, stop)]).buffer(0)
        plot.drive = (s, half, stop)
        laid.append((shape, kind, np.arctan2(*along(plot.path, s)[1][::-1])))
        cut(kerb, half)
        if not plot.dug and room > 6 and plot.deep > 1.4 and half < 1.5:
            # A path from the drive to the front door.
            t = door[0] if door else (plot.start + plot.end) / 2
            laid.append((Polygon([plot.at(s, plot.deep - 1.2), plot.at(t, plot.deep - 1.2), plot.at(t, plot.deep + .2), plot.at(s, plot.deep + .2)]).convex_hull.difference(shape), "slabs", 0.0))
    # Drives that overlap would flicker where they lie on each other, so the first one laid wins.
    tree = shapely.STRtree([shape for shape, *_ in laid])
    for i, (shape, kind, angle) in enumerate(laid):
        under = [laid[j][0] for j in tree.query(shape, predicate="intersects") if j < i]
        layout.drives.append((shape.difference(unary_union(under).buffer(.01)) if under else shape, kind, angle))
    for p in world["points"]:
        if p["tags"].get("highway") == "crossing" and layout.everything.distance(Point(p["p"])) < 4:
            q = np.array(p["p"])
            near = shapely.clip_by_rect(layout.lanes, *Point(q).buffer(9).bounds).boundary
            for a in np.arange(0, 2 * np.pi, np.pi / 8):
                # Walk outwards from the middle of the road to the kerbs on either side.
                line = LineString([q, q + 7 * np.array([np.cos(a), np.sin(a)])]).intersection(near)
                if not line.is_empty:
                    cut(np.array(min(getattr(line, "geoms", [line]), key=lambda g: g.distance(Point(q))).coords[0]), .8)
    return plots, empty, cuts


class Fence:
    """Builds boundaries along part of a property line."""

    def __init__(self, batch, layout, height):
        self.batch, self.height, self.rng, self.layout, self.walls = batch, height, None, layout, []

    def points(self, plot, a, b, step, inset=0.0):
        s = np.linspace(a, b, max(2, int(round((b - a) / step)) + 1))
        return np.array([plot.at(k, inset) for k in s])

    def ground(self, p):
        return self.height(np.atleast_2d(p))

    def runs(self, pts):
        """A frame for each straight piece, following the slope of the ground, looking towards the road or away from it: (frame, width)."""
        for p, q in zip(pts[:-1], pts[1:]):
            w = float(np.linalg.norm(q - p))
            za, zb = self.ground([p, q])
            for a, b, inside in ((p, q, False), (q, p, True)):
                f = Frame(self.batch, a, b - a, za if not inside else zb)
                f.u = np.array([*(b - a), zb - za if not inside else za - zb]) / w
                yield f, w, inside

    def wall(self, pts, tall, brick, piers):
        tint = tuple(c * self.rng.uniform(.88, 1.06) for c in BRICKS[brick])
        for f, w, _ in self.runs(pts):
            f.rect(brick, 0, w, -.35, tall, .11, tint), f.box("concrete", -.01, w + .01, tall, tall + .055, 0, .155, COPING, "ftb")
        for p, d in zip(pts[[0, -1]], (pts[1] - pts[0], pts[-1] - pts[-2])):
            self.pier(p, d, tall + (.22 if piers else .055), brick, tint, .19 if piers else .125)

    def pier(self, p, d, tall, brick, tint, r=.19):
        z = self.ground([p])[0]
        d = unit(d)
        for way in (d, left(d), -d, -left(d)):
            f = Frame(self.batch, p - way * r, way, z)
            f.rect(brick, 0, 2 * r, -.35, tall, r, tint)
            if r > .15:
                f.box("concrete", -.04, 2 * r + .04, tall, tall + .06, r, r + .04, COPING, "fb"), f.quad("concrete", [(-.04, tall + .06, r + .04), (2 * r + .04, tall + .06, r + .04), (r, tall + .15, 0), (r, tall + .15, 0)], COPING)

    def rails(self, pts, tall, kind):
        """Pickets, iron railings on a low wall, close boards, or a post and rail fence."""
        # Where there are fewer uprights, each is wider, so that as much shows through.
        rng, wide = self.rng, 1 if self.batch.fine else 1.45
        if kind == "railings":
            self.wall(pts, .42, rng.choice(("brick_old", "brick_red", "stone")), True)
        for f, w, inside in self.runs(pts):
            if kind == "pickets":
                for v in (.28, tall - .26):
                    f.box("plain", 0, w, v, v + .07, 0, .02, PICKET, "ftb")
                if not inside:
                    for u in np.arange(.08, w, .16 if self.batch.fine else .24):
                        f.rect("plain", u - .043 * wide, u + .043 * wide, .06, tall, .035, PICKET), f.quad("plain", [(u - .043 * wide, tall, .035), (u + .043 * wide, tall, .035), (u, tall + .05, .035), (u, tall + .05, .035)], PICKET)
            elif kind == "railings" and not inside:
                f.box("metal", 0, w, 1.18, 1.21, -.012, .012, IRON, "ftb")
                for u in np.arange(.06, w, .125 if self.batch.fine else .2):
                    f.rect("metal", u - .009 * wide, u + .009 * wide, .47, 1.32, .012, IRON)
            elif kind == "boards":
                n = max(1, round(w / (.22 if self.batch.fine else .45))) if not inside else 1
                for i in range(n):
                    k = rng.uniform(.75, 1.15)
                    f.rect("wood", w * i / n, w * (i + 1) / n, .05, tall, .02 + (i % 2) * .014, tuple(c * k for c in TIMBER))
                if not inside:
                    f.box("wood", 0, w, tall, tall + .035, -.05, .05, TIMBER, "ftb"), f.rect("concrete", 0, w, -.1, .09, .04, COPING)
            elif kind == "post and rail":
                for v in (.42, .92):
                    f.box("wood", 0, w, v, v + .10, 0, .03, (.24, .19, .13), "f" if inside else "ft")
        if kind in ("post and rail", "boards", "pickets"):
            r, h, tint = {"post and rail": (.06, 1.16, (.23, .18, .125)), "boards": (.055, tall + .05, (.42, .40, .36)), "pickets": (.05, tall + .06, PICKET)}[kind]
            for p in pts:
                spin(self.batch, "wood" if kind != "pickets" else "plain", p, self.ground([p])[0], [(r, -.1), (r, h), (0, h + .04)], tint, 6)

    def hedge(self, plot, a, b, tall):
        pts = self.points(plot, a, b, 1.1, .30)
        hedge(self.batch, pts, self.ground(pts), tall, self.rng, self.rng.uniform(.28, .40), "hedge" if self.rng.random() < .75 else "shrub", self.rng.uniform(.8, 1.05))
        self.walls.append(LineString(pts))

    def build(self, plot, a, b, kind, brick):
        if b - a < .7:
            return
        rng = self.rng
        if "hedge" in kind and b - a < 3:
            kind = "wall"
        up = rise(self.height, plot, a, b)
        if up > .45:
            # The garden is held back by a wall of the local stone, or of brick, with whatever grows there on top of it.
            pts = self.points(plot, a, b, 2.2)
            tall = min(up + .25, 2.0)
            self.wall(pts, tall, "stone" if brick == "stone" or rng.random() < .65 else brick, False)
            self.walls.append(LineString(pts))
            if "hedge" in kind and b - a > 3:
                tops = self.points(plot, a + .3, b - .3, 1.1, .75)
                hedge(self.batch, tops, self.ground(tops) - .1, rng.uniform(.9, 1.5), rng, .30)
            return
        if kind == "stone wall":
            pts = self.points(plot, a, b, 2.2)
            self.wall(pts, rng.uniform(.7, 1.3), "stone", rng.random() < .3)
            self.walls.append(LineString(pts))
            return
        if kind == "hedge":
            self.hedge(plot, a, b, rng.uniform(1.0, 1.75))
            return
        if kind == "wall and hedge":
            pts = self.points(plot, a, b, 2.6)
            self.wall(pts, .5, brick, True)
            tops = self.points(plot, a + .3, b - .3, 1.1, .42)
            hedge(self.batch, tops, self.ground(tops), rng.uniform(.95, 1.5), rng, .27, tone=.95)
        elif kind == "wall":
            pts = self.points(plot, a, b, 2.6)
            self.wall(pts, rng.uniform(.55, 1.0), brick, rng.random() < .8)
        else:
            pts = self.points(plot, a, b, 1.8 if kind != "post and rail" else 2.4)
            self.rails(pts, {"pickets": .95, "railings": 1.3, "boards": 1.8, "post and rail": 1.1}[kind], kind)
        self.walls.append(LineString(pts))


def gate(fence, plot, a, b, tall):
    """A garden gate, standing shut."""
    p, q = plot.at(a), plot.at(b)
    z, iron = fence.ground([(p + q) / 2])[0], fence.rng.random() < .55
    w = float(np.linalg.norm(q - p))
    tint = fence.rng.choice((IRON, (.03, .06, .04), PICKET, (.10, .06, .035)))
    for x, y in ((p, q), (q, p)):
        f = Frame(fence.batch, x, y - x, z)
        for v in (.12, tall - .1):
            f.box("paint", .06, w - .06, v, v + .05, 0, .02, tint, "ftb")
        for u in np.arange(.08, w - .05, .11 if iron else .10):
            f.rect("paint", u, u + (.018 if iron else .085), .1, tall, .012, tint)


KINDS = ("hedge", "wall", "wall and hedge", "pickets", "railings", "open", "stone wall")


def boundary(plot):
    """How a plot is fenced at the front: (kind, brick). Neighbours often match, as they were built together."""
    middle = plot.at((plot.start + plot.end) / 2)
    rng = seeded("fence", *np.round(middle, 1).tolist())
    if rng.random() < .5:
        # The same for everybody in this stretch of the street.
        rng = seeded("row", *np.round(middle / 45).tolist(), plot.deep > 2.6)
    weight = FRONTS[plot.era] if plot.deep > 2.6 else (.08, .42, .14, .05, .18, .05, .08)
    brick = {"victorian": "brick_red", "villa": "stone", "cottage": "stone"}.get(plot.era) if rng.random() < .4 else None
    return rng.choices(KINDS, weight)[0], brick or rng.choices(list(BRICKS), (.42, .22, .30, .06))[0]


def dug_out(fence, plot):
    """The walls that hold the bank back round a parking space."""
    s, half, deep, level = plot.dug
    rng, height = fence.rng, fence.height
    brick = "stone" if plot.era in ("victorian", "villa", "cottage") or rng.random() < .4 else rng.choice(("brick_red", "brick_old"))
    tint = tuple(c * rng.uniform(.88, 1.04) for c in BRICKS[brick])
    # Round the space from its front left corner, with the bank always on the right.
    corners = [(s - half - .1, .2), (s - half - .1, deep + .1), (s + half + .1, deep + .1), (s + half + .1, .2)]
    for (u0, i0), (u1, i1) in zip(corners[:-1], corners[1:]):
        n = max(1, round(np.hypot(u1 - u0, i1 - i0) / 1.8))
        ends = [np.array([u0 + (u1 - u0) * k / n, i0 + (i1 - i0) * k / n]) for k in range(n + 1)]
        side = np.array([i1 - i0, u0 - u1]) / np.hypot(u1 - u0, i1 - i0)
        # The bank behind, a little further off than the ground takes to climb back up to it.
        away = -side if (np.array([s, deep / 2]) - ends[0]) @ side > 0 else side
        pts = [plot.at(*e) for e in ends]
        tall = [float(np.clip(height([plot.at(*(e + away * 2.0))])[0] - level + .18, .30, 2.6)) for e in ends]
        for p, q, a, b in zip(pts[:-1], pts[1:], tall[:-1], tall[1:]):
            for x, y, hx, hy in ((p, q, a, b), (q, p, b, a)):
                f, w = Frame(fence.batch, x, y - x, level), float(np.linalg.norm(y - x))
                f.quad(brick, [(0, -.4, .11), (w, -.4, .11), (w, hy, .11), (0, hx, .11)], tint, [(0, -.4), (w, -.4), (w, hy), (0, hx)])
                f.quad("concrete", [(0, hx, .15), (w, hy, .15), (w, hy + .06, .15), (0, hx + .06, .15)], COPING), f.quad("concrete", [(0, hx + .06, .15), (w, hy + .06, .15), (w, hy + .06, 0), (0, hx + .06, 0)], COPING)
        fence.walls.append(LineString(pts))


def flight(batch, plot, height):
    """Steps up or down to the front door."""
    s, a, b = plot.steps
    ins = np.linspace(a, b, max(3, int((b - a) / .1)))
    z = height([plot.at(s, i) for i in ins])
    climb = 1 if z[-1] > z[0] else -1
    order = range(len(ins)) if climb > 0 else range(len(ins) - 1, -1, -1)
    into = unit(plot.at(s, 1.0) - plot.at(s, 0.0)) * climb
    start, base = None, None
    for k in order:
        if base is None or z[k] > base + .17:
            if start is not None:
                step(batch, plot.at(s, start), plot.at(s, ins[k]), into, base)
            start, base = ins[k], float(z[k]) + .02 if base is None else base + .17
    step(batch, plot.at(s, start), plot.at(s, ins[-1] if climb > 0 else ins[0]), into, base)


def step(batch, p, q, into, top):
    deep = float((q - p) @ into)
    if deep < .05:
        return
    f = Frame(batch, p + left(into) * .52, -left(into), top)
    f.rect("concrete", 0, 1.04, -.32, 0, 0, COPING), f.quad("concrete", [(0, 0, 0), (1.04, 0, 0), (1.04, 0, -deep), (0, 0, -deep)], COPING)
    for u, turn in ((0, False), (1.04, True)):
        quad = [(u, -.4, -deep), (u, -.4, 0), (u, 0, 0), (u, 0, -deep)]
        f.quad("concrete", quad[::-1] if turn else quad, COPING)


def rise(height, plot, a, b):
    """How much higher the garden is than the pavement, a little way in from the property line."""
    at = np.linspace(a, b, 4)
    return float(np.median(height([plot.at(s, 1.4) for s in at]) - height([plot.at(s, -.3) for s in at])))


def dress(batch, layout, height, plots, empty):
    """Build every boundary, gate, bed and bin. Returns lines that cars can't cross."""
    ground = height
    fence = Fence(batch, layout, ground)
    hard = unary_union([*(d[0] for d in layout.drives), layout.beds()[1]]).buffer(.12)
    shapely.prepare(hard)
    gardens = layout.gardens.difference(hard).buffer(-.12)
    shapely.prepare(gardens)
    here = lambda p: float(ground([p])[0])
    for plot in plots:
        if plot.public:
            continue
        batch.fine = layout.driven.distance(Point(plot.at(plot.start))) < 9
        rng = fence.rng = seeded("plot", *np.round(plot.at((plot.start + plot.end) / 2), 1).tolist())
        kind, brick = boundary(plot)
        if plot.deep > .9:
            cursor = plot.start + (.0 if rng.random() < .7 else .3)
            for a, b in [*sorted(plot.gaps), (plot.end, plot.end)]:
                if kind != "open":
                    fence.build(plot, cursor, min(a, plot.end), kind, brick)
                    if b - a < 1.3 and b < plot.end and rng.random() < .7 and kind != "hedge":
                        gate(fence, plot, a + .1, b - .1, rng.uniform(.85, 1.05))
                cursor = b
        if plot.deep > 2.2 and not plot.grand:
            # Between this garden and the next.
            low = rng.choices(("hedge", "boards", None), (.35, .3, .35))[0]
            stop = min(plot.deep - .2, 9)
            if low and plot.end < plot.path.length - 1 and gardens.contains(LineString([plot.at(plot.end, .6), plot.at(plot.end, stop)])):
                pts = np.array([plot.at(plot.end, k) for k in np.linspace(.6, stop, max(2, int(stop)))])
                if low == "hedge":
                    hedge(batch, pts, fence.ground(pts), rng.uniform(.9, 1.6), rng, .27)
                    fence.walls.append(LineString(pts))
                else:
                    side = pts[::2] if len(pts) > 3 else pts[[0, -1]]
                    fence.rails(side, 1.1, "boards"), fence.walls.append(LineString(side))
        if plot.dug:
            dug_out(fence, plot)
        if plot.steps:
            flight(batch, plot, height)
        planting(batch, plot, gardens, here, kind, rng)
        bins(fence, plot, layout, gardens, here, rng)
    batch.fine = False
    between(fence, plots, layout)
    batch.fine = True
    batch.fine = False
    verges(fence, layout, gardens, empty, here)
    batch.fine = True
    lawns(batch, layout, hard, here)
    undergrowth(batch, layout, hard, here)
    return fence.walls


def planting(batch, plot, gardens, here, kind, rng):
    """Shrubs under the windows and flowers along the front."""
    if plot.deep < 1.1:
        return
    for s in np.arange(plot.start + .5, plot.end - .4, .85):
        near_house = plot.at(s, max(.6, plot.deep - .55))
        if plot.deep < 14 and rng.random() < .5 and gardens.contains(Point(near_house).buffer(.3)):
            size = rng.uniform(.6, 1.15)
            shrub(batch, rng.choice(SHRUBS), near_house, here(near_house) - .05, size, size * rng.uniform(.7, 1.2), rng, (rng.uniform(.85, 1.1),) * 3)
        front = plot.at(s, .85 if "hedge" in kind else .42)
        if plot.deep > 2 and rng.random() < .42 and gardens.contains(Point(front).buffer(.25)):
            size = rng.uniform(.45, .85)
            shrub(batch, rng.choice(SHRUBS), front, here(front) - .05, size, size * rng.uniform(.7, 1.25), rng, (rng.uniform(.9, 1.1),) * 3, 6)
    if plot.deep > 5 and rng.random() < .5:
        at = plot.at(rng.uniform(plot.start + 1.2, max(plot.start + 1.3, plot.end - 1.2)), rng.uniform(1.8, plot.deep - 1.8))
        if gardens.contains(Point(at).buffer(.7)):
            size = rng.uniform(1.1, 1.9)
            shrub(batch, rng.choice(("shrub", "white", "pink", "hedge")), at, here(at) - .05, size, size * rng.uniform(.9, 1.4), rng)


def bins(fence, plot, layout, gardens, here, rng):
    """Wheelie bins, in ones and twos, against the house or just inside the gate."""
    if plot.grand or plot.deep < 1.6 or rng.random() > .42:
        return
    s = plot.start + rng.uniform(.8, max(.9, plot.end - plot.start - .8))
    lids = rng.sample([(.015, .016, .018), (.03, .07, .20), (.02, .10, .045), (.18, .05, .03)], rng.choice((1, 2, 2, 3)))
    for i, lid in enumerate(lids):
        at = plot.at(s + i * .66, max(.55, plot.deep - .5) if plot.deep < 6 else .6)
        if not gardens.contains(Point(at).buffer(.28)):
            continue
        d = along(plot.path, s)[1]
        towards = -left(d) * plot.out
        z, body = here(at), (.018, .019, .021)
        for way in (towards, left(towards), -towards, -left(towards)):
            f = Frame(fence.batch, at, (-way[1], way[0]), z)
            f.quad("paint", [(-.22, .06, .24), (.22, .06, .24), (.28, .98, .30), (-.28, .98, .30)], body), f.quad("paint", [(-.30, .98, .32), (.30, .98, .32), (.24, 1.07, .24), (-.24, 1.07, .24)], lid)
        f = Frame(fence.batch, at, (-towards[1], towards[0]), z)
        f.quad("paint", [(-.24, 1.07, .24), (.24, 1.07, .24), (.24, 1.07, -.24), (-.24, 1.07, -.24)], lid)


def between(fence, plots, layout):
    """Tall fences and gates that close the gaps between houses."""
    for one, two in zip(plots[:-1], plots[1:]):
        if one.path is not two.path or one.home is two.home or one.public or two.public or abs(one.end - two.start) > .1:
            continue
        rng = fence.rng = seeded("between", *np.round(one.at(one.end), 1).tolist())
        back = max(one.deep, two.deep) + rng.uniform(.6, 1.8)
        middle = one.at(one.end, back)
        if layout.solid.distance(Point(middle)) < .15 or not layout.gardens.contains(Point(middle)):
            continue
        d = along(one.path, one.end)[1]
        ends = []
        for sign, home in ((-1, one.home), (1, two.home)):
            hit = LineString([middle, middle + d * sign * 7]).intersection(layout.solid)
            if hit.is_empty:
                break
            ends.append(middle + d * sign * hit.distance(Point(middle)))
        if len(ends) == 2 and np.linalg.norm(ends[1] - ends[0]) > .6:
            line = LineString(ends)
            if line.intersects(layout.lanes):
                continue
            pts = np.array([line.interpolate(k, normalized=True).coords[0] for k in np.linspace(0, 1, max(2, int(round(line.length / 1.8)) + 1))])
            fence.rails(pts, 1.8, "boards"), fence.walls.append(line)


def verges(fence, layout, gardens, empty, here):
    """Hedges, fences and rough grass beside open land."""
    for edge in empty:
        path, a, b, out = edge.path, edge.start, edge.end, edge.out
        plot = Plot(path, a, b, out, 20.0, None, True)
        rng = fence.rng = seeded("verge", *np.round(plot.at((a + b) / 2), 1).tolist())
        wild = any(g.distance(Point(plot.at((a + b) / 2, 3))) < 2 for g in getattr(layout.greens, "geoms", [layout.greens]))
        s = a + .3
        # Fields have a gateway here and there, and long hedges a gap for one.
        gate_at = a + (b - a) * rng.uniform(.25, .75) if b - a > 34 and rng.random() < .75 else None
        while s < b - 1:
            if gate_at is not None and s >= gate_at:
                field_gate(fence, plot, s + .3, s + 4.2, rng)
                s, gate_at = s + 4.5, None
                continue
            length = rng.uniform(9, 26)
            if b - s - length < 5:
                length = b - s
            if gate_at is not None:
                length = min(length, max(gate_at - s, 1.2))
            kind = rng.choices(("post and rail", "hedge", "open", "boards"), (.5, .3, .2, 0) if wild else (.12, .62, .14, .12))[0]
            if kind == "hedge" and length < 3:
                kind = "open"
            if kind == "hedge":
                fence.hedge(plot, s, s + length, rng.uniform(1.3, 2.1) if not wild else rng.uniform(1.0, 1.5))
            elif kind != "open":
                fence.build(plot, s, s + length, kind, "stone" if rng.random() < .8 else "brick_old")
            # Rough growth at the foot of whatever's there.
            for k in np.arange(s, s + length, .6):
                at = plot.at(k, rng.uniform(.05, .55) if kind != "hedge" else -.08)
                sprite, tall = rng.choices((("grass", .32), ("daisies", .24), ("parsley", .85), ("grass", .5)), (.45, .2, .17 if wild else .06, .18))[0]
                if gardens.distance(Point(at)) < .3:
                    tuft(fence.batch, sprite, at, here(at), tall * 1.5 if sprite != "parsley" else .62, tall, rng, turn=np.arctan2(*along(path, k)[1][::-1]), cards=3 if sprite == "parsley" else 1)
            s += length + (rng.uniform(0, 1.5) if rng.random() < .3 else 0)
        if wild:
            for _ in range(int((b - a) * 5)):
                at = plot.at(rng.uniform(a, b), .5 + 13 * rng.random() ** 1.6)
                if gardens.contains(Point(at)):
                    sprite, tall = rng.choice((("grass", .30), ("daisies", .22), ("grass", .42), ("daisies", .26), ("grass", .36), ("daisies", .2), ("parsley", .55)))
                    tuft(fence.batch, sprite, at, here(at), tall * 1.7 if sprite != "parsley" else .55, tall, rng, cards=2)


# How far into a wood the undergrowth is drawn, from its edge or from a road through it, and square metres to each plant.
THICKET, ROOMY = 9.0, 5.0


def undergrowth(batch, layout, hard, here):
    """Brambles, ferns and saplings along the edges of woods, which is what stops you from seeing right through them."""
    if layout.woods.is_empty:
        return
    lit = unary_union([layout.woods.boundary.intersection(layout.everything.buffer(60)).buffer(THICKET), layout.lanes.intersection(layout.everything.buffer(5)).buffer(THICKET + 2)])
    zone = layout.woods.intersection(lit).difference(unary_union([layout.lanes.buffer(1.7), layout.walk.buffer(.6), layout.solid.buffer(1), layout.water, layout.ballast.buffer(2.6), hard]))
    shapely.prepare(zone)
    x0, y0, x1, y1 = zone.bounds if not zone.is_empty else (0, 0, 0, 0)
    step = ROOMY ** .5
    for i in range(int(x0 // step), int(x1 // step) + 1):
        for j in range(int(y0 // step), int(y1 // step) + 1):
            rng = seeded("wood", i, j)
            at = np.array([(i + rng.random()) * step, (j + rng.random()) * step])
            if not batch.near(at, 2) or not zone.contains(Point(at)):
                continue
            kind = rng.random()
            if kind < .52:
                size = rng.uniform(1.0, 2.3)
                bramble(batch, at, here(at) - .1, size, size * rng.uniform(.6, 1.0), rng)
            elif kind < .70:
                # A sapling, with leaves all the way down.
                tall = rng.uniform(2.2, 4.2)
                bramble(batch, at, here(at) - .1, tall * .5, tall, rng)
            else:
                tuft(batch, rng.choice(("parsley", "grass", "parsley")), at, here(at), rng.uniform(.7, 1.1), rng.uniform(.5, .9), rng, (.50, .58, .40), cards=2)


def field_gate(fence, plot, a, b, rng):
    """A five-barred gate between two posts, of galvanised tube or of oak, with the ground in front of it churned up."""
    p, q = plot.at(a), plot.at(b)
    z, w = fence.ground([p, q]), float(np.linalg.norm(q - p))
    steel = rng.random() < .55
    material, tint = ("metal", (.46, .48, .49)) if steel else ("wood", (.27, .22, .155))
    for at, foot in ((p, z[0]), (q, z[1])):
        spin(fence.batch, "wood", at, float(foot), [(.10, -.2), (.10, 1.35), (0, 1.40)], (.20, .155, .105), 7)
    for x, y, lo, hi in ((p, q, z[0], z[1]), (q, p, z[1], z[0])):
        f = Frame(fence.batch, x, y - x, float(lo))
        f.u = np.array([*(y - x), hi - lo]) / w
        for v in (.18, .36, .56, .80, 1.10):
            f.rect(material, .12, w - .12, v, v + (.045 if steel else .085), .03, tint)
        for u in (.14, w / 2, w - .2):
            f.rect(material, u, u + .07, .16, 1.16, .04, tint)
        f.quad(material, [(.2, .18, .035), (.32, .18, .035), (w - .2, 1.12, .035), (w - .32, 1.12, .035)], tint)
    fence.walls.append(LineString([p, q]))


def lawns(batch, layout, hard, here):
    """Longer grass that the mower misses, where lawns meet pavements, walls and drives near the road."""
    edge = layout.gardens.boundary.intersection(layout.driven.buffer(15)).difference(unary_union([layout.town.buffer(26), layout.region.boundary.buffer(.1)]))
    for path in polylines(edge):
        for s in np.arange(.2, path.length, .75):
            p, d = along(path, s)
            rng = seeded("lawn", *np.round(p, 1).tolist())
            if rng.random() < .75 and not hard.contains(Point(p)):
                tall = rng.uniform(.08, .17)
                tuft(batch, "grass" if rng.random() < .85 else "daisies", p, here(p) + .02, .66, tall, rng, turn=np.arctan2(d[1], d[0]))


def riverside(batch, layout, height):
    """Reeds, flags and long grass along the water, near where roads cross it."""
    zone = layout.decks.buffer(75)
    for shape in height.waters:
        edge = shape.boundary.intersection(zone).difference(unary_union([layout.decks.buffer(1.5), layout.solid.buffer(1), layout.region.boundary.buffer(.1)]))
        for path in polylines(edge):
            for s in np.arange(0, path.length, .38):
                p, d = along(path, s)
                rng = seeded("reeds", *np.round(p, 1).tolist())
                thick = np.sin(p[0] * .37 + p[1] * .23) + np.sin(p[0] * .11 - p[1] * .31) + rng.gauss(0, .5)
                out = left(d) * (-1 if shape.contains(Point(p + left(d) * .3)) else 1)
                turn, level = np.arctan2(d[1], d[0]), float(height.water([p])[0])
                if thick > 0:
                    at = p - out * rng.uniform(-.1, .9)
                    sprite, tall = ("reeds", rng.uniform(1.1, 1.8)) if rng.random() < .7 else ("iris", rng.uniform(.6, .9))
                    tuft(batch, sprite, at, level - .12, .95 if sprite == "reeds" else .8, tall, rng, (.95, .95, .95), turn=turn)
                at = p + out * rng.uniform(.1, 2.2)
                sprite, tall = rng.choice((("grass", .5), ("grass", .7), ("parsley", 1.0), ("daisies", .35)))
                tuft(batch, sprite, at, max(float(height([at])[0]), level - .05), tall * 1.5 if sprite != "parsley" else .7, tall, rng, turn=turn + rng.gauss(0, .4))
