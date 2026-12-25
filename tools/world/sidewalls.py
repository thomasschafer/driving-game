"""
Life for the blank walls that drivers see: side windows, chimney breasts, pipes, meters, vents, damp, faded signs and ivy.

It works from the finished geometry, whichever module built it. Each wall is found by joining up the flat pieces of masonry
that make it. Rays then say which parts can be seen from the road and which are hidden behind a neighbour or already have
something on them, and only what's left is filled.
"""
import random

import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely import STRtree
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

import details
import houses
from ground import polylines
from kit import Frame, block_of, polygons
from landmarks import LANDMARKS
from mass import flank_window
from plants import leafy
from sprites import DECAL, corners

BRICKS = ("brick_old", "brick_red", "brick_dark")
WALLS = (*BRICKS, "stone", "render", "tiles", "metal")
NEAR, CELL, EYE = 62.0, .4, 2.0
# Landmarks whose other walls are left for this.
ONE_SIDED = {403694872, 403382370, 385030712, 952336130, 419752052, 1034175625, 401690802, 158722399, 258076739, 403943774}
# How much of a driver's view a wall must fill (in steradians, where it looks largest) to be worth the triangles.
LEAST_SEEN = .013
STONE, WHITE, CLAY = (.72, .68, .60), (.86, .85, .81), (.44, .19, .11)


class Tracer:
    """Rays against everything built so far."""

    def __init__(self, batch):
        from embreex import rtcore_scene
        from embreex.mesh_construction import TriangleMesh
        solid = [np.asarray(p)[t] for data in (batch.data, batch.around) for name, items in data.items() if name not in ("decal", "cutout", "sign", "marking", "hedge", "shopglass") for p, _, _, _, t in items]
        self.scene = rtcore_scene.EmbreeScene()
        self.mesh = TriangleMesh(self.scene, np.concatenate(solid).astype("f4"))

    def reach(self, origin, direction):
        """How far each ray gets, in units of its direction's length."""
        hit = self.scene.run(origin.astype("f4"), direction.astype("f4"), output=1)
        return np.where(hit["primID"] < 0, np.inf, hit["tfar"])


class Wall:
    """One flat stretch of masonry, with the places on it that are still free."""

    def __init__(self, batch, material, tint, shape, frame, height, things):
        self.material, self.tint, self.shape, self.f = material, tint, shape, frame
        self.u0, _, self.u1, self.top = shape.bounds
        self.ground = lambda u: float(height(frame.at(u, 0, .3)[None, :2])[0]) - frame.o[2]
        self.low = min(self.ground(self.u0), self.ground(self.u1))
        self.eaves = min(self.top_at(self.u0 + .15), self.top_at(self.u1 - .15))
        # Boxes (u0, v0, u1, v1) round whatever is on the wall already.
        self.things = things
        self.glazed = 0
        inside = shape.buffer(-.02)
        us, vs = np.arange(self.u0 + CELL / 2, self.u1, CELL), np.arange(max(shape.bounds[1], self.low) + CELL / 2, self.top, CELL)
        self.us, self.vs = us, vs
        gu, gv = np.meshgrid(us, vs)
        self.open = shapely.contains_xy(inside, gu, gv)

    def top_at(self, u):
        cut = self.shape.intersection(box(u - .01, -99, u + .01, 199))
        return cut.bounds[3] if not cut.is_empty else self.shape.bounds[3]

    def look(self, tracer, road):
        """Which cells can be seen, from which the wall's largest share of the view follows."""
        k, i = np.nonzero(self.open)
        if not len(k):
            return 0.0
        p = self.f.at(self.us[i], self.vs[k], .06)
        clear = tracer.reach(p, np.tile(self.f.w, (len(p), 1))) > 1.1
        middle = self.f.at((self.u0 + self.u1) / 2, (self.low + self.top) / 2)
        eyes = road[(np.linalg.norm(road - middle, axis=1) < NEAR) & ((road - middle) @ self.f.w > .5)]
        seen, share = np.zeros(len(p), bool), 0.0
        for eye in eyes[:: max(1, len(eyes) // 14)]:
            to = eye - p
            far = np.linalg.norm(to, axis=1)
            on = clear & (tracer.reach(p, to) > 1)
            seen |= on
            share = max(share, float((np.clip(to @ self.f.w, 0, None) / far ** 3 * on).sum() * CELL ** 2))
        self.open[k, i] = seen
        return share

    def free(self, u0, v0, u1, v1, margin=.12, hidden=.0):
        """Whether a box fits on the wall, clear of everything else. `hidden` is the share of it that needn't be in view."""
        if not self.shape.contains(box(u0, max(v0, self.shape.bounds[1] + .01), u1, v1)):
            return False
        if any(u0 - margin < b[2] and u1 + margin > b[0] and v0 - margin < b[3] and v1 + margin > b[1] for b in self.things):
            return False
        cells = self.open[np.ix_((self.vs > v0) & (self.vs < v1), (self.us > u0) & (self.us < u1))]
        return cells.size == 0 or cells.mean() >= 1 - hidden

    def take(self, u0, v0, u1, v1):
        self.things.append((u0, v0, u1, v1))

    def blank(self):
        """The largest square metres-wide gap that's visible and empty."""
        free = self.open.copy()
        for a, b, c, d in self.things:
            free[np.ix_((self.vs > b) & (self.vs < d), (self.us > a) & (self.us < c))] = False
        size = np.zeros((free.shape[0] + 1, free.shape[1] + 1), int)
        for k in range(free.shape[0]):
            for i in range(free.shape[1]):
                if free[k, i]:
                    size[k + 1, i + 1] = 1 + min(size[k, i], size[k + 1, i], size[k, i + 1])
        return size.max(initial=0) * CELL

    def decal(self, name, u0, v0, u1, v1, strength=1.0, tint=(1, 1, 1), out=.012, flip=False):
        p = self.f.at(np.array([u0, u1, u1, u0]), np.array([v0, v0, v1, v1]), out)
        self.f.batch.add("decal", p, [self.f.w] * 4, corners(DECAL, name, flip), [[0, 1, 2], [0, 2, 3]], tint, strength)


def flat_pieces(batch, driven):
    """Every upright flat piece of masonry near the road: (material, points, normal, triangles, tint)."""
    out = []
    for material in WALLS:
        for p, n, _, colour, t in batch.data.get(material, ()):
            if abs(n[0][2]) < .02 and np.abs(n - n[0]).max() < .01 and np.ptp(p[:, 2]) > .25:
                out.append((material, p, n[0].astype("f8"), t, tuple(colour[0, :3])))
    if not out:
        return out
    near = shapely.distance(shapely.points([p[:, :2].mean(0) for _, p, *_ in out]), driven) < NEAR
    return [piece for piece, on in zip(out, near) if on]


def joined(pieces):
    """Groups of pieces that lie in one plane and touch."""
    lines = np.array([shapely.LineString([p[np.argmin(along)][:2], p[np.argmax(along)][:2]]) for _, p, n, *_ in pieces for along in [p[:, :2] @ [-n[1], n[0]]]])
    normals = np.array([n for _, _, n, *_ in pieces])
    low, high = (np.array([f(p[:, 2]) for _, p, *_ in pieces]) for f in (np.min, np.max))
    middle = np.array([p.mean(0) for _, p, *_ in pieces])
    a, b = STRtree(lines).query(lines, predicate="dwithin", distance=.04)
    same = ((normals[a] * normals[b]).sum(1) > .9995) & (low[a] < high[b] + .04) & (low[b] < high[a] + .04) & (np.abs(((middle[a] - middle[b]) * normals[a]).sum(1)) < .035)
    count, label = connected_components(coo_matrix((np.ones(same.sum()), (a[same], b[same])), shape=(len(pieces),) * 2))
    order = np.argsort(label, kind="stable")
    return [[pieces[i] for i in group] for group in np.split(order, np.cumsum(np.bincount(label, minlength=count))[:-1])]


def fittings(batch):
    """Boxes round everything that could be fixed to a wall, with a search tree over them."""
    found = []
    for name, items in (*batch.data.items(), *batch.around.items()):
        if name in ("under", "around", "field", "grass", "asphalt", "asphalt_old", "marking", "water", "setts", "pavers", "paving", "hedge", "decal"):
            continue
        found += [(name, p) for p, *_ in items]
    lows, highs = np.array([p.min(0) for _, p in found]), np.array([p.max(0) for _, p in found])
    return found, STRtree(shapely.box(lows[:, 0], lows[:, 1], highs[:, 0], highs[:, 1]))


def survey(batch, height, driven, tracer, road):
    """The walls that show, most noticeable first, with how large each looks."""
    found, tree = fittings(batch)
    walls = []
    pieces = flat_pieces(batch, driven)
    for group in joined(pieces) if pieces else ():
        # Sheds are clad all the way round, however narrow the wall.
        shed = group[0][0] == "metal"
        least = 1.0 if shed else 7.0
        if sum(np.ptp(p[:, 2]) * np.ptp(p[:, :2] @ [-n[1], n[0]]) for _, p, n, *_ in group) < least:
            continue
        n = group[0][2]
        u = np.array([-n[1], n[0]])
        points = np.concatenate([p for _, p, *_ in group])
        start = points[np.argmin(points[:, :2] @ u)]
        ground = float(height(points[:, :2].mean(0)[None] + n[:2] * .3)[0])
        f = Frame(batch, start[:2], u, ground)
        flat = [Polygon(np.column_stack([(p[t] - f.o) @ f.u, p[t][:, 2] - ground])) for _, p, _, tri, _ in group for t in tri]
        whole = unary_union([s.buffer(.012, join_style="mitre") for s in flat if s.area > 1e-4])
        for shape in polygons(whole):
            u0, v0, u1, v1 = shape.bounds
            if shape.area < least or u1 - u0 < (.3 if shed else 2.2) or v1 < 2.4 or v0 > 3.2:
                continue
            things, glazed = [], 0
            a, b = f.at(u0, 0)[:2], f.at(u1, 0)[:2]
            for i in tree.query(shapely.LineString([a, b]).buffer(1.0)):
                name, p = found[i]
                q = p - f.o
                su, w = q @ f.u, q @ f.w
                # Only what's against the wall counts, and not overhead wires or roofs that pass through its plane.
                if w.max() < .004 or w.min() > .6 or w.min() < -.6 or w.max() > 1.4 or su.max() < u0 or su.min() > u1 or (name in WALLS and w.max() < .02):
                    continue
                things.append((su.min(), q[:, 2].min(), su.max(), q[:, 2].max()))
                glazed += name in ("glass", "shopglass")
            # Openings cut in the wall count as well.
            things += [(r[0], r[1], r[2], r[3]) for r in (Polygon(ring).bounds for ring in shape.interiors)]
            material, _, _, _, tint = max(group, key=lambda g: np.ptp(g[1][:, 2]) * np.ptp(g[1][:, :2] @ u))
            wall = Wall(batch, material, tint, shape, f, height, things)
            wall.glazed = glazed
            share = wall.look(tracer, road)
            if share > 0 if shed else share > LEAST_SEEN and wall.blank() >= 2.0:
                walls.append((share, wall))
    return sorted(walls, key=lambda w: -w[0])


def bricked_up(wall, u, v, rng, wide=.95, tall=1.45):
    """A window that was filled in long ago: newer bricks, a little recessed, under the old lintel and over the old sill."""
    f, k = wall.f, rng.uniform(.78, 1.12)
    material = rng.choice([m for m in BRICKS if m != wall.material])
    f.rect(material, u - wide / 2, u + wide / 2, v, v + tall, .010, (k, k * .92, k * .84))
    f.box("plain", u - wide / 2 - .06, u + wide / 2 + .06, v - .09, v, 0, .06, STONE, "ftb")
    f.box("plain", u - wide / 2 - .10, u + wide / 2 + .10, v + tall, v + tall + .16, 0, .025, STONE, "fb")
    for side in (-1, 1):
        edge = u + side * wide / 2
        f.rect("plain", edge - .012, edge + .012, v, v + tall, .013, (.16, .13, .11))


def small_window(wall, u, v, rng):
    """Frosted glass for a bathroom or the stairs."""
    f = wall.f
    f.rect("glass", u - .26, u + .26, v + .04, v + .86, .02, (1, 1, 1), [(0, 0), (1, 0), (1, 1), (0, 1)], details.glass_alpha(rng, "office"))
    for a, b, c, d in ((-.32, -.25, 0, .90), (.25, .32, 0, .90), (-.25, .25, .84, .90), (-.25, .25, 0, .06), (-.25, .25, .56, .60)):
        f.box("plain", u + a, u + b, v + c, v + d, 0, .045, WHITE, "flrtb")
    f.box("plain", u - .37, u + .37, v - .06, v, 0, .09, WHITE, "ftb")


def side_door(wall, u, rng):
    """A plain door to the stairs or the yard, with a light over it."""
    f, foot = wall.f, wall.ground(u)
    colour = rng.choice(((.10, .11, .12), (.02, .06, .04), (.16, .16, .15), (.03, .05, .10), (.20, .06, .04)))
    f.box("plain", u - .58, u + .58, foot - .2, foot + 2.20, 0, .03, WHITE, "flrt")
    f.rect("paint", u - .48, u + .48, foot + .04, foot + 2.10, .035, colour)
    for v in (.28, 1.15):
        f.box("paint", u - .34, u + .34, foot + v, foot + v + .70, .035, .045, tuple(c * .8 for c in colour), "ft")
    f.box("plain", u - .70, u + .70, foot + 2.24, foot + 2.42, 0, .03, STONE, "fb")
    f.box("concrete", u - .62, u + .62, foot - .2, foot + .05, 0, .30, (.62, .60, .55), "flrt")
    details.wall_light(f, u + .85, foot + 2.0, rng.choice(("modern", "lantern")))


def windows(wall, rng, sacred, trade, low=False):
    """
    Columns of side windows, some of them filled in, and perhaps a door below. Returns how many were placed. With `low`, every
    column has one on the ground floor.
    """
    wide, placed = wall.u1 - wall.u0, 0
    columns = 1 if wide < 7.5 else (2 if wide < 13 else round(wide / 5.2))
    off = rng.uniform(-.12, .12)
    if wall.glazed < 3 and not sacred and wide > 4.5 and rng.random() < (.5 if trade else .28):
        for u in (wall.u0 + wide * t for t in rng.sample((.2, .35, .5, .65, .8), 5)):
            if wall.free(u - .75, wall.ground(u) + .25, u + 1.05, wall.ground(u) + 2.5, .15, .5):
                side_door(wall, u, rng)
                wall.take(u - .75, wall.low, u + 1.05, wall.ground(u) + 2.5)
                placed += 1
                break
    for i in range(columns):
        u = wall.u0 + wide * ((i + .5) / columns + off / columns)
        habit = rng.random()
        for level in range(4):
            if level == 0 and not low and rng.random() < (.6 if trade else .4):
                continue
            # The nearest place that has room.
            spots = ((u + shift, wall.ground(u) + .95 + 2.75 * level + lift) for lift in (0, -.45) for shift in (0, .7, -.7, 1.4, -1.4, 2.1, -2.1))
            spot = next((s for s in spots if wall.free(s[0] - .62, s[1] - .15, s[0] + .62, s[1] + 1.6, .25, .3)), None)
            if spot is None:
                continue
            at, v = spot
            closed = sacred or habit > .72 or (trade and level == 0 and habit > .3)
            if closed and wall.material in BRICKS:
                bricked_up(wall, at, v, rng)
            elif habit < .22 or (trade and level == 0):
                small_window(wall, at, v + .45, rng)
            else:
                flank_window(wall.f, at, v, rng)
            wall.take(at - .62, v - .15, at + .62, v + 1.6)
            if not closed:
                wall.decal("runs", at - .62, v - rng.uniform(1.2, 1.9), at + .62, v - .08, .75)
            placed += 1
    return placed


def chimney_breast(wall, rng, crowded):
    """A flue built up the outside of a gable, narrowing at the shoulders. It carries its own stack unless the roof has one there."""
    peak = wall.u0 + (wall.u1 - wall.u0) / 2
    tops = [(wall.top_at(u), -abs(u - peak), u) for u in np.linspace(wall.u0 + 1.2, wall.u1 - 1.2, 15)] if wall.u1 - wall.u0 > 3.6 else []
    if not tops:
        return False
    top, _, u = max(tops)
    if top < wall.eaves + 1.0 or top < 6:
        return False
    half, foot, shoulder = .62, wall.ground(u), wall.eaves - .9
    if not wall.free(u - half, foot + .4, u + half, top - .5, .1, .25):
        return False
    f, deep = wall.f, .34
    tint = tuple(c * .96 for c in wall.tint)
    reach = top - .30
    f.box(wall.material, u - half, u + half, foot - .5, shoulder, 0, deep, tint, "flr")
    for side in (-1, 1):
        a, b = u + side * half, u + side * .40
        slope = [(a, shoulder, 0), (a, shoulder, deep), (b, shoulder + .42, deep), (b, shoulder + .42, 0)]
        f.quad("concrete", slope if side < 0 else slope[::-1], (.62, .58, .52))
    f.polygon(wall.material, [(u - half, shoulder), (u + half, shoulder), (u + .40, shoulder + .42), (u - .40, shoulder + .42)], deep, tint)
    end = reach if crowded else top + rng.uniform(.9, 1.3)
    f.box(wall.material, u - .40, u + .40, shoulder + .42, end, 0, deep, tint, "flrt")
    if not crowded:
        back = f.shifted(u + .40, 0, -.22)
        back.u, back.w = -f.u, -f.w
        back.rect(wall.material, 0, .80, reach - .6, end, 0, tint)
        f.box(wall.material, u - .40, u + .40, reach - .6, end, -.22, 0, tint, "lrt")
        f.box(wall.material, u - .47, u + .47, end - .16, end, -.29, deep + .07, tuple(c * .86 for c in tint), "flrtb")
        for shift in (-.18, .18):
            f.box("clay", u + shift - .09, u + shift + .09, end, end + .42, -.03, .15, (1.02, .78, .66), "flrt")
    wall.take(u - half - .05, foot, u + half + .05, 99)
    return True


def services(wall, rng, trade):
    """Pipes, meters, vents and boxes."""
    f, wide = wall.f, wall.u1 - wall.u0
    for end in rng.sample((wall.u0 + .22, wall.u1 - .22), 2):
        foot, top = wall.ground(end), wall.top_at(end)
        if top - foot > 2.6 and wall.free(end - .1, foot + .2, end + .1, top - .5, .04, .35):
            details.party_drainpipe(f, end, foot, top - .25, hopper=rng.random() < .35)
            wall.take(end - .12, foot, end + .12, top)
            break
    if wall.eaves > 5 and rng.random() < .5:
        # A waste pipe with a branch from the bathroom.
        u = wall.u0 + wide * rng.uniform(.25, .75)
        foot = wall.ground(u)
        if wall.free(u - .9, foot + .2, u + .1, foot + 5.0, .05, .35):
            f.box("metal", u - .05, u + .05, foot, min(wall.eaves + .3, wall.top_at(u) - .1), .03, .13, (.05, .05, .055) if rng.random() < .6 else (.42, .42, .42), "flr")
            f.box("metal", u - .75, u - .05, foot + 3.35, foot + 3.43, .03, .10, (.05, .05, .055), "ftb")
            wall.take(u - .8, foot + 3.2, u + .1, foot + 3.6), wall.take(u - .1, foot, u + .1, wall.eaves)
    u = rng.choice((wall.u0 + rng.uniform(.8, 1.6), wall.u1 - rng.uniform(.8, 1.6)))
    foot = wall.ground(u)
    if rng.random() < .34 and wall.free(u - .27, foot + .45, u + .27, foot + 1.15):
        f.box("plain", u - .22, u + .22, foot + .5, foot + 1.08, 0, .07, rng.choice((WHITE, (.60, .58, .53), (.20, .085, .05))), "flrt")
        f.rect("plain", u - .20, u + .20, foot + .785, foot + .795, .073, (.5, .5, .48))
        wall.take(u - .27, foot + .4, u + .27, foot + 1.15)
    for u in np.arange(wall.u0 + 1.1, wall.u1 - .6, 2.4):
        v = wall.ground(u) + .24
        if wall.free(u - .13, v - .04, u + .13, v + .10, .03):
            f.rect("plain", u - .11, u + .11, v, v + .075, .008, (.07, .035, .022))
    if rng.random() < .5:
        u, v = wall.u0 + wide * rng.uniform(.2, .8), rng.choice((2.15, 4.7))
        v += wall.ground(u)
        if wall.free(u - .2, v - .2, u + .2, v + .2):
            # A boiler flue or a fan's grille, with the stain it leaves.
            f.box("plain", u - .10, u + .10, v - .10, v + .10, 0, .10 if rng.random() < .5 else .03, WHITE, "flrtb")
            f.rect("plain", u - .06, u + .06, v - .06, v + .06, .104, (.10, .10, .10))
            wall.decal("runs", u - .2, v - 1.0, u + .2, v - .1, .6)
            wall.take(u - .2, v - .3, u + .2, v + .2)
    for chance, draw, v in ((.42, lambda u, v: details.burglar_alarm(f, u, v, rng), wall.low + (3.4 if trade else 4.9)), (.26, lambda u, v: details.satellite_dish(f, u, v), wall.low + 4.6)):
        u = rng.choice((wall.u0 + rng.uniform(.5, 1.1), wall.u1 - rng.uniform(.5, 1.1)))
        if rng.random() < chance and wall.free(u - .3, v - .25, u + .3, v + .35):
            draw(u, v)
            wall.take(u - .3, v - .25, u + .3, v + .35)


def roof_scar(wall, rng):
    """The line of a lower building that once stood against this one, with its limewash still inside it."""
    wide = wall.u1 - wall.u0
    span, rise = min(wide * .8, 6.0), rng.uniform(1.0, 1.7)
    u, foot = (wall.u0 + .35 + span / 2) if rng.random() < .5 else (wall.u1 - .35 - span / 2), wall.ground((wall.u0 + wall.u1) / 2)
    eaves = min(foot + rng.uniform(2.7, 3.3), wall.eaves - rise - .4)
    if eaves < foot + 2.3 or not wall.free(u - span / 2, foot + .5, u + span / 2, eaves + rise, .05, .3):
        return False
    f, k = wall.f, rng.uniform(.80, 1.0)
    outline = [(u - span / 2, foot - .3), (u + span / 2, foot - .3), (u + span / 2, eaves), (u, eaves + rise), (u - span / 2, eaves)]
    f.polygon("brick_old" if wall.material != "brick_old" else "brick_dark", outline, .010, (k * 1.5, k * 1.5, k * 1.45))
    for (a, b), (c, d) in ((outline[4], outline[3]), (outline[3], outline[2])):
        f.quad("lead", [(a, b - .05, .03), (c, d - .05, .03), (c, d + .07, .03), (a, b + .07, .03)], (1.1, 1.1, 1.1))
    wall.take(u - span / 2, eaves - .1, u + span / 2, eaves + rise + .1)
    return True


def ivy(wall, rng):
    """Ivy climbing from one corner of the foot, thinning as it goes."""
    end, across = rng.choice(((wall.u0, 1), (wall.u1, -1)))
    tall = min(wall.eaves - .6, wall.low + rng.uniform(3.2, 6.0))
    spread = min(2.6, (wall.u1 - wall.u0) * .38)
    near, far = sorted((end + across * .2, end + across * (spread + .2)))
    if not wall.free(near, wall.low + .5, far, tall, 0, .3):
        return False
    f, count = wall.f, int(spread * (tall - wall.low) * 2.1)
    for i in range(count):
        t = (i + rng.random()) / count
        v = wall.low + .2 + (tall - wall.low - .3) * t
        u = end + across * (.25 + spread * rng.random() * (1 - t * .72))
        shade = rng.uniform(.62, .92)
        leafy(f.batch, "shrub", f.at(u, v, .07), f.w * 3, rng.uniform(.65, 1.0) * (1 - .3 * t), rng, (shade, shade, shade * .95))
    wall.take(min(end, end + across * spread), wall.low, max(end, end + across * spread), tall)
    return True


def stains(wall, rng):
    """Damp at the foot, streaks from the top, and patches of new mortar."""
    wide = wall.u1 - wall.u0
    if wide > 3:
        n = max(1, round(wide / 5))
        for i in range(n):
            a, b = wall.u0 + wide * i / n, wall.u0 + wide * (i + 1) / n
            foot = max(wall.ground(a), wall.ground(b))
            if rng.random() < .7 and wall.free(a + .05, foot + .1, b - .05, foot + .6, 0, .4):
                wall.decal("rising damp", a, foot - .05, b, foot + rng.uniform(.7, 1.3), rng.uniform(.5, .9), flip=rng.random() < .5)
    for _ in range(max(1, round(wide / 4))):
        u, size = rng.uniform(wall.u0 + .8, wall.u1 - .8) if wide > 1.8 else 0, rng.uniform(1.0, 2.2)
        top = min(wall.top_at(u - size / 2 + .1), wall.top_at(u + size / 2 - .1)) - .12 if wall.u0 < u - size / 2 and u + size / 2 < wall.u1 else 0
        if top > 2.4 and wall.free(u - size / 2, top - 1.5, u + size / 2, top - .1, 0, .3):
            wall.decal("runs", u - size / 2, top - rng.uniform(1.4, 2.8), u + size / 2, top, rng.uniform(.45, .8), flip=rng.random() < .5)
        v, tall = rng.uniform(wall.low + 1, max(wall.low + 1.1, wall.eaves - 1.6)), size * .55
        if wall.material in BRICKS and rng.random() < .6 and wall.free(u - size / 2, v, u + size / 2, v + tall, 0, .3):
            wall.decal("repointed", u - size / 2, v, u + size / 2, v + tall, rng.uniform(.35, .6), (.72, .66, .58), flip=rng.random() < .5)


def piers(wall, rng):
    """Shallow brick piers, which long plain walls are built with to stop them bowing, and a course of darker brick between them."""
    wide, f = wall.u1 - wall.u0, wall.f
    n = max(2, round(wide / 4.2))
    for i in range(n + 1):
        u = np.clip(wall.u0 + wide * i / n, wall.u0 + .2, wall.u1 - .2)
        foot, top = wall.ground(u), wall.top_at(u) - .35
        if top - foot > 1.6 and wall.free(u - .2, foot + .3, u + .2, top, .02, .4):
            f.box(wall.material, u - .2, u + .2, foot - .3, top, 0, .11, tuple(c * .97 for c in wall.tint), "flrt")
            wall.take(u - .2, foot, u + .2, top)


def cladding(wall, rng):
    """A metal shed's side: folded sheets on a brick base, with gutters' pipes, a louvre and a light over a steel door."""
    f, wide = wall.f, wall.u1 - wall.u0
    base = max(wall.ground(wall.u0), wall.ground(wall.u1)) + .9
    if base < wall.top - 1.5:
        f.rect("brick_old", wall.u0, wall.u1, wall.low - .3, base, .02, (.86, .76, .68))
        f.box("concrete", wall.u0, wall.u1, base, base + .07, 0, .07, (.60, .58, .54), "ft")
    shade = tuple(c * .62 for c in wall.tint)
    for u in np.arange(wall.u0 + .45, wall.u1 - .1, .45):
        f.rect("metal", u - .035, u + .035, base + .07, wall.top_at(u) - .02, .008, shade)
    for u in np.arange(wall.u0 + .3, wall.u1, max(7.0, wide / 4)) if wide > 3 else ():
        foot = wall.ground(u)
        if wall.free(u - .1, foot + .3, u + .1, wall.top - .4, .02, .5):
            f.box("metal", u - .055, u + .055, foot, wall.top - .1, .02, .14, (.09, .095, .10), "flr")
            wall.take(u - .1, foot, u + .1, wall.top)
    u = wall.u0 + wide * rng.uniform(.3, .7)
    foot = wall.ground(u)
    if wide > 3 and wall.free(u - .6, foot + .2, u + .6, foot + 2.2, .1, .5):
        f.box("paint", u - .5, u + .5, foot - .1, foot + 2.1, 0, .05, (.10, .13, .16), "flrt")
        details.wall_light(f, u, foot + 2.5, "modern")
        wall.take(u - .6, foot, u + .6, foot + 2.7)
    for u in (wall.u0 + wide * .2, wall.u0 + wide * .8):
        if wall.free(u - .8, base + 1.6, u + .8, base + 2.5, .1, .4):
            f.box("metal", u - .7, u + .7, base + 1.7, base + 2.4, 0, .05, (.05, .055, .06), "flrtb")
            for v in np.arange(base + 1.78, base + 2.36, .14):
                f.rect("metal", u - .66, u + .66, v, v + .06, .055, (.22, .23, .24))


def limewash(wall):
    """Painted white, as many side walls in the town are."""
    f = wall.f
    f.polygon("render", list(wall.shape.exterior.coords)[:-1], .012, (.90, .89, .84))
    f.box("paint", wall.u0, wall.u1, wall.low - .3, wall.low + .55, 0, .02, (.02, .02, .022), "f")
    wall.material, wall.tint = "render", (.90, .89, .84)


def spare_draws(batch, before):
    """Leave out stains and lamps in blocks that had none, as each would need a draw of its own."""
    for name in ("decal", "lantern", "cutout"):
        items = batch.data.get(name)
        if not items:
            continue
        had = {tuple(block_of(p[t].mean(1).mean(0))) for p, *_, t in items[:before.get(name, 0)]}
        kept = items[:before.get(name, 0)] + [i for i in items[before.get(name, 0):] if tuple(block_of(i[0].mean(0))) in had]
        if kept:
            batch.data[name] = kept
        else:
            del batch.data[name]


def dress(batch, world, height, driven):
    """Fill the blank walls that a driver sees most of."""
    before = {name: len(items) for name, items in batch.data.items()}
    tracer = Tracer(batch)
    line = [shapely.line_interpolate_point(part, np.arange(0, part.length, 4)) for part in polylines(driven)]
    if not line:
        return {}
    at = shapely.get_coordinates(np.concatenate(line))
    road = np.column_stack([at, height(at) + EYE])
    tags = houses.get_context()["eff_tags"]
    footprints = [(Polygon(b["poly"]), tags.get(b["id"], b["tags"]), b["id"]) for b in world["buildings"]]
    tree = STRtree([p for p, _, _ in footprints])
    slabs = [p for data in (batch.data, batch.around) for name in WALLS for p, *_ in data.get(name, ()) if len(p) == 4]
    roofs, tops = STRtree([Point(p.mean(0)) for p in slabs]), np.array([p[:, 2].max() for p in slabs])
    walls = survey(batch, height, driven, tracer, road)
    done = dict.fromkeys(("sheds", "limewashed", "windows", "breasts", "scars", "signs", "ivy"), 0)
    for share, wall in walls:
        rng = random.Random(int(abs(wall.f.o[0]) * 97 + abs(wall.f.o[1]) * 389 + wall.u1 * 13))
        behind = wall.f.at((wall.u0 + wall.u1) / 2, 0, -.6)[:2]
        hit = next(((footprints[i][1], footprints[i][2]) for i in tree.query(Point(behind), predicate="intersects")), ({}, None))
        owner, owner_id = hit
        # Bridges and garden walls have no owner, and most landmarks are finished already. The rest have photos of only one side.
        if owner_id is None or owner_id in LANDMARKS and owner_id not in ONE_SIDED:
            continue
        # Whatever's added stays with its wall.
        batch.owned, batch.fine = True, houses.get_context()["driven"].distance(Point(wall.f.o[:2])) < 24
        sacred = owner.get("amenity") == "place_of_worship"
        trade = bool(owner.get("shop") or owner.get("amenity") or owner.get("building") in ("retail", "commercial", "industrial", "warehouse"))
        wide, tall = wall.u1 - wall.u0, wall.eaves - wall.low
        brick = wall.material in BRICKS
        if wall.material == "metal":
            if wall.top - wall.low > 2.8:
                cladding(wall, rng)
                done["sheds"] += 1
            continue
        if owner_id not in ONE_SIDED and trade and brick and wall.glazed == 0 and not wall.shape.interiors and wall.blank() > 3 and rng.random() < .3:
            limewash(wall)
            done["limewashed"] += 1
            brick = False
        if wall.top - wall.low < 5 and wide > 9 or sacred:
            piers(wall, rng)
        else:
            peak = wall.f.at((wall.u0 + wall.u1) / 2, 0, -.8)[:2]
            crowded = any(tops[i] > wall.top + wall.f.o[2] + .5 for i in roofs.query(Point(peak), predicate="dwithin", distance=2.6))
            if wall.glazed == 0 and wide > 4.2 and rng.random() < .42 and chimney_breast(wall, rng, crowded):
                done["breasts"] += 1
            elif brick and wall.glazed == 0 and tall > 6 and wide > 5 and rng.random() < .22 and roof_scar(wall, rng):
                done["scars"] += 1
            if brick and tall > 6.5 and wide > 6 and wall.blank() > 4 and rng.random() < .35:
                u, v = wall.u0 + wide * rng.uniform(.35, .65), wall.low + 3.7
                if wall.free(u - 1.7, v, u + 1.7, v + 2.5, .1, .2):
                    wall.decal("ghost sign", u - 1.7, v, u + 1.7, v + 2.5, .75)
                    wall.take(u - 1.7, v, u + 1.7, v + 2.5)
                    done["signs"] += 1
            if wall.blank() >= (2.2 if wall.glazed < 3 else 2.6):
                placed = windows(wall, rng, sacred, trade)
                if placed < 2 and wall.blank() >= 2.8:
                    placed += windows(wall, rng, sacred, trade, low=True)
                done["windows"] += placed
        if not trade and wall.blank() >= 2.6 and rng.random() < .22 and ivy(wall, rng):
            done["ivy"] += 1
        services(wall, rng, trade or sacred)
        stains(wall, rng)
    batch.owned, batch.fine = None, True
    spare_draws(batch, before)
    return done
