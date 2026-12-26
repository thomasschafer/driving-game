"""Turning a tile's layout into geometry: roads, pavements, kerbs, water and open ground, all lying on the same triangles."""
import mapbox_earcut as earcut
import numpy as np
import shapely
from ground import (
    BANK,
    CELL,
    KERB,
    SETTS_FROM,
    SETTS_REACH,
    measured,
    polylines,
    walked,
)
from kit import Frame, flat_polygon, polygons
from plants import leafy
from rasterio import features
from rasterio.transform import Affine
from scipy import ndimage
from shapely import STRtree, prepare
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import substring, unary_union
from streets import seeded
from tin import FOLD, twist

LOOKS = {"verge": ("grass", (1, .97, .84)), "court": ("asphalt_old", (.46, .66, .52)), "woodland": ("grass", (.52, .40, .24)), "crop": ("grass", (1.12, 1.02, .62)), "rough": ("grass", (.98, .92, .66)), "yard": ("asphalt_old", (.92, .92, .93)), "channel": ("concrete", (.66, .64, .60)), "footway": ("asphalt_old", (.80, .79, .78)), "ballast": ("asphalt_old", (1.05, .88, .72)), "gravel": ("asphalt_old", (1.75, 1.42, 1.02)),
         "bricks": ("pavers", (.80, .72, .68)), "tarmac": ("asphalt_old", (.55, .55, .56)), "slabs": ("asphalt_old", (1.35, 1.28, 1.15)), "blocks": ("pavers", (.95, .92, .90)), "blocks grey": ("pavers", (.62, .78, .92))}


# How short each kind of grass is kept, from 0 for a woodland floor to 1 for a mown lawn, which the game reads from the colour's alpha.
GROWING = {"grass": 1.0, "verge": .5, "crop": .5, "rough": .5, "woodland": 0.0}
# How grass looks where the ground is too steep to mow, rougher and browner, and how steep a bank has to be for ivy to cover it.
STEEP, IVY = (.56, .58, .42), .81
IVIES = np.array([.27, .42, .20])


# How roads weather: freshly laid, middling and bleached, with how common each is.
AGES = (((.74, .74, .76), .20), ((.90, .90, .91), .25), ((1.0, 1.0, 1.0), .25), ((1.14, 1.13, 1.10), .20), ((1.24, 1.21, 1.15), .10))


def ages(layout, lanes):
    """
    The road in pieces that were surfaced at different times, as (shape, tint). Busier roads take the junctions, and the joints run
    straight across. The drives round the town are all of one age.
    """
    left, out = lanes, []
    own = layout.driven.buffer(9)
    prepare(own)
    for street in sorted(layout.streets, key=lambda s: (-s.rank, s.id)):
        rng, s = street.rng("surface"), 0.0
        while s < street.line.length:
            step = rng.uniform(70, 260)
            tint = rng.choices([a for a, _ in AGES], [w for _, w in AGES])[0]
            part = substring(street.line, s, min(s + step, street.line.length))
            s += step
            if part.geom_type != "LineString" or not part.intersects(layout.region) or own.contains(part):
                continue
            piece = unary_union(polygons(left.intersection(part.buffer(street.width / 2 + 1.6, cap_style="flat")).difference(own)))
            if piece.area > 4:
                out.append((piece, tint))
                left = unary_union(polygons(left.difference(piece)))
    return [*out, (left, (1, 1, 1))]


def surfaces(layout):
    """(shape, material, height above the ground, texture angle, tint) for everything that can be driven over."""
    lanes, walk = layout.lanes, layout.walk
    setts = lanes.intersection(substring(layout.town, SETTS_FROM, layout.town.length).buffer(SETTS_REACH, cap_style="flat"))
    channel = setts.boundary.intersection(lanes.boundary.buffer(.02)).buffer(.30).intersection(setts)
    # The bricks end square to the kerbs: straight across the street at one end, and in an arc round the junction at the other.
    brick = walk.intersection(layout.shops(16))
    # An island is paved in one material all over.
    central = layout.town.buffer(60)
    slabs = walk.difference(brick).intersection(unary_union([central, *(i for i in polygons(layout.islands) if i.intersects(central))]))
    course = brick.intersection(slabs.buffer(.22))
    beds, scraps = layout.beds()
    slopes = layout.slopes()
    level = walk.difference(brick).difference(slabs)
    out = [(setts.difference(channel), "setts", 0, .14), (channel, "channel", 0, .14), *((shape, ("asphalt", tint), 0, 0) for shape, tint in ages(layout, lanes.difference(setts))),
           (brick.difference(course), "bricks", KERB, .14), (course, "channel", KERB, .14), (slabs, "paving", KERB, .14), (level.difference(unary_union(slopes).buffer(.001)), "footway", KERB, 0),
           (layout.yard.difference(unary_union([d[0] for d in layout.drives])), "yard", 0, 0), (scraps, "tarmac", .008, 0)]
    # What grows on the open ground.
    left = unary_union(polygons(beds))
    for zone, name in ((layout.courts, "court"), (layout.woods, "woodland"), (layout.crops, "crop"), (layout.rough, "rough")):
        part = unary_union(polygons(left.intersection(zone)))
        out.append((part, name, 0, 0))
        left = unary_union(polygons(left.difference(part)))
    # People mow round their houses and in parks.
    mown = left.intersection(unary_union([layout.solid.buffer(22, quad_segs=3), layout.greens]))
    out += [(unary_union(polygons(mown)), "grass", 0, 0), (unary_union(polygons(left.difference(mown))), "verge", 0, 0)]
    out += [(piece.intersection(level.intersection(box(*piece.bounds))), "footway", layout.pavement, 0) for piece in slopes]
    open_ = unary_union([layout.gardens, layout.yard])
    return out + [(shape.intersection(open_.intersection(box(*shape.bounds))), material, .008, angle) for shape, material, angle in layout.drives if not shape.is_empty]


def ivy(layout, surface):
    """Where ivy covers the steepest banks beside the lanes, in patches that come to a ragged end."""
    x0, y0, x1, y1 = layout.region.bounds
    x, y = np.meshgrid(np.arange(x0, x1, .5) + .25, np.arange(y0, y1, .5) + .25)
    level = ndimage.gaussian_filter(surface.normals(np.column_stack([x.ravel(), y.ravel()]))[:, 2].reshape(x.shape), 1.5)
    rough = .4 * np.sin(x * 1.1 + y * .7) + .35 * np.sin(x * .6 - y * 1.7 + 2) + .3 * np.sin(x * 2.9 + y * 2.1 + 1) + .3 * np.sin(y * 3.3 - x * 2.3)
    much = (IVY - level) / .06 + rough * .8
    likely = np.flatnonzero(much > 0)
    if not len(likely):
        return Polygon()
    gap = shapely.distance(shapely.points(x.flat[likely], y.flat[likely]), layout.lanes)
    # It starts behind whatever holds the bank back.
    kept = (gap > 2.2 + .25 * rough.flat[likely]) & (much.flat[likely] > np.clip((gap - 4.5) / 1.6, 0, None))
    there = np.zeros(x.shape, "u1")
    there.flat[likely[kept]] = 1
    patches = [Polygon(g["coordinates"][0], g["coordinates"][1:]) for g, _ in features.shapes(there, there == 1, transform=Affine(.5, 0, x0, 0, .5, y0))]
    return unary_union(patches).buffer(.4).buffer(-.7).buffer(.5).simplify(.07)


def clumps(batch, zone, surface):
    """Loose sprays of leaves over ivy, and past its edges, so that it thins out into the grass."""
    x0, y0, x1, y1 = zone.bounds if not zone.is_empty else (0, 0, 0, 0)
    prepare(zone)
    spots = [(p, .34) for path in polylines(zone.boundary) for p in shapely.get_coordinates(path.segmentize(.5))] if not zone.is_empty else []
    spots += [((i, j), .5) for i in np.arange(np.floor(x0), x1) for j in np.arange(np.floor(y0), y1) if zone.contains(Point(i, j))]
    for at, stray in spots:
        if not batch.near(at, 1):
            continue
        rng = seeded("ivy", *np.round(at, 1).tolist())
        for _ in range(3 if stray < .5 else 2):
            p = np.array([[at[0] + rng.gauss(0, stray), at[1] + rng.gauss(0, stray)]])
            up = surface.normals(p)[0]
            leafy(batch, "hedge", [*p[0], float(surface(p)[0]) + rng.uniform(.03, .09)], up * 1.6, rng.uniform(.3, .75), rng, IVIES * rng.uniform(.9, 1.9))


def squares(bounds, step):
    x0, y0, x1, y1 = bounds
    for x in np.arange(np.floor(x0 / step) * step, x1, step):
        for y in np.arange(np.floor(y0 / step) * step, y1, step):
            yield box(x, y, x + step, y + step)


class Draped:
    """Lays flat shapes on the ground's own triangles, so that whatever lies on them is exactly as high as they are."""

    def __init__(self, surface, triangles):
        """`triangles` is (n, 3, 2), in metres."""
        self.surface = surface
        self.triangles = self.bent(triangles)
        self.shapes = shapely.polygons(self.triangles)
        self.tree = STRtree(self.shapes)

    def bent(self, triangles):
        """
        The game works out heights inside a cell from all four of its corners, and two flat triangles only match that where the cell
        isn't twisted. Cells twisted by more than FOLD are cut into smaller squares.
        """
        folds = twist(self.surface.z)
        edges = np.linalg.norm(triangles - np.roll(triangles, -1, 1), axis=2).max(1)
        middle = triangles.mean(1)
        c, r = ((middle[:, 0] - self.surface.x0) // CELL).astype(int), ((middle[:, 1] - self.surface.y0) // CELL).astype(int)
        odd = (edges < CELL * 1.5) & (folds[r, c] > FOLD)
        out = [triangles[~odd]]
        for k in np.flatnonzero(odd):
            n = min(max(int(np.ceil(np.sqrt(folds[r[k], c[k]] / (FOLD * 1.5)))), 2), 5)
            a, b, d = triangles[k]
            grid = {(i, j): a + (b - a) * i / n + (d - a) * j / n for i in range(n + 1) for j in range(n + 1 - i)}
            out.append(np.array([t for i in range(n) for j in range(n - i) for t in ([grid[i, j], grid[i + 1, j], grid[i, j + 1]], *([[grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]]] if i + j < n - 1 else ()))]))
        return np.concatenate(out)

    def lay(self, batch, material, shape, raised, tint=(1, 1, 1), angle=0.0, growing=None, scale=1.0):
        """`growing` gives the tint of what grows at each point, and how short it's kept."""
        if shape.is_empty:
            return
        prepare(shape)
        near = self.tree.query(shape, predicate="intersects")
        whole = shapely.contains_properly(shape, self.shapes[near])
        corners, index = [self.triangles[near[whole]].reshape(-1, 2)], [np.arange(whole.sum() * 3).reshape(-1, 3)]
        base = whole.sum() * 3
        for piece in shapely.intersection(self.shapes[near[~whole]], shape):
            for g in polygons(piece):
                if g.area < 1e-4:
                    continue
                rings = [shapely.get_coordinates(r)[:-1] for r in (g.exterior, *g.interiors)]
                c = np.concatenate(rings)
                t = earcut.triangulate_float64(c, np.cumsum([len(r) for r in rings]).astype("u4")).reshape(-1, 3).astype("i8")
                a, b, d = c[t[:, 0]], c[t[:, 1]], c[t[:, 2]]
                turn = (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0])
                t[turn < 0] = t[turn < 0][:, [0, 2, 1]]
                corners.append(c), index.append(t + base)
                base += len(c)
        c, t = np.concatenate(corners), np.concatenate(index)
        if not len(t):
            return
        cos, sin = np.cos(angle), np.sin(angle)
        uv = np.column_stack([c[:, 0] * cos + c[:, 1] * sin, -c[:, 0] * sin + c[:, 1] * cos]) * scale
        normals = self.surface.normals(c)
        short = 1.0
        if growing:
            tint, short = growing(c)
            steep = np.clip((.94 - normals[:, 2]) / .16, 0, 1)
            tint, short = tint * (1 - steep[:, None] * (1 - np.array(STEEP))), np.where(short > .5, short - steep * .5, short)
        batch.add(material, np.column_stack([c, self.surface(c) + (raised(c) if callable(raised) else raised)]), normals, uv, t, tint(c) if callable(tint) else tint, short)


def lay(batch, layout, surface, triangles, tile):
    """Turn the layout into geometry. Only the tile itself gets the real surfaces; its surroundings get what the light needs."""
    draped = Draped(surface, triangles)
    dry = unary_union([layout.water, layout.ballast])
    laid = surfaces(layout)
    grown = [(part, *LOOKS.get(name, (name, (1, 1, 1)))[1], GROWING[name]) for shape, name, _, _ in laid if name in GROWING for part in polygons(shape)]
    zones, looks = STRtree([g[0] for g in grown]), np.array([g[1:] for g in grown]).reshape(-1, 4)

    def growing(points):
        """Where two kinds of ground meet, their edge looks like the average of both, so that one fades into the other."""
        at, zone = zones.query(shapely.points(points), predicate="dwithin", distance=.03)
        count = np.bincount(at, minlength=len(points))
        mix = np.column_stack([np.bincount(at, looks[zone, k], len(points)) for k in range(4)]) / np.maximum(count, 1)[:, None]
        if not count.all():
            raise ValueError(f"nothing grows at {points[count == 0][0]}")
        return mix[:, :3], mix[:, 3]

    climbing = unary_union(polygons(ivy(layout, surface).intersection(unary_union([g[0] for g in grown])).difference(dry)))
    for shape, name, up, angle in laid:
        material, tint = name if isinstance(name, tuple) else LOOKS.get(name, (name, (1, 1, 1)))
        wild = name in GROWING
        shape = unary_union(polygons(shape.intersection(tile))).difference(unary_union([dry, climbing]) if wild else dry) if wild or name == "yard" else shape.intersection(tile)
        for part in polygons(shape):
            draped.lay(batch, material, part, up, tint, angle, growing if wild else None)
    for part in polygons(climbing.intersection(tile)):
        draped.lay(batch, "hedge", part, 0, lambda c: IVIES * (1 + .22 * np.sin(c[:, :1] * 1.1 + c[:, 1:]) + .18 * np.sin(c[:, :1] * .5 - c[:, 1:] * .9)), scale=2.4)
    clumps(batch, climbing, surface)
    under = lambda p: surface.low(p)
    for shape, material, lift, tint in ((layout.water, "under", 0, (1, 1, 1)), (layout.ballast.difference(layout.water), "asphalt_old", .06, LOOKS["ballast"][1])):
        for cell in squares(tile.bounds, 4.0):
            flat_polygon(batch, material, shape.intersection(cell), lambda p: under(p) + lift, tint)
    for cell in squares(tile.bounds, 16.0):
        flat_polygon(batch, "water", layout.water.buffer(.6).difference(layout.solid).intersection(cell).intersection(tile), surface.water)
    skirts(batch, layout, surface, tile)
    around = layout.region.difference(tile.buffer(.5))
    batch.owned = False
    for cell in squares(layout.region.bounds, 12.0):
        flat_polygon(batch, "around", cell.intersection(around).difference(layout.water), surface)
    batch.owned = None
    kerbs(batch, layout, surface)
    edging(batch, layout, surface)
    rails = []
    for bridge in surface.bridges:
        rails += bridge.build(batch, KERB, layout.lanes)
    return rails


def skirts(batch, layout, surface, tile):
    """Walls that hold the ground up beside bridges, where it stops short of the river or the railway below."""
    if layout.decks.is_empty:
        return
    edge = unary_union([layout.water, layout.ballast]).boundary.intersection(layout.decks.buffer(BANK + 1)).intersection(tile)
    for path in polylines(edge):
        pts = shapely.get_coordinates(path.segmentize(2))
        top, foot = surface(pts), surface.low(pts)
        for p, q, a, b, c, d in zip(pts[:-1], pts[1:], top[:-1], top[1:], foot[:-1], foot[1:]):
            wide = float(np.linalg.norm(q - p))
            if wide < .02 or max(a - c, b - d) < .12:
                continue
            for x, y, xt, yt, xf, yf in ((p, q, a, b, c, d), (q, p, b, a, d, c)):
                f = Frame(batch, x, y - x, xf)
                f.quad("stone", [(0, -.3, 0), (wide, yf - xf - .3, 0), (wide, yt - xf + .02, 0), (0, xt - xf + .02, 0)], (.80, .76, .68), [(0, -.3), (wide, yf - xf - .3), (wide, yt - xf), (0, xt - xf)])


def kerbs(batch, layout, height):
    """A stone strip along every edge between road and pavement."""
    lanes = layout.lanes
    prepare(lanes)
    edge = lanes.boundary.intersection(layout.walk.buffer(.05)).difference(layout.region.boundary.buffer(.05))
    bends = np.array([Point(middle + d * a) for middle, d, _, half in layout.ramps for a in (-half - .9, -half, half, half + .9)])
    near = STRtree(bends)
    main = layout.driven.buffer(14)
    prepare(main)
    for path in polylines(shapely.line_merge(edge)):
        if path.length < .3:
            continue
        close = path.intersects(main)
        path = path.simplify(.012 if close else .035)
        drops = [path.project(p) for p in bends[near.query(path, predicate="dwithin", distance=.4)]]
        corners, along = measured(path)
        # The stones follow every rise and dip in the pavement, which would cover them otherwise.
        often = np.linspace(0, along[-1], max(2, int(along[-1] / .7) + 1))
        rises = shapely.get_coordinates(LineString(np.column_stack([often, height(walked(corners, along, often))])).simplify(.004))[:, 0]
        pts = walked(corners, along, np.unique(np.round([*(np.linspace(0, along[-1], max(2, int(along[-1]) + 1)) if close else ()), *rises, *along, *drops], 6)))
        z, stand = height(pts), layout.pavement(pts) + .012
        d = np.diff(pts, axis=0)
        size = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
        n = np.column_stack([-d[:, 1], d[:, 0]]) / size[:, None]
        inward = shapely.contains_xy(lanes, *((pts[:-1] + pts[1:]) / 2 + n * .1).T)
        for k in range(len(d)):
            i, j, out = (k, k + 1, n[k]) if not inward[k] else (k + 1, k, -n[k])
            (px, py), (qx, qy), (ox, oy) = pts[i], pts[j], out * .14
            zp, zq, up, uq = z[i], z[j], stand[i], stand[j]
            back = max(0.0, *(height(pts[[i, j]] + out) - z[[i, j]]))
            tone = .8 + .25 * ((int(px * 7) * 31 + int(py * 7)) % 10) / 10
            quad = [[px, py, zp + up], [qx, qy, zq + uq], [qx + ox, qy + oy, zq + uq + back], [px + ox, py + oy, zp + up + back], [qx, qy, zq - .02], [px, py, zp - .02], [px, py, zp + up], [qx, qy, zq + uq]]
            uv = [(0, 0), (size[k], 0), (size[k], .14), (0, .14)]
            batch.add("concrete", quad, [(0, 0, 1)] * 4 + [(-out[0], -out[1], 0)] * 4, uv * 2, [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]], (tone * .95, tone * .92, tone * .86))


def edging(batch, layout, height):
    """The outer edges of the pavement, where it stands above a verge or a garden."""
    walk = layout.walk
    if walk.is_empty or walk.boundary is None:
        return
    prepare(walk)
    edge = walk.boundary.difference(unary_union([layout.lanes.buffer(.03), layout.solid.buffer(.45), layout.decks, layout.region.boundary.buffer(.05)]))
    for path in polylines(shapely.line_merge(edge)):
        if path.length < .05:
            continue
        pts = shapely.get_coordinates(shapely.segmentize(path, 4.0))
        d = np.diff(pts, axis=0)
        size = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
        out = np.column_stack([d[:, 1], -d[:, 0]]) / size[:, None]
        inward = shapely.contains_xy(walk, *((pts[:-1] + pts[1:]) / 2 + out * .05).T)
        z, top = height(pts), layout.pavement(pts)
        for k in range(len(d)):
            i, j, n = (k, k + 1, out[k]) if not inward[k] else (k + 1, k, -out[k])
            (px, py), (qx, qy) = pts[i], pts[j]
            quad = [[px, py, z[i] - .04], [qx, qy, z[j] - .04], [qx, qy, z[j] + top[j]], [px, py, z[i] + top[i]]]
            batch.add("concrete", quad, [(n[0], n[1], 0)] * 4, [(0, 0), (size[k], 0), (size[k], .12), (0, .12)], [[0, 1, 2], [0, 2, 3]], (.62, .60, .56))
