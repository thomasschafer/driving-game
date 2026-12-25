"""Everything on the EX90 that isn't its body shell: lamp internals, badges, mirrors, roof fittings, cabin, wheels and what shows underneath.

Each function returns {label: [part, ...]} in the body's axes, for the whole car unless it says it covers the left half.
Sizes and places were measured from the "tail" and "lamp" photos in photos.py.
"""
import numpy as np
import trimesh
from shapely.affinity import affine_transform, translate
from shapely.geometry import LineString, Polygon, box as rectangle
from shapely.ops import unary_union

import ex90
import parts as P
from ex90 import body
from surface import Surface, polygon_sdf, smax, smin


def surface_point(axis, at, inside, outside):
    """Points where the body's skin crosses lines along one axis, given the other two coordinates in order."""
    a, b = np.atleast_1d(*np.broadcast_arrays(*(np.asarray(q, float) for q in at)))
    lo, hi = np.full(a.shape, float(inside)), np.full(a.shape, float(outside))

    def place(q):
        p = [a, b]
        p.insert(axis, q)
        return p

    if (body(*place(lo)) > 0).any() or (body(*place(hi)) < 0).any():
        raise ValueError(f"the body's skin isn't between {inside} and {outside} at {at}")
    for _ in range(36):
        mid = (lo + hi) / 2
        solid = body(*place(mid)) < 0
        lo, hi = np.where(solid, mid, lo), np.where(solid, hi, mid)
    return np.stack(place(hi), -1)


def on_tail(y, z):
    return surface_point(0, (y, z), -1.9, -2.9)


def on_nose(y, z):
    return surface_point(0, (y, z), 1.6, 2.7)


def normals(p):
    h = 1.5e-3
    x, y, z = np.asarray(p).T
    g = np.stack([body(x + h, y, z) - body(x - h, y, z), body(x, y + h, z) - body(x, y - h, z), body(x, y, z + h) - body(x, y, z - h)], 1)
    return g / np.linalg.norm(g, axis=1, keepdims=True)


def bent(points, reach):
    """An open line with its corners rounded, starting up to `reach` before each."""
    p, out = np.array(points, float), []
    for i, at in enumerate(p):
        if i in (0, len(p) - 1):
            out.append(at)
            continue
        a, b = p[i - 1] - at, p[i + 1] - at
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        s, e = at + a / la * min(reach, la * .48), at + b / lb * min(reach, lb * .48)
        out += [(1 - t) ** 2 * s + 2 * t * (1 - t) * at + t * t * e for t in np.linspace(0, 1, 9)]
    return np.array(out)


def spaced(line, step):
    """The same line with points no further apart than `step`."""
    line = np.asarray(line, float)
    out = [line[:1]]
    for a, b in zip(line[:-1], line[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + (b - a) * np.linspace(0, 1, n + 1)[1:, None])
    return np.concatenate(out)


def light_guide(line, width, depth, height, place=on_tail, across=8):
    """
    A moulded clear bar with a domed face, laid along a (y, z) line just under the skin. `width` is as seen from straight
    behind, and may change along the line. The normals are those of the dome, so that shading can tell its middle from its edges.
    """
    line = spaced(line, .012)
    p = place(line[:, 0], line[:, 1])
    n = normals(p)
    along = np.gradient(p, axis=0)
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    side = np.cross(n, along)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    half = np.broadcast_to(np.interp(np.linspace(0, 1, len(p)), np.linspace(0, 1, np.size(width)), np.atleast_1d(width)) / 2, len(p)) / np.linalg.norm(side[:, 1:], axis=1)
    a = np.linspace(0, np.pi, across + 1)
    c, s = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .6, np.sin(a) ** .6
    v = p[:, None] + side[:, None] * (half[:, None] * c)[..., None] + n[:, None] * (height * s - depth)[None, :, None]
    m = side[:, None] * np.cos(a)[None, :, None] + n[:, None] * np.sin(a)[None, :, None]
    # The ends lean over, so that they catch the light as cut faces do.
    m[0] -= along[0] * .8
    m[-1] += along[-1] * .8
    m /= np.linalg.norm(m, axis=2, keepdims=True)
    k = across + 1
    i, j = np.meshgrid(np.arange(len(p) - 1), np.arange(across), indexing="ij")
    q = i * k + j
    t = np.concatenate([np.stack([q, q + 1, q + k], -1).reshape(-1, 3), np.stack([q + 1, q + k + 1, q + k], -1).reshape(-1, 3)])
    v, m = v.reshape(-1, 3), m.reshape(-1, 3)
    if (np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]) * m[t].mean(1)).sum() < 0:
        t = t[:, [0, 2, 1]]
    return v, m, t


def lamps():
    """What sits inside the tail lamps, for the left half: light guides, and a stack of lenses beside them."""
    bars = {
        "tail_glow": [
            light_guide(bent([(.643, 1.1690), (.755, 1.1625), (.7805, .9165), (.645, .9235)], .042), .0125, .012, .009),
            light_guide(bent([(.643, 1.1597), (.7405, 1.1555), (.7625, .9345), (.645, .9350)], .034), .0075, .013, .007),
            light_guide([(.625, .9258), (.463, .9270)], [.0110, .0075], .012, .008),
            light_guide([(.625, .9378), (.457, .9365)], [.0075, .0060], .013, .006),
        ],
        "indicator": [light_guide(bent([(.643, 1.1520), (.7270, 1.1480), (.7490, .9430), (.645, .9435)], .030), .0055, .015, .005)],
        "reverse": [light_guide([(.622, .9475), (.550, .9470)], .0065, .014, .005)],
        "brake_glow": [],
    }
    # Four wide lenses that brighten under braking, with narrow ones between them.
    for i in range(7):
        z = 1.1155 - .01935 * i
        inner, outer = .6930 + .0021 * i, .7245 + .0021 * i
        if i % 2:
            bars["indicator"].append(light_guide([(inner + .008, z), (outer - .005, z)], .0100, .016, .003))
        else:
            for k in range(3):
                bars["brake_glow"].append(light_guide([(inner, z + (k - 1) * .0052), (outer, z + (k - 1) * .0052)], .0046, .015, .004))
    # The lamps up the pillars: six pairs of short bars.
    for i, (z, inner, outer) in enumerate(((1.415, .5930, .6170), (1.3835, .5990, .6245), (1.3535, .6070, .6325), (1.3215, .6130, .6400), (1.2870, .6185, .6480), (1.2510, .6250, .6560))):
        lean = (outer - inner) * .02
        for dz, w in ((.0038, .0064), (-.0044, .0050)):
            bars["tail_glow"].append(light_guide([(inner - .004, z + dz - lean), (outer + .002, z + dz + lean)], w, .008, .006))
    return bars


def embossed(shape, height, bevel):
    """An outline standing `height` proud of the xy plane with bevelled edges."""
    out = []
    for g in getattr(shape, "geoms", [shape]):
        g = g.simplify(2e-5)
        rings = [np.array(g.exterior.coords)[:-1], *(np.array(r.coords)[:-1] for r in g.interiors)]
        inset = []
        for k, ring in enumerate(rings):
            if (Polygon(ring).exterior.is_ccw) != (k == 0):
                ring = ring[::-1]
            d = np.roll(ring, -1, 0) - ring
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            left = np.stack([-d[:, 1], d[:, 0]], 1)
            mitre = left + np.roll(left, 1, 0)
            mitre /= np.maximum((mitre * left).sum(1, keepdims=True), .35)
            inner = ring + mitre * bevel
            inset.append(inner)
            nxt = np.arange(1, len(ring) + 1) % len(ring)
            for (a, za), (b, zb) in (((ring, 0), (ring, height - bevel)), ((ring, height - bevel), (inner, height))):
                lift = lambda q, z: np.column_stack([q, np.full(len(q), z)])
                quad = np.stack([lift(a, za), lift(a, za)[nxt], lift(b, zb)[nxt], lift(b, zb)], 1)
                n = np.cross(quad[:, 1] - quad[:, 0], quad[:, 3] - quad[:, 0])
                n /= np.linalg.norm(n, axis=1, keepdims=True)
                base = np.arange(len(quad))[:, None] * 4
                out.append((quad.reshape(-1, 3), np.repeat(n, 4, 0), np.concatenate([base + [0, 1, 2], base + [0, 2, 3]])))
        v, t = trimesh.creation.triangulate_polygon(Polygon(inset[0], inset[1:]), engine="earcut")
        (ax, ay), (bx, by) = (v[t[:, 1]] - v[t[:, 0]]).T, (v[t[:, 2]] - v[t[:, 0]]).T
        t = np.where((ax * by - ay * bx)[:, None] < 0, t[:, [0, 2, 1]], t)
        out.append((np.column_stack([v, np.full(len(v), height)]), np.tile([0., 0, 1], (len(v), 1)), t))
    return merge(out)


def merge(group):
    vs, ns, ts, base = [], [], [], 0
    for v, n, t in group:
        vs.append(v), ns.append(n), ts.append(t + base)
        base += len(v)
    return np.concatenate(vs), np.concatenate(ns), np.concatenate(ts)


def stuck_on(part, y, z, place=on_tail):
    """Lay a part made in the xy plane on the back (or nose) of the car, following its curve, reading the right way round."""
    v, n, t = part
    s = 1 if place is on_nose else -1
    p = place(y + s * v[:, 0], z + v[:, 1])
    up = normals(p)
    right = np.cross([0, 0, 1.], up)
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    top = np.cross(up, right)
    return p + up * v[:, 2:3], right * n[:, :1] + top * n[:, 1:2] + up * n[:, 2:3], t


def wordmark(height, spacing):
    """VOLVO in broad slab-serif capitals, `spacing` apart from centre to centre."""
    wide = {"V": 1.62, "O": 1.30, "L": 1.42}
    out = []
    for i, letter in enumerate("VOLVO"):
        g = P.text_shape(letter, height, "Rockwell", "bold")
        x0, _, x1, _ = g.bounds
        out.append(translate(affine_transform(g, [wide[letter] * height / (x1 - x0), 0, 0, 1, 0, 0]), (i - 2) * spacing))
    return unary_union(out).simplify(height * .004)


def badge():
    """EX, then a bright box with 90 cut out of it, then a plain tile, all leaning forwards. Returns the bright shape and the dark backing."""
    h = .0255
    w = .0052
    stroke = lambda *lines: unary_union([LineString(q).buffer(w / 2, cap_style="flat", join_style="mitre") for q in lines])
    e = stroke([(0, w / 2), (.0255, w / 2)], [(0, h / 2), (.0235, h / 2)], [(0, h - w / 2), (.0255, h - w / 2)], [(w / 2, 0), (w / 2, h)])
    x = stroke([(.0285, 0), (.0590, h)], [(.0285, h), (.0590, 0)])
    x = x.intersection(rectangle(0, 0, .07, h))
    ring = lambda a, b, c, d: Polygon(ex90.curved([(a, b), (c, b), (c, d), (a, d)], .004))
    low, high, s = .0046, h - .0046, .0038
    nine = unary_union([ring(.0710, .0118, .0890, high).difference(ring(.0710 + s, .0118 + s * .8, .0890 - s, high - s * .8)),
                        rectangle(.0890 - s, low + .002, .0890, .017), rectangle(.0725, low, .0880, low + s * .85)])
    nought = ring(.0930, low, .1110, high).difference(ring(.0930 + s, low + s * .85, .1110 - s, high - s * .85))
    panel = rectangle(.0650, 0, .1168, h).difference(unary_union([nine, nought]))
    tile = rectangle(.1182, 0, .1600, h)
    lean = lambda g: affine_transform(g, [1, .22, 0, 1, -.0815, -h / 2])
    return lean(unary_union([e, x, panel, tile])), lean(rectangle(.0650, 0, .1600, h))


def badges():
    raised, backing = badge()
    on_plate = lambda part, y, z: stuck_on(part, y, z)
    return {"rim_bright": [on_plate(embossed(wordmark(.0255, .1235), .0045, .0011), 0, 1.0565), on_plate(embossed(raised, .0024, .0004), .5280, .8835)],
            "satin": [on_plate(embossed(backing, .0010, .0003), .5280, .8835)]}


def wedge(outline, top, height):
    """A block standing on the xy plane whose top is a smaller copy of its base."""
    a, b = np.array(outline, float), np.array(top, float)
    mesh = trimesh.convex.convex_hull(np.concatenate([np.column_stack([a, np.zeros(len(a))]), np.column_stack([a, np.full(len(a), height * .6)]), np.column_stack([b, np.full(len(b), height)])]))
    return P.flat(mesh)


def block(centre, size, r):
    """A box with its edges cut off at 45 degrees."""
    h = np.array(size) / 2
    corners = np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T
    points = [corners * (h - r * (1 - np.eye(3)[k])) for k in range(3)]
    return P.flat(trimesh.convex.convex_hull(np.concatenate(points) + centre))


def ball(r, squash=1.0, n=24):
    a = np.linspace(-np.pi / 2, np.pi / 2, 10)
    return P.lathe([(max(r * np.cos(q), 1e-4), r * squash * np.sin(q)) for q in a], n)


STAND = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)  # Turns a lathed part's axis from y to z.


def tail_fittings():
    """The camera and its housing in the black strip, the washer beside it, parking sensors, and the number plate's holder and lights."""
    out = {"gloss": [], "satin": [], "gap": []}
    # A hood with sloping sides holds the camera and its washer.
    out["gloss"].append(stuck_on(wedge([(-.062, -.017), (.062, -.017), (.046, .014), (-.046, .014)], [(-.046, -.015), (.046, -.015), (.038, .008), (-.038, .008)], .022), 0, 1.170))
    eye = P.moved(ball(.0085, .8), STAND)
    collar = P.moved(P.lathe([(.0125, 0), (.0125, .004), (.0095, .006), (.0095, .002)], 28), STAND)
    for y, part in ((.014, 1.0), (-.016, .55)):
        at = np.diag([part, part, part, 1.])
        at[:3, 3] = [0, 0, .0215]
        out["gap"].append(stuck_on(P.moved(eye, at), y, 1.1625))
        out["gloss"].append(stuck_on(P.moved(collar, at), y, 1.1625))
    for y in (.280, -.280):
        out["gap"].append(stuck_on(P.moved(P.lathe([(.0130, 0), (.0130, .0008), (.0112, .0008), (.0112, .0002)], 28), STAND), y, .4620))
        out["satin"].append(stuck_on(P.moved(P.lathe([(.0112, .0002), (.0108, .0012), (.0001, .0014)], 28), STAND), y, .4620))
    # The cover over the towing eye.
    out["gap"].append(stuck_on(P.flat(P.extrude(Polygon(ex90.curved([(-.042, -.034), (.042, -.034), (.042, .034), (-.042, .034)], .012)).difference(
        Polygon(ex90.curved([(-.0405, -.0325), (.0405, -.0325), (.0405, .0325), (-.0405, .0325)], .012))), .0008)), -.452, .5900))
    return out


def plate_place(front):
    return P.frame((0, 1, 0), (-.02, 0, 1), (2.385, 0, .505)) if front else P.frame((0, -1, 0), (.06, 0, 1), (-2.588, 0, .626))


def plates():
    """Number plates in shallow holders, with the two lamps that light the rear one."""
    sheet = Polygon(ex90.curved([(-.26, -.0555), (.26, -.0555), (.26, .0555), (-.26, .0555)], .008))
    holder = Polygon(ex90.curved([(-.272, -.066), (.272, -.066), (.272, .0655), (-.272, .0655)], .012))
    out = {"plate_rear": [], "plate_front": [], "plate_text": [], "satin": [], "lens": []}
    for front in (True, False):
        place = plate_place(front)
        shift = lambda z, place=place: place @ np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, z], [0, 0, 0, 1.]])
        out["plate_front" if front else "plate_rear"].append(P.moved(embossed(sheet, .0035, .0006), shift(.0015)))
        out["satin"].append(P.moved(embossed(holder.difference(sheet.buffer(.0008)), .0085, .0020), shift(-.004)))
        out["plate_text"].append(P.moved(embossed(P.text_shape("EX90 EVS", .079, "DIN Condensed", "bold", .10), .0007, .0002), shift(.0050)))
        out["plate_text"].append(P.moved(embossed(sheet.buffer(-.0035).difference(sheet.buffer(-.0046)), .0003, .0001), shift(.0050)))
    for y in (.085, -.085):
        out["lens"].append(P.moved(block((0, 0, 0), (.012, .036, .006), .002), P.frame((1, 0, 0), (0, 1, 0), (-2.578, y, .6945))))
    return out


def wiper():
    """An arm that runs right from the foot of the window: a long tapered cover that hides all but the edge of its blade."""
    def frame(y, z, lift):
        p = surface_point(0, (y, z), -1.9, -2.9)[0]
        n = normals([p])[0]
        return p + n * lift, n, np.cross([0, 1., 0], n)

    rows = []
    for t in np.linspace(0, 1, 26):
        # How far along it is from either end, for rounding them off.
        end = np.sqrt(np.clip(min(t / .02, (1 - t) / .05), .1, 1))
        p, n, up = frame(.018 - .425 * t, 1.300 - .010 * t, .006)
        wide, tall = (.0285 - .0125 * t) * end, (.030 - .014 * t ** .7) * (.35 + .65 * end)
        rows.append([p + up * (wide * a) + n * (tall * h) for a, h in ((-1, 0), (-1, .45), (-.70, .92), (-.45, 1), (.30, .86), (.86, .42), (1, 0))])
    ring = np.array(rows)
    k, i, j = ring.shape[1], *(q.ravel() for q in np.meshgrid(np.arange(len(ring) - 1), np.arange(ring.shape[1] - 1), indexing="ij"))
    q = i * k + j
    t = np.concatenate([np.stack([q, q + k, q + 1], -1), np.stack([q + 1, q + k, q + k + 1], -1)])
    last = (len(ring) - 1) * k
    t = np.concatenate([t, [[0, a, a + 1] for a in range(1, k - 1)], [[last, last + a + 1, last + a] for a in range(1, k - 1)]])
    mesh = trimesh.Trimesh(ring.reshape(-1, 3), t, process=False)
    if (mesh.face_normals * (mesh.triangles_center - ring.mean((0, 1)))).sum() < 0:
        mesh.invert()
    blade = [frame(.012 - .435 * s, 1.2745 - .008 * s, .005)[0] for s in np.linspace(0, 1, 16)]
    return {"wiper": [P.flat(mesh), P.tube(blade, .0045, 6)]}


def roof_fittings():
    """Rails that follow the roof's edge, and the sensor housing above the windscreen."""
    out = {"gloss": []}
    x = np.linspace(.30, -2.10, 70)
    for sign in (1, -1):
        rise = np.clip(np.minimum((.30 - x) / .16, (x + 2.10) / .06), 0, 1)
        rise = rise * rise * (3 - 2 * rise)
        y = .612 + ex90.cabin_plan(x) - .010 * np.clip((x + .1) / .4, 0, 1)
        base = surface_point(2, (x, y), 1.3, 2.0)
        rows = []
        # A flat-topped bar, a little wider at its foot, that grows out of the roof at each end.
        for dy, dz in ((.019, -.012), (.017, .55), (.011, .92), (.0, 1.0), (-.010, .92), (-.015, .55), (-.016, -.012)):
            rows.append(base + np.stack([np.zeros_like(x), np.full_like(x, dy), np.where(dz > 0, dz * (.005 + .020 * rise), -.03)], 1))
        ring = np.stack(rows, 1)
        k = ring.shape[1]
        i, j = np.meshgrid(np.arange(len(x) - 1), np.arange(k - 1), indexing="ij")
        q = i * k + j
        t = np.concatenate([np.stack([q, q + 1, q + k], -1).reshape(-1, 3), np.stack([q + 1, q + k + 1, q + k], -1).reshape(-1, 3),
                            [[0, a, a + 1] for a in range(1, k - 1)], [[(len(x) - 1) * k + b for b in (0, a, a + 1)] for a in range(1, k - 1)]])
        mesh = trimesh.Trimesh(ring.reshape(-1, 3), t, process=False)
        part = (mesh.vertices.copy(), mesh.vertex_normals.copy(), t)
        away = part[0] - np.repeat(base - [0, 0, .01], k, 0)
        face = np.cross(part[0][t[:, 1]] - part[0][t[:, 0]], part[0][t[:, 2]] - part[0][t[:, 0]])
        bad = (face * away[t].mean(1)).sum(1) < 0
        t = np.where(bad[:, None], t[:, [0, 2, 1]], t)
        n = np.zeros_like(part[0])
        np.add.at(n, t.reshape(-1), np.repeat(np.where(bad[:, None], -face, face), 3, 0))
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        out["gloss"].append((part[0], n, t) if sign > 0 else P.moved((part[0], n, t), np.diag([1, -1, 1, 1])))
    return out


def mirrors():
    """The left door mirror: a pointed shell on a foot, its glass, and the indicator along its edge."""
    outline = ex90.curved([(.930, 1.184), (1.075, 1.196), (1.150, 1.238), (1.120, 1.296), (1.060, 1.312), (.934, 1.306)], .035)

    def shell(x, y, z):
        shape = np.stack([y.ravel(), z.ravel()], 1)
        round_front = .070 * np.clip((x - .650) / .165, 0, 1.3) ** 2.4
        pod = polygon_sdf(shape, outline).reshape(x.shape) + round_front
        pod = smax(smax(pod, .640 - x, .006), x - .812, .02)
        foot = smax(smax(np.hypot((x - .735) / 2.0, (z - 1.166 + .05 * (y - .93)) / .62) - .0215, .78 - y, .01), y - 1.045, .01)
        return smin(pod, foot, .006)

    s = Surface(shell, (.60, .77, 1.12), (.85, 1.19, 1.34), .0075, "gloss")
    facing = lambda p: p[:, 0] - .6455
    glass = [(.940, 1.194), (1.072, 1.205), (1.138, 1.240), (1.112, 1.288), (1.058, 1.303), (.942, 1.297)]
    s.paint(lambda p: np.maximum(facing(p), polygon_sdf(p[:, [1, 2]], ex90.curved(glass, .028))), "mirror", .004)
    s.paint(lambda p: np.maximum(np.abs(p[:, 2] - 1.2300 - .10 * (p[:, 1] - 1.1)) - .0042, np.maximum(.668 - p[:, 0], 1.035 - p[:, 1])), "indicator", .0015, ("gloss",))
    return s.parts()


def slab(outline, x_face, thickness, place, bulge=.0, cell=.018):
    """A cushion: a (y, z) outline given thickness along x, rounded all over and fuller in the middle."""
    pts = np.array(outline, float)
    lo, hi = pts.min(0), pts.max(0)
    mid, half = (lo + hi) / 2, (hi - lo) / 2

    def f(x, y, z):
        d = polygon_sdf(np.stack([y.ravel(), z.ravel()], 1), pts).reshape(x.shape)
        swell = bulge * np.clip(1 - ((y - mid[0]) / half[0]) ** 2, 0, 1) * np.clip(1 - ((z - mid[1]) / half[1]) ** 2, 0, 1)
        return smax(d, np.abs(x - x_face) - thickness / 2 - swell, min(thickness * .48, .045))

    pad = thickness / 2 + bulge + .02
    part = Surface(f, (x_face - pad, lo[0] - .02, lo[1] - .02), (x_face + pad, hi[0] + .02, hi[1] + .02), cell, "x").parts()["x"]
    return P.moved(part, place)


def lean(x, z, degrees):
    """Tilt backwards about a sideways axis at (x, z)."""
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    m = np.array([[c, 0, -s, 0], [0, 1, 0, 0], [s, 0, c, 0], [0, 0, 0, 1.]])
    to, back = np.eye(4), np.eye(4)
    to[:3, 3], back[:3, 3] = [-x, 0, -z], [x, 0, z]
    return back @ m @ to


def seat(x, y, width, cushion, shoulder, head, tilt, open_head):
    """A seat whose back meets its cushion at (x, cushion). `open_head` leaves an arch under the headrest, as the third row has."""
    tilted = lean(x, cushion, tilt)
    w = width / 2
    back = ex90.curved([(y - w * .92, cushion - .06), (y + w * .92, cushion - .06), (y + w, cushion + .22), (y + w * .90, shoulder - .10), (y + w * .52, shoulder), (y - w * .52, shoulder), (y - w * .90, shoulder - .10), (y - w, cushion + .22)], .10)
    centre = ex90.curved([(y - w * .56, cushion), (y + w * .56, cushion), (y + w * .62, shoulder - .16), (y + w * .42, shoulder - .035), (y - w * .42, shoulder - .035), (y - w * .62, shoulder - .16)], .06)
    hw = min(width * .42, .132)
    top, foot = head, shoulder + .008
    outer = [(y - hw * .80, foot), (y - hw * .34, foot), (y - hw * .30, foot + .052), (y + hw * .30, foot + .052), (y + hw * .34, foot), (y + hw * .80, foot)] if open_head else [(y - hw * .74, foot), (y + hw * .74, foot)]
    rest = ex90.curved([*outer, (y + hw, foot + (top - foot) * .52), (y + hw * .78, top - .03), (y + hw * .45, top), (y - hw * .45, top), (y - hw * .78, top - .03), (y - hw, foot + (top - foot) * .52)], .045)
    parts = [slab(back, x, .125, tilted, .015, .022), slab(centre, x + .045, .085, tilted, .018, .022), slab(rest, x - .012, .085, tilted, .018, .012)]
    parts.append(P.box((x + .26, y, cushion), (.50, width * .98, .17), .065))
    posts = [P.moved(P.tube([(x - .012, y + s * hw * .5, shoulder - .02), (x - .013, y + s * hw * .5, foot + .03)], .007, 8), tilted) for s in (1, -1)]
    return parts, posts


def cabin():
    """Three rows of seats, the trim below the windows, dashboard, screens, wheel and mirror."""
    out = {"cloth": [], "trim": [], "chrome": [], "gloss": [], "screen": []}
    for sign in (1, -1):
        for row in ((-.12, .385, .54, .62, 1.205, 1.445, 15, False), (-1.06, .445, .47, .66, 1.185, 1.405, 14, False), (-1.90, .285, .44, .72, 1.215, 1.435, 10, True)):
            x, y, *rest = row
            parts, posts = seat(x, sign * y, *rest)
            out["cloth"] += parts
            out["chrome"] += posts
    parts, posts = seat(-1.08, 0, .32, .68, 1.145, 1.315, 14, False)
    out["cloth"] += parts
    out["chrome"] += posts
    # Load cover, floor and centre console.
    out["trim"] += [block((-2.23, 0, .93), (.42, 1.10, .03), .012), block((-.6, 0, .42), (3.5, 1.5, .10), .03), block((.32, 0, .70), (.90, .26, .22), .04)]
    out["cloth"].append(block((-.08, 0, .83), (.42, .24, .07), .03))
    # Dashboard: a soft top over a pale band, with a tall screen in the middle and a small one behind the wheel.
    out["trim"].append(block((.96, 0, 1.03), (.42, 1.46, .15), .055))
    out["cloth"].append(block((.86, 0, .955), (.26, 1.40, .10), .04))
    upright = lambda x, y, z: P.frame((0, -1, 0), (.18, 0, 1), (x, y, z))
    pane = lambda w, h, r: Polygon(ex90.curved([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)], r))
    for x, y, z, w, h in ((.705, 0, .955, .205, .325), (.745, -.385, 1.085, .235, .080)):
        out["gloss"].append(P.moved(P.flat(P.extrude(pane(w, h, .014), .014)), upright(x + .015, y, z)))
        out["screen"].append(P.moved(P.flat(P.extrude(pane(w - .012, h - .012, .010), .001)), upright(x, y, z)))
    rim = np.linspace(0, 2 * np.pi, 33)
    tilt = np.array([.42, 0, .9])
    out["trim"].append(P.tube([np.array([.50, -.385, .985]) + .180 * (np.cos(a) * np.array([0, 1., 0]) + np.sin(a) * tilt / np.linalg.norm(tilt)) for a in rim], .0145, 8))
    out["trim"].append(block((.53, -.385, .975), (.05, .15, .11), .022))
    out["gloss"].append(block((.435, 0, 1.475), (.045, .235, .062), .018))
    out["trim"].append(block((.52, 0, 1.535), (.10, .10, .10), .03))
    return out


def driver():
    """Whoever is at the wheel, seen only through tinted glass."""
    y0 = -.385
    seg = lambda q, a, b, r, wide=1.: _segment(q, np.array(a), np.array(b), wide) - r

    def f(x, y, z):
        q = np.stack([x, y - y0, z], -1)
        head = (np.sqrt(((q - [-.205, 0, 1.345]) ** 2 / np.array([.098, .078, .120]) ** 2).sum(-1)) - 1) * .085
        body = seg(q, (-.12, 0, .68), (-.235, 0, 1.00), .118, 1.45)
        shoulders = seg(q, (-.235, -.150, 1.085), (-.235, .150, 1.085), .066)
        d = smin(smin(body, shoulders, .06), seg(q, (-.225, 0, 1.10), (-.215, 0, 1.28), .054), .03)
        d = smin(d, head, .018)
        for s in (1, -1):
            elbow = (.02, s * .265, .875)
            d = smin(d, seg(q, (-.23, s * .185, 1.075), elbow, .050), .03)
            d = smin(d, seg(q, elbow, (.455, s * .165, 1.02), .038), .02)
        return d

    return {"driver": [Surface(f, (-.42, y0 - .36, .55), (.52, y0 + .36, 1.50), .016, "x").parts()["x"]]}


def _segment(q, a, b, wide):
    """Distance from points to a line between a and b, with sideways distances counting for less if it's `wide`."""
    k = np.array([1, 1 / wide, 1])
    p, d = (q - a) * k, (b - a) * k
    t = np.clip((p @ d) / (d @ d), 0, 1)
    return np.linalg.norm(p - t[..., None] * d, axis=-1)


def underside():
    """The rear subframe, suspension arms and tray that show between the wheels."""
    out = {"trim": [block((-1.49, 0, .30), (.62, .70, .16), .05), block((-2.12, 0, .315), (.56, .92, .10), .04), block((.0, 0, .235), (2.0, 1.30, .09), .03)], "satin": []}
    for s in (1, -1):
        for x, z, r in ((-1.32, .285, .026), (-1.68, .270, .030), (1.32, .285, .026), (1.62, .270, .026)):
            out["satin"].append(P.tube([(x, s * .30, z + .05), (x + .02, s * .50, z + .015), (x, s * .70, z)], r, 8))
        for x in (-1.55, 1.50):
            out["satin"].append(P.tube([(x, s * .56, .33), (x, s * .60, .62)], .045, 12))
        out["trim"].append(block((-1.78, s * .50, .285), (.26, .30, .05), .02))
    return out


BLADE = [(.0305, .2600), (.0315, .1460), (-.0285, .0880), (-.0330, .2590)]


def wheel():
    """
    A 21-inch nine-blade wheel facing +y, centred on the hub: broad machined blades, each with a black web on one side and a slot
    on the other, swirling in to a deep hub.
    """
    out = {"tyre": [tyre()], "chrome": [], "satin": [sidewall_text()], "blade": []}
    outer = .1230
    out["rim_black"] = [
        P.lathe([(.2560, outer - .006), (.2520, outer - .014), (.2470, outer - .045), (.243, .0), (.246, -.10), (.262, -.118)], 72),
        P.lathe([(.0001, -.095), (.12, -.095), (.262, -.112)], 36),
        P.lathe([(.135, .052), (.095, .066), (.060, .074), (.045, .0755)], 45),
        P.lathe([(.0300, .070), (.0300, .0865), (.0285, .0885), (.0001, .0890)], 36),
    ]
    out["rim_bright"] = [P.lathe([(.2690, outer - .010), (.2682, outer - .002), (.2660, outer), (.2620, outer), (.2595, outer - .002), (.2590, outer - .010)], 90)]
    out["chrome"].append(P.lathe([(.0245, .0885), (.0245, .0905), (.0205, .0905), (.0205, .0885)], 32))
    out["chrome"].append(P.moved(block((0, 0, 0), (.038, .0016, .0030), .0004), P.frame((1, 0, .75), (0, 1, 0), (0, .0895, 0))))
    out["disc"] = [P.lathe([(.196, -.020), (.196, .006), (.112, .006), (.106, .014), (.050, .014)], 64)]
    sink = lambda r: -.036 * np.clip((.150 - r) / .115, 0, 1) ** 1.2
    web = [(-.0330, .2560), (-.0980, .2370), (-.0640, .1450), (-.0300, .1230)]
    arm = [(.0315, .1500), (-.0285, .0900), (-.0480, .1330), (-.0560, .1050), (-.0330, .0560), (-.0200, .0300), (.0180, .0240), (.0270, .0520), (.0270, .1000)]
    for i in range(9):
        turn = i * 2 * np.pi / 9
        for shape, label, low, high in ((Polygon(BLADE), "blade", .1135, .1185), (Polygon(BLADE).buffer(.0030, join_style="mitre"), "rim_black", .070, .1160),
                                        (Polygon(web), "rim_black", .078, .0980), (Polygon(arm), "rim_black", .058, .1090)):
            m = P.extrude(shape, high - low)
            v = m.vertices.copy()
            r = np.hypot(v[:, 0], v[:, 1])
            v[:, 2] += low + sink(r) * (label == "rim_black")
            if shape.equals(Polygon(web)):
                # The web tilts down towards the slot.
                v[:, 2] -= .020 * np.clip((-.033 - v[:, 0]) / .06, 0, 1)
            m = trimesh.Trimesh(np.stack([v[:, 0] * np.cos(turn) - v[:, 1] * np.sin(turn), v[:, 2], v[:, 0] * np.sin(turn) + v[:, 1] * np.cos(turn)], 1), m.faces, process=False)
            if m.volume < 0:
                m.invert()
            out[label].append(P.flat(m))
    valve = np.radians(60)
    spot = np.array([np.cos(valve), 0, np.sin(valve)])
    out["satin"].append(P.tube([spot * .246 + [0, .070, 0], spot * .222 + [0, .088, 0]], .0045, 8))
    return out


def sidewall_text():
    """Raised lettering round the outside of the tyre."""
    parts = []
    for text, middle in (("SURREY GT", 90), ("265/40 R21", 180), ("SURREY GT", 270), ("ELECTRIC", 0)):
        v, n, t = embossed(P.text_shape(text, .0165 if "/" not in text else .0095, "Helvetica Neue", "bold", .12).simplify(.0003), .0012, .0003)
        r = .3270 + v[:, 1]
        a = np.radians(middle) - v[:, 0] / .3270
        # Seen from outside, letters run clockwise with their feet towards the hub.
        depth = .1370 + v[:, 2]
        c, s = np.cos(a), np.sin(a)
        flipped = -c
        out_n = np.stack([-(n[:, 1] * c + n[:, 0] * s), n[:, 2], n[:, 1] * s - n[:, 0] * c], 1)
        q = np.stack([r * flipped, depth, r * s], 1)
        face = np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]])
        t = np.where(((face * out_n[t].mean(1)).sum(1) < 0)[:, None], t[:, [0, 2, 1]], t)
        parts.append((q, out_n, t))
    return merge(parts)


def tyre(radius=.382, rim=.268, width=.275):
    w = width / 2
    side = [(rim - .010, w - .034), (rim, w - .024), (rim + .005, w - .013), (rim + .016, w - .004), (rim + .036, w), (radius - .046, w - .001), (radius - .030, w - .007), (radius - .017, w - .017), (radius - .008, w - .029), (radius - .003, w - .042)]
    tread = []
    for centre in (.070, .025, -.025, -.070):
        for dy, dr in ((.0058, 0), (.0046, -.0075), (-.0046, -.0075), (-.0058, 0)):
            tread.append((radius + dr - .0035 * (abs(centre) / .1) ** 2, centre + dy))
    return P.lathe((side + tread + [(r, -y) for r, y in reversed(side)])[::-1], 96)


def hub():
    """What sits still behind the left wheel's spokes: a four-piston caliper, gripping the front of the disc."""
    def f(x, y, z):
        r, a = np.hypot(x, z), np.arctan2(z, x)
        block = smax(np.abs(r - .172) - .040, np.abs(a) * .17 - .098, .014)
        return smax(block, np.abs(y - .002) - .040, .012)

    return {"satin": [Surface(f, (.08, -.06, -.13), (.24, .06, .13), .009, "x").parts()["x"]]}


def wheel_blur():
    """A dish that stands in for the blades once they're too fast to see. The shader works out what they smear into."""
    return {"rim_blur": [P.lathe([(.0301, .0800), (.060, .0850), (.088, .0930), (.120, .1080), (.146, .1185), (.2595, .1190)][::-1], 72)]}
