"""Everything on the car that isn't its body shell: wheels, mirrors, badges, trim and a simple interior."""
import numpy as np
import trimesh
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from shapely.geometry import Polygon
from shapely.ops import unary_union

from surface import Surface, smax


def lathe(profile, segments, crease=30):
    """
    Spin (radius, y) points round the y axis. Corners sharper than `crease` degrees get split normals. The surface faces
    outwards where y rises along the profile, and inwards where it falls.
    """
    p = np.array(profile, float)
    d = np.diff(p, axis=0)
    n = np.stack([d[:, 1], -d[:, 0]], 1) / np.linalg.norm(d, axis=1, keepdims=True)
    angle = np.linspace(0, 2 * np.pi, segments + 1)
    c, s = np.cos(angle), np.sin(angle)
    vs, ns, ts, base = [], [], [], 0
    for i in range(len(d)):
        ends = []
        for j, other in ((i, i - 1), (i + 1, i + 1)):
            smooth = 0 <= other < len(d) and n[i] @ n[other] > np.cos(np.radians(crease))
            m = n[i] + n[other] if smooth else n[i]
            ends.append((p[j], m / np.linalg.norm(m)))
        for (r, y), (nr, ny) in ends:
            vs.append(np.stack([r * c, np.full_like(c, y), r * s], 1))
            ns.append(np.stack([nr * c, np.full_like(c, ny), nr * s], 1))
        a = np.arange(segments)
        b = a + segments + 1
        ts.append(np.concatenate([np.stack([a, a + 1, b], 1), np.stack([a + 1, b + 1, b], 1)]) + base)
        base += 2 * (segments + 1)
    v, n, t = np.concatenate(vs), np.concatenate(ns), np.concatenate(ts)
    face = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    wrong = (face * n[t].mean(1)).sum(1) < 0
    t[wrong] = t[wrong][:, [0, 2, 1]]
    return v, n, t


def flat(mesh):
    """A trimesh with one normal per face."""
    v = mesh.triangles.reshape(-1, 3)
    return v, np.repeat(mesh.face_normals, 3, 0), np.arange(len(v)).reshape(-1, 3)


def extrude(shape, depth):
    shapes = getattr(shape, "geoms", [shape])
    return trimesh.util.concatenate([trimesh.creation.extrude_polygon(g, depth) for g in shapes if g.area > 1e-8])


def moved(part, matrix):
    v, n, t = part
    m = np.array(matrix, float)
    nn = n @ np.linalg.inv(m[:3, :3])
    t = t[:, [0, 2, 1]] if np.linalg.det(m[:3, :3]) < 0 else t
    return v @ m[:3, :3].T + m[:3, 3], nn / np.linalg.norm(nn, axis=1, keepdims=True), t


def frame(x_axis, y_axis, origin):
    x = np.array(x_axis, float) / np.linalg.norm(x_axis)
    z = np.cross(x, y_axis)
    z /= np.linalg.norm(z)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, np.cross(z, x), z, origin
    return m


def tube(path, radius, segments=10):
    """A round bar following a 3D path, with closed ends."""
    path = np.asarray(path, float)
    d = np.gradient(path, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    side = np.cross(d, [0, 0, 1])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up = np.cross(side, d)
    a = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    n = side[:, None] * np.cos(a)[None, :, None] + up[:, None] * np.sin(a)[None, :, None]
    v = path[:, None] + n * radius
    i, j = np.meshgrid(np.arange(len(path) - 1), np.arange(segments), indexing="ij")
    p, q = i * segments + j, i * segments + (j + 1) % segments
    t = np.concatenate([np.stack([p, p + segments, q], -1).reshape(-1, 3), np.stack([q, p + segments, q + segments], -1).reshape(-1, 3)])
    fan = np.stack([np.zeros(segments - 2, int), np.arange(1, segments - 1), np.arange(2, segments)], 1)
    t = np.concatenate([t, fan, fan[:, ::-1] + (len(path) - 1) * segments])
    v, n = v.reshape(-1, 3), n.reshape(-1, 3)
    if (np.cross(v[t[0, 1]] - v[t[0, 0]], v[t[0, 2]] - v[t[0, 0]]) @ n[t[0, 0]]) < 0:
        t = t[:, [0, 2, 1]]
    return v, n, t


def text_shape(text, height, font="Helvetica Neue", weight="bold", spacing=0.0):
    """Outlines of a line of text centred on the origin."""
    shapes, x = [], 0.0
    for ch in text:
        if ch == " ":
            x += 28
            continue
        path = TextPath((0, 0), ch, size=100, prop=FontProperties(family=font, weight=weight))
        rings = [Polygon(r) for r in path.to_polygons() if len(r) > 3]
        glyph = Polygon()
        for r in sorted(rings, key=lambda r: -r.area):
            glyph = glyph.symmetric_difference(r.buffer(0))
        shapes.append((glyph, x))
        x += path.get_extents().x1 + 6 + spacing * 100
    from shapely.affinity import scale, translate
    joined = unary_union([translate(g, dx) for g, dx in shapes])
    x0, y0, x1, y1 = joined.bounds
    k = height / (y1 - y0)
    return scale(translate(joined, -(x0 + x1) / 2, -(y0 + y1) / 2), k, k, origin=(0, 0))


def tyre(radius=.382, rim=.268, width=.275):
    w = width / 2
    side = [(rim, w - .030), (rim + .006, w - .016), (rim + .020, w - .006), (rim + .045, w), (radius - .040, w - .004), (radius - .018, w - .016), (radius - .006, w - .030)]
    tread = []
    for centre in (.078, .028, -.028, -.078):
        for dy, dr in ((.0055, 0), (.0045, -.007), (-.0045, -.007), (-.0055, 0)):
            tread.append((radius + dr - .0045 * (abs(centre) / .1) ** 2, centre + dy))
    return lathe((side + tread + [(r, -y) for r, y in reversed(side)])[::-1], 96)


def wheel():
    """A 21-inch nine-blade wheel facing +y, centred on the hub."""
    out = {"tyre": [tyre()]}
    outer = .122
    out["rim_black"] = [
        lathe([(.254, outer - .012), (.247, outer - .030), (.243, .0), (.246, -.10), (.262, -.118)], 96),
        lathe([(.235, .012), (.10, .020), (.05, .03)], 48),
        lathe([(.0001, -.085), (.12, -.085), (.262, -.112)], 48),
        lathe([(.052, .052), (.052, .080), (.046, .088), (.0001, .090)], 48),
    ]
    out["rim_bright"] = [lathe([(.270, outer - .012), (.268, outer - .004), (.2645, outer), (.258, outer), (.254, outer - .004), (.254, outer - .012)], 96)]
    out["chrome"] = [lathe([(.026, .0895), (.026, .0925), (.0215, .0925), (.0215, .0895)], 32)]
    out["disc"] = [lathe([(.20, -.012), (.20, .004), (.11, .004), (.10, .012)], 64)]
    blade = Polygon([(.2525, -.012), (.2490, .046), (.150, .040), (.128, -.012)]).buffer(.003).buffer(-.003)
    arm = Polygon([(.2530, -.036), (.2470, .050), (.150, .044), (.105, .012), (.03, .030), (.03, -.026), (.10, -.038), (.16, -.034)])
    pieces = []
    for i in range(9):
        for shape, label, low, high in ((blade, "rim_bright", .096, .1165), (arm, "rim_black", .062, .108)):
            m = extrude(shape, high - low)
            v = m.vertices.copy()
            # Dish the wheel: blades rise from the hub to the rim.
            r = np.hypot(v[:, 0], v[:, 1])
            v[:, 2] += low - .030 * np.clip((.25 - r) / .22, 0, 1) ** 1.3
            a = i * 2 * np.pi / 9
            m = trimesh.Trimesh(np.stack([v[:, 0] * np.cos(a) - v[:, 1] * np.sin(a), v[:, 2], v[:, 0] * np.sin(a) + v[:, 1] * np.cos(a)], 1), m.faces, process=False)
            if m.volume < 0:
                m.invert()
            pieces.append((label, flat(m)))
    for label, p in pieces:
        out[label].append(p)
    return out


def mirror():
    """Left door mirror, as its own small surface."""
    c = np.array([.690, 1.035, 1.238])

    def shell(x, y, z):
        u, v, w = (x - c[0]) / .086, (y - c[1]) / .118, (z - c[2]) / .066
        ball = (np.abs(u) ** 2.4 + np.abs(v) ** 3.0 + np.abs(w) ** 2.8) ** (1 / 2.7) - 1
        arm = smax(np.hypot((x - .735) / 1.9, (z - 1.168 + .06 * (y - .95)) / .7) - .020, np.maximum(.80 - y, y - 1.02), .008)
        return np.minimum(smax(ball * .085, c[0] - .052 - x, .006), arm)

    s = Surface(shell, (.55, .79, 1.11), (.86, 1.19, 1.33), .008, "gloss")
    s.paint(lambda p: np.maximum(p[:, 0] - (c[0] - .046), np.maximum(np.abs(p[:, 1] - c[1] - .004) - .096, np.abs(p[:, 2] - c[2]) - .048)), "mirror", .003)
    return s.parts()


def box(centre, size, r):
    """A rounded box; used for the seats and dashboard."""
    c, h = np.array(centre), np.array(size) / 2 - r

    def f(x, y, z):
        d = [np.abs(q - k) - w for q, k, w in zip((x, y, z), c, h)]
        return np.sqrt(sum(np.maximum(q, 0) ** 2 for q in d)) + np.minimum(np.maximum(np.maximum(d[0], d[1]), d[2]), 0) - r

    pad = np.array(size) / 2 + .03
    return Surface(f, c - pad, c + pad, max(min(size) / 7, .02), "x").parts()["x"]


def interior():
    seat = [box((.10, .40, .66), (.52, .52, .20), .07), box((-.20, .40, .98), (.16, .50, .66), .07), box((-.235, .40, 1.37), (.10, .27, .20), .045),
            box((-.86, .40, .68), (.50, .62, .20), .07), box((-1.14, .40, .98), (.16, .60, .62), .07), box((-1.18, .40, 1.34), (.10, .26, .17), .045),
            box((-1.95, .34, .98), (.14, .46, .56), .06), box((-1.98, .34, 1.30), (.09, .25, .15), .04)]
    return {"cloth": seat, "trim": [box((.93, .0, 1.02), (.36, 1.44, .16), .05), box((-.6, 0, .45), (3.4, 1.5, .10), .03)]}
