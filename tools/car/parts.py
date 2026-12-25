"""Building blocks for whatever isn't a car's body shell: turned, extruded and tubular parts, lettering and rounded boxes."""
import numpy as np
import trimesh
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from shapely.geometry import Polygon
from shapely.ops import unary_union

from surface import Surface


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
    return v @ m[:3, :3].T + m[:3, 3], nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9), t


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


def text_face(text, height, font="Helvetica Neue", weight="bold", spacing=0.0):
    """Flat front-facing lettering in the xy plane, facing +z, for plaques and destination displays."""
    mesh = extrude(text_shape(text, height, font, weight, spacing), .004)
    keep = mesh.face_normals[:, 2] > .5
    faces = mesh.faces[keep]
    used, index = np.unique(faces, return_inverse=True)
    v = mesh.vertices[used].copy()
    v[:, 2] = 0.0
    n = np.tile([0.0, 0.0, 1.0], (len(v), 1))
    return v, n, index.reshape(-1, 3)


def box(centre, size, r):
    """A rounded box."""
    c, h = np.array(centre), np.array(size) / 2 - r

    def f(x, y, z):
        d = [np.abs(q - k) - w for q, k, w in zip((x, y, z), c, h)]
        return np.sqrt(sum(np.maximum(q, 0) ** 2 for q in d)) + np.minimum(np.maximum(np.maximum(d[0], d[1]), d[2]), 0) - r

    pad = np.array(size) / 2 + .03
    return Surface(f, c - pad, c + pad, max(min(size) / 7, .02), "x").parts()["x"]
