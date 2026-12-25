"""Turning an implicit body shape into cut, labelled triangle meshes.

A shape is a function f(x, y, z) that is negative inside. Details such as lights and panel gaps are 2D outlines projected on
to the surface: the mesh is sliced along each outline, so edges are crisp, and normals come from f's gradient, so reflections
stay smooth whatever the triangulation.
"""
import numpy as np
from skimage.measure import marching_cubes


def smax(a, b, r):
    """Maximum with a circular fillet of radius r where the two meet: an outer edge of a solid."""
    return np.minimum(-r, np.maximum(a, b)) + np.hypot(np.maximum(a + r, 0), np.maximum(b + r, 0))


def smin(a, b, r):
    return -smax(-a, -b, r)


def polygon_sdf(points, polygon, radius=0.0):
    """Signed distance (negative inside) from 2D points to a closed polygon with its convex corners rounded by about `radius`."""
    poly = np.asarray(polygon, float)
    a, b = poly, np.roll(poly, -1, 0)
    best, inside = np.full(len(points), np.inf), np.zeros(len(points), bool)
    px, py = points[:, 0], points[:, 1]
    for (ax, ay), (bx, by) in zip(a, b):
        ex, ey = bx - ax, by - ay
        t = np.clip(((px - ax) * ex + (py - ay) * ey) / max(ex * ex + ey * ey, 1e-12), 0, 1)
        best = np.minimum(best, np.hypot(px - ax - t * ex, py - ay - t * ey))
        crosses = (ay > py) != (by > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            inside ^= crosses & (px < (bx - ax) * (py - ay) / (by - ay) + ax)
    d = np.where(inside, -best, best)
    if radius == 0:
        return d
    from shapely.geometry import Polygon
    shrunk = Polygon(poly).buffer(-radius)
    if shrunk.is_empty or shrunk.geom_type != "Polygon":
        raise ValueError("corner radius is too large for this outline")
    return polygon_sdf(points, np.array(shrunk.exterior.coords)[:-1]) - radius


def polyline_sdf(points, line, width):
    line = np.asarray(line, float)
    best = np.full(len(points), np.inf)
    for (ax, ay), (bx, by) in zip(line[:-1], line[1:]):
        ex, ey = bx - ax, by - ay
        t = np.clip(((points[:, 0] - ax) * ex + (points[:, 1] - ay) * ey) / (ex * ex + ey * ey), 0, 1)
        best = np.minimum(best, np.hypot(points[:, 0] - ax - t * ex, points[:, 1] - ay - t * ey))
    return best - width / 2


class Surface:
    """A triangle mesh on f = 0 whose triangles carry a material label."""

    def __init__(self, f, lo, hi, cell, label, ease=1.5e-3):
        """`ease` is the distance in metres over which a sudden change of bend is spread, as far as light can tell."""
        self.f, self.ease = f, ease
        axes = [np.arange(a, b + cell, cell) for a, b in zip(lo, hi)]
        volume = np.stack([f(*np.meshgrid([x], axes[1], axes[2], indexing="ij"))[0] for x in axes[0]]).astype("f4")
        v, t, _, _ = marching_cubes(volume, 0.0, spacing=(cell,) * 3)
        self.v = v.astype("f8") + np.array(lo)
        self.t = t.astype("i8")
        for _ in range(3):
            g = self.gradient(self.v)
            self.v -= (f(*self.v.T) / np.maximum((g * g).sum(1), 1e-3))[:, None].clip(-cell / 4, cell / 4) * g
        self.v[:, 1] = np.where(np.abs(self.v[:, 1]) < cell * 0.3, 0, self.v[:, 1])
        e1, e2 = self.v[self.t[:, 1]] - self.v[self.t[:, 0]], self.v[self.t[:, 2]] - self.v[self.t[:, 0]]
        flip = (np.cross(e1, e2) * self.gradient(self.v[self.t].mean(1))).sum(1) < 0
        self.t[flip] = self.t[flip][:, [0, 2, 1]]
        self.label = np.full(len(self.t), label, dtype=object)
        self.depth = np.zeros(len(self.t))

    def gradient(self, p, h=1.5e-3):
        x, y, z = p.T
        return np.stack([self.f(x + h, y, z) - self.f(x - h, y, z), self.f(x, y + h, z) - self.f(x, y - h, z),
                         self.f(x, y, z + h) - self.f(x, y, z - h)], 1) / (2 * h)

    def normals(self, p):
        g = self.gradient(p, self.ease)
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)

    def cut(self, field):
        """Slice triangles along field(points) = 0."""
        d = field(self.v)
        d[np.abs(d) < 2e-5] = 0
        s = np.sign(d)[self.t]
        crossed = (s.min(1) < 0) & (s.max(1) > 0)
        if not crossed.any():
            return
        tri = self.t[crossed]
        edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
        cross_edge = d[edges[:, 0]] * d[edges[:, 1]] < 0
        key, inverse = np.unique(np.sort(edges[cross_edge], 1), axis=0, return_inverse=True)
        lo, hi = np.zeros(len(key)), np.ones(len(key))
        a, b = self.v[key[:, 0]], self.v[key[:, 1]]
        sign = np.sign(d[key[:, 0]])
        for _ in range(12):
            mid = (lo + hi) / 2
            same = np.sign(field(a + (b - a) * mid[:, None])) == sign
            lo, hi = np.where(same, mid, lo), np.where(same, hi, mid)
        new = np.full(len(edges), -1)
        new[cross_edge] = inverse.ravel() + len(self.v)
        self.v = np.concatenate([self.v, a + (b - a) * ((lo + hi) / 2)[:, None]])
        mids = new.reshape(3, -1).T
        out, parent = [], []
        for i, (t, m) in enumerate(zip(tri, mids)):
            hit = [k for k in range(3) if m[k] >= 0]
            if len(hit) == 2:
                # Rotate so that the corner between the two cut edges comes first.
                k = hit[1] if hit == [0, 1] else (hit[1] if hit == [1, 2] else 0)
                p, q, r = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
                e, g = m[k], m[(k + 2) % 3]
                out += [(p, e, g), (e, q, r), (e, r, g)]
                parent += [i] * 3
            else:
                k = hit[0]
                p, q, r = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
                out += [(p, m[k], r), (m[k], q, r)]
                parent += [i] * 2
        keep = ~crossed
        parent = np.array(parent)
        self.t = np.concatenate([self.t[keep], np.array(out)])
        self.label = np.concatenate([self.label[keep], self.label[crossed][parent]])
        self.depth = np.concatenate([self.depth[keep], self.depth[crossed][parent]])

    def refine_bends(self, angle, size, where):
        """Split triangles whose middles satisfy `where` until none turns through more than `angle` radians, down to edges of `size`, so that reflections don't zigzag where the shape bends tightly."""
        def bend(p):
            chosen = where(p.mean(1))
            n = self.normals(p[chosen].reshape(-1, 3)).reshape(-1, 3, 3)
            chosen[chosen] = np.minimum(np.minimum((n[:, 0] * n[:, 1]).sum(1), (n[:, 1] * n[:, 2]).sum(1)), (n[:, 2] * n[:, 0]).sum(1)) < np.cos(angle)
            return chosen

        self.refine(None, size, True, bend)

    def refine(self, field, size, sealed=False, chosen=None):
        """
        Split triangles inside an outline until their edges are shorter than `size`, for features finer than the base mesh.
        Instead of an outline, `chosen` can say which triangles to split, given their corners.
        `sealed` also splits their neighbours to match, without which parts() can't find some of the walls between depths, and
        lays the new corners on the surface instead of on the old triangles.
        """
        original = len(self.v)
        while True:
            p = self.v[self.t]
            longest = np.linalg.norm(p - np.roll(p, -1, 1), axis=2).max(1)
            big = longest > size
            big[big] = chosen(p[big]) if chosen else field(p[big].mean(1)) < longest[big]
            if not big.any():
                break
            tri = self.t[big]
            edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
            key, inverse = np.unique(np.sort(edges, 1), axis=0, return_inverse=True)
            count = len(self.v)
            a, b, c = (inverse.ravel() + count).reshape(3, -1)
            self.v = np.concatenate([self.v, self.v[key].mean(1)])
            p, q, r = tri.T
            new = np.concatenate([np.stack(k, 1) for k in ((p, a, c), (a, q, b), (c, b, r), (a, b, c))])
            rest, label, depth = self.t[~big], self.label[~big], self.depth[~big]
            if sealed:
                rest, label, depth = self._match(rest, label, depth, key, count)
            self.t = np.concatenate([rest, new])
            self.label = np.concatenate([label, np.tile(self.label[big], 4)])
            self.depth = np.concatenate([depth, np.tile(self.depth[big], 4)])

        if sealed and len(self.v) > original:
            for _ in range(3):
                p = self.v[original:]
                g = self.gradient(p)
                self.v[original:] = p - (self.f(*p.T) / np.maximum((g * g).sum(1), .05))[:, None].clip(-size / 3, size / 3) * g

    @staticmethod
    def _match(t, label, depth, split, first):
        """Split triangles whose edges are among `split`, sorted pairs of vertices whose midpoints are numbered from `first`."""
        base = max(int(t.max()), int(split.max())) + 1
        codes = split[:, 0] * base + split[:, 1]
        for _ in range(3):
            edges = np.sort(np.stack([t, np.roll(t, -1, 1)], 2), 2)
            code = edges[..., 0] * base + edges[..., 1]
            at = np.searchsorted(codes, code).clip(max=len(codes) - 1)
            hit = codes[at] == code
            chosen = hit.any(1)
            if not chosen.any():
                break
            k, rows = hit[chosen].argmax(1), np.arange(chosen.sum())
            p, q, r = (t[chosen][rows, (k + i) % 3] for i in range(3))
            m = at[chosen][rows, k] + first
            t = np.concatenate([t[~chosen], np.stack([p, m, r], 1), np.stack([m, q, r], 1)])
            label, depth = (np.concatenate([w[~chosen], w[chosen], w[chosen]]) for w in (label, depth))
        return t, label, depth

    def select(self, field):
        return field(self.v[self.t].mean(1)) < 0

    def paint(self, field, label, depth=0.0, on=None):
        """Give everything inside an outline a label, sunk below the surface by `depth`, optionally only over some labels."""
        self.cut(field)
        chosen = self.select(field)
        if on is not None:
            chosen &= np.isin(self.label, on)
        self.label[chosen], self.depth[chosen] = label, depth

    def groove(self, field, width, label, depth, on, where=None):
        """A gap of constant width along an outline's edge, optionally only where another field is negative."""
        self.cut(lambda p: field(p) - width / 2)
        self.cut(lambda p: field(p) + width / 2)
        chosen = (np.abs(field(self.v[self.t].mean(1))) < width / 2) & np.isin(self.label, on)
        if where is not None:
            chosen &= self.select(where)
        self.label[chosen], self.depth[chosen] = label, depth

    def parts(self):
        """Per label: positions, normals and triangles, with walls joining surfaces at different depths."""
        normal = self.normals(self.v)
        out = {}

        def add(label, v, n, t):
            parts = out.setdefault(label, [[], [], [], 0])
            parts[0].append(v), parts[1].append(n), parts[2].append(t + parts[3])
            parts[3] += len(v)

        edge = np.concatenate([self.t[:, [0, 1]], self.t[:, [1, 2]], self.t[:, [2, 0]]])
        owner = np.tile(np.arange(len(self.t)), 3)
        order = np.lexsort(np.sort(edge, 1).T)
        e, o = np.sort(edge, 1)[order], owner[order]
        pair = np.nonzero((e[:-1] == e[1:]).all(1))[0]
        a, b = o[pair], o[pair + 1]
        step = np.abs(self.depth[a] - self.depth[b]) > 1e-6
        deep = np.where(self.depth[a] > self.depth[b], a, b)[step]
        high = np.where(self.depth[a] > self.depth[b], b, a)[step]
        ends = e[pair][step]
        for label in np.unique(self.label.astype(str)):
            for depth in np.unique(self.depth[self.label == label]):
                t = self.t[(self.label == label) & (self.depth == depth)]
                used, idx = np.unique(t, return_inverse=True)
                add(label, self.v[used] - normal[used] * depth, normal[used], idx.reshape(-1, 3))
            mine = self.label[deep] == label
            if mine.any():
                p, q = ends[mine].T
                inwards = self.v[self.t[deep[mine]]].mean(1) - self.v[self.t[high[mine]]].mean(1)
                top, low = self.depth[high[mine]][:, None], self.depth[deep[mine]][:, None]
                quad = np.stack([self.v[p] - normal[p] * top, self.v[q] - normal[q] * top,
                                 self.v[q] - normal[q] * low, self.v[p] - normal[p] * low], 1)
                n = np.cross(quad[:, 1] - quad[:, 0], quad[:, 3] - quad[:, 0])
                n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
                back = (n * inwards).sum(1) < 0
                quad[back], n[back] = quad[back][:, ::-1], -n[back]
                base = np.arange(len(quad))[:, None] * 4
                add(label, quad.reshape(-1, 3), np.repeat(n, 4, 0), np.concatenate([base + [0, 1, 2], base + [0, 2, 3]]))
        return {k: (np.concatenate(v), np.concatenate(n), np.concatenate(t)) for k, (v, n, t, _) in out.items()}
