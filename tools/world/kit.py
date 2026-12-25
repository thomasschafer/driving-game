"""Batched geometry building. Coordinates are world metres (x east, y north, z up); UVs are in metres unless a caller says otherwise."""
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import mapbox_earcut as earcut
from shapely.geometry import Polygon

# The world is drawn in square blocks this many metres across, four to a tile.
BLOCK = 128.0


# How big a piece of the world each repeating texture covers, in metres.
SIZES = {name: np.array(entry["size"], "f4") for name, entry in json.loads((Path(__file__).resolve().parents[2] / "public" / "assets" / "textures" / "textures.json").read_text()).items()}


THIN = .13                    # Metres.


def block_of(points):
    """Which block each point is in."""
    return np.floor(np.asarray(points)[..., :2] / BLOCK).astype(int)


def across(a, b):
    """The cross product of two vectors, many times quicker than numpy's for one pair."""
    (ax, ay, az), (bx, by, bz) = a.tolist(), b.tolist()
    return np.array([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx])


class Batch:
    """
    Collects quads and triangles per material. With a tile, everything around it is built as well, for the light and the walls
    that show, but kept apart in `around`: a piece belongs to the tile that its middle is in, unless `owned` says otherwise.
    """

    def __init__(self, tile=None):
        self.data, self.around, self.bounds, self.owned = {}, {}, tile.bounds if tile is not None else None, None
        # Away from the drives round the town, thin things are drawn as their fronts alone.
        self.fine = True

    def holds(self, x, y):
        if self.bounds is None:
            return True
        x0, y0, x1, y1 = self.bounds
        return x0 <= x < x1 and y0 <= y < y1

    def near(self, point, margin=8.0):
        """Whether something at a point could be in the tile. Small things further off than this needn't be built at all."""
        if self.bounds is None:
            return True
        x0, y0, x1, y1 = self.bounds
        return x0 - margin <= point[0] < x1 + margin and y0 - margin <= point[1] < y1 + margin

    @contextmanager
    def whole(self, point):
        """Keep everything added meanwhile together, in the tile that holds a point."""
        before, self.owned = self.owned, self.holds(*point[:2])
        try:
            yield self.owned
        finally:
            self.owned = before

    def add(self, material, position, normal, uv, index, tint=(1, 1, 1), extra=1.0):
        n, position = len(position), np.asarray(position, "f8")
        if not n:
            return
        mine = self.owned if self.owned is not None else self.bounds is None or self.holds(*((position[:, :2].min(0) + position[:, :2].max(0)) / 2).tolist())
        uv = np.asarray(uv, "f8")
        if material in SIZES:
            # Whole pictures make no difference to what's seen, and small numbers take less room in the file.
            uv = uv - np.floor(uv.min(0) / SIZES[material]) * SIZES[material]
        colour = np.empty((n, 4), "f4")
        colour[:, :3], colour[:, 3] = tint, extra
        (self.data if mine else self.around).setdefault(material, []).append((position, np.asarray(normal, "f4"), np.asarray(uv, "f4"), colour, np.asarray(index, "i8")))

    def parts(self, data=None):
        out = {}
        for material, items in (self.data if data is None else data).items():
            base, index = 0, []
            for p, *_, t in items:
                index.append(t + base)
                base += len(p)
            position, normal, uv, colour = (np.concatenate([i[k] for i in items]) for k in range(4))
            out[material] = dict(position=position, normal=normal, uv=uv, colour=colour, index=np.concatenate(index))
        return out


class Frame:
    """A wall's own axes: u along it, v up, w out towards the viewer."""

    def __init__(self, batch, origin, along, z):
        self.batch = batch
        self.u = np.array([*along, 0.0]) / np.linalg.norm(along)
        self.v = np.array([0.0, 0.0, 1.0])
        self.w = np.cross(self.u, self.v)
        self.o = np.array([*origin, z], float)

    def at(self, u, v, w=0.0):
        u, v, w = np.broadcast_arrays(u, v, w)
        return self.o + u[..., None] * self.u + v[..., None] * self.v + w[..., None] * self.w

    def shifted(self, u=0.0, v=0.0, w=0.0):
        other = Frame.__new__(Frame)
        other.batch, other.u, other.v, other.w, other.o = self.batch, self.u, self.v, self.w, self.at(u, v, w)
        return other

    def turned(self, sign):
        """The same corner facing sideways: sign +1 looks along +u, -1 along -u."""
        other = Frame.__new__(Frame)
        other.batch, other.v, other.o = self.batch, self.v, self.o
        other.u, other.w = -self.w * sign, self.u * sign
        return other

    def quad(self, material, corners, tint=(1, 1, 1), uv=None, extra=1.0):
        """Four (u, v, w) corners, anticlockwise seen from the front."""
        c = np.asarray(corners, float)
        p = self.at(c[:, 0], c[:, 1], c[:, 2])
        n = across(p[1] - p[0], p[3] - p[0])
        size = np.sqrt(n @ n)
        if size < 1e-10:
            n = across(p[2] - p[1], p[3] - p[1])
            size = max(np.sqrt(n @ n), 1e-10)
        n = n / size
        if uv is None:
            # Project on to the axes that best face the quad, so textures keep their scale.
            a, b = p[1] - p[0], p[3] - p[0]
            a = a / max(np.sqrt(a @ a), 1e-9)
            b = across(n, a)
            uv = np.stack([(p - self.o) @ a + c[0, 0] * (abs(a @ self.u) > .5), (p - self.o) @ b + c[0, 1] * 0], 1)
        self.batch.add(material, p, np.repeat(n[None], 4, 0), uv, [[0, 1, 2], [0, 2, 3]], tint, extra)

    def rect(self, material, u0, u1, v0, v1, w=0.0, tint=(1, 1, 1), uv=None, extra=1.0):
        if u1 - u0 < 1e-4 or v1 - v0 < 1e-4:
            return
        self.quad(material, [(u0, v0, w), (u1, v0, w), (u1, v1, w), (u0, v1, w)], tint, uv if uv is not None else [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], extra)

    def box(self, material, u0, u1, v0, v1, w0, w1, tint=(1, 1, 1), faces="fltrb"):
        """A box standing off the wall. Faces: front, left, right, top, bottom."""
        if not self.batch.fine and w1 - w0 < THIN and "f" in faces:
            faces = "f"
        if "f" in faces:
            self.rect(material, u0, u1, v0, v1, w1, tint)
        if "l" in faces:
            self.quad(material, [(u0, v0, w0), (u0, v0, w1), (u0, v1, w1), (u0, v1, w0)], tint, [(w0, v0), (w1, v0), (w1, v1), (w0, v1)])
        if "r" in faces:
            self.quad(material, [(u1, v0, w1), (u1, v0, w0), (u1, v1, w0), (u1, v1, w1)], tint, [(w1, v0), (w0, v0), (w0, v1), (w1, v1)])
        if "t" in faces:
            self.quad(material, [(u0, v1, w1), (u1, v1, w1), (u1, v1, w0), (u0, v1, w0)], tint, [(u0, w1), (u1, w1), (u1, w0), (u0, w0)])
        if "b" in faces:
            self.quad(material, [(u0, v0, w0), (u1, v0, w0), (u1, v0, w1), (u0, v0, w1)], tint, [(u0, w0), (u1, w0), (u1, w1), (u0, w1)])

    def wall(self, material, u0, u1, v0, v1, holes=(), w=0.0, tint=(1, 1, 1), extra=1.0):
        """A flat wall with rectangular openings (u0, u1, v0, v1)."""
        us = sorted({u0, u1, *(np.clip(x, u0, u1) for h in holes for x in h[:2])})
        vs = sorted({v0, v1, *(np.clip(x, v0, v1) for h in holes for x in h[2:4])})
        for a, b in zip(us[:-1], us[1:]):
            start = None
            for c, d in zip(vs[:-1], vs[1:]):
                mu, mv = (a + b) / 2, (c + d) / 2
                open_ = any(h[0] < mu < h[1] and h[2] < mv < h[3] for h in holes)
                if open_ and start is not None:
                    self.rect(material, a, b, start, c, w, tint, extra=extra)
                    start = None
                elif not open_ and start is None:
                    start = c
            if start is not None:
                self.rect(material, a, b, start, v1, w, tint, extra=extra)

    def polygon(self, material, points, w=0.0, tint=(1, 1, 1), extra=1.0):
        """A flat (u, v) outline facing out."""
        shape = Polygon(points)
        if shape.exterior.is_ccw is False:
            points = points[::-1]
        c = np.asarray(points, float)
        t = earcut.triangulate_float64(c, np.array([len(c)], "u4")).reshape(-1, 3)
        a, b, d = c[t[:, 0]], c[t[:, 1]], c[t[:, 2]]
        back = (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0]) < 0
        t[back] = t[back][:, [0, 2, 1]]
        p = self.at(c[:, 0], c[:, 1], w)
        self.batch.add(material, p, np.repeat(self.w[None], len(p), 0), c, t, tint, extra)


def polygons(shape):
    """Every polygon in a shape, however deeply it's nested in collections."""
    if shape.geom_type == "Polygon":
        return [] if shape.is_empty else [shape]
    return [p for g in getattr(shape, "geoms", []) for p in polygons(g)]


def flat_polygon(batch, material, shape, height, tint=(1, 1, 1), extra=1.0, lift=0.0, angle=0.0):
    """Lay a (possibly holed) polygon on a surface: height(xy) gives z for each vertex and normals follow it."""
    for g in polygons(shape):
        if g.area < 1e-4:
            continue
        rings = [np.array(r.coords)[:-1, :2] for r in (g.exterior, *g.interiors)]
        c = np.concatenate(rings)
        t = earcut.triangulate_float64(c, np.cumsum([len(r) for r in rings]).astype("u4")).reshape(-1, 3)
        a, b, d = c[t[:, 0]], c[t[:, 1]], c[t[:, 2]]
        back = (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0]) < 0
        t[back] = t[back][:, [0, 2, 1]]
        h, e = height(c), .4
        gx = (height(c + [e, 0]) - height(c - [e, 0])) / (2 * e)
        gy = (height(c + [0, e]) - height(c - [0, e])) / (2 * e)
        n = np.stack([-gx, -gy, np.ones(len(c))], 1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        cos, sin = np.cos(angle), np.sin(angle)
        uv = np.stack([c[:, 0] * cos + c[:, 1] * sin, -c[:, 0] * sin + c[:, 1] * cos], 1)
        batch.add(material, np.column_stack([c, h + lift]), n, uv, t, tint, extra)
