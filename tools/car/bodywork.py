"""What every parked car is made of: a body shape given by its own curves, and the features cut into it or stood on it.

Cars point along x, with the rear axle at x = 0, the ground at z = 0 and y to the left. Shapes are built for y >= 0 and mirrored.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

import parts as P
from ex90 import both, curve, curved, line, mirrored, poly, soften, stripes
from surface import Surface, smax, smin

# Per label: which drawn material it joins, its linear colour, opacity, roughness and metalness.
LOOKS = {
    "paint": ("paint", (1, 1, 1), 1, .4, 0),
    "gloss": ("solid", (.006, .006, .007), 1, .10, 0),
    "satin": ("solid", (.010, .010, .011), 1, .38, 0),
    "trim": ("solid", (.020, .020, .021), 1, .62, 0),
    "worn": ("solid", (.032, .033, .034), 1, .74, 0),
    "under": ("solid", (.004, .004, .004), 1, .95, 0),
    "gap": ("solid", (.0025, .0025, .0025), 1, .95, 0),
    "tyre": ("solid", (.013, .013, .013), 1, .86, 0),
    "alloy": ("solid", (.36, .37, .385), 1, .36, .8),
    "dark_alloy": ("solid", (.055, .057, .062), 1, .34, .6),
    "wheel_trim": ("solid", (.22, .225, .235), 1, .45, .2),
    "disc": ("solid", (.16, .15, .145), 1, .45, .7),
    "chrome": ("solid", (.74, .75, .77), 1, .14, 1),
    "mirror": ("solid", (.80, .81, .82), 1, .03, 1),
    "lamp_black": ("solid", (.012, .012, .014), 1, .22, 0),
    "lamp_silver": ("solid", (.42, .43, .45), 1, .26, .8),
    "lamp_white": ("solid", (.70, .72, .74), 1, .3, 0),
    "projector": ("solid", (.10, .115, .13), 1, .04, .35),
    "red": ("solid", (.20, .004, .006), 1, .12, 0),
    "deep_red": ("solid", (.10, .002, .004), 1, .14, 0),
    "glow_red": ("solid", (.50, .016, .016), 1, .2, 0),
    "amber": ("solid", (.62, .16, .012), 1, .2, 0),
    "marker_amber": ("solid", (.58, .20, .015), 1, .16, 0),
    "dest_amber": ("solid", (.75, .36, .02), 1, .16, 0),
    "livery_cream": ("solid", (.64, .61, .52), 1, .16, 0),
    "livery_gold": ("solid", (.50, .33, .03), 1, .18, .18),
    "livery_roof": ("solid", (.50, .51, .50), 1, .34, 0),
    "plate": ("plate", (1, 1, 1), 1, .4, 0),
    "glass": ("glass", (.010, .013, .013), .50, .03, 0),
    "privacy": ("glass", (.006, .007, .008), .84, .03, 0),
    "lens": ("glass", (.10, .11, .12), .10, .03, 0),
    "red_lens": ("glass", (.17, .003, .005), .60, .05, 0),
    "lining": ("cabin", (.050, .050, .051), 1, .95, 0),
    "headlining": ("cabin", (.15, .147, .14), 1, .95, 0),
    "cloth": ("cabin", (.036, .037, .040), 1, .9, 0),
    "cloth_light": ("cabin", (.085, .083, .080), 1, .9, 0),
    "dash": ("cabin", (.020, .020, .021), 1, .7, 0),
    "bus_seat": ("cabin", (.020, .062, .075), 1, .88, 0),
    "bus_pole": ("cabin", (.58, .40, .018), 1, .34, 0),
    "bus_floor": ("cabin", (.036, .038, .042), 1, .86, 0),
}
PAINT = ("paint",)


# How far each of a body's curves is smoothed along its length, so that reflections flow over the points that define it.
EASE = dict(belt=.15, plan=.10, flank=.014, bonnet=.05, nose=.012, nose_plan=.03, tail=.006, tail_plan=.03, roof=.10, cabin_side=.05, cabin_plan=.10, screen=.02, back=.015)


def eased(points, by):
    """A curve through points with its bends spread over about `by`, carrying straight on past its ends."""
    f, (lo, hi) = curve(points), (min(points)[0], max(points)[0])
    reach = max(.3, by * 5)
    x = np.linspace(lo - reach, hi + reach, max(200, int((hi - lo + 2 * reach) / by * 4)))
    step, y = 1e-3, f(x)
    y = np.where(x < lo, f(lo) + (x - lo) * (f(lo + step) - f(lo)) / step, np.where(x > hi, f(hi) + (x - hi) * (f(hi) - f(hi - step)) / step, y))
    spline = CubicSpline(x, gaussian_filter1d(y, by / (x[1] - x[0]), mode="nearest"))
    return lambda q: spline(np.clip(q, x[0], x[-1]))


@dataclass(frozen=True)
class Crease:
    """A pressed line along the side: heights along x, how proud it stands, and how far it fades at each end."""
    path: tuple
    proud: float
    above: float = .10
    below: float = .16
    fade: float = .6
    line: object = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "line", eased(self.path, .10))

    def offset(self, x, z):
        d = z - self.line(x)
        soft = np.hypot(d, .012) - .012  # Pressed steel has no knife edges.
        out = np.clip(1 - soft / np.where(d > 0, self.above, self.below), 0, 1) ** 2
        ends = [p[0] for p in self.path]
        w = np.clip(np.minimum(x - min(ends), max(ends) - x) / self.fade, 0, 1)
        return self.proud * out * w * w * (3 - 2 * w)


@dataclass(frozen=True)
class Shape:
    """A body as curves, each a list of points. Lengths are along x, heights along z, half-widths along y."""
    base: float        # Wheelbase
    radius: float      # Tyre
    arch: float        # Wheel arch
    height: float      # Highest point of the roof
    belt: tuple        # x -> height where glass meets body
    plan: tuple        # x -> half-width at the widest height
    flank: tuple       # z -> how much narrower the lower body is there
    bonnet: tuple      # x -> height of the lower body's top on the centre line
    nose: tuple        # z -> x of the front on the centre line
    nose_plan: tuple   # y -> how far back the front has curved
    tail: tuple        # z -> x of the back on the centre line
    tail_plan: tuple   # y -> how far forward the back has curved
    roof: tuple        # x -> height of the roof on the centre line
    cabin_side: tuple  # Share of the way from belt to roof -> half-width
    cabin_plan: tuple  # x -> change in the cabin's half-width
    screen: tuple      # z -> x of the windscreen on the centre line
    back: tuple        # z -> x of the rear window on the centre line
    creases: tuple = ()
    crown: float = .085        # Curvature of the bonnet across the car
    ridge: float = .012        # Height of the pressed ridges along the bonnet
    roof_crown: float = .05
    roof_edge: float = .045    # Radius where the roof turns into the side
    shoulder: float = .05      # Radius where the bonnet turns into the wing
    front_edge: float = .045
    back_edge: float = .035
    sweep: float = .19         # How far the windscreen curves back at its sides
    back_sweep: float = .10
    flare: tuple = (.010, .05)  # Height and width of the lip round the arches
    floor: float = .20
    spoiler: tuple | None = None  # (x of its rear edge, x where it leaves the roof, thickness)
    f: object = field(init=False)

    def __post_init__(self):
        c = {k: eased(getattr(self, k), by) for k, by in EASE.items()}
        object.__setattr__(self, "c", c)
        object.__setattr__(self, "level", float(c["belt"](self.base * .5)))
        object.__setattr__(self, "half", max(w for _, w in self.plan))
        object.__setattr__(self, "x0", min(x for _, x in self.tail))
        object.__setattr__(self, "x1", max(x for _, x in self.nose))
        object.__setattr__(self, "f", self.solid)

    def wheels(self, x, z):
        return np.minimum(np.hypot(x, z - self.radius), np.hypot(x - self.base, z - self.radius))

    def skin(self, x, z):
        """Half-width of the lower body."""
        lift = np.clip((z - .45) / (self.level - .5), 0, 1)
        out = self.c["plan"](x) + self.c["flank"](z - (self.c["belt"](x) - self.level) * lift)
        for crease in self.creases:
            out = out + crease.offset(x, z)
        tall, wide = self.flare
        return out + tall * np.exp(-(((self.wheels(x, z) - self.arch) / wide) ** 2)) * (z > .1)

    def solid(self, x, y, z):
        a, c = np.abs(y), self.c
        ridges = self.ridge * np.exp(-(((a - self.half * .62) / .11) ** 2)) * np.clip((x - self.base * .85) / .4, 0, 1)
        low = smax(a - self.skin(x, z), z - (c["bonnet"](x) - self.crown * a ** 2 + ridges), self.shoulder)
        low = smax(low, x - (c["nose"](z) - c["nose_plan"](a)), self.front_edge)
        low = smax(low, c["tail"](z) + c["tail_plan"](a) - x, self.back_edge)
        low = smax(low, self.floor - z, .025)
        belt = c["belt"](x)
        q = (z - belt) / (self.height - belt)
        wall = (a - (c["cabin_side"](q) + c["cabin_plan"](x))) * .92
        crown = c["roof"](x) - self.roof_crown * (a / (self.half * .7)) ** 2.5
        fore = (x - (c["screen"](z) - self.sweep * (a / (self.half * .8)) ** 2.2)) * .62
        aft = (c["back"](z) + self.back_sweep * (a / (self.half * .75)) ** 2.4 - x) * .84
        cab = smax(smax(smax(wall, z - crown, self.roof_edge), fore, .03), aft, .022)
        cab = smax(cab, belt - .14 - z, .02)
        if self.spoiler:
            end, start, thick = self.spoiler
            blade = smax(smax(wall, z - crown, self.roof_edge), end + .10 * (a / (self.half * .7)) ** 2.4 - x, .014)
            cab = smin(cab, smax(smax(blade, crown - thick - z, .010), x - start, .02), .008)
        return smin(low, cab, .025)

    # Points on the finished surface.
    def front_x(self, y, z):
        return self._edge(lambda t: (t, y, z), self.base * .5, self.x1 + .3)

    def back_x(self, y, z):
        return self._edge(lambda t: (t, y, z), self.base * .3, self.x0 - .3)

    def side_y(self, x, z):
        return self._edge(lambda t: (x, t, z), self.half * .3, self.half + .3)

    def top_z(self, x, y):
        return self._edge(lambda t: (x, y, t), .7, self.height + .3)

    def _edge(self, at, inside, outside):
        value = lambda t: float(self.f(*[np.array([float(k)]) for k in at(t)])[0])
        if value(inside) > 0 or value(outside) < 0:
            raise ValueError(f"no surface between {at(inside)} and {at(outside)}")
        for _ in range(40):
            mid = (inside + outside) / 2
            inside, outside = (mid, outside) if value(mid) < 0 else (inside, mid)
        return inside

    def normal(self, x, y, z, h=2e-3):
        p = np.array([[x, y, z]], float)
        g = np.array([(self.f(*(p + d).T) - self.f(*(p - d).T))[0] for d in np.eye(3) * h])
        return g / np.linalg.norm(g)


def refine(s, outline, size):
    """
    Split edges near an outline's border until they're shorter than `size`, so that narrow strips aren't missed. Neighbours are
    split along with them, which leaves no gaps for the simplifier to trip over.
    """
    for _ in range(8):
        edges = np.concatenate([s.t[:, [0, 1]], s.t[:, [1, 2]], s.t[:, [2, 0]]])
        nv = len(s.v)
        lo = np.minimum(edges[:, 0], edges[:, 1]).astype(np.int64)
        hi = np.maximum(edges[:, 0], edges[:, 1]).astype(np.int64)
        packed, inverse = np.unique(lo * nv + hi, return_inverse=True)
        k0, k1 = packed // nv, packed % nv
        a, b = s.v[k0], s.v[k1]
        length = np.linalg.norm(a - b, axis=1)
        split = (length > size) & (np.abs(outline((a + b) / 2)) < length * .75)
        if not split.any():
            return
        number = np.where(split, np.cumsum(split) - 1 + nv, -1)
        s.v = np.concatenate([s.v, ((a + b) / 2)[split]])
        m = number[inverse.ravel()].reshape(3, -1).T
        count, t = (m >= 0).sum(1), s.t
        # Turn each triangle so that its split edges come first, or its whole edge last.
        first = np.where(count == 1, m.argmax(1), np.where(count == 2, (m.argmin(1) + 1) % 3, 0))
        turn = (first[:, None] + np.arange(3)) % 3
        (p, q, r), (d, e, f) = np.take_along_axis(t, turn, 1).T, np.take_along_axis(m, turn, 1).T
        new, parent = [t[count == 0]], [np.nonzero(count == 0)[0]]
        for k, corners in ((1, ((p, d, r), (d, q, r))), (2, ((p, d, r), (d, e, r), (d, q, e))), (3, ((p, d, f), (d, q, e), (f, e, r), (d, e, f)))):
            for c in corners:
                new.append(np.stack(c, 1)[count == k]), parent.append(np.nonzero(count == k)[0])
        parent = np.concatenate(parent)
        s.t, s.label, s.depth = np.concatenate(new), s.label[parent], s.depth[parent]


class Car:
    """Collects a car's shell, with its cut details, and the parts that stand on it. `far` leaves out what can't be seen from a distance."""

    def __init__(self, shape, cell, far=False, asymmetric=False, lining_front=None):
        self.shape, self.far, self.asymmetric, self.extras, self.cabin = shape, far, asymmetric, [], []
        self.lining_front = shape.base - .12 if lining_front is None else lining_front
        s = shape
        y0 = -(s.half + .08) if asymmetric else 0
        self.shell = Surface(s.f, (s.x0 - .06, y0, .12), (s.x1 + .06, s.half + .08, s.height + .08), cell, "paint")
        self.fine = cell * .55
        self.shell.paint(lambda p: p[:, 2] - s.floor - .03, "under", 0, PAINT)

    def arches(self):
        """Cuts the wheel arches, through anything already painted there, and hollows out the wells behind them."""
        s, shell = self.shape, self.shell
        side = np.abs if self.asymmetric else (lambda q: q)
        shell.paint(lambda p: np.maximum(s.wheels(p[:, 0], p[:, 2]) - s.arch, s.half * .5 - side(p[:, 1])), "under", .24)
        v = shell.v[shell.t]
        up = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        kept = ~((shell.depth == .24) & (up[:, 2] < -.6 * np.linalg.norm(up, axis=1)))
        shell.t, shell.label, shell.depth = shell.t[kept], shell.label[kept], shell.depth[kept]

    # Outlines, each a signed distance over points on the shell.
    def side(self, outline, inner=.45, which="both"):
        if not self.asymmetric or which == "left":
            return lambda p: np.maximum(outline(p[:, [0, 2]]), self.shape.half * inner - p[:, 1])
        if which == "right":
            return lambda p: np.maximum(outline(p[:, [0, 2]]), self.shape.half * inner + p[:, 1])
        return lambda p: np.maximum(outline(p[:, [0, 2]]), self.shape.half * inner - np.abs(p[:, 1]))

    def back(self, outline, depth=.75, signed=False):
        if self.asymmetric and not signed:
            return lambda p: np.maximum(outline(np.stack([np.abs(p[:, 1]), p[:, 2]], 1)), p[:, 0] - self.shape.x0 - depth)
        return lambda p: np.maximum(outline(p[:, [1, 2]]), p[:, 0] - self.shape.x0 - depth)

    def front(self, outline, depth=.75, signed=False):
        if self.asymmetric and not signed:
            return lambda p: np.maximum(outline(np.stack([np.abs(p[:, 1]), p[:, 2]], 1)), self.shape.x1 - depth - p[:, 0])
        return lambda p: np.maximum(outline(p[:, [1, 2]]), self.shape.x1 - depth - p[:, 0])

    def top(self, outline, above, signed=False):
        if self.asymmetric and not signed:
            return lambda p: np.maximum(outline(np.stack([p[:, 0], np.abs(p[:, 1])], 1)), above - p[:, 2])
        return lambda p: np.maximum(outline(p[:, [0, 1]]), above - p[:, 2])

    def round_front(self, outline, start, k=.8, depth=1.0):
        """Outlines in (y + how far round the corner, z), for lamps that wrap from the nose on to the wing."""
        x = self.shape.x1 - start
        side = np.abs if self.asymmetric else (lambda q: q)
        return lambda p: np.maximum(outline(np.stack([side(p[:, 1]) + k * np.maximum(x - p[:, 0], 0), p[:, 2]], 1)), self.shape.x1 - depth - p[:, 0])

    def round_back(self, outline, start, k=.8, depth=1.0):
        x = self.shape.x0 + start
        side = np.abs if self.asymmetric else (lambda q: q)
        return lambda p: np.maximum(outline(np.stack([side(p[:, 1]) + k * np.maximum(p[:, 0] - x, 0), p[:, 2]], 1)), p[:, 0] - self.shape.x0 - depth)

    def area(self, outline, label, depth=0.0, on=PAINT, detail=False, fine=False):
        if detail and self.far:
            return
        if (fine or detail) and not self.far:
            refine(self.shell, outline, self.fine)
        self.shell.paint(outline, label, 0 if self.far else depth, on)

    def gap(self, outline, width=.0045, depth=.012, on=PAINT, where=None, label="gap"):
        if not self.far:
            self.shell.groove(outline, width, label, depth, on, where)

    def lens(self, outline, label="lens"):
        """A clear cover over a sunken lamp, level with the bodywork."""
        if self.far:
            return
        s = self.shell
        kept = s.select(outline) & (s.depth > 1e-6)
        if not kept.any():
            raise ValueError("no sunken lamp under this lens")
        used, index = np.unique(s.t[kept], return_inverse=True)
        n = s.normals(s.v[used])
        self.add(label, (s.v[used] - n * .001, n, index.reshape(-1, 3)), not self.asymmetric)

    def add(self, label, part, mirror=False):
        """Something standing on the outside."""
        for p in [part, *([P.moved(part, np.diag([1, -1, 1, 1]))] if mirror else [])]:
            self.extras.append((label, p))

    def small(self, label, part, mirror=False):
        if not self.far:
            self.add(label, part, mirror)

    def inside(self, label, part, mirror=False):
        for p in [part, *([P.moved(part, np.diag([1, -1, 1, 1]))] if mirror else [])]:
            self.cabin.append((label, p))

    def shell_parts(self):
        """The shell's surfaces as (label, part) for both sides, with walls round the sunken areas shaded smoothly along their length."""
        s, out = self.shell, []
        normal = s.normals(s.v)
        labels = s.label.astype(str)
        for label in np.unique(labels):
            for depth in np.unique(s.depth[labels == label]):
                used, index = np.unique(s.t[(labels == label) & (s.depth == depth)], return_inverse=True)
                out.append((label, (s.v[used] - normal[used] * depth, normal[used], index.reshape(-1, 3))))
        edge = np.concatenate([s.t[:, [0, 1]], s.t[:, [1, 2]], s.t[:, [2, 0]]])
        owner = np.tile(np.arange(len(s.t)), 3)
        order = np.lexsort(np.sort(edge, 1).T)
        e, o = np.sort(edge, 1)[order], owner[order]
        pair = np.nonzero((e[:-1] == e[1:]).all(1))[0]
        a, b = o[pair], o[pair + 1]
        step = np.abs(s.depth[a] - s.depth[b]) > 1e-6
        deep, high = np.where(s.depth[a] > s.depth[b], a, b)[step], np.where(s.depth[a] > s.depth[b], b, a)[step]
        ends = e[pair][step]
        for key in {(labels[d], s.depth[h], s.depth[d]) for d, h in zip(deep, high)}:
            mine = (labels[deep] == key[0]) & (s.depth[high] == key[1]) & (s.depth[deep] == key[2])
            p, q = ends[mine].T
            n = np.cross(s.v[q] - s.v[p], normal[p])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            back = (n * (s.v[s.t[deep[mine]]].mean(1) - s.v[p])).sum(1) < 0
            p[back], q[back], n[back] = q[back].copy(), p[back].copy(), -n[back]
            used, index = np.unique(np.concatenate([p, q]), return_inverse=True)
            index, k = index.ravel(), len(used)
            smooth = np.zeros((k, 3))
            np.add.at(smooth, index, np.concatenate([n, n]))
            size = np.linalg.norm(smooth, axis=1, keepdims=True)
            smooth = np.where(size > 1e-6, smooth / np.maximum(size, 1e-9), normal[used])
            v = np.concatenate([s.v[used] - normal[used] * key[1], s.v[used] - normal[used] * key[2]])
            i, j = index[:len(p)], index[len(p):]
            t = np.concatenate([np.stack([i, j, j + k], 1), np.stack([i, j + k, i + k], 1)])
            facing = (np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]) * np.concatenate([n, n])).sum(1) < 0
            t[facing] = t[facing][:, [0, 2, 1]]
            out.append((key[0], (v, np.concatenate([smooth, smooth]), t)))
        if self.asymmetric:
            return out
        return out + [(label, P.moved(part, np.diag([1, -1, 1, 1]))) for label, part in out]

    def lining(self):
        """The inside of the shell, seen through the glass."""
        s = self.shell
        middle = s.v[s.t].mean(1)
        kept = ~np.isin(s.label.astype(str), ["glass", "privacy", "under"]) & (middle[:, 2] > .42) & (middle[:, 0] < self.lining_front)
        used, index = np.unique(s.t[kept], return_inverse=True)
        n, part = s.normals(s.v[used]), index.reshape(-1, 3)[:, [0, 2, 1]]
        v = s.v[used] - n * .035
        high = v[part].mean(1)[:, 2] > self.shape.height - .14
        out = []
        for label, mine in (("headlining", high), ("lining", ~high)):
            if not mine.any():
                continue
            keep, index = np.unique(part[mine], return_inverse=True)
            half = (v[keep], -n[keep], index.reshape(-1, 3))
            out.append((label, half))
            if not self.asymmetric:
                out.append((label, P.moved(half, np.diag([1, -1, 1, 1]))))
        return out


def ring(field, width):
    return lambda p: np.abs(field(p)) - width / 2


def grow(outline, by):
    return lambda q: outline(q) - by


def cut(*outlines):
    """Where all the outlines overlap."""
    return lambda q: np.max([o(q) for o in outlines], axis=0)


def disc(at, r):
    return lambda q: np.hypot(q[:, 0] - at[0], q[:, 1] - at[1]) - r


def slats(axis, pitch, width, offset=0.0):
    return lambda q: np.abs(((q[:, axis] - offset) / pitch + .5) % 1 - .5) * pitch - width / 2


def solid_box(centre, size, r, tilt=0.0, cell=None):
    """A rounded box, leaning back by `tilt` radians about y."""
    part = P.box((0, 0, 0), size, r) if cell is None else rounded(size, r, cell)
    c, s = np.cos(tilt), np.sin(tilt)
    return P.moved(part, np.array([[c, 0, -s, centre[0]], [0, 1, 0, centre[1]], [s, 0, c, centre[2]], [0, 0, 0, 1]]))


def rounded(size, r, cell):
    h = np.array(size) / 2 - r

    def f(x, y, z):
        d = [np.abs(q) - w for q, w in zip((x, y, z), h)]
        return np.sqrt(sum(np.maximum(q, 0) ** 2 for q in d)) + np.minimum(np.maximum(np.maximum(d[0], d[1]), d[2]), 0) - r

    pad = np.array(size) / 2 + cell * 1.5
    return Surface(f, -pad, pad, cell, "x").parts()["x"]


# ---- Features. Each takes the car and its own measurements.

def windows(car, outline, pillars, seal=.016, glasses=("glass", "privacy"), pillar=.055, border="gloss", trim=None, reach=.05):
    """
    Side glass inside one dark outline. `pillars` are (x at the belt, lean) from front to back, and the glass behind the first
    takes the second kind.
    """
    level = car.shape.level
    whole = poly(curved(outline, reach))
    car.area(car.side(whole), border, .004, fine=True)
    if trim:
        car.gap(car.side(whole), .009, -.002, ("paint", border), lambda p: p[:, 2] - level - .10, trim)
    edges = [(9, 0), *pillars, (-9, 0)]
    for i, ((a, la), (b, lb)) in enumerate(zip(edges[:-1], edges[1:])):
        pane = lambda q, a=a, la=la, b=b, lb=lb: np.maximum(whole(q) + seal, np.maximum(q[:, 0] - (a + la * (q[:, 1] - level)) + pillar / 2, (b + lb * (q[:, 1] - level)) - q[:, 0] + pillar / 2))
        car.area(car.side(pane), glasses[min(i, 1)], .007, (border,))


def glasshouse(s, rear, drop=.105, lift=.018, pillar=.080):
    """
    The outline of the side windows: up behind the windscreen pillar, along under the roof, down through the points in `rear` and
    forward along the waist.
    """
    edge = lambda z: float(s.c["screen"](z) - s.sweep * (s.c["cabin_side"]((z - s.level) / (s.height - s.level)) / (s.half * .8)) ** 2.2 - pillar)
    low, high = s.level + lift, s.height - drop - .01
    front = [(edge(z), z) for z in np.linspace(low, high, 7)]
    front = [(x, z) for x, z in front if z < s.c["roof"](x) - drop]
    end = rear[0][0]
    along = [(x, float(s.c["roof"](x) - drop)) for x in np.linspace(front[-1][0] - .12, end + .12, 6)]
    back = rear[-1][0]
    waist = [(x, float(s.c["belt"](x) + lift)) for x in np.linspace(back, front[0][0], 7)[1:-1]]
    return front + along + list(rear) + waist


def windscreen(car, foot, head, wide, narrow, band=.035):
    """Glass with a printed dark border. foot and head are x on the centre line; wide and narrow the half-widths at each."""
    s = car.shape
    bow = s.sweep * .82
    edge = [(foot, 0), (foot - bow * .22, wide * .5), (foot - bow * .62, wide * .82), (foot - bow * .98, wide), (head - bow * .42, narrow), (head - bow * .10, narrow * .55), (head, 0)]
    car.area(car.top(poly(both(edge), .025), s.level - .05), "gloss", .003, fine=True)
    inner = poly(both(edge), .025)
    car.area(car.top(lambda q: np.maximum(inner(q) + band, q[:, 0] - foot + .075 + bow * .9 * (np.abs(q[:, 1]) / wide) ** 2), s.level - .05), "glass", .003, ("gloss",))


def rear_window(car, outline, band=.035, glass="glass", r=.035):
    whole = poly(mirrored(outline), r)
    car.area(car.back(whole, .95), "gloss", .004, fine=True)
    clear = grow(whole, band)
    car.area(car.back(clear, .95), glass, .005, ("gloss",))


def wiper(car, y0, z0, y1, z1, back=False):
    """An arm and blade lying on the glass between two points seen from the front or back."""
    at = car.shape.back_x if back else car.shape.front_x
    out = -1 if back else 1
    points = [(y0 + (y1 - y0) * t, z0 + (z1 - z0) * t) for t in np.linspace(0, 1, 6)]
    arm = np.array([(at(abs(y), z) + out * (.020 - .004 * i / 5), y, z) for i, (y, z) in enumerate(points)])
    car.small("trim", P.tube(arm, .0075, 4))


def screen_wipers(car, foot, wide, reach=.62):
    """The pair of wipers parked along the bottom of the windscreen, for a right-hand-drive car."""
    s = car.shape
    for y0, y1 in ((-wide * .62, wide * .12), (wide * .02, wide * .02 + reach)):
        ys = np.linspace(y0, y1, 7)
        xs = foot - .055 - s.sweep * .82 * (np.abs(ys) / wide) ** 2.1 - .05 * np.linspace(0, 1, 7)
        arm = np.array([(x, y, s.top_z(x, abs(y)) + .014) for x, y in zip(xs, ys)])
        car.small("trim", P.tube(arm, .008, 4))
        car.small("trim", P.tube(arm[1:] + [-.022, 0, .010], .006, 4))


def handle(car, x, z, label="paint", length=.20, tall=.030):
    """A bar handle over a shallow scoop in the door."""
    if car.far:
        return
    car.area(car.side(poly([(x - .055, z - .034), (x + .062, z - .034), (x + .062, z + .026), (x - .055, z + .026)], .028)), "paint", .014)
    s = car.shape
    xs = np.linspace(x - length / 2, x + length / 2, 8)
    bow = .017 + .012 * np.sin(np.linspace(0, np.pi, 8)) ** .6
    ys = np.array([s.side_y(k, z) for k in xs]) + bow - .010
    v, n, t = [], [], []
    section = [(-tall / 2, -.008), (-tall / 2 * .8, .006), (0, .011), (tall / 2 * .8, .006), (tall / 2, -.008)]
    for i, (px, py) in enumerate(zip(xs, ys)):
        shrink = .62 if i in (0, len(xs) - 1) else 1
        for dz, dy in section:
            v.append((px, py + dy * shrink, z + dz * shrink))
            m = np.array([(-.5 if i == 0 else .5 if i == len(xs) - 1 else 0), max(dy, 0) * 60 + .25, dz * 45])
            n.append(m / np.linalg.norm(m))
    k = len(section)
    for i in range(len(xs) - 1):
        for j in range(k - 1):
            a = i * k + j
            t += [(a, a + 1, a + k), (a + 1, a + k + 1, a + k)]
    v, n, t = np.array(v), np.array(n), np.array(t)
    wrong = (np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]) * n[t].mean(1)).sum(1) < 0
    t[wrong] = t[wrong][:, [0, 2, 1]]
    car.add(label, (v, n, t), True)


def mirror(car, x, z, size=(.085, .115, .070), shell="paint", reach=.10, square=2.7):
    """A door mirror on an arm, with its glass facing back. A higher `square` makes a boxier one."""
    s = car.shape
    root = s.side_y(x, z - .06)
    c, (w, d, h) = np.array([x + .02, root + reach, z]), size

    def f(px, py, pz):
        u, v, t = (px - c[0]) / w, (py - c[1]) / d, (pz - c[2] - .10 * (py - c[1])) / h
        ball = (np.abs(u) ** (square - .2) + np.abs(v) ** (square + .3) + np.abs(t) ** square) ** (1 / square) - 1
        head = smax(ball * h, c[0] - w * .55 - px, .010)
        arm = smax(np.maximum(np.abs(px - c[0] - .01) - .038, np.abs(pz - c[2] + h * .72 + .10 * (c[1] - py)) - .017), smax(root - .05 - py, py - c[1] - .01, .01), .012)
        return smin(head, arm, .012)

    cell = .032 if car.far else .013
    m = Surface(f, (c[0] - w * .55 - .03, root - .06, c[2] - h * 1.7), (c[0] + w + .03, c[1] + d + .03, c[2] + h * 1.4), cell, shell)
    if not car.far:
        m.paint(lambda p: p[:, 2] - (c[2] - h * .46 + .10 * (p[:, 1] - c[1])), "trim")
        m.paint(lambda p: p[:, 0] - (c[0] - w * .52), "trim")
        glass = lambda p: np.maximum(np.maximum(p[:, 0] - (c[0] - w * .5), np.abs(p[:, 1] - c[1]) - d * .80), np.abs(p[:, 2] - c[2] - .10 * (p[:, 1] - c[1])) - h * .74)
        m.paint(glass, "mirror", .004, ("trim",))
    for label, part in m.parts().items():
        car.add(label, part, True)


def plate(car, x, z, back, lean=0.0, y=0.0):
    """A number plate standing just proud of the surface, over a dark edge."""
    out = -1 if back else 1
    m = P.frame((0, out, 0), (-out * lean, 0, 1), (x + out * .004, y, z))
    w, h = .26, .0555
    u = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)
    # The left half of the texture is a white plate and the right half a yellow one.
    v, n, t = P.moved((np.array([(-w, -h, .001), (w, -h, .001), (w, h, .001), (-w, h, .001)]), np.tile([0., 0, 1], (4, 1)), np.array([(0, 1, 2), (0, 2, 3)])), m)
    car.extras.append(("plate", (v, n, t, np.stack([u[:, 0] * .498 + (.501 if back else .001), u[:, 1]], 1))))
    car.small("trim", P.moved(P.flat(P.extrude(P.Polygon([(-w - .004, -h - .004), (w + .004, -h - .004), (w + .004, h + .004), (-w - .004, h + .004)]), .010)), m @ np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, -.0105], [0, 0, 0, 1]], float)))


def projector(car, y, z, r, sink=.012, ring_label="lamp_silver", core="projector", mirror_it=True, tilt=.35):
    """A round lamp unit standing in a headlamp: a domed lens in a bright ring."""
    if car.far:
        return
    s = car.shape
    x = s.front_x(y, z)
    n = s.normal(x, y, z)
    axis = np.array([1, n[1] * tilt, 0.0])
    axis /= np.linalg.norm(axis)
    at = np.array([x, y, z]) - n * sink
    side = np.cross(axis, [0, 0, 1])
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = side, axis, np.cross(side, axis), at
    car.add(core, P.moved(P.lathe([(r * .98, -.004), (r * .85, .004), (r * .55, .0095), (.0001, .012)], 14), m), mirror_it)
    car.add(ring_label, P.moved(P.lathe([(r * 1.22, -.02), (r * 1.22, .004), (r * 1.12, .009), (r, .004), (r * .96, -.006)], 14), m), mirror_it)


def fin(car, x, z_lift=.0):
    """A small roof aerial."""
    s = car.shape
    shape = P.Polygon([(-.085, -.02), (.075, -.02), (.055, .006), (-.02, .042), (-.070, .050)])
    m = P.flat(P.extrude(shape, .026))
    car.small("gloss", P.moved(m, P.frame((1, 0, 0), (0, 0, 1), (x, .013, s.top_z(x, 0) + z_lift))))


def rod(car, x, length=.32, lean=.9):
    z = car.shape.top_z(x, 0)
    car.small("trim", P.tube([(x, 0, z), (x - length * np.sin(lean), 0, z + length * np.cos(lean))], .0045, 4))
    car.small("trim", P.moved(P.lathe([(.022, -.01), (.018, .012), (.0001, .016)], 8), np.array([[1, 0, 0, x], [0, 0, -1, 0], [0, 1, 0, z], [0, 0, 0, 1]], float)))


def rails(car, start, end, inset=.055, label="satin", lift=.036):
    """Roof bars along both sides."""
    s = car.shape
    x = np.linspace(start, end, 14)
    share = np.minimum(1, np.minimum(start - x, x - end) / .10) ** .6
    y = np.array([s.c["cabin_side"](1.0) + s.c["cabin_plan"](k) - inset for k in x])
    z = np.array([s.top_z(k, j) for k, j in zip(x, y)])
    car.small(label, P.tube(np.stack([x, y, z - .006 + lift * share], 1), .013, 6), True)


def fuel_flap(car, x, z, r=.075):
    car.gap(car.side(poly([(x - r, z - r), (x + r, z - r), (x + r, z + r), (x - r, z + r)], r * .55)), .0035, .008)


def arch_band(car, width, label="worn", depth=-.006, low=None):
    """Plastic cladding round the arches, joined along the sill below `low`, a curve of height along x."""
    s = car.shape
    band = lambda p: np.maximum(s.wheels(p[:, 0], p[:, 2]) - s.arch - width, s.half * .5 - p[:, 1])
    car.area(band, label, depth, ("paint",))
    if low:
        height = curve(low)
        car.area(lambda p: p[:, 2] - height(p[:, 0]), label, depth, ("paint",))


def bulkhead(car, x):
    """The wall behind a van's seats."""
    if not car.far:
        s = car.shape
        wide = s.half * .81
        wall = P.extrude(P.Polygon([(-wide, .40), (wide, .40), (wide, s.height - .12), (-wide, s.height - .12)]), .04)
        car.inside("lining", P.moved(P.flat(wall), P.frame((0, 1, 0), (0, 0, 1), (x, 0, 0))))


def seats(car, rows, belt, back_row=True, light=False, bench=1.16):
    """Front seats, a back bench, dashboard and steering wheel. rows are x of the front and back seat hips."""
    car.seat = (rows[0], belt + .06)  # The driver's hips, and the top of the seat back.
    if car.far:
        return
    label, s = "cloth_light" if light else "cloth", car.shape
    front = rows[0]
    top = belt + .06
    x, y, wide = front, .37, .50
    car.inside(label, solid_box((x + .16, y, .44), (.52, wide, .17), .06, cell=.055), True)
    car.inside(label, solid_box((x - .16, y, (top + .42) / 2 + .02), (.15, wide * .96, top - .38), .06, .30, cell=.05), True)
    car.inside(label, solid_box((x - .285, y, top + .115), (.10, .27, .17), .045, .22, cell=.04), True)
    for side in (-.055, .055):
        car.inside("dash", P.tube([(x - .27, y + side, top - .03), (x - .285, y + side, top + .06)], .006, 4), True)
    if back_row:
        x = rows[1]
        car.inside(label, solid_box((x + .20, 0, .46), (.50, bench, .18), .06, cell=.07))
        car.inside(label, solid_box((x - .15, 0, (top + .44) / 2), (.15, bench, top - .44), .06, .38, cell=.07))
        for y in (.36, 0, -.36):
            car.inside(label, solid_box((x - .29, y, top + .045), (.09, .25, .13), .04, .3, cell=.04))
    dash = s.c["screen"](belt + .02) - .34
    wide = s.half - .13
    car.inside("dash", solid_box((dash, 0, belt - .135), (.42, wide * 2, .22), .08, cell=.07))
    car.inside("dash", solid_box((dash - .05, -.37, belt - .02), (.22, .34, .09), .035, cell=.04))
    turn = P.lathe([(.185 + .014 * np.cos(a), .014 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 7)], 22, 80)
    lean = np.array([-.90, 0, .42]) / np.hypot(.90, .42)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = (0, 1, 0), lean, np.cross((0, 1, 0), lean), (dash - .36, -.37, belt - .10)
    car.inside("dash", P.moved(turn, m))
    hub = P.flat(P.extrude(P.Polygon([(-.175, .022), (-.05, .045), (.05, .045), (.175, .022), (.175, -.01), (.05, -.05), (.02, -.17), (-.02, -.17), (-.05, -.05), (-.175, -.01)]), .03))
    upright = np.array([[1, 0, 0, 0], [0, 0, 1, -.02], [0, 1, 0, 0], [0, 0, 0, 1]], float)
    car.inside("dash", P.moved(hub, m @ upright))
    car.inside("lining", solid_box(((front + s.base) / 2 - .5, 0, .30), (s.base, s.half * 1.7, .10), .03, cell=.2))
    mirror_x = s.c["screen"](s.height - .16) - .10
    car.inside("dash", solid_box((mirror_x, 0, s.height - .175), (.03, .22, .06), .012, cell=.02))
