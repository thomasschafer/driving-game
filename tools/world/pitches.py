"""Sports grounds: football and rugby pitches with their goals, and hard courts with nets and fences."""
import numpy as np
from shapely.geometry import LineString
from shapely.ops import substring

from furniture import spin
from kit import Frame, flat_polygon

LINE, NET, POST, MESH = (.62, .62, .60), (.05, .06, .05), (.75, .75, .73), (.09, .15, .11)
HARD = ("tennis", "basketball", "netball", "multi", "hockey", "field_hockey")


class Field:
    """A pitch's own axes: x along its length and y across it, from its middle."""

    def __init__(self, shape):
        c = np.array(shape.minimum_rotated_rectangle.exterior.coords)[:-1]
        a, b = c[1] - c[0], c[2] - c[1]
        if np.linalg.norm(a) < np.linalg.norm(b):
            a, b = b, a
        self.middle, self.long, self.wide = c.mean(0), float(np.linalg.norm(a)), float(np.linalg.norm(b))
        self.x, self.y = a / max(self.long, 1e-6), b / max(self.wide, 1e-6)

    def at(self, x, y):
        return self.middle + self.x * x + self.y * y


def lined(batch, height, field, points, wide=.09, closed=False):
    pts = [field.at(*p) for p in points]
    line = LineString([*pts, pts[0]] if closed else pts)
    flat_polygon(batch, "marking", line.segmentize(2.0).buffer(wide / 2, cap_style="flat", join_style="mitre"), lambda p: height(p) + .012, LINE)


def goal(batch, height, field, x, wide, tall, rugby):
    """A pair of posts and a bar. Returns the lines that stop a car."""
    ends = [field.at(x, s * wide / 2) for s in (-1, 1)]
    z = float(height(ends).max())
    for p in ends:
        spin(batch, "paint", p, z, [(.06, -.4), (.06, tall if not rugby else 9.0)], POST, 6)
    f = Frame(batch, ends[0], ends[1] - ends[0], z)
    bar = 3.0 if rugby else tall
    f.box("paint", 0, wide, bar - .1, bar, -.05, .05, POST, "ftb"), Frame(batch, ends[1], ends[0] - ends[1], z).rect("paint", 0, wide, bar - .1, bar, .05, POST)
    return [LineString([p - field.x * .1, p + field.x * .1]) for p in ends] if rugby else [LineString(ends)]


def court(batch, height, field, across):
    """The lines of one hard court, and its net."""
    out, l, w = [], 11.885, 5.485
    turned = lambda a, b: (a, across + b)
    lined(batch, height, field, [turned(-l, -w), turned(l, -w), turned(l, w), turned(-l, w)], .06, True)
    for s in (-1, 1):
        lined(batch, height, field, [turned(-l, s * 4.115), turned(l, s * 4.115)], .06), lined(batch, height, field, [turned(s * 6.4, -4.115), turned(s * 6.4, 4.115)], .06)
    lined(batch, height, field, [turned(-6.4, 0), turned(6.4, 0)], .06)
    a, b = field.at(*turned(0, -6.4)), field.at(*turned(0, 6.4))
    z = float(height([a, b]).mean())
    for p, q in ((a, b), (b, a)):
        Frame(batch, p, q - p, z).rect("metal", 0, 12.8, .05, .92, .01, NET), Frame(batch, p, q - p, z).rect("plain", 0, 12.8, .88, .96, .015, LINE)
    out.append(LineString([a, b]))
    return out


def lay_out(batch, layout, height):
    """Mark and fence every pitch. Returns the lines that cars can't cross."""
    lines = []
    for shape, sport in layout.pitches:
        field = Field(shape)
        if not batch.near(field.middle, field.long):
            continue
        if sport in ("soccer", "rugby_union") and field.long > 40:
            rugby, l, w = sport != "soccer", min(field.long / 2 - 2, 52), min(field.wide / 2 - 2, 34)
            lined(batch, height, field, [(-l, -w), (l, -w), (l, w), (-l, w)], .1, True), lined(batch, height, field, [(0, -w), (0, w)], .1)
            for s in (-1, 1):
                if rugby:
                    lined(batch, height, field, [(s * (l - 22), -w), (s * (l - 22), w)], .1)
                else:
                    k = min(20.15, w * .6)
                    lined(batch, height, field, [(s * l, -k), (s * (l - 16.5), -k), (s * (l - 16.5), k), (s * l, k)], .1)
                lines += goal(batch, height, field, s * l, 5.6 if rugby else 7.32, 2.44, rugby)
            if not rugby:
                lined(batch, height, field, [(np.cos(a) * 9.15, np.sin(a) * 9.15) for a in np.linspace(0, 2 * np.pi, 33)[:-1]], .1, True)
        elif sport in HARD and field.long > 20:
            # Several courts are often mapped as one, side by side.
            turn = Field(shape)
            if field.long > 34:
                turn.x, turn.y, turn.long, turn.wide = field.y, field.x, field.wide, field.long
            count = max(1, int(turn.wide // 15.5))
            if sport == "tennis" and turn.long > 25:
                for k in range(count):
                    lines += court(batch, height, turn, turn.wide * ((k + .5) / count - .5), sport)
            lines += cage(batch, shape, height)
    return lines


def cage(batch, shape, height):
    """A tall wire fence round a court, seen as posts and rails with a few strands between them."""
    ring = shape.minimum_rotated_rectangle.buffer(.4, join_style="mitre").exterior
    n = max(4, round(ring.length / 3.4))
    pts = [np.array(ring.interpolate(k / n, normalized=True).coords[0]) for k in range(n + 1)]
    z = height(pts)
    for p, q, a, b in zip(pts[:-1], pts[1:], z[:-1], z[1:]):
        if not batch.near(p):
            continue
        wide = float(np.linalg.norm(q - p))
        spin(batch, "metal", p, float(a), [(.035, -.1), (.035, 2.8)], MESH, 5)
        for x, y, lo, hi in ((p, q, a, b), (q, p, b, a)):
            f = Frame(batch, x, y - x, lo)
            f.u = np.array([*(y - x), hi - lo]) / wide
            for v in (.05, .55, 1.1, 1.65, 2.2, 2.72):
                f.rect("metal", 0, wide, v, v + (.045 if v in (.05, 2.72) else .02), .01, MESH)
    # A gate stands open at one corner.
    path = LineString(pts)
    return [substring(path, 1.6, path.length)] if path.length > 10 else [path]
