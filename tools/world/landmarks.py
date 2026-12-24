"""Buildings that deserve their own model."""
import numpy as np
from shapely.geometry import Polygon

from kit import Frame, flat_polygon

STUCCO, STONE, LEAD = (.93, .92, .88), (.70, .66, .57), (.32, .34, .36)


def pepperpot(batch, b, ground):
    """The old town hall of 1814: an arcaded ground floor, a white upper room and a clock cupola."""
    poly = Polygon(b["poly"]).simplify(.15)
    poly = poly if poly.exterior.is_ccw else Polygon(poly.exterior.coords[::-1])
    pts = np.array(poly.exterior.coords)[:-1]
    arcade, top = 3.3, 6.9
    for p, q in zip(pts, np.roll(pts, -1, 0)):
        w = float(np.linalg.norm(q - p))
        f = Frame(batch, p, q - p, ground)
        n = max(1, round(w / 2.6))
        bay = w / n
        for i in range(n):
            u0, u1 = i * bay, (i + 1) * bay
            pier, spring, r = min(.32, bay * .16), 1.9, (bay - 2 * min(.32, bay * .16)) / 2
            c = (u0 + u1) / 2
            arch = [(c + r * np.cos(t), spring + min(r, arcade - spring - .25) * np.sin(t)) for t in np.linspace(0, np.pi, 13)]
            for depth, face in ((0, 1), (-.42, -1)):
                g = f.shifted(0, 0, depth)
                shapes = [[(u0, 0), (c - r, 0), (c - r, spring), (u0, spring)], [(c + r, 0), (u1, 0), (u1, spring), (c + r, spring)],
                          [(u0, spring), *arch[::-1], (u1, spring), (u1, arcade), (u0, arcade)]]
                for s in shapes:
                    if face > 0:
                        g.polygon("render", s, 0, STUCCO)
                    else:
                        m = f.shifted(w, 0, depth)
                        m.u, m.w = -f.u, -f.w
                        m.polygon("render", [(w - a, z) for a, z in s][::-1], 0, STUCCO)
            rim = [(c + r, 0), *arch, (c - r, 0)]
            for a, d in zip(rim[:-1], rim[1:]):
                f.quad("render", [(a[0], a[1], 0), (d[0], d[1], 0), (d[0], d[1], -.42), (a[0], a[1], -.42)][::-1], STUCCO)
            if bay > 1.6:
                ww, v0, v1 = .52, 4.15, 5.75
                f.wall("render", u0, u1, arcade, top, [(c - ww, c + ww, v0, v1)], 0, STUCCO)
                from facade import WHITE, window
                import random
                window(f, c - ww, c + ww, v0, v1, "sash", WHITE, random.Random(i))
                f.box("plain", c - ww - .1, c + ww + .1, v1, v1 + .12, 0, .06, STUCCO, "flrtb")
            else:
                f.wall("render", u0, u1, arcade, top, (), 0, STUCCO)
        f.box("plain", -.04, w + .04, arcade - .02, arcade + .16, 0, .09, STUCCO, "flrtb")
        f.box("plain", -.12, w + .12, top - .10, top + .18, 0, .22, STUCCO, "flrtb")
    flat = lambda z: (lambda p: np.full(len(np.atleast_2d(p)), ground + z))
    flat_polygon(batch, "pavers", poly, flat(.01))
    ceiling = Polygon(poly.exterior.coords)
    for g in [ceiling]:
        c = np.array(g.exterior.coords)[:-1]
        f = Frame(batch, c[0], c[1] - c[0], ground)
        centre = c.mean(0)
        for p, q in zip(c, np.roll(c, -1, 0)):
            batch.add("render", [[*p, ground + arcade - .02], [*centre, ground + arcade - .02], [*q, ground + arcade - .02]], [[0, 0, -1]] * 3, [p, centre, q], [[0, 1, 2]], (.6, .58, .54))
    # Low hipped roof up to the cupola.
    centre = np.array(poly.centroid.coords[0])
    r0, base = 1.05, top + 1.25
    ring = [centre + r0 * np.array([np.cos(t), np.sin(t)]) for t in np.linspace(0, 2 * np.pi, 65)[:-1]]
    eave = np.array(poly.buffer(.2, join_style="mitre").exterior.segmentize(.6).coords)[:-1]
    near = np.array([centre + r0 * (e - centre) / np.linalg.norm(e - centre) for e in eave])
    for a, d, e, g in zip(eave, np.roll(eave, -1, 0), np.roll(near, -1, 0), near):
        quad = np.array([[*a, ground + top + .18], [*d, ground + top + .18], [*e, ground + base], [*g, ground + base]])
        n = np.cross(quad[1] - quad[0], quad[3] - quad[0])
        if n[2] < 0:
            quad, n = quad[::-1], -n
        long = np.linalg.norm(e - d)
        batch.add("slate", quad, [n / np.linalg.norm(n)] * 4, [(0, 0), (np.linalg.norm(d - a), 0), (np.linalg.norm(d - a), long), (0, long)], [[0, 1, 2], [0, 2, 3]], (.9, .9, .92))
    # Cupola: clock stage, open lantern, dome and weathervane.
    octagon = [centre + 1.02 / np.cos(np.pi / 8) * np.array([np.cos(t), np.sin(t)]) for t in np.pi / 8 + np.arange(8) * np.pi / 4]
    for i, (p, q) in enumerate(zip(octagon, octagon[1:] + octagon[:1])):
        w = float(np.linalg.norm(q - p))
        f = Frame(batch, p, q - p, ground + base - .25)
        f.wall("plain", 0, w, 0, 1.75, (), 0, STUCCO)
        f.box("plain", -.05, w + .05, 1.62, 1.78, 0, .12, STUCCO, "flrtb")
        if i % 2 == 1:
            circle = lambda r, d, material, tint: f.polygon(material, [(w / 2 + r * np.cos(t), .92 + r * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 33)[:-1]], d, tint)
            circle(.37, .02, "plain", (.02, .02, .022)), circle(.335, .028, "plain", (.88, .87, .82))
            for t, length, wide in ((np.radians(90 - 305), .20, .022), (np.radians(90 - 60), .29, .016)):
                d, s = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)]) * wide
                tip, m = np.array([w / 2, .92]) + d * length, np.array([w / 2, .92]) - d * .05
                f.polygon("plain", [m - s, tip - s * .5, tip + s * .5, m + s], .034, (.01, .01, .01))
        else:
            f.box("plain", w / 2 - .22, w / 2 + .22, .45, 1.35, 0, .02, (.10, .11, .11), "flrtb")
        rings = [(1.10, 1.78)] + [(1.05 * np.cos(t), 1.80 + .95 * np.sin(t)) for t in np.linspace(0, np.pi / 2 - .12, 8)]
        a0, a1 = [np.arctan2(*(c - centre)[::-1]) for c in (p, q)]
        for (r, z), (s, y) in zip(rings[:-1], rings[1:]):
            v = np.array([[*(centre + r0_ * np.array([np.cos(a), np.sin(a)])), ground + base - .25 + zz] for r0_, a, zz in ((r, a0, z), (r, a1, z), (s, a1, y), (s, a0, y))])
            n = np.cross(v[1] - v[0], v[3] - v[0])
            batch.add("lead", v, [n / max(np.linalg.norm(n), 1e-9)] * 4, [(0, 0), (1, 0), (1, 1), (0, 1)], [[0, 1, 2], [0, 2, 3]], LEAD)
    pole = Frame(batch, centre - [.02, 0], (1, 0), ground + base + 2.4)
    pole.box("metal", 0, .04, 0, 1.3, -.02, .02, (.02, .02, .02), "flrt")
    back = pole.shifted(.04, 0, -.02)
    back.u, back.w = -pole.u, -pole.w
    back.rect("metal", 0, .04, 0, 1.3, 0, (.02, .02, .02))
    pole.box("metal", -.35, .45, .85, .90, -.01, .01, (.55, .40, .10), "flrtb")


LANDMARKS = {402531510: pepperpot}
