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


BARGATE = (1.00, .90, .74)
ASHLAR_TRIM = (.96, .93, .85)
CHURCH_TILE = (.82, .68, .58)
SPIRE_LEAD = (.50, .54, .62)
SPIRE_RIB = (.36, .39, .45)
GOLD_VANE = (.92, .74, .22)
DARK_GLASS = (.04, .045, .055)


def _outward_quad(batch, mat, pts, outward_hint, tint, uv=None):
    """Add a 4-vertex quad whose normal agrees with outward_hint."""
    v = np.asarray(pts, float)
    n = np.cross(v[1] - v[0], v[3] - v[0])
    size = np.linalg.norm(n)
    if size < 1e-10:
        return
    if n @ np.asarray(outward_hint, float) < 0:
        v, n = v[::-1], -n
        if uv is not None:
            uv = uv[::-1]
    n = n / size
    if uv is None:
        w0 = float(np.linalg.norm(v[1] - v[0]))
        h0 = float(np.linalg.norm(v[3] - v[0]))
        uv = [(0.0, 0.0), (w0, 0.0), (w0, h0), (0.0, h0)]
    batch.add(mat, v, [n] * 4, uv, [[0, 1, 2], [0, 2, 3]], tint)


def _outward_tri(batch, mat, pts, outward_hint, tint, uv=None):
    """Add a 3-vertex triangle whose normal agrees with outward_hint."""
    v = np.asarray(pts, float)
    n = np.cross(v[1] - v[0], v[2] - v[0])
    size = np.linalg.norm(n)
    if size < 1e-10:
        return
    if n @ np.asarray(outward_hint, float) < 0:
        v, n = v[::-1], -n
        if uv is not None:
            uv = uv[::-1]
    n = n / size
    if uv is None:
        w0 = float(np.linalg.norm(v[1] - v[0]))
        h0 = float(np.linalg.norm(v[2] - v[0]))
        uv = [(0.0, 0.0), (w0, 0.0), (w0 * .5, h0)]
    batch.add(mat, v, [n] * 3, uv, [[0, 1, 2]], tint)


def _gothic_window(f, u, v0, w, h, lights=2):
    """Pointed Gothic church window in pale limestone tracery set slightly proud of the stone wall."""
    r = w / 2
    spring = v0 + h - r * 1.15
    top = v0 + h
    # Pointed two-centred arch curve.
    pts_l = [(u - r + r * (1 - np.cos(t)), spring + (top - spring) * np.sin(t)) for t in np.linspace(0, np.pi / 2, 6)]
    pts_r = [(u + r - r * (1 - np.cos(t)), spring + (top - spring) * np.sin(t)) for t in np.linspace(np.pi / 2, 0, 6)][1:]
    arch = pts_l + pts_r
    # Outer pale stone surround + sill.
    pad = .14
    out_l = [(u - (r + pad) + (r + pad) * (1 - np.cos(t)), spring + (top - spring + pad * 1.1) * np.sin(t)) for t in np.linspace(0, np.pi / 2, 6)]
    out_r = [(u + (r + pad) - (r + pad) * (1 - np.cos(t)), spring + (top - spring + pad * 1.1) * np.sin(t)) for t in np.linspace(np.pi / 2, 0, 6)][1:]
    f.polygon("ashlar", [(u - r - pad, v0 - .08), (u + r + pad, v0 - .08), *(out_l + out_r)[::-1]], .04, ASHLAR_TRIM)
    f.box("ashlar", u - r - pad - .05, u + r + pad + .05, v0 - .14, v0 - .02, 0, .14, ASHLAR_TRIM, "flrtb")
    # Dark recessed leaded glass inside the pointed arch.
    f.polygon("glass", [(u - r, v0), (u + r, v0), *arch[::-1]], .065, DARK_GLASS)
    # Stone mullions and hood transom bar.
    for i in range(1, lights):
        mu = u - r + w * i / lights
        f.box("ashlar", mu - .038, mu + .038, v0, spring + (top - spring) * .55, .065, .105, ASHLAR_TRIM, "flr")
    f.box("ashlar", u - r, u + r, spring - .03, spring + .03, .065, .10, ASHLAR_TRIM, "ftb")


def _buttress(f, u, v_bot, v_top, w=.52, proj=.44):
    """Two-stage stepped stone buttress against a church wall."""
    mid = v_bot + (v_top - v_bot) * .55
    f.box("stone", u - w / 2, u + w / 2, v_bot, mid, 0, proj, BARGATE, "flrt")
    f.box("stone", u - w * .42, u + w * .42, mid, v_top, 0, proj * .68, BARGATE, "flr")
    # Sloped ashlar weatherings at set-off and cap.
    f.quad("ashlar", [(u - w / 2 - .03, mid, proj + .03), (u + w / 2 + .03, mid, proj + .03),
                      (u + w * .42 + .03, mid + .22, proj * .68), (u - w * .42 - .03, mid + .22, proj * .68)], ASHLAR_TRIM)
    f.quad("ashlar", [(u - w * .42 - .03, v_top, proj * .68 + .03), (u + w * .42 + .03, v_top, proj * .68 + .03),
                      (u + w * .42 + .03, v_top + .24, 0), (u - w * .42 - .03, v_top + .24, 0)], ASHLAR_TRIM)


def _gable_block(batch, origin, ax, perp, ground, x0, x1, y0, y1, eaves, ridge, ridge_along="x", buttresses=True, windows_sides=()):
    """Stone-walled church wing with clay-tile pitched roof, ashlar coping, optional buttresses and Gothic windows."""
    pt = lambda x, y: origin + x * ax + y * perp
    bot = ground - 0.8
    # Four corner coordinates in anticlockwise order (SW, SE, NE, NW).
    c_sw, c_se, c_ne, c_nw = pt(x0, y0), pt(x1, y0), pt(x1, y1), pt(x0, y1)
    mid_xy = pt((x0 + x1) / 2, (y0 + y1) / 2)
    ov = 0.22

    # Walls: S (sw->se), E (se->ne), N (ne->nw), W (nw->sw).
    edges = [
        ("S", c_sw, c_se, x1 - x0),
        ("E", c_se, c_ne, y1 - y0),
        ("N", c_ne, c_nw, x1 - x0),
        ("W", c_nw, c_sw, y1 - y0),
    ]
    gabled = {"E", "W"} if ridge_along == "x" else {"N", "S"}
    for tag, p, q, length in edges:
        f = Frame(batch, p, q - p, ground)
        if tag in gabled:
            f.polygon("stone", [(0, -.8), (length, -.8), (length, eaves), (length / 2, ridge), (0, eaves)], 0, BARGATE)
            # Ashlar stone gable coping along the two raking edges.
            for a_pt, b_pt in (((-.08, eaves), (length / 2, ridge + .10)), ((length / 2, ridge + .10), (length + .08, eaves))):
                f.quad("ashlar", [(a_pt[0], a_pt[1], .12), (b_pt[0], b_pt[1], .12), (b_pt[0], b_pt[1], -.20), (a_pt[0], a_pt[1], -.20)][::-1], ASHLAR_TRIM)
                f.quad("ashlar", [(a_pt[0], a_pt[1] - .14, .12), (b_pt[0], b_pt[1] - .14, .12), (b_pt[0], b_pt[1], .12), (a_pt[0], a_pt[1], .12)], ASHLAR_TRIM)
        else:
            f.rect("stone", 0, length, -.8, eaves, 0, BARGATE)
            f.box("ashlar", -.04, length + .04, eaves - .14, eaves + .04, 0, .14, ASHLAR_TRIM, "flrtb")
        if buttresses and tag not in gabled and length > 7.5:
            n_b = max(2, round(length / 5.2))
            for i in range(n_b + 1):
                bu = length * i / n_b
                if i == 0:
                    bu = .45
                elif i == n_b:
                    bu = length - .45
                _buttress(f, bu, -.8, eaves - .65)
        for wtag, count, ww, wh, lights in windows_sides:
            if wtag != tag:
                continue
            for i in range(count):
                wu = length * (i + .5) / count
                v0 = max(1.5, eaves * .32)
                _gothic_window(f, wu, v0, min(ww, length / count - .9), min(wh, (ridge if tag in gabled else eaves) - v0 - .6), lights)

    # Clay-tile pitched roof slopes + ridge tiles.
    if ridge_along == "x":
        ym = (y0 + y1) / 2
        half = (y1 - y0) / 2
        slope = np.hypot(half + ov, ridge - eaves)
        drop = ov * (ridge - eaves) / max(half, .1)
        _outward_quad(batch, "tiles",
                      [[*pt(x0 - .1, y0 - ov), ground + eaves - drop], [*pt(x1 + .1, y0 - ov), ground + eaves - drop],
                       [*pt(x1 + .1, ym), ground + ridge], [*pt(x0 - .1, ym), ground + ridge]],
                      np.array([*-perp, 1.0]), CHURCH_TILE, [(0, 0), (x1 - x0 + .2, 0), (x1 - x0 + .2, slope), (0, slope)])
        _outward_quad(batch, "tiles",
                      [[*pt(x1 + .1, y1 + ov), ground + eaves - drop], [*pt(x0 - .1, y1 + ov), ground + eaves - drop],
                       [*pt(x0 - .1, ym), ground + ridge], [*pt(x1 + .1, ym), ground + ridge]],
                      np.array([*perp, 1.0]), CHURCH_TILE, [(0, 0), (x1 - x0 + .2, 0), (x1 - x0 + .2, slope), (0, slope)])
        rf = Frame(batch, pt(x0 - .1, ym), ax, ground + ridge)
        rf.box("clay", 0, x1 - x0 + .2, -.04, .12, -.10, .10, CHURCH_TILE, "flrtb")
    else:
        xm = (x0 + x1) / 2
        half = (x1 - x0) / 2
        slope = np.hypot(half + ov, ridge - eaves)
        drop = ov * (ridge - eaves) / max(half, .1)
        _outward_quad(batch, "tiles",
                      [[*pt(x0 - ov, y1 + .1), ground + eaves - drop], [*pt(x0 - ov, y0 - .1), ground + eaves - drop],
                       [*pt(xm, y0 - .1), ground + ridge], [*pt(xm, y1 + .1), ground + ridge]],
                      np.array([*-ax, 1.0]), CHURCH_TILE, [(0, 0), (y1 - y0 + .2, 0), (y1 - y0 + .2, slope), (0, slope)])
        _outward_quad(batch, "tiles",
                      [[*pt(x1 + ov, y0 - .1), ground + eaves - drop], [*pt(x1 + ov, y1 + .1), ground + eaves - drop],
                       [*pt(xm, y1 + .1), ground + ridge], [*pt(xm, y0 - .1), ground + ridge]],
                      np.array([*ax, 1.0]), CHURCH_TILE, [(0, 0), (y1 - y0 + .2, 0), (y1 - y0 + .2, slope), (0, slope)])
        rf = Frame(batch, pt(xm, y0 - .1), perp, ground + ridge)
        rf.box("clay", 0, y1 - y0 + .2, -.04, .12, -.10, .10, CHURCH_TILE, "flrtb")


def parish_church(batch, b, ground):
    """The Parish Church of St Peter and St Paul: Norman Bargate-stone crossing tower, 48 m lead spire and tiled aisles."""
    pts = np.array(b["poly"], float)
    # East-west church axis from the straight north aisle wall (v0 -> v1).
    d = pts[1] - pts[0]
    ax = d / np.linalg.norm(d)
    perp = np.array([-ax[1], ax[0]])
    # Central crossing tower centre from LIDAR peak (-228.5, 149.0).
    centre = np.array([-228.5, 149.0])
    pt = lambda x, y: centre + x * ax + y * perp

    # 1. Main church body: nave, chancel, north & south aisles, gabled south transept and south chapel.
    _gable_block(batch, centre, ax, perp, ground, -24.0, -3.5, -4.4, 4.4, 7.6, 13.8, "x", buttresses=False,
                 windows_sides=[("W", 1, 2.8, 5.2, 4)])
    _gable_block(batch, centre, ax, perp, ground, 3.5, 18.0, -3.9, 4.0, 7.2, 13.0, "x", buttresses=False,
                 windows_sides=[("E", 1, 2.8, 5.0, 3)])
    _gable_block(batch, centre, ax, perp, ground, -24.6, 17.8, 4.0, 10.9, 5.6, 11.4, "x", buttresses=True,
                 windows_sides=[("N", 6, 1.4, 2.7, 2), ("E", 1, 1.8, 3.4, 3), ("W", 1, 1.8, 3.4, 2)])
    _gable_block(batch, centre, ax, perp, ground, -22.4, -4.5, -11.6, -4.2, 5.5, 11.0, "x", buttresses=True,
                 windows_sides=[("S", 3, 1.5, 2.8, 2), ("W", 1, 1.6, 3.2, 2)])
    _gable_block(batch, centre, ax, perp, ground, -4.8, 3.8, -10.0, -3.5, 6.8, 11.8, "y", buttresses=False,
                 windows_sides=[("S", 1, 2.2, 4.4, 3)])
    _gable_block(batch, centre, ax, perp, ground, 3.5, 15.8, -9.8, -3.8, 5.6, 10.0, "x", buttresses=True,
                 windows_sides=[("S", 3, 1.5, 2.6, 2), ("E", 1, 1.8, 3.2, 3)])

    # Low NW vestry / parish hall annex covering the northern extension of the OSM footprint.
    _gable_block(batch, centre, ax, perp, ground, -25.4, -8.5, 10.9, 22.4, 3.8, 6.2, "x", buttresses=False)

    # 2. Central Norman Bargate-stone crossing tower (7.4 m square, parapet at 20.0 m above ground).
    th = 3.7
    tower_h = 20.0
    tc = [pt(-th, -th), pt(th, -th), pt(th, th), pt(-th, th)]
    for p, q in zip(tc, tc[1:] + tc[:1]):
        w = float(np.linalg.norm(q - p))
        f = Frame(batch, p, q - p, ground)
        f.rect("stone", 0, w, -.8, tower_h, 0, BARGATE)
        # Alternating pale ashlar corner quoins.
        v, row = 9.0, 0
        while v < tower_h - .5:
            top_q = min(v + .55, tower_h - .3)
            ql = .56 if row % 2 == 0 else .34
            f.box("ashlar", 0, ql, v, top_q, 0, .05, ASHLAR_TRIM, "frtb")
            f.box("ashlar", w - ql, w, v, top_q, 0, .05, ASHLAR_TRIM, "fltb")
            v += .58
            row += 1
        # Mid-tower ashlar string course and overhanging corbel-table cornice parapet.
        f.box("ashlar", -.05, w + .05, 15.4, 15.68, 0, .14, ASHLAR_TRIM, "flrtb")
        f.box("ashlar", -.10, w + .10, tower_h - .38, tower_h + .24, 0, .24, ASHLAR_TRIM, "flrtb")
        for u_c in np.linspace(.45, w - .45, 9):
            f.box("ashlar", u_c - .10, u_c + .10, tower_h - .62, tower_h - .38, 0, .18, ASHLAR_TRIM, "flrb")
        # Paired narrow Norman belfry louvre openings + lower lancet.
        for bu in (w / 2 - .82, w / 2 + .82):
            f.box("ashlar", bu - .36, bu + .36, 16.4, 18.6, 0, .05, ASHLAR_TRIM, "flrtb")
            f.rect("plain", bu - .24, bu + .24, 16.5, 18.45, .055, (.08, .08, .09))
        f.box("ashlar", w / 2 - .28, w / 2 + .28, 13.4, 14.8, 0, .05, ASHLAR_TRIM, "flrtb")
        f.rect("plain", w / 2 - .18, w / 2 + .18, 13.5, 14.7, .055, (.08, .08, .09))

    # Flat lead deck on top of the tower behind the cornice.
    _outward_quad(batch, "render", [[*c, ground + tower_h + .05] for c in tc], (0, 0, 1), SPIRE_RIB)

    # 3. Tall, slender octagonal lead-covered spire (20.0 m -> 45.4 m) + finial & gilded weathercock to 48.2 m.
    # Uses render tinted silvery-blue-grey so the spire stays visible beyond 260 m (solid's cutoff) from across town.
    spire_base = ground + tower_h + .05
    spire_tip = ground + 45.4
    r_base, r_tip = 3.42, 0.14
    # Align octagon with the church axis so cardinal faces run parallel to the tower walls.
    ang0 = float(np.arctan2(ax[1], ax[0])) + np.pi / 8
    oct_dirs = [np.array([np.cos(ang0 + i * np.pi / 4), np.sin(ang0 + i * np.pi / 4)]) for i in range(8)]
    base_ring = [centre + r_base * d_ for d_ in oct_dirs]
    tip_ring = [centre + r_tip * d_ for d_ in oct_dirs]

    for i in range(8):
        p0, p1 = base_ring[i], base_ring[(i + 1) % 8]
        q0, q1 = tip_ring[i], tip_ring[(i + 1) % 8]
        out_dir = (oct_dirs[i] + oct_dirs[(i + 1) % 8])
        out_dir = out_dir / np.linalg.norm(out_dir)
        face_hint = np.array([out_dir[0], out_dir[1], 0.14])
        # Slight tonal variation between adjacent octagonal facets so the spire catches the sun cleanly.
        tone = 1.0 if i % 2 == 0 else .93
        col = tuple(c * tone for c in SPIRE_LEAD)
        _outward_quad(batch, "render", [[*p0, spire_base], [*p1, spire_base], [*q1, spire_tip], [*q0, spire_tip]], face_hint, col)
        # Raised standing-seam lead roll along each octagonal arris edge.
        edge_dir = oct_dirs[i]
        tan = np.array([-edge_dir[1], edge_dir[0]])
        rw = .065
        _outward_quad(batch, "render",
                      [[*(p0 - tan * rw + edge_dir * .04), spire_base], [*(p0 + tan * rw + edge_dir * .04), spire_base],
                       [*(q0 + tan * (rw * .5) + edge_dir * .03), spire_tip], [*(q0 - tan * (rw * .5) + edge_dir * .03), spire_tip]],
                      np.array([edge_dir[0], edge_dir[1], .12]), SPIRE_RIB)
        # Subtle chevron/herringbone lead-roll bands up the facet.
        for frac in np.linspace(.10, .86, 10):
            f2 = frac + .045
            a0 = p0 * (1 - frac) + q0 * frac
            a1 = p1 * (1 - frac) + q1 * frac
            am = (p0 + p1) * .5 * (1 - f2) + (q0 + q1) * .5 * f2
            z0 = spire_base + (spire_tip - spire_base) * frac
            zm = spire_base + (spire_tip - spire_base) * f2
            dz = .09
            for end_pt in (a0, a1):
                _outward_quad(batch, "render",
                              [[*(end_pt + out_dir * .025), z0], [*(am + out_dir * .025), zm],
                               [*(am + out_dir * .025), zm + dz], [*(end_pt + out_dir * .025), z0 + dz]],
                              face_hint, SPIRE_RIB)

    # Four corner broach hips where the octagonal spire meets the square tower parapet.
    broach_z = spire_base + 2.8
    for corner_i, oct_i in ((0, 4), (1, 6), (2, 0), (3, 2)):
        cp = tc[corner_i]
        o_a = base_ring[oct_i]
        o_b = base_ring[(oct_i + 1) % 8]
        frac = (broach_z - spire_base) / (spire_tip - spire_base)
        apex = (o_a + o_b) * .5 * (1 - frac) + (tip_ring[oct_i] + tip_ring[(oct_i + 1) % 8]) * .5 * frac
        out = cp - centre
        out = out / np.linalg.norm(out)
        _outward_tri(batch, "render", [[*cp, spire_base], [*o_a, spire_base], [*apex, broach_z]], np.array([out[0], out[1], .4]), SPIRE_RIB)
        _outward_tri(batch, "render", [[*o_b, spire_base], [*cp, spire_base], [*apex, broach_z]], np.array([out[0], out[1], .4]), SPIRE_RIB)

    # Finial rod and gilded weathercock at 48.2 m above ground (in render + metal so visible from afar).
    pole = Frame(batch, centre - ax * .035, ax, spire_tip - .2)
    pole.box("render", 0, .07, 0, 2.8, -.035, .035, (.12, .12, .13), "flrt")
    back = pole.shifted(.07, 0, -.035)
    back.u, back.w = -pole.u, -pole.w
    back.rect("render", 0, .07, 0, 2.8, 0, (.12, .12, .13))
    # Gilded ball knop & weathercock silhouette.
    pole.box("render", -.12, .19, .35, .62, -.14, .14, GOLD_VANE, "flrtb")
    pole.box("render", -.48, .55, 2.15, 2.65, -.03, .03, GOLD_VANE, "flrtb")
    pole.box("render", .32, .68, 2.48, 2.90, -.03, .03, GOLD_VANE, "flrtb")


LANDMARKS = {402531510: pepperpot, 344369671: parish_church}
