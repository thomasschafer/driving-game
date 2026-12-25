"""Buildings that deserve their own model."""
import numpy as np
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import split

import mapbox_earcut as earcut

from kit import Frame, flat_polygon
from landmarks_route import (
    ASHLAR,
    BLACK,
    CHARCOAL,
    CREAM,
    DARK_TIMBER,
    FOREST_GREEN,
    GOLD,
    NAVY,
    RED_BRICK,
    ROUTE_LANDMARKS,
    ROUTE_SIGNS,
    SLATE_COL,
    WHITE,
    _ccw_pts,
    _chimney,
    _draw_sign,
    _edge_ground,
    _eaves_trim,
    _poly_roof_ridge,
    _sash,
)

STUCCO, STONE, LEAD = (.93, .92, .88), (.70, .66, .57), (.32, .34, .36)


def pepperpot(batch, b, ground, height=None):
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


def _gothic_window(f, u, v0, w, h, lights=2, tracery=False):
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
    # Dark recessed leaded glass inside the pointed arch (extra=0 disables domestic curtains).
    f.polygon("glass", [(u - r, v0), (u + r, v0), *arch[::-1]], .065, DARK_GLASS, extra=0.0)
    # Stone mullions and hood transom bar.
    for i in range(1, lights):
        mu = u - r + w * i / lights
        f.box("ashlar", mu - .038, mu + .038, v0, spring + (top - spring) * .62, .065, .105, ASHLAR_TRIM, "flr")
    f.box("ashlar", u - r, u + r, spring - .03, spring + .03, .065, .10, ASHLAR_TRIM, "ftb")
    if tracery and w >= 2.2:
        # Decorated Gothic quatrefoil/rose tracery ring in the pointed arch head.
        cy = spring + (top - spring) * .48
        tr = min(r * .42, (top - spring) * .36)
        ring_a = np.linspace(0, 2 * np.pi, 13)[:-1]
        for a0, a1 in zip(ring_a, np.roll(ring_a, -1)):
            p0 = (u + tr * np.cos(a0), cy + tr * np.sin(a0))
            p1 = (u + tr * np.cos(a1), cy + tr * np.sin(a1))
            q0 = (u + (tr - .08) * np.cos(a0), cy + (tr - .08) * np.sin(a0))
            q1 = (u + (tr - .08) * np.cos(a1), cy + (tr - .08) * np.sin(a1))
            f.quad("ashlar", [(p0[0], p0[1], .10), (p1[0], p1[1], .10), (q1[0], q1[1], .10), (q0[0], q0[1], .10)], ASHLAR_TRIM)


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


def _gable_block(batch, origin, ax, perp, ground, x0, x1, y0, y1, eaves, ridge, ridge_along="x", buttresses=True, windows_sides=(),
                 wall_mat="stone", wall_tint=BARGATE, roof_mat="tiles", roof_tint=CHURCH_TILE):
    """Stone- or brick-walled wing with pitched roof, ashlar coping, optional buttresses and Gothic windows."""
    pt = lambda x, y: origin + x * ax + y * perp
    # Four corner coordinates in anticlockwise order (SW, SE, NE, NW).
    c_sw, c_se, c_ne, c_nw = pt(x0, y0), pt(x1, y0), pt(x1, y1), pt(x0, y1)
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
            f.polygon(wall_mat, [(0, -.8), (length, -.8), (length, eaves), (length / 2, ridge), (0, eaves)], 0, wall_tint)
            # Ashlar stone gable coping along the two raking edges.
            for a_pt, b_pt in (((-.08, eaves), (length / 2, ridge + .10)), ((length / 2, ridge + .10), (length + .08, eaves))):
                f.quad("ashlar", [(a_pt[0], a_pt[1], .12), (b_pt[0], b_pt[1], .12), (b_pt[0], b_pt[1], -.20), (a_pt[0], a_pt[1], -.20)][::-1], ASHLAR_TRIM)
                f.quad("ashlar", [(a_pt[0], a_pt[1] - .14, .12), (b_pt[0], b_pt[1] - .14, .12), (b_pt[0], b_pt[1], .12), (a_pt[0], a_pt[1], .12)], ASHLAR_TRIM)
        else:
            f.rect(wall_mat, 0, length, -.8, eaves, 0, wall_tint)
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

    # Pitched roof slopes + ridge cap.
    ridge_mat = "clay" if roof_mat == "tiles" else "lead"
    if ridge_along == "x":
        ym = (y0 + y1) / 2
        half = (y1 - y0) / 2
        slope = np.hypot(half + ov, ridge - eaves)
        drop = ov * (ridge - eaves) / max(half, .1)
        _outward_quad(batch, roof_mat,
                      [[*pt(x0 - .1, y0 - ov), ground + eaves - drop], [*pt(x1 + .1, y0 - ov), ground + eaves - drop],
                       [*pt(x1 + .1, ym), ground + ridge], [*pt(x0 - .1, ym), ground + ridge]],
                      np.array([*-perp, 1.0]), roof_tint, [(0, 0), (x1 - x0 + .2, 0), (x1 - x0 + .2, slope), (0, slope)])
        _outward_quad(batch, roof_mat,
                      [[*pt(x1 + .1, y1 + ov), ground + eaves - drop], [*pt(x0 - .1, y1 + ov), ground + eaves - drop],
                       [*pt(x0 - .1, ym), ground + ridge], [*pt(x1 + .1, ym), ground + ridge]],
                      np.array([*perp, 1.0]), roof_tint, [(0, 0), (x1 - x0 + .2, 0), (x1 - x0 + .2, slope), (0, slope)])
        rf = Frame(batch, pt(x0 - .1, ym), ax, ground + ridge)
        rf.box(ridge_mat, 0, x1 - x0 + .2, -.04, .12, -.10, .10, roof_tint, "flrtb")
    else:
        xm = (x0 + x1) / 2
        half = (x1 - x0) / 2
        slope = np.hypot(half + ov, ridge - eaves)
        drop = ov * (ridge - eaves) / max(half, .1)
        _outward_quad(batch, roof_mat,
                      [[*pt(x0 - ov, y1 + .1), ground + eaves - drop], [*pt(x0 - ov, y0 - .1), ground + eaves - drop],
                       [*pt(xm, y0 - .1), ground + ridge], [*pt(xm, y1 + .1), ground + ridge]],
                      np.array([*-ax, 1.0]), roof_tint, [(0, 0), (y1 - y0 + .2, 0), (y1 - y0 + .2, slope), (0, slope)])
        _outward_quad(batch, roof_mat,
                      [[*pt(x1 + ov, y0 - .1), ground + eaves - drop], [*pt(x1 + ov, y1 + .1), ground + eaves - drop],
                       [*pt(xm, y1 + .1), ground + ridge], [*pt(xm, y0 - .1), ground + ridge]],
                      np.array([*ax, 1.0]), roof_tint, [(0, 0), (y1 - y0 + .2, 0), (y1 - y0 + .2, slope), (0, slope)])
        rf = Frame(batch, pt(xm, y0 - .1), perp, ground + ridge)
        rf.box(ridge_mat, 0, y1 - y0 + .2, -.04, .12, -.10, .10, roof_tint, "flrtb")


def parish_church(batch, b, ground, height=None):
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


CHURCH_SLATE = (.50, .52, .57)
ST_JOHN_TILE = (.42, .37, .33)
WAITROSE_GREEN = (.012, .125, .048)
FIRE_RED = (.48, .016, .016)
ROYAL_BLUE = (.012, .045, .24)
BOROUGH_BRICK = (1.02, .74, .58)
COUNCIL_BRICK = (.90, .80, .70)


def _octagonal_prism(batch, centre, z0, z1, r0, r1, mat, col, ang0=0.0):
    """Eight-sided vertical or tapered stone/slate shaft or spire frustum."""
    dirs = [np.array([np.cos(ang0 + i * np.pi / 4), np.sin(ang0 + i * np.pi / 4)]) for i in range(8)]
    b_ring = [centre + r0 * d for d in dirs]
    t_ring = [centre + r1 * d for d in dirs]
    for i in range(8):
        p0, p1 = b_ring[i], b_ring[(i + 1) % 8]
        q0, q1 = t_ring[i], t_ring[(i + 1) % 8]
        out = dirs[i] + dirs[(i + 1) % 8]
        out = out / np.linalg.norm(out)
        tone = 1.0 if i % 2 == 0 else .94
        c = tuple(v * tone for v in col)
        if r1 < .03:
            _outward_tri(batch, mat, [[*p0, z0], [*p1, z0], [*centre, z1]], np.array([out[0], out[1], .2]), c)
        else:
            _outward_quad(batch, mat, [[*p0, z0], [*p1, z0], [*q1, z1], [*q0, z1]], np.array([out[0], out[1], .15]), c)


def _clock_dial(f, cx, cy, r, w=.03):
    """Compact 12-segment circular clock dial with black bezel, white face and hands."""
    ang = np.linspace(0, 2 * np.pi, 13)[:-1]
    f.polygon("plain", [(cx + r * np.cos(t), cy + r * np.sin(t)) for t in ang], w, BLACK)
    f.polygon("plain", [(cx + r * .88 * np.cos(t), cy + r * .88 * np.sin(t)) for t in ang], w + .01, WHITE)
    for deg, ln, wd in ((60, r * .55, r * .07), (320, r * .76, r * .05)):
        t = np.radians(90 - deg)
        d, s = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)]) * wd
        m, tip = np.array([cx, cy]) - d * (r * .10), np.array([cx, cy]) + d * ln
        f.polygon("plain", [m - s, tip - s * .5, tip + s * .5, m + s], w + .018, BLACK)


def godalming_united_church(batch, b, ground, height=None):
    """Godalming United Church (Bridge Rd, wey:160): Bargate-stone nave, twin octagonal corner turrets, giant 5-light west window & slate roof."""
    poly, pts = _ccw_pts(b)
    # West gable facing Bridge Road: v0=(335.6,319.6) -> v1=(330.3,307.6), w=13.1 m, out=156.5 deg WNW.
    v0, v1 = pts[0], pts[1]
    front_w = float(np.linalg.norm(v1 - v0))
    perp = (v0 - v1) / front_w  # Points NNE along front wall from v1 to v0.
    ax = np.array([perp[1], -perp[0]])  # Points ESE into the nave from Bridge Road!
    origin = (v0 + v1) * .5

    # 1. Main Bargate-stone nave with steep dark slate roof, buttresses & 2-light Gothic nave windows.
    eaves, ridge = 6.6, 13.0
    _gable_block(batch, origin, ax, perp, ground, 0.0, 29.0, -front_w * .5, front_w * .5, eaves, ridge, "x",
                 buttresses=True, windows_sides=[("N", 4, 1.55, 3.2, 2), ("S", 3, 1.55, 3.2, 2)],
                 wall_mat="stone", wall_tint=BARGATE, roof_mat="slate", roof_tint=CHURCH_SLATE)

    # 2. West gable facade (facing Bridge Road): twin octagonal corner turrets, giant 5-light Decorated window, gabled porch & paired niches.
    wf = Frame(batch, v0, v1 - v0, ground)
    cx = front_w * .5
    # Giant 5-light Decorated Gothic west window high in the gable.
    _gothic_window(wf, cx, 4.55, 4.95, 5.95, lights=5, tracery=True)
    # Projecting gabled pale-ashlar entrance porch with pointed oak double doors + glazed fanlight.
    pw = 3.55
    wf.box("stone", cx - pw * .5, cx + pw * .5, -.8, 3.15, 0.0, .82, BARGATE, "flr")
    wf.polygon("ashlar", [(cx - pw * .5 - .14, 3.15), (cx + pw * .5 + .14, 3.15), (cx, 4.65)], .82, ASHLAR_TRIM)
    wf.quad("slate", [(cx - pw * .5 - .16, 3.12, .90), (cx, 4.68, .90), (cx, 4.68, 0.0), (cx - pw * .5 - .16, 3.12, 0.0)], CHURCH_SLATE)
    wf.quad("slate", [(cx, 4.68, .90), (cx + pw * .5 + .16, 3.12, .90), (cx + pw * .5 + .16, 3.12, 0.0), (cx, 4.68, 0.0)], CHURCH_SLATE)
    wf.box("ashlar", cx - 1.15, cx + 1.15, 0.0, 2.85, .82, .92, ASHLAR_TRIM, "flrt")
    wf.rect("wood", cx - .90, cx + .90, .04, 2.08, .94, (.14, .09, .05))
    wf.rect("glass", cx - .86, cx + .86, 2.14, 2.68, .94, DARK_GLASS, [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)
    # Flanking paired arched stone niches with circular quatrefoil windows (signature detail in April 2015 photo 3!).
    for nu in (2.25, 3.50, front_w - 3.50, front_w - 2.25):
        _gothic_window(wf, nu, 1.35, .86, 1.42, lights=1)
    # Stone apex cross at top of west gable.
    wf.box("ashlar", cx - .08, cx + .08, ridge, ridge + .95, -.05, .10, ASHLAR_TRIM, "flrtb")
    wf.box("ashlar", cx - .30, cx + .30, ridge + .54, ridge + .68, -.05, .10, ASHLAR_TRIM, "flrtb")

    # Twin octagonal Bargate-stone corner turrets with pale ashlar banding and pinnacled spirelets!
    ang0 = float(np.arctan2(ax[1], ax[0])) + np.pi / 8
    for side in (-1.0, 1.0):
        tc = origin + perp * (side * (front_w * .5 - .15)) + ax * .25
        _octagonal_prism(batch, tc, ground - .8, ground + 8.6, 1.15, 1.12, "stone", BARGATE, ang0)
        _octagonal_prism(batch, tc, ground + 8.6, ground + 8.95, 1.24, 1.24, "ashlar", ASHLAR_TRIM, ang0)
        _octagonal_prism(batch, tc, ground + 8.95, ground + 12.1, 1.04, 1.02, "stone", BARGATE, ang0)
        _octagonal_prism(batch, tc, ground + 12.1, ground + 12.45, 1.16, 1.16, "ashlar", ASHLAR_TRIM, ang0)
        # Tall octagonal stone pinnacle spirelet rising to 16.4 m + finial.
        _octagonal_prism(batch, tc, ground + 12.45, ground + 16.3, .92, .02, "ashlar", (.88, .85, .76), ang0)
        pf = Frame(batch, tc - ax * .03, ax, ground + 16.2)
        pf.box("metal", 0.0, .06, 0.0, .95, -.03, .03, CHARCOAL, "flrt")

    # 3. Rear SE Church Hall wing (red brick & stone, tiled/slate roof, covering v4..v11 cleanly).
    _gable_block(batch, origin, ax, perp, ground, 13.0, 31.0, -25.0, -front_w * .5 + .4, 4.7, 8.3, "y",
                 buttresses=False, windows_sides=[("S", 1, 2.4, 3.6, 3), ("W", 2, 1.3, 2.2, 2)],
                 wall_mat="brick_red", wall_tint=RED_BRICK, roof_mat="slate", roof_tint=CHURCH_SLATE)

    # 4. Freestanding dark-green church noticeboard ("Godalming United Church") angled slightly toward Town Bridge traffic.
    board_dir = (v1 - v0) / front_w
    angled = board_dir * .88 + ax * .47
    bf = Frame(batch, v0 + (v1 - v0) * .78 - ax * 2.8, angled, ground)
    bf.box("metal", -1.25, -1.17, -.2, 2.15, -.05, .05, CHARCOAL, "flrt")
    bf.box("metal", 1.17, 1.25, -.2, 2.15, -.05, .05, CHARCOAL, "flrt")
    bf.box("paint", -1.20, 1.20, .82, 2.08, -.06, .06, (.012, .052, .028), "flrtb")
    _draw_sign(bf, "landmark:united_church", 0.0, 1.45, .068, 2.15, .68, CREAM)


def british_school_clock_tower(batch, b, ground, height=None):
    """Former Godalming British School (Bridge Rd, wey:240): twin Bargate-stone gables flanking iconic octagonal clock tower & concave spire."""
    poly, pts = _ccw_pts(b)
    # Road-facing alignment from v7=(366.8,394.1) -> v16=(355.1,369.1) (w=27.4 m, out=155 deg WNW).
    v_n, v_s = pts[7], pts[16]
    span = float(np.linalg.norm(v_s - v_n))
    perp = (v_n - v_s) / span  # Points NNE along Bridge Road.
    ax = np.array([perp[1], -perp[0]])  # Points ESE into the building.
    origin = (v_n + v_s) * .5
    _, z_hi = _edge_ground(height, v_n, v_s, ground)
    base = max(ground, z_hi - .35)

    # 1. Twin steep Bargate-stone school gables facing Bridge Road (north & south wings) + central connecting hall.
    _gable_block(batch, origin, ax, perp, base, 0.0, 19.8, 5.2, span * .5, 5.5, 11.4, "x",
                 buttresses=False, windows_sides=[("N", 3, 1.35, 2.6, 2)],
                 wall_mat="stone", wall_tint=BARGATE, roof_mat="slate", roof_tint=CHURCH_SLATE)
    _gable_block(batch, origin, ax, perp, base, 0.0, 20.6, -span * .5, -4.1, 5.5, 11.6, "x",
                 buttresses=False, windows_sides=[("S", 3, 1.35, 2.6, 2)],
                 wall_mat="stone", wall_tint=BARGATE, roof_mat="slate", roof_tint=CHURCH_SLATE)
    _gable_block(batch, origin, ax, perp, base, 1.6, 14.5, -4.4, 5.5, 5.0, 8.8, "y",
                 buttresses=False, wall_mat="stone", wall_tint=BARGATE, roof_mat="slate", roof_tint=CHURCH_SLATE)

    # Large tall multi-pane arched schoolroom windows with pale limestone quoins in both road-facing gables!
    wf = Frame(batch, v_n, v_s - v_n, base)
    for gu in (4.2, span - 4.7):
        _sash(wf, gu - 1.36, gu + 1.36, 1.60, 5.75, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (4, 4), arched=True, extra=0.0)
        # Pale ashlar stone gable-window architrave & corner quoins.
        for vq in np.arange(1.6, 5.4, .55):
            wf.box("ashlar", gu - 1.60, gu - 1.38, vq, vq + .36, 0.0, .06, ASHLAR_TRIM, "flrtb")
            wf.box("ashlar", gu + 1.38, gu + 1.60, vq, vq + .36, 0.0, .06, ASHLAR_TRIM, "flrtb")

    # 2. Iconic central octagonal Bargate-stone Clock Tower projecting forward on the road line (Sheet 1, tiles 12-14)!
    tc = origin + perp * .75 - ax * .45
    ang0 = float(np.arctan2(ax[1], ax[0])) + np.pi / 8
    _octagonal_prism(batch, tc, base - 1.2, base + 7.6, 2.08, 2.00, "stone", BARGATE, ang0)
    _octagonal_prism(batch, tc, base + 7.6, base + 8.08, 2.22, 2.16, "ashlar", ASHLAR_TRIM, ang0)
    # Upper octagonal clock stage with pale ashlar trefoil/corbel frieze.
    _octagonal_prism(batch, tc, base + 8.08, base + 11.45, 1.78, 1.74, "stone", BARGATE, ang0)
    _octagonal_prism(batch, tc, base + 11.45, base + 11.98, 1.98, 2.04, "ashlar", ASHLAR_TRIM, ang0)
    # Prominent circular clock dials facing Bridge Road (WNW) plus NNE and SSW approaches!
    for c_ang in (float(np.arctan2(-ax[1], -ax[0])), float(np.arctan2(perp[1], perp[0])), float(np.arctan2(-perp[1], -perp[0]))):
        out_v = np.array([np.cos(c_ang), np.sin(c_ang)])
        u_v = np.array([out_v[1], -out_v[0]])
        cf = Frame(batch, tc + out_v * 1.64, u_v, base + 9.85)
        _clock_dial(cf, 0.0, 0.0, .74, .06)
    # Concave conical grey slate/lead spire (3 stacked frustums giving the characteristic bell curve!).
    _octagonal_prism(batch, tc, base + 11.98, base + 13.7, 1.86, 1.08, "slate", (.46, .48, .53), ang0)
    _octagonal_prism(batch, tc, base + 13.7, base + 15.7, 1.08, .48, "slate", (.46, .48, .53), ang0)
    _octagonal_prism(batch, tc, base + 15.7, base + 17.7, .48, .02, "lead", (.40, .42, .46), ang0)
    # Ornate dark-iron spire finial to 19.2 m.
    fin = Frame(batch, tc - ax * .03, ax, base + 17.6)
    fin.box("metal", 0.0, .06, 0.0, 1.55, -.03, .03, CHARCOAL, "flrt")
    fin.box("metal", -.26, .32, .80, .88, -.02, .02, CHARCOAL, "flrtb")
    fin.box("metal", -.11, .17, .34, .54, -.11, .11, CHARCOAL, "flrtb")


def godalming_fire_station(batch, b, ground, height=None):
    """Godalming Fire Station (Bridge Rd, wey:199): modernist glazed & white-fascia appliance hall with twin red doors & tall concrete drill tower."""
    poly, pts = _ccw_pts(b)
    wall_h = 4.45
    # Flat grey membrane roof over appliance hall.
    t = earcut.triangulate_float64(pts, np.array([len(pts)], "u4")).reshape(-1, 3)
    v = np.column_stack([pts, np.full(len(pts), ground + wall_h)])
    face = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    t[face[:, 2] < 0] = t[face[:, 2] < 0][:, [0, 2, 1]]
    batch.add("lead", v, [[0.0, 0.0, 1.0]] * len(pts), pts, t, (.34, .35, .37))

    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        w = float(np.linalg.norm(q - p))
        if w < .2:
            continue
        f = Frame(batch, p, q - p, ground)
        # Warm dark brown-red brick walls + crisp overhanging modernist bright-white roof fascia.
        f.rect("brick_old", 0.0, w, -.8, wall_h - .58, 0.0, (.82, .66, .58))
        f.box("plain", -.06, w + .06, wall_h - .58, wall_h + .08, 0.0, .28, (.94, .94, .92), "flrtb")
        if i == 0:
            # Bridge Road facade (12.2 m): left fully-glazed watchroom bay + right twin bright pillar-box red folding appliance doors!
            # Left corner glazed bay (u = 0.2..4.2 m) over low brick plinth.
            f.box("plain", .2, 4.2, .65, wall_h - .60, 0.0, .06, WHITE, "flrtb")
            f.rect("plain", .28, 4.12, .72, wall_h - .66, .02, (.16, .16, .15))
            f.rect("glass", .28, 4.12, .72, wall_h - .66, .045, (.92, .95, .98), [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)
            for mu in (1.5, 2.85):
                f.box("plain", mu - .04, mu + .04, .65, wall_h - .60, .04, .08, WHITE, "flr")
            f.box("plain", .2, 4.2, 2.35, 2.43, .04, .08, WHITE, "ftb")
            # Pale grey concrete appliance surround + TWO tall pillar-box red folding appliance bay doors!
            f.rect("concrete", 4.3, w, -.8, wall_h - .58, .01, (.84, .84, .82))
            for du in (6.15, 10.05):
                f.box("paint", du - 1.62, du + 1.62, 0.0, 3.58, .01, .06, FIRE_RED, "flrt")
                # Vertical folding-door panel seams + upper glazed vision panels.
                for su in (-0.80, 0.0, 0.80):
                    f.rect("metal", du + su - .015, du + su + .015, 0.0, 3.58, .066, CHARCOAL)
                f.rect("glass", du - 1.35, du + 1.35, 2.65, 3.18, .066, DARK_GLASS, [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)
            # Crisp red & white sign on the overhanging white fascia.
            f.box("paint", 4.6, w - .4, wall_h - .48, wall_h - .04, .28, .32, FIRE_RED, "flrtb")
            _draw_sign(f, "landmark:fire_station", (4.6 + w - .4) * .5, wall_h - .26, .33, 6.8, .30, WHITE)
        elif i == 5:
            # Corner glazing wrapping onto north return (v5->v0).
            f.box("plain", .2, w - .2, .65, wall_h - .60, 0.0, .06, WHITE, "flrtb")
            f.rect("glass", .28, w - .28, .72, wall_h - .66, .045, (.92, .95, .98), [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)

    # Iconic 4-storey pale-grey/white concrete drill tower rising behind the south-east corner (Sheet 1, tile 11)!
    # d_ax runs SSW along the front; d_in = (-d_ax[1], d_ax[0]) points ESE INTO the site so corners are CCW!
    d_ax = (pts[1] - pts[0]) / np.linalg.norm(pts[1] - pts[0])
    d_in = np.array([-d_ax[1], d_ax[0]])
    tc = pts[2] - d_ax * 2.2 - d_in * 2.2
    tw, th = 3.65, 14.2
    # Anticlockwise corners (SW, SE, NE, NW in local (d_ax, d_in) -> outward normals face all 4 exterior sides!).
    corners = [tc - d_ax * (tw * .5) - d_in * (tw * .5),
               tc + d_ax * (tw * .5) - d_in * (tw * .5),
               tc + d_ax * (tw * .5) + d_in * (tw * .5),
               tc - d_ax * (tw * .5) + d_in * (tw * .5)]
    if not Polygon(corners).exterior.is_ccw:
        corners = corners[::-1]
    for ci, (p0, p1) in enumerate(zip(corners, corners[1:] + corners[:1])):
        tf = Frame(batch, p0, p1 - p0, ground)
        tf.rect("concrete", 0.0, tw, -.8, th, 0.0, (.90, .90, .88))
        tf.box("metal", -.05, tw + .05, th - .10, th + .10, -.04, .08, CHARCOAL, "flrtb")
        for lvl in range(4):
            lv = 1.45 + lvl * 2.95
            tf.box("concrete", 0.0, tw, lv - .32, lv - .18, 0.0, .05, (.78, .78, .76), "ftb")
            tf.rect("plain", tw * .5 - .64, tw * .5 + .64, lv, lv + 1.65, .025, (.08, .085, .09))
            tf.box("plain", tw * .5 - .72, tw * .5 + .72, lv - .08, lv + .02, 0.0, .10, (.80, .80, .78), "flrtb")
    _outward_quad(batch, "lead", [[*c, ground + th + .02] for c in corners], (0, 0, 1), (.36, .37, .39))


def st_john_farncombe(batch, b, ground, height=None):
    """St John the Evangelist Church (Farncombe, farncombe:691): Bargate stone, steep dark tile roof, west bell-turret spire & dark-oak south porch."""
    poly, pts = _ccw_pts(b)
    # South nave wall facing St John's St: v0=(600.5,1133.1) -> v1=(630.9,1118.3), w=33.9 m, out=-116 deg SSW.
    # West gable: v10=(606.8,1146.6) -> v0=(600.5,1133.1), w=14.9 m, out=155 deg WNW.
    v0, v1 = pts[0], pts[1]
    nave_len = float(np.linalg.norm(v1 - v0))
    ax = (v1 - v0) / nave_len  # WNW -> ESE along nave.
    perp = np.array([-ax[1], ax[0]])  # Points NNE across church from south wall.
    nave_w = 14.8

    # 1. Main Bargate-stone nave & chancel with very steep dark weathered brownish-grey clay-tile roof (Sheet 0, tiles 5-6).
    eaves, ridge = 4.65, 12.25
    _gable_block(batch, v0, ax, perp, ground, 0.0, nave_len, 0.0, nave_w, eaves, ridge, "x",
                 buttresses=True, windows_sides=[("E", 3, .95, 3.2, 1)],
                 wall_mat="stone", wall_tint=BARGATE, roof_mat="tiles", roof_tint=ST_JOHN_TILE)

    # South wall facing St John's Street: iconic dark-oak open timber-framed gabled porch + paired Early English narrow lancets!
    sf = Frame(batch, v0, v1 - v0, ground)
    pu = 9.2
    # Projecting dark-oak timber-framed gabled south porch (2.8 m wide, 2.4 m deep, steep dark clay-tile roof!).
    pw, pd = 2.85, 2.45
    sf.box("stone", pu - pw * .5, pu + pw * .5, -.8, 1.05, 0.0, pd, BARGATE, "flr")
    # Dark-oak corner posts, timber side rails, and open timber-framed gable front!
    for su in (pu - pw * .5 + .09, pu + pw * .5 - .09):
        sf.box("wood", su - .11, su + .11, 1.05, 2.85, pd - .22, pd, DARK_TIMBER, "flr")
        sf.box("wood", su - .09, su + .09, 1.05, 2.85, .05, .25, DARK_TIMBER, "flr")
    sf.box("wood", pu - pw * .5, pu + pw * .5, 2.68, 2.88, 0.0, pd + .06, DARK_TIMBER, "flrtb")
    sf.polygon("render", [(pu - pw * .5, 2.85), (pu + pw * .5, 2.85), (pu, 4.55)], pd - .02, (.86, .84, .78))
    sf.box("wood", pu - .09, pu + .09, 2.85, 4.55, pd - .02, pd + .06, DARK_TIMBER, "flr")
    for side in (-1, 1):
        sf.quad("wood", [(pu, 2.95, pd + .04), (pu + side * .85, 3.65, pd + .04),
                         (pu + side * .85, 3.80, pd + .04), (pu, 3.10, pd + .04)], DARK_TIMBER)
    # Porch pitched roof + recessed pointed dark-oak church door inside porch.
    sf.quad("tiles", [(pu - pw * .5 - .22, 2.75, pd + .22), (pu, 4.62, pd + .22), (pu, 4.62, -.1), (pu - pw * .5 - .22, 2.75, -.1)], ST_JOHN_TILE)
    sf.quad("tiles", [(pu, 4.62, pd + .22), (pu + pw * .5 + .22, 2.75, pd + .22), (pu + pw * .5 + .22, 2.75, -.1), (pu, 4.62, -.1)], ST_JOHN_TILE)
    sf.box("ashlar", pu - .88, pu + .88, 0.0, 2.55, 0.0, .10, ASHLAR_TRIM, "flrt")
    sf.rect("wood", pu - .72, pu + .72, .05, 2.40, .12, (.12, .07, .04))
    # Paired Early English narrow lancets along the south wall (left & right of the timber porch).
    for pair_u in (3.5, 15.6, 21.4, 27.6):
        _gothic_window(sf, pair_u - .52, 1.35, .66, 2.55, lights=1)
        _gothic_window(sf, pair_u + .52, 1.35, .66, 2.55, lights=1)

    # Royal-blue church noticeboard ("ST JOHN THE EVANGELIST") beside the path facing St John's Street.
    nf = Frame(batch, v0 + ax * 4.8 - perp * 5.4, ax, ground)
    nf.box("wood", -1.05, -.97, -.2, 2.05, -.05, .05, DARK_TIMBER, "flrt")
    nf.box("wood", .97, 1.05, -.2, 2.05, -.05, .05, DARK_TIMBER, "flrt")
    nf.box("paint", -1.00, 1.00, .84, 2.00, -.05, .05, ROYAL_BLUE, "flrtb")
    _draw_sign(nf, "landmark:st_john", 0.0, 1.42, .058, 1.82, .64, WHITE)

    # 2. West gable with iconic vertical stepped Bargate-stone bell-cote buttress, ashlar quoins, louvred belfry & stubby broached spire!
    wf = Frame(batch, v0 + perp * nave_w, -perp, ground)
    wcx = nave_w * .5
    for vq in np.arange(.2, eaves - .3, .55):
        ql = .48 if int(vq / .55) % 2 == 0 else .30
        wf.box("ashlar", 0.0, ql, vq, vq + .42, 0.0, .05, ASHLAR_TRIM, "frtb")
        wf.box("ashlar", nave_w - ql, nave_w, vq, vq + .42, 0.0, .05, ASHLAR_TRIM, "fltb")
    # Central vertical stepped Bargate-stone bell-buttress climbing the west gable face with ashlar weatherings.
    wf.box("stone", wcx - 1.05, wcx + 1.05, -.8, 7.2, 0.0, .74, BARGATE, "flrt")
    wf.box("ashlar", wcx - 1.12, wcx + 1.12, 7.15, 7.38, 0.0, .78, ASHLAR_TRIM, "flrtb")
    wf.box("stone", wcx - .82, wcx + .82, 7.38, ridge + .2, 0.0, .48, BARGATE, "flr")
    for wu in (wcx - 3.2, wcx + 3.2):
        _gothic_window(wf, wu, 1.65, .86, 3.35, lights=1)
    # Square Bargate-stone bell-turret base + dark timber-louvred belfry + stubby broached octagonal grey spire right over west gable!
    sc = v0 + perp * (nave_w * .5) + ax * 1.95
    th = 1.42
    tc = [sc - ax * th - perp * th, sc + ax * th - perp * th, sc + ax * th + perp * th, sc - ax * th + perp * th]
    for p0, p1 in zip(tc, tc[1:] + tc[:1]):
        tf = Frame(batch, p0, p1 - p0, ground + 10.6)
        tf.rect("stone", 0.0, 2 * th, 0.0, 2.2, 0.0, BARGATE)
        tf.rect("wood", 0.0, 2 * th, 2.2, 3.6, 0.0, (.14, .12, .10))
        tf.rect("plain", .45, 2 * th - .45, 2.35, 3.45, .02, (.06, .06, .07))
    ang0 = float(np.arctan2(ax[1], ax[0])) + np.pi / 8
    _octagonal_prism(batch, sc, ground + 14.2, ground + 18.6, 1.46, .02, "slate", (.44, .46, .50), ang0)
    fin = Frame(batch, sc - ax * .03, ax, ground + 18.5)
    fin.box("metal", 0.0, .06, 0.0, 1.05, -.03, .03, CHARCOAL, "flrt")

    # 3. Projecting gabled north-west church hall / north aisle & south-east transept covering the OSM polygon.
    _gable_block(batch, v0, ax, perp, ground, -2.2, 22.0, nave_w - .4, nave_w + 11.2, 4.4, 9.2, "x",
                 buttresses=False, windows_sides=[("W", 2, .85, 2.4, 1), ("N", 3, .85, 2.4, 1)],
                 wall_mat="stone", wall_tint=BARGATE, roof_mat="tiles", roof_tint=ST_JOHN_TILE)
    _gable_block(batch, v0, ax, perp, ground, 22.0, 33.0, nave_w - .4, nave_w + 6.5, 4.5, 9.8, "y",
                 buttresses=False, windows_sides=[("N", 3, .85, 2.6, 1)],
                 wall_mat="stone", wall_tint=BARGATE, roof_mat="tiles", roof_tint=ST_JOHN_TILE)


def borough_hall_and_council(batch, b, ground, height=None):
    """Godalming Borough Hall (Bridge St pedimented red-brick civic hall + buff arched wing) & Waverley Borough Council ('The Burys')."""
    poly, pts = _ccw_pts(b)
    # Bridge Street frontage edges: 13 (SW red-brick wing), 15 (central pedimented Borough Hall), 17, 19, 21 (NE buff arched wing).
    p_sw, p_ne = pts[13], pts[22]
    ax_st = (p_ne - p_sw) / np.linalg.norm(p_ne - p_sw)  # SW -> NE along Bridge Street.
    back = np.array([-ax_st[1], ax_st[0]])  # NW into The Burys.
    _, z_hi = _edge_ground(height, p_sw, p_ne, ground)
    base = max(ground, z_hi - .35)
    hall_eaves, hall_rise = 7.45, 2.85

    # 1. Front 13 m deep strip along Bridge Street: Godalming Borough Hall!
    front_strip = Polygon([p_sw - ax_st * 1.0 - back * 1.0, p_ne + ax_st * 1.0 - back * 1.0,
                           p_ne + ax_st * 1.0 + back * 13.0, p_sw - ax_st * 1.0 + back * 13.0])
    front_poly = poly.intersection(front_strip)
    front_geoms = [g for g in getattr(front_poly, "geoms", [front_poly]) if g.geom_type == "Polygon" and g.area > 30]
    for fg in front_geoms:
        fgp = Polygon(fg.exterior).simplify(.10)
        if not fgp.exterior.is_ccw:
            fgp = Polygon(fgp.exterior.coords[::-1])
        _poly_roof_ridge(batch, fgp, base + hall_eaves - .55, hall_rise + .55, ax_st, "slate", SLATE_COL, hip=False)
    # Small octagonal lead roof cupola behind the central Borough Hall pediment (Sheet 0, tile 10!).
    cup_c = (pts[15] + pts[16]) * .5 + back * 5.2
    _octagonal_prism(batch, cup_c, base + hall_eaves + hall_rise - .4, base + hall_eaves + hall_rise + 1.45, .82, .80, "ashlar", ASHLAR_TRIM)
    _octagonal_prism(batch, cup_c, base + hall_eaves + hall_rise + 1.45, base + hall_eaves + hall_rise + 2.35, .86, .02, "lead", LEAD)

    # Bridge Street facade wings AND all side/step returns (edges 12..22) so Borough Hall is 100% solid and watertight!
    for ei in range(12, 23):
        p, q = pts[ei], pts[(ei + 1) % len(pts)]
        w = float(np.linalg.norm(q - p))
        if w < .2:
            continue
        f = Frame(batch, p, q - p, base)
        if ei == 15:
            # CENTRAL PEDIMENTED BOROUGH HALL (8.6 m): warm orange-red brick, 3 wide semicircular arches, 3 tall sashes, pediment + oculus!
            f.rect("brick_red", 0.0, w, -1.6, hall_eaves, 0.0, BOROUGH_BRICK)
            f.box("ashlar", -.08, w + .08, 3.65, 3.85, 0.0, .10, ASHLAR_TRIM, "flrtb")
            f.box("ashlar", -.14, w + .14, hall_eaves - .22, hall_eaves + .06, 0.0, .24, ASHLAR_TRIM, "flrtb")
            # Triangular red-brick pediment with ashlar raking cornice, solid slate gable roof behind it, & circular white-framed oculus!
            ped_h = 2.65
            f.polygon("brick_red", [(0.0, hall_eaves), (w, hall_eaves), (w * .5, hall_eaves + ped_h)], .04, BOROUGH_BRICK)
            f.quad("slate", [(0.0, hall_eaves, .04), (w * .5, hall_eaves + ped_h, .04), (w * .5, hall_eaves + ped_h, -6.0), (0.0, hall_eaves, -6.0)], SLATE_COL)
            f.quad("slate", [(w * .5, hall_eaves + ped_h, .04), (w, hall_eaves, .04), (w, hall_eaves, -6.0), (w * .5, hall_eaves + ped_h, -6.0)], SLATE_COL)
            for a0, a1 in (((-.14, hall_eaves), (w * .5, hall_eaves + ped_h + .12)),
                           ((w * .5, hall_eaves + ped_h + .12), (w + .14, hall_eaves))):
                f.quad("ashlar", [(a0[0], a0[1] - .16, .24), (a1[0], a1[1] - .16, .24), (a1[0], a1[1] + .06, .24), (a0[0], a0[1] + .06, .24)], ASHLAR_TRIM)
            oc_a = np.linspace(0, 2 * np.pi, 13)[:-1]
            f.polygon("ashlar", [(w * .5 + .58 * np.cos(t), hall_eaves + 1.05 + .58 * np.sin(t)) for t in oc_a], .07, WHITE)
            f.polygon("glass", [(w * .5 + .44 * np.cos(t), hall_eaves + 1.05 + .44 * np.sin(t)) for t in oc_a], .085, DARK_GLASS, extra=0.0)
            # 3 wide semicircular arched ground-floor openings + 3 tall white 12-pane first-floor sashes + "Borough Hall" lettering!
            for bi in range(3):
                cu = w * (bi + .5) / 3.0
                _sash(f, cu - .96, cu + .96, .15, 3.05, WHITE, ASHLAR_TRIM, (.88, .54, .40), (3, 3), arched=True, extra=0.0)
                _sash(f, cu - .64, cu + .64, 4.35, 6.45, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (3, 4), extra=.15)
            _draw_sign(f, "landmark:borough_hall", w * .5, 3.38, .08, 4.4, .34, NAVY)
        elif ei in (12, 13, 14):
            # SW 2-bay warm orange-red brick wing & return walls (edges 12, 13, 14).
            eh = hall_eaves - .55
            f.rect("brick_red", 0.0, w, -1.6, eh, 0.0, BOROUGH_BRICK)
            if ei == 12:
                # Triangular SW gable end wall closing the roof cleanly!
                f.polygon("brick_red", [(0.0, eh), (w, eh), (w * .5, eh + hall_rise + .55)], 0.0, BOROUGH_BRICK)
                _sash(f, w * .35 - .58, w * .35 + .58, .95, 2.75, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (2, 3), extra=.1)
                _sash(f, w * .35 - .58, w * .35 + .58, 4.15, 6.05, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (2, 3), extra=.2)
            elif ei == 13:
                f.box("ashlar", 0.0, w, 3.55, 3.72, 0.0, .08, ASHLAR_TRIM, "ftb")
                _eaves_trim(f, w, eh, WHITE)
                for bi in range(2):
                    cu = w * (bi + .5) / 2.0
                    _sash(f, cu - .68, cu + .68, .95, 2.75, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (3, 3), extra=.05)
                    _sash(f, cu - .68, cu + .68, 4.15, 6.05, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (3, 3), extra=.20)
        elif ei in (16, 18, 20, 22):
            # Step/return walls along NE wing (keep solid buff brick so no holes appear from oblique angles).
            eh = hall_eaves - .70
            f.rect("brick_old", 0.0, w, -1.6, eh, 0.0, (1.02, .94, .78))
            if ei == 22:
                f.polygon("brick_old", [(0.0, eh), (w, eh), (w * .5, eh + hall_rise + .55)], 0.0, (1.02, .94, .78))
        else:
            # NE pale buff-brick/stone arched wing (edges 17, 19, 21 — Sheet 0, tile 9 right half!).
            eh = hall_eaves - .70
            f.rect("brick_old", 0.0, w, -1.6, eh, 0.0, (1.02, .94, .78))
            f.box("ashlar", 0.0, w, 3.45, 3.62, 0.0, .08, ASHLAR_TRIM, "ftb")
            _eaves_trim(f, w, eh, ASHLAR_TRIM)
            n_b = max(1, round(w / 2.7))
            for bi in range(n_b):
                cu = w * (bi + .5) / n_b
                _sash(f, cu - .64, cu + .64, .85, 2.75, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (2, 3), arched=True, extra=0.0)
                _sash(f, cu - .58, cu + .58, 4.05, 5.75, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (2, 3), extra=.25)

    # 2. Rear Waverley Borough Council ("The Burys") civic complex: brown-buff brick + steep grey-slate roofs with rhythmic roof windows!
    rear = poly.difference(front_strip.buffer(-.2))
    rear_eaves, rear_rise = 5.45, 4.45
    for g in getattr(rear, "geoms", [rear]):
        if g.geom_type != "Polygon" or g.area < 18.0:
            continue
        gp = Polygon(g.exterior).simplify(.15)
        if not gp.exterior.is_ccw:
            gp = Polygon(gp.exterior.coords[::-1])
        gpts = np.array(gp.exterior.coords)[:-1]
        z_fn = _poly_roof_ridge(batch, gp, base + rear_eaves, rear_rise, ax_st, "slate", (.48, .51, .56), hip=False)
        across_st = back
        mid_c = float(((gpts @ across_st).min() + (gpts @ across_st).max()) * .5)
        for p, q in zip(gpts, np.roll(gpts, -1, 0)):
            w = float(np.linalg.norm(q - p))
            if w < .3 or front_strip.buffer(.4).contains(Point((p + q) * .5)):
                continue
            f = Frame(batch, p, q - p, base)
            zp, zq = float(z_fn(p)[0]) - base, float(z_fn(q)[0]) - base
            dp, dq = float(p @ across_st - mid_c), float(q @ across_st - mid_c)
            tops = [(0.0, zp), (w, zq)]
            is_gable = (dp * dq < 0)
            if is_gable:
                tops.insert(1, (w * dp / (dp - dq), rear_eaves + rear_rise))
            f.polygon("brick_old", [(0.0, -1.6), (w, -1.6), *tops[::-1]], 0.0, COUNCIL_BRICK)
            if not is_gable and abs(zp - rear_eaves) < .4 and abs(zq - rear_eaves) < .4:
                _eaves_trim(f, w, rear_eaves, CHARCOAL)
                # Rhythmic square white-framed roof windows set into the steep slate roof (hallmark of The Burys in Sheet 0, tile 14!).
                if w >= 8.0:
                    n_rw = max(2, round(w / 3.4))
                    for ri in range(n_rw):
                        ru = w * (ri + .5) / n_rw
                        # Tilted skylight frame sitting proud of the steep slate slope.
                        f.quad("plain", [(ru - .62, rear_eaves + 1.05, -1.15), (ru + .62, rear_eaves + 1.05, -1.15),
                                         (ru + .62, rear_eaves + 2.25, -2.45), (ru - .62, rear_eaves + 2.25, -2.45)], WHITE)
                        f.quad("glass", [(ru - .52, rear_eaves + 1.15, -1.24), (ru + .52, rear_eaves + 1.15, -1.24),
                                         (ru + .52, rear_eaves + 2.15, -2.34), (ru - .52, rear_eaves + 2.15, -2.34)],
                               (.78, .84, .90), [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)
            if w >= 5.5:
                # Dark-red framed glazed council ground-floor entrance & office windows (Sheet 0, tile 14).
                cols = max(2, round(w / 3.2))
                for ci in range(cols):
                    cu = w * (ci + .5) / cols
                    _sash(f, cu - .82, cu + .82, .65, 2.45, (.34, .035, .04), COUNCIL_BRICK, None, (2, 2), extra=0.0)
                    _sash(f, cu - .72, cu + .72, 3.25, 4.75, CHARCOAL, ASHLAR_TRIM, None, (2, 2), extra=.20)


def waitrose_godalming(batch, b, ground, height=None):
    """Waitrose, Godalming (Bridge St / Flambard Way, link:81): brick & dark-green pitched-roof supermarket with undercroft & glazed pyramidal entrance canopy."""
    poly, pts = _ccw_pts(b)
    # Main Flambard Way edge: edge 5 (43.3 m, out=-43 deg SE); Bridge St / NE car-park edge: edge 6 (46.3 m, out=49 deg NE).
    d = pts[6] - pts[5]
    axis = d / np.linalg.norm(d)
    # 4.38 m terrain slope across footprint: Flambard Way at ~38.8 m, Bridge Street deck at ~42.3 m!
    deck_z = ground + 3.35
    eaves_z = deck_z + 4.45
    rise = 3.25
    # Shallow hipped dark grey-slate roof (NOT a flat shed!).
    _poly_roof_ridge(batch, poly, eaves_z, rise, axis, "slate", (.44, .47, .52), hip=True)

    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        w = float(np.linalg.norm(q - p))
        if w < .2:
            continue
        f = Frame(batch, p, q - p, ground)
        deck_v = deck_z - ground
        eaves_v = eaves_z - ground

        if i in (3, 5) and w >= 8.0:
            # Sloping Flambard Way flank: brick-piered open ground-floor undercroft car park + brick/glazed upper supermarket + Waitrose-green fascia!
            f.rect("concrete", 0.0, w, -.8, deck_v, -.75, (.24, .24, .23))
            f.box("concrete", 0.0, w, deck_v - .32, deck_v + .12, -.80, .08, (.70, .69, .65), "flrtb")
            n_piers = max(2, round(w / 5.4))
            for pi in range(n_piers + 1):
                pu = min(max(w * pi / n_piers, .35), w - .35)
                f.box("brick_old", pu - .42, pu + .42, -.8, deck_v - .30, -.75, .06, (.94, .78, .66), "flr")
            # Upper supermarket deck in warm red-buff brick with brick pilasters & dark-green framed glazed retail bays.
            f.rect("brick_old", 0.0, w, deck_v + .12, eaves_v - .95, 0.0, (.96, .80, .68))
            n_bays = max(2, round(w / 5.4))
            bw = w / n_bays
            for bi in range(n_bays):
                ba, bb = bi * bw + .48, (bi + 1) * bw - .48
                if bb - ba > 1.2:
                    v_lo, v_hi = deck_v + .85, eaves_v - 1.08
                    # Hollow dark-green perimeter window frame with glass cleanly in front of interior backing!
                    f.rect("inside", ba + .08, bb - .08, v_lo + .08, v_hi - .08, .016, (.24, .22, .20))
                    f.rect("shopglass", ba + .08, bb - .08, v_lo + .08, v_hi - .08, .036)
                    f.box("paint", ba, bb, v_lo, v_lo + .09, 0.0, .07, WAITROSE_GREEN, "flrtb")
                    f.box("paint", ba, bb, v_hi - .09, v_hi, 0.0, .07, WAITROSE_GREEN, "flrtb")
                    f.box("paint", ba, ba + .09, v_lo, v_hi, 0.0, .07, WAITROSE_GREEN, "flr")
                    f.box("paint", bb - .09, bb, v_lo, v_hi, 0.0, .07, WAITROSE_GREEN, "flr")
                    for mu in np.linspace(ba + 1.2, bb - 1.2, max(1, int((bb - ba) / 1.4))):
                        f.box("paint", mu - .03, mu + .03, v_lo, v_hi, .038, .068, WAITROSE_GREEN, "flr")
            # Deep Waitrose-green fascia band + wide overhanging dark-grey-green eaves canopy.
            f.box("paint", 0.0, w, eaves_v - .95, eaves_v, 0.0, .14, WAITROSE_GREEN, "flrtb")
            f.box("metal", -.1, w + .1, eaves_v - .12, eaves_v + .06, 0.0, .82, CHARCOAL, "flrtb")
            if i == 5:
                _draw_sign(f, "landmark:waitrose", w * .38, eaves_v - .48, .15, 8.2, .76, WHITE)
                _draw_sign(f, "landmark:waitrose", w * .76, eaves_v - .48, .15, 6.4, .68, WHITE)
        else:
            # Bridge Street / car-park / side elevations: warm brick + Waitrose-green fascia & overhanging dark eaves.
            f.rect("brick_old", 0.0, w, -.8, eaves_v - .95, 0.0, (.96, .80, .68))
            f.box("paint", 0.0, w, eaves_v - .95, eaves_v, 0.0, .14, WAITROSE_GREEN, "flrtb")
            f.box("metal", -.05, w + .05, eaves_v - .12, eaves_v + .06, 0.0, .65, CHARCOAL, "flrtb")
            if i == 6:
                # Bridge Street / car-park front (46.3 m): wide glazed store entrance + signature glazed pyramidal entrance canopy (Sheet 0, tile 15)!
                cu = w * .28
                # Glazed entrance storefront below canopy.
                f.rect("inside", cu - 5.5, cu + 5.5, deck_v - .2, eaves_v - 1.0, .015, (.24, .23, .20))
                f.rect("shopglass", cu - 5.5, cu + 5.5, deck_v - .2, eaves_v - 1.0, .04)
                for mu in np.linspace(cu - 5.2, cu + 5.2, 6):
                    f.box("paint", mu - .05, mu + .05, deck_v - .2, eaves_v - .95, 0.0, .08, WAITROSE_GREEN, "flr")
                _draw_sign(f, "landmark:waitrose", cu, eaves_v - .48, .15, 6.8, .72, WHITE)
                # Glazed pyramidal / hipped glass entrance atrium canopy projecting 4.6 m into the forecourt!
                cw, cd = 8.4, 4.6
                apex = f.at(cu, eaves_v + 1.85, cd * .5)
                base_pts = [f.at(cu - cw * .5, eaves_v - .15, 0.0), f.at(cu + cw * .5, eaves_v - .15, 0.0),
                            f.at(cu + cw * .5, eaves_v - .15, cd), f.at(cu - cw * .5, eaves_v - .15, cd)]
                for p0, p1 in zip(base_pts, base_pts[1:] + base_pts[:1]):
                    _outward_tri(batch, "glass", [p0, p1, apex], (0, 0, 1), (.82, .88, .92))
                f.box("metal", cu - cw * .5, cu + cw * .5, eaves_v - .32, eaves_v - .10, cd - .12, cd + .08, CHARCOAL, "flrtb")
                for pu in (cu - cw * .46, cu + cw * .46):
                    f.box("metal", pu - .10, pu + .10, deck_v - .6, eaves_v - .22, cd - .16, cd + .04, CHARCOAL, "flr")


LANDMARK_SIGNS = {
    "landmark:united_church": ("Godalming\nUnited Church", 1),
    "landmark:st_john": ("ST JOHN THE\nEVANGELIST", 4),
    "landmark:borough_hall": ("Borough Hall", 1),
    "landmark:waverley_bc": ("Waverley\nBorough Council", 4),
    "landmark:waitrose": ("Waitrose", 4),
    "landmark:fire_station": ("GODALMING FIRE STATION", 2),
    **ROUTE_SIGNS,
}

LANDMARKS = {
    402531510: pepperpot,
    344369671: parish_church,
    404418678: godalming_united_church,
    404418680: british_school_clock_tower,
    404418679: godalming_fire_station,
    469951092: st_john_farncombe,
    373757622: borough_hall_and_council,
    301054186: waitrose_godalming,
    **ROUTE_LANDMARKS,
}
