"""Buildings that deserve their own model."""
import numpy as np
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import split, unary_union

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
    SLATE_DARK,
    SLATE_PURPLE,
    TILE_DARK,
    WHITE,
    _ccw_pts,
    _chimney,
    _draw_sign,
    _edge_ground,
    _eaves_trim,
    _poly_roof_ridge,
    _rect_gable_building,
    _sash,
    _solid_box,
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


def _glass_polygon(f, points, w=0.0, tint=DARK_GLASS, extra=0.0):
    """Flat (u, v) glass polygon with UVs normalised to [0, 1] so the glass shader's vertical gradient never extrapolates."""
    shape = Polygon(points)
    if shape.exterior.is_ccw is False:
        points = points[::-1]
    c = np.asarray(points, float)
    t = earcut.triangulate_float64(c, np.array([len(c)], "u4")).reshape(-1, 3)
    a, b, d = c[t[:, 0]], c[t[:, 1]], c[t[:, 2]]
    back = (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0]) < 0
    t[back] = t[back][:, [0, 2, 1]]
    p = f.at(c[:, 0], c[:, 1], w)
    lo = c.min(0)
    span = np.maximum(c.max(0) - lo, 1e-4)
    uv = (c - lo) / span
    f.batch.add("glass", p, np.repeat(f.w[None], len(p), 0), uv, t, tint, extra)


def _gothic_window(f, u, v0, w, h, lights=2, tracery=False, segs=5):
    """Pointed Gothic church window in pale limestone tracery set slightly proud of the stone wall."""
    r = w / 2
    spring = v0 + h - min(r * 1.15, h * .45)
    top = v0 + h
    # Pointed two-centred arch curve.
    pts_l = [(u - r + r * (1 - np.cos(t)), spring + (top - spring) * np.sin(t)) for t in np.linspace(0, np.pi / 2, segs)]
    pts_r = [(u + r - r * (1 - np.cos(t)), spring + (top - spring) * np.sin(t)) for t in np.linspace(np.pi / 2, 0, segs)][1:]
    arch = pts_l + pts_r
    # Outer pale stone surround + sill.
    pad = .14
    out_l = [(u - (r + pad) + (r + pad) * (1 - np.cos(t)), spring + (top - spring + pad * 1.1) * np.sin(t)) for t in np.linspace(0, np.pi / 2, segs)]
    out_r = [(u + (r + pad) - (r + pad) * (1 - np.cos(t)), spring + (top - spring + pad * 1.1) * np.sin(t)) for t in np.linspace(np.pi / 2, 0, segs)][1:]
    f.polygon("ashlar", [(u - r - pad, v0 - .08), (u + r + pad, v0 - .08), *(out_l + out_r)[::-1]], .04, ASHLAR_TRIM)
    f.box("ashlar", u - r - pad - .05, u + r + pad + .05, v0 - .14, v0 - .02, 0, .14, ASHLAR_TRIM, "flrtb")
    # Dark recessed leaded glass inside the pointed arch (normalised UV, extra=0 disables domestic curtains).
    _glass_polygon(f, [(u - r, v0), (u + r, v0), *arch[::-1]], .072, DARK_GLASS, extra=0.0)
    # Stone mullions and hood transom bar.
    for i in range(1, lights):
        mu = u - r + w * i / lights
        f.box("ashlar", mu - .038, mu + .038, v0, spring + (top - spring) * .62, .076, .112, ASHLAR_TRIM, "flr")
    f.box("ashlar", u - r, u + r, spring - .03, spring + .03, .076, .112, ASHLAR_TRIM, "ftb")
    if tracery and w >= 1.8:
        # Decorated Gothic quatrefoil/rose tracery ring in the pointed arch head.
        cy = spring + (top - spring) * .48
        tr = min(r * .42, (top - spring) * .36)
        ring_a = np.linspace(0, 2 * np.pi, 11)[:-1]
        for a0, a1 in zip(ring_a, np.roll(ring_a, -1)):
            p0 = (u + tr * np.cos(a0), cy + tr * np.sin(a0))
            p1 = (u + tr * np.cos(a1), cy + tr * np.sin(a1))
            q0 = (u + (tr - .08) * np.cos(a0), cy + (tr - .08) * np.sin(a0))
            q1 = (u + (tr - .08) * np.cos(a1), cy + (tr - .08) * np.sin(a1))
            f.quad("ashlar", [(p0[0], p0[1], .118), (p1[0], p1[1], .118), (q1[0], q1[1], .118), (q0[0], q0[1], .118)], ASHLAR_TRIM)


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


CHURCH_SLATE = SLATE_DARK
ST_JOHN_TILE = (.12, .16, .19)
WAITROSE_GREEN = (.012, .125, .048)
FIRE_RED = (.48, .016, .016)
ROYAL_BLUE = (.012, .045, .24)
BOROUGH_BRICK = (1.02, .74, .58)
COUNCIL_BRICK = (.90, .80, .70)


def _octagonal_prism(batch, centre, z0, z1, r0, r1, mat, col, ang0=0.0, sides=8):
    """Regular n-sided vertical or tapered stone/slate shaft or spire frustum."""
    dirs = [np.array([np.cos(ang0 + i * 2 * np.pi / sides), np.sin(ang0 + i * 2 * np.pi / sides)]) for i in range(sides)]
    b_ring = [centre + r0 * d for d in dirs]
    t_ring = [centre + r1 * d for d in dirs]
    for i in range(sides):
        p0, p1 = b_ring[i], b_ring[(i + 1) % sides]
        q0, q1 = t_ring[i], t_ring[(i + 1) % sides]
        out = dirs[i] + dirs[(i + 1) % sides]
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
    f.polygon("plain", [(cx + r * .88 * np.cos(t), cy + r * .88 * np.sin(t)) for t in ang], w + .026, WHITE)
    for deg, ln, wd in ((60, r * .55, r * .07), (320, r * .76, r * .05)):
        t = np.radians(90 - deg)
        d, s = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)]) * wd
        m, tip = np.array([cx, cy]) - d * (r * .10), np.array([cx, cy]) + d * ln
        f.polygon("plain", [m - s, tip - s * .5, tip + s * .5, m + s], w + .050, BLACK)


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
    _solid_box(wf, "ashlar", cx - .08, cx + .08, ridge, ridge + .95, -.05, .10, ASHLAR_TRIM)
    _solid_box(wf, "ashlar", cx - .30, cx + .30, ridge + .54, ridge + .68, -.05, .10, ASHLAR_TRIM)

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
        _solid_box(pf, "metal", 0.0, .06, 0.0, .95, -.03, .03, CHARCOAL)

    # 3. Rear SE Church Hall wing (red brick & stone, dark slate roof, covering v4..v11 cleanly).
    _gable_block(batch, origin, ax, perp, ground, 13.0, 31.0, -25.0, -front_w * .5 + .4, 4.7, 8.3, "y",
                 buttresses=False, windows_sides=[("S", 1, 2.4, 3.6, 3), ("W", 2, 1.3, 2.2, 2)],
                 wall_mat="brick_red", wall_tint=RED_BRICK, roof_mat="slate", roof_tint=CHURCH_SLATE)

    # 4. Freestanding dark-green church noticeboard ("Godalming United Church") angled slightly toward Town Bridge traffic.
    board_dir = (v1 - v0) / front_w
    angled = board_dir * .88 + ax * .47
    bf = Frame(batch, v0 + (v1 - v0) * .78 - ax * 2.8, angled, ground)
    _solid_box(bf, "metal", -1.25, -1.17, -.2, 2.15, -.05, .05, CHARCOAL)
    _solid_box(bf, "metal", 1.17, 1.25, -.2, 2.15, -.05, .05, CHARCOAL)
    _solid_box(bf, "paint", -1.20, 1.20, .82, 2.08, -.06, .06, (.012, .052, .028))
    _draw_sign(bf, "landmark:united_church", 0.0, 1.45, .082, 2.15, .68, CREAM)


def _decorated_white_bargeboard(f, w, eaves, ridge, ov_w=.36):
    """Crisp Victorian white decorated bargeboards with overhanging eaves and cusped apex arch on a road-facing gable."""
    cx = w * .5
    # Two raking white fascia boards standing cleanly proud of the stone gable wall.
    for a0, a1 in (((-.24, eaves - .30), (cx, ridge + .18)), ((cx, ridge + .18), (w + .24, eaves - .30))):
        d = np.array([a1[0] - a0[0], a1[1] - a0[1]])
        L = float(np.linalg.norm(d))
        du = d / max(L, 1e-6)
        # Outward/downward perpendicular in (u, v) plane: downward along the bargeboard face.
        n_down = np.array([du[1], -du[0]])
        if n_down[1] > 0:
            n_down = -n_down
        bw = .30
        b0 = (a0[0] + n_down[0] * bw, a0[1] + n_down[1] * bw)
        b1 = (a1[0] + n_down[0] * bw, a1[1] + n_down[1] * bw)
        # Front face (facing road, +w) and inner edge thickness so bargeboard reads crisply from oblique road angles!
        f.quad("plain", [(b0[0], b0[1], ov_w), (b1[0], b1[1], ov_w), (a1[0], a1[1], ov_w), (a0[0], a0[1], ov_w)], WHITE)
        # Underside soffit of overhanging dark roof between stone wall (w=0) and bargeboard (w=ov_w).
        f.quad("plain", [(b0[0], b0[1], 0.0), (b1[0], b1[1], 0.0), (b1[0], b1[1], ov_w), (b0[0], b0[1], ov_w)], (.82, .81, .78))
        # Scalloped/cusped white timber brackets along the lower bargeboard edge.
        n_cusps = max(3, int(L / 1.05))
        for ci in range(1, n_cusps):
            t = ci / n_cusps
            pu = b0[0] + (b1[0] - b0[0]) * t
            pv = b0[1] + (b1[1] - b0[1]) * t
            f.box("plain", pu - .06, pu + .06, pv - .14, pv + .04, ov_w - .06, ov_w, WHITE, "flrb")
    # Decorative white pointed-arch / collar trim right below the gable apex (exact signature detail in Geograph 3495933!).
    apex_drop = min(1.35, (ridge - eaves) * .30)
    span_a = apex_drop * (w * .5) / max(ridge - eaves, .5)
    f.box("plain", cx - span_a * .82, cx + span_a * .82, ridge - apex_drop - .08, ridge - apex_drop + .08, ov_w - .08, ov_w, WHITE, "flrtb")
    f.box("plain", cx - .06, cx + .06, ridge - apex_drop, ridge + .05, ov_w - .08, ov_w, WHITE, "flr")


def british_school_clock_tower(batch, b, ground, height=None):
    """Former Godalming British School (Bridge Rd, wey:240): four steep road-facing Bargate-stone gables with white bargeboards & tapering stone clock tower."""
    poly, pts = _ccw_pts(b)
    # Local coords: origin = pts[7] (NW corner), ax along Bridge Road NNE->SSW (pts[7]->pts[16], 27.6 m), back ESE into site.
    v_n, v_s = pts[7], pts[16]
    span = float(np.linalg.norm(v_s - v_n))
    ax = (v_s - v_n) / span
    back = np.array([-ax[1], ax[0]])
    pt = lambda s, t: v_n + s * ax + t * back
    _, z_hi = _edge_ground(height, v_n, v_s, ground)
    base = max(ground, z_hi - .35)
    eaves = 3.75

    # 1. FOUR steep Bargate-stone gables FACING Bridge Road (ridges run perpendicular along `back`, dark blue-grey slate roofs!).
    # Exact OSM footprint bays:
    #   North outer gable (e7):  s = [0.00,  7.14], t = [0.00, 19.8], ridge = 9.45
    #   North inner gable (e9):  s = [7.14, 11.84], t = [1.05, 10.1], ridge = 8.45
    #   South inner gable (e13): s = [14.12, 18.25], t = [0.95, 10.1], ridge = 8.35
    #   South outer gable (e15): s = [18.25, 27.59], t = [0.00, 20.6], ridge = 9.95
    # Plus central hall connector behind the clock tower (s = [11.5, 14.4], t = [1.6, 10.1]).
    gables_spec = [
        (0.00, 7.14, 0.00, 19.8, 9.45, "north_outer"),
        (7.14, 11.84, 1.05, 10.1, 8.45, "north_inner"),
        (14.12, 18.25, 0.95, 10.1, 8.35, "south_inner"),
        (18.25, 27.59, 0.00, 20.6, 9.95, "south_outer"),
    ]
    for s0, s1, t0, t1, ridge, kind in gables_spec:
        gw = s1 - s0
        gf = _rect_gable_building(batch, v_n, ax, back, base, s0, s1, t0, t1, eaves, ridge,
                                  "stone", BARGATE, "slate", SLATE_DARK, ridge_along="t", gable_coping=None, hip=False)
        ff = gf["front"]
        # Crisp white decorated Victorian bargeboards + pale ashlar corner quoins on every road-facing gable!
        _decorated_white_bargeboard(ff, gw, eaves, ridge, ov_w=.36)
        for vq in np.arange(.1, eaves - .15, .50):
            ql = .40 if int(vq / .50) % 2 == 0 else .24
            ff.box("ashlar", 0.0, ql, vq, min(vq + .38, eaves), 0.0, .05, ASHLAR_TRIM, "frtb")
            ff.box("ashlar", gw - ql, gw, vq, min(vq + .38, eaves), 0.0, .05, ASHLAR_TRIM, "fltb")
        # Dark-iron ridge cresting along the top of the steep dark slate roof.
        rf = Frame(batch, pt((s0 + s1) * .5, t0 - .22), back, base + ridge)
        rf.box("metal", 0.0, t1 - t0 + .44, .06, .22, -.03, .03, CHARCOAL, "flrtb")

        cx = gw * .5
        if kind == "north_outer":
            # Massive tall bright-white multi-pane schoolroom window (Geograph 3495933 left gable!).
            _sash(ff, cx - 1.65, cx + 1.65, .95, 5.25, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (4, 4), extra=.08)
        elif kind in ("north_inner", "south_inner"):
            # Tall white multi-pane schoolroom window flanking the clock tower.
            _sash(ff, cx - 1.05, cx + 1.05, .95, 4.75, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (3, 4), extra=.08)
        elif kind == "south_outer":
            # Signature 3-window vertical school gable composition + small stone-rimmed oculus + ashlar plaque (Geograph 3495933 & 3504043!).
            _sash(ff, cx - .66, cx + .66, 1.75, 5.75, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (2, 4), extra=.08)
            _sash(ff, cx - 2.35, cx - 1.55, 1.05, 4.15, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (1, 3), extra=.08)
            _sash(ff, cx + 1.55, cx + 2.35, 1.05, 4.15, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (1, 3), extra=.08)
            ff.box("ashlar", cx - .80, cx + .80, .82, 1.38, 0.0, .06, ASHLAR_TRIM, "flrtb")
            # Small circular stone-rimmed oculus high in the gable apex.
            oc_a = np.linspace(0, 2 * np.pi, 13)[:-1]
            ff.polygon("ashlar", [(cx + .42 * np.cos(t), 6.85 + .42 * np.sin(t)) for t in oc_a], .04, ASHLAR_TRIM)
            ff.polygon("glass", [(cx + .28 * np.cos(t), 6.85 + .28 * np.sin(t)) for t in oc_a], .070, DARK_GLASS, extra=0.0)
            # South flank (e16, facing south approach from United Church): eaves trim & white stone-dressed flank windows!
            sf = gf["right"]
            _eaves_trim(sf, t1 - t0, eaves, CHARCOAL)
            for wu in (3.2, 8.2, 13.4, 17.6):
                _sash(sf, wu - .62, wu + .62, 1.15, 3.15, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (2, 3), extra=.15)
        if kind == "north_outer":
            nf = gf["left"]
            _eaves_trim(nf, t1 - t0, eaves, CHARCOAL)
            for wu in (3.2, 8.2, 13.4):
                _sash(nf, wu - .62, wu + .62, 1.15, 3.15, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (2, 3), extra=.15)

    # Central connecting hall behind the clock tower closing s = [11.6, 14.3], t = [1.8, 10.1].
    _rect_gable_building(batch, v_n, ax, back, base, 11.6, 14.3, 1.8, 10.1, eaves, 7.6,
                         "stone", BARGATE, "slate", SLATE_DARK, ridge_along="s", gable_coping=None, hip=False)

    # 2. ICONIC 5-STAGE TAPERING STONE CLOCK TOWER standing right on the pavement line at e11 (s = [11.84, 14.12], t = 0..2.3)!
    tc = pt(12.98, 1.18)
    ang_ax = float(np.arctan2(ax[1], ax[0]))
    ang8 = ang_ax + np.pi / 8
    ang12 = ang_ax + np.pi / 12

    # Stage 1 (base -1.0 -> 3.45 m): battered square Bargate-stone plinth with heavy stepped angled corner buttresses & pale ashlar caps!
    bw0 = 1.24
    sq0 = [pt(12.98 - bw0, 1.18 - bw0), pt(12.98 + bw0, 1.18 - bw0),
           pt(12.98 + bw0, 1.18 + bw0), pt(12.98 - bw0, 1.18 + bw0)]
    for p0, p1 in zip(sq0, sq0[1:] + sq0[:1]):
        tf = Frame(batch, p0, p1 - p0, base)
        L = float(np.linalg.norm(p1 - p0))
        tf.rect("stone", 0.0, L, -1.0, 3.45, 0.0, BARGATE)
        tf.box("ashlar", -.05, L + .05, 1.75, 2.02, 0.0, .09, ASHLAR_TRIM, "flrtb")
        tf.box("ashlar", -.05, L + .05, 3.32, 3.56, 0.0, .10, ASHLAR_TRIM, "flrtb")
        # Corner stepped buttresses projecting out towards the pavement line.
        for bu in (.18, L - .18):
            tf.box("stone", bu - .26, bu + .26, -1.0, 1.80, 0.0, .44, BARGATE, "flr")
            tf.quad("ashlar", [(bu - .28, 1.80, .46), (bu + .28, 1.80, .46), (bu + .24, 2.08, .24), (bu - .24, 2.08, .24)], ASHLAR_TRIM)
            tf.box("stone", bu - .22, bu + .22, 2.04, 3.36, 0.0, .24, BARGATE, "flr")
            tf.quad("ashlar", [(bu - .24, 3.36, .26), (bu + .24, 3.36, .26), (bu + .20, 3.60, 0.0), (bu - .20, 3.60, 0.0)], ASHLAR_TRIM)

    # Stage 2 (3.45 -> 5.55 m): steeply tapering Bargate-stone broach transition from square base to slender octagonal shaft!
    _octagonal_prism(batch, tc, base + 3.45, base + 5.55, 1.46, 1.06, "stone", BARGATE, ang8, sides=8)
    _octagonal_prism(batch, tc, base + 5.45, base + 5.68, 1.12, 1.10, "ashlar", ASHLAR_TRIM, ang8, sides=8)

    # Stage 3 (5.68 -> 8.00 m): slender octagonal Bargate-stone lancet stage + pale ashlar triangular zigzag chevron frieze (signature photo detail!).
    _octagonal_prism(batch, tc, base + 5.68, base + 8.00, 1.06, 1.04, "stone", BARGATE, ang8, sides=8)
    # Recessed narrow arched lancets + sawtooth pale-ashlar zigzag frieze triangles on each of the 8 faces (outward normal = +out_v)!
    oct_dirs = [np.array([np.cos(ang8 + i * np.pi / 4), np.sin(ang8 + i * np.pi / 4)]) for i in range(8)]
    for i in range(8):
        out_v = oct_dirs[i] + oct_dirs[(i + 1) % 8]
        out_v = out_v / np.linalg.norm(out_v)
        u_v = np.array([-out_v[1], out_v[0]])
        face_r = 1.05 * np.cos(np.pi / 8)
        ff_t = Frame(batch, tc + out_v * face_r, u_v, base)
        ff_t.box("ashlar", -.22, .22, 5.88, 6.95, 0.0, .04, ASHLAR_TRIM, "flrtb")
        ff_t.rect("plain", -.13, .13, 5.95, 6.86, .058, (.08, .08, .09))
        # Triangular ashlar zigzag chevron motif around top of octagon (v = 7.12..8.00 m).
        ff_t.polygon("ashlar", [(-.38, 7.12), (.38, 7.12), (0.0, 8.00)], .045, ASHLAR_TRIM)
        ff_t.polygon("stone", [(-.25, 7.22), (.25, 7.22), (0.0, 7.82)], .072, (.54, .46, .34))

    # Stage 4 (7.95 -> 9.95 m): 12-sided circular pale-stone clock drum with clock faces, dark quatrefoils & bold flared stone ring cornice!
    _octagonal_prism(batch, tc, base + 7.95, base + 9.72, 1.08, 1.12, "ashlar", (.84, .79, .68), ang12, sides=12)
    _octagonal_prism(batch, tc, base + 9.65, base + 9.95, 1.14, 1.32, "ashlar", ASHLAR_TRIM, ang12, sides=12)
    _octagonal_prism(batch, tc, base + 9.95, base + 10.10, 1.32, 1.24, "ashlar", ASHLAR_TRIM, ang12, sides=12)
    # Circular white clock faces facing Bridge Road (WNW) plus NNE and SSW approaches, with recessed dark roundels between them!
    for c_ang in (float(np.arctan2(-back[1], -back[0])), float(np.arctan2(-ax[1], -ax[0])), float(np.arctan2(ax[1], ax[0]))):
        out_v = np.array([np.cos(c_ang), np.sin(c_ang)])
        u_v = np.array([-out_v[1], out_v[0]])
        cf = Frame(batch, tc + out_v * 1.10, u_v, base + 8.88)
        _clock_dial(cf, 0.0, 0.0, .44, .04)
    for d_ang in (float(np.arctan2(-back[1], -back[0])) + np.pi / 4, float(np.arctan2(-back[1], -back[0])) - np.pi / 4):
        out_v = np.array([np.cos(d_ang), np.sin(d_ang)])
        u_v = np.array([-out_v[1], out_v[0]])
        qf = Frame(batch, tc + out_v * 1.10, u_v, base + 8.88)
        ang_q = np.linspace(0, 2 * np.pi, 13)[:-1]
        qf.polygon("ashlar", [(.34 * np.cos(t), .34 * np.sin(t)) for t in ang_q], .03, ASHLAR_TRIM)
        qf.polygon("plain", [(.22 * np.cos(t), .22 * np.sin(t)) for t in ang_q], .058, (.12, .12, .13))

    # Stage 5 (10.10 -> 15.85 m): SMOOTH CONCAVE FLARED SLATE SPIRE (5 bell-curved 12-sided frustums!) + ornate finial to 17.2 m!
    spire_rings = [
        (10.10, 1.18),
        (11.00, .82),
        (12.10, .54),
        (13.40, .30),
        (14.70, .14),
        (15.85, .02),
    ]
    for (z_a, r_a), (z_b, r_b) in zip(spire_rings[:-1], spire_rings[1:]):
        _octagonal_prism(batch, tc, base + z_a, base + z_b, r_a, r_b, "slate", (.16, .17, .21), ang12, sides=12)
    fin = Frame(batch, tc - ax * .03, ax, base + 15.75)
    _solid_box(fin, "metal", 0.0, .06, 0.0, 1.45, -.03, .03, CHARCOAL)
    _solid_box(fin, "metal", -.24, .30, .78, .86, -.03, .03, CHARCOAL)
    _solid_box(fin, "metal", -.10, .16, .34, .54, -.10, .10, CHARCOAL)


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
        # Crisp overhanging modernist bright-white roof fascia on all sides.
        f.box("plain", -.06, w + .06, wall_h - .58, wall_h + .08, 0.0, .28, (.94, .94, .92), "flrtb")
        if i == 0:
            # Bridge Road facade (12.2 m): left brick plinth + hollow-framed glazed watchroom bay; right concrete + twin bright red appliance doors!
            f.rect("brick_old", 0.0, 4.3, -.8, .68, 0.0, (.82, .66, .58))
            f.rect("brick_old", 0.0, .20, .68, wall_h - .58, 0.0, (.82, .66, .58))
            f.rect("brick_old", 4.20, 4.30, .68, wall_h - .58, 0.0, (.82, .66, .58))
            # Hollow white perimeter frame for glazed watchroom bay (no solid "f" face blocking the glass!).
            f.rect("inside", .20, 4.20, .68, wall_h - .60, .018, (.16, .16, .15))
            f.rect("shopglass", .20, 4.20, .68, wall_h - .60, .048)
            f.box("plain", .20, 4.20, .65, .74, 0.0, .08, WHITE, "flrtb")
            f.box("plain", .20, 4.20, wall_h - .68, wall_h - .58, 0.0, .08, WHITE, "flrtb")
            f.box("plain", .20, .28, .65, wall_h - .58, 0.0, .08, WHITE, "flr")
            f.box("plain", 4.12, 4.20, .65, wall_h - .58, 0.0, .08, WHITE, "flr")
            for mu in (1.5, 2.85):
                f.box("plain", mu - .04, mu + .04, .65, wall_h - .60, .052, .085, WHITE, "flr")
            f.box("plain", .20, 4.20, 2.35, 2.43, .052, .085, WHITE, "ftb")
            # Pale grey concrete appliance surround (starts cleanly at u=4.3 -> zero z-fighting with brick!) + twin pillar-box red folding doors!
            f.rect("concrete", 4.3, w, -.8, wall_h - .58, 0.0, (.84, .84, .82))
            for du in (6.15, 10.05):
                f.box("paint", du - 1.62, du + 1.62, 0.0, 3.58, 0.0, .06, FIRE_RED, "flrt")
                for su in (-0.80, 0.0, 0.80):
                    f.box("metal", du + su - .018, du + su + .018, 0.0, 3.58, .06, .082, CHARCOAL, "flr")
                f.rect("glass", du - 1.35, du + 1.35, 2.65, 3.18, .084, DARK_GLASS, [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)
            # Crisp red & white sign on the overhanging white fascia.
            f.box("paint", 4.6, w - .4, wall_h - .48, wall_h - .04, .28, .32, FIRE_RED, "flrtb")
            _draw_sign(f, "landmark:fire_station", (4.6 + w - .4) * .5, wall_h - .26, .342, 6.8, .30, WHITE)
        elif i == 5:
            # Corner glazing wrapping onto north return (v5->v0) with hollow frame!
            f.rect("brick_old", 0.0, w, -.8, .68, 0.0, (.82, .66, .58))
            f.rect("brick_old", 0.0, .20, .68, wall_h - .58, 0.0, (.82, .66, .58))
            f.rect("brick_old", w - .20, w, .68, wall_h - .58, 0.0, (.82, .66, .58))
            f.rect("inside", .20, w - .20, .68, wall_h - .60, .018, (.16, .16, .15))
            f.rect("shopglass", .20, w - .20, .68, wall_h - .60, .048)
            f.box("plain", .20, w - .20, .65, .74, 0.0, .08, WHITE, "flrtb")
            f.box("plain", .20, w - .20, wall_h - .68, wall_h - .58, 0.0, .08, WHITE, "flrtb")
            f.box("plain", .20, .28, .65, wall_h - .58, 0.0, .08, WHITE, "flr")
            f.box("plain", w - .28, w - .20, .65, wall_h - .58, 0.0, .08, WHITE, "flr")
        else:
            f.rect("brick_old", 0.0, w, -.8, wall_h - .58, 0.0, (.82, .66, .58))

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
        _solid_box(sf, "wood", su - .11, su + .11, 1.05, 2.85, pd - .22, pd, DARK_TIMBER)
        _solid_box(sf, "wood", su - .09, su + .09, 1.05, 2.85, .05, .25, DARK_TIMBER)
    sf.box("wood", pu - pw * .5, pu + pw * .5, 2.68, 2.88, 0.0, pd + .06, DARK_TIMBER, "flrtb")
    sf.polygon("render", [(pu - pw * .5, 2.85), (pu + pw * .5, 2.85), (pu, 4.55)], pd - .02, (.86, .84, .78))
    sf.box("wood", pu - .09, pu + .09, 2.85, 4.55, pd - .02, pd + .06, DARK_TIMBER, "flr")
    for side in (-1, 1):
        pts_d = [(pu, 2.95, pd + .04), (pu + side * .85, 3.65, pd + .04),
                 (pu + side * .85, 3.80, pd + .04), (pu, 3.10, pd + .04)]
        sf.quad("wood", pts_d if side > 0 else pts_d[::-1], DARK_TIMBER)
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
    _solid_box(nf, "wood", -1.05, -.97, -.2, 2.05, -.05, .05, DARK_TIMBER)
    _solid_box(nf, "wood", .97, 1.05, -.2, 2.05, -.05, .05, DARK_TIMBER)
    _solid_box(nf, "paint", -1.00, 1.00, .84, 2.00, -.05, .05, ROYAL_BLUE)
    _draw_sign(nf, "landmark:st_john", 0.0, 1.42, .072, 1.82, .64, WHITE)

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
    # Square Bargate-stone bell-turret base + dark timber-louvred belfry + stubby broached octagonal dark-slate spire right over west gable!
    sc = v0 + perp * (nave_w * .5) + ax * 1.95
    th = 1.42
    tc = [sc - ax * th - perp * th, sc + ax * th - perp * th, sc + ax * th + perp * th, sc - ax * th + perp * th]
    for p0, p1 in zip(tc, tc[1:] + tc[:1]):
        tf = Frame(batch, p0, p1 - p0, ground + 10.6)
        tf.rect("stone", 0.0, 2 * th, 0.0, 2.2, 0.0, BARGATE)
        tf.rect("wood", 0.0, 2 * th, 2.2, 3.6, 0.0, (.14, .12, .10))
        tf.rect("plain", .45, 2 * th - .45, 2.35, 3.45, .025, (.06, .06, .07))
    ang0 = float(np.arctan2(ax[1], ax[0])) + np.pi / 8
    _octagonal_prism(batch, sc, ground + 14.2, ground + 18.6, 1.46, .02, "slate", SLATE_DARK, ang0)
    fin = Frame(batch, sc - ax * .03, ax, ground + 18.5)
    _solid_box(fin, "metal", 0.0, .06, 0.0, 1.05, -.03, .03, CHARCOAL)

    # 3. Projecting gabled north-west church hall / north aisle & south-east transept covering the OSM polygon.
    _gable_block(batch, v0, ax, perp, ground, -2.2, 22.0, nave_w - .4, nave_w + 11.2, 4.4, 9.2, "x",
                 buttresses=False, windows_sides=[("W", 2, .85, 2.4, 1), ("N", 3, .85, 2.4, 1)],
                 wall_mat="stone", wall_tint=BARGATE, roof_mat="tiles", roof_tint=ST_JOHN_TILE)
    _gable_block(batch, v0, ax, perp, ground, 22.0, 33.0, nave_w - .4, nave_w + 6.5, 4.5, 9.8, "y",
                 buttresses=False, windows_sides=[("N", 3, .85, 2.6, 1)],
                 wall_mat="stone", wall_tint=BARGATE, roof_mat="tiles", roof_tint=ST_JOHN_TILE)


def _borough_hall_arcade(f, w, arcade_h, wall_tint, stone_tint):
    """Three clean deeply-recessed semicircular brick arches on the ground floor of Godalming Borough Hall."""
    depth = .44
    bay = w / 3.0
    spring = 1.98
    for bi in range(3):
        u0, u1 = bi * bay, (bi + 1) * bay
        pier = .36
        r = (bay - 2 * pier) * .5
        c = (u0 + u1) * .5
        top_r = min(r, arcade_h - spring - .38)
        arch = [(c + r * np.cos(t), spring + top_r * np.sin(t)) for t in np.linspace(0, np.pi, 13)]
        # Front brick face with arch cutout (piers + spandrel).
        f.polygon("brick_red", [(u0, -1.6), (c - r, -1.6), (c - r, spring), (u0, spring)], 0.0, wall_tint)
        f.polygon("brick_red", [(c + r, -1.6), (u1, -1.6), (u1, spring), (c + r, spring)], 0.0, wall_tint)
        f.polygon("brick_red", [(u0, spring), *arch[::-1], (u1, spring), (u1, arcade_h), (u0, arcade_h)], 0.0, wall_tint)
        # Recessed brick inner arch soffit/reveals.
        rim = [(c + r, 0.0), *arch, (c - r, 0.0)]
        for a, d_pt in zip(rim[:-1], rim[1:]):
            f.quad("brick_red", [(a[0], a[1], 0.0), (d_pt[0], d_pt[1], 0.0), (d_pt[0], d_pt[1], -depth), (a[0], a[1], -depth)][::-1], tuple(v * .82 for v in wall_tint))
        # Sandstone impost blocks & prominent trapezoidal keystone at top of arch!
        f.box("ashlar", u0, c - r + .02, spring - .10, spring + .04, -depth, .07, stone_tint, "flrtb")
        f.box("ashlar", c + r - .02, u1, spring - .10, spring + .04, -depth, .07, stone_tint, "flrtb")
        f.box("ashlar", c - .16, c + .16, spring + top_r - .08, spring + top_r + .28, 0.0, .10, stone_tint, "flrtb")
        # Recessed glazing/doors inside the arch at w = -depth: left 2 arches = white multi-pane glazed doors; right arch = recessed dark oak entrance!
        rf = f.shifted(0.0, 0.0, -depth)
        if bi < 2:
            rf.rect("inside", c - r - .02, c + r + .02, 0.0, spring + top_r + .02, .01, (.16, .16, .15))
            rf.rect("shopglass", c - r - .02, c + r + .02, 0.0, spring + top_r + .02, .04)
            # Crisp white French-door / multi-pane framing inside the arch.
            for mu in np.linspace(c - r + .08, c + r - .08, 5):
                rf.box("plain", mu - .022, mu + .022, 0.0, spring + top_r, .042, .068, WHITE, "flr")
            for mv in (.78, 1.42, 2.02, 2.52):
                rf.box("plain", c - r, c + r, mv - .022, mv + .022, .042, .068, WHITE, "ftb")
        else:
            rf.rect("wood", c - r - .02, c + r + .02, 0.0, spring + top_r + .02, .01, (.12, .06, .04))
            rf.rect("glass", c - r * .55, c + r * .55, 1.55, 2.55, .04, DARK_GLASS, [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)


def borough_hall_and_council(batch, b, ground, height=None):
    """Godalming Borough Hall (Bridge St: clean central pediment over 3 arches flanked by lower plain-slate wings) & Waverley Borough Council ('The Burys')."""
    poly, pts = _ccw_pts(b)
    # Exact Bridge Street axis from central pedimented hall edge e15 (pts[15]->pts[16], L=8.65 m, SW->NE).
    origin = pts[15]
    ax_st = (pts[16] - pts[15]) / np.linalg.norm(pts[16] - pts[15])
    back = np.array([-ax_st[1], ax_st[0]])
    pt = lambda s, t: origin + s * ax_st + t * back
    _, z_hi = _edge_ground(height, pts[13], pts[20], ground)
    base = max(ground, z_hi - .35)
    buff_sand = (.92, .80, .58)
    ne_stone = (.95, .88, .70)

    # 1. CENTRAL PEDIMENTED BOROUGH HALL (e15: s=[0.00, 8.65], t=[0.00, 11.20]):
    #    Built with its own perpendicular dark-slate roof (ridge along `back`) so NO slab ever cuts the pediment or walls!
    hw, hd = 8.65, 11.20
    hall_eaves, hall_ridge = 7.50, 10.15
    arc_h = 3.55
    # Front wall: deeply recessed 3-arch arcade (0..3.55) + upper brick wall + triangular pediment (3.55..10.15).
    cf = Frame(batch, pt(0.0, 0.0), ax_st, base)
    _borough_hall_arcade(cf, hw, arc_h, BOROUGH_BRICK, buff_sand)
    cf.polygon("brick_red", [(0.0, arc_h), (hw, arc_h), (hw, hall_eaves), (hw * .5, hall_ridge), (0.0, hall_eaves)], 0.0, BOROUGH_BRICK)
    # Sandstone band course above arches + bold blue "Borough Hall" lettering!
    cf.box("ashlar", -.08, hw + .08, arc_h - .02, arc_h + .22, 0.0, .12, buff_sand, "flrtb")
    _draw_sign(cf, "landmark:borough_hall", hw * .5, arc_h + .08, .142, 4.4, .44, (.01, .06, .34))
    # 3 tall white 18-pane first-floor sash windows with pale sandstone surrounds & raised trapezoidal keystones!
    for bi in range(3):
        cu = hw * (bi + .5) / 3.0
        cf.box("ashlar", cu - .78, cu + .78, 4.28, 6.62, 0.0, .055, buff_sand, "flrtb")
        cf.box("ashlar", cu - .16, cu + .16, 6.44, 6.82, 0.0, .11, buff_sand, "flrtb")
        _sash(cf.shifted(0.0, 0.0, .055), cu - .64, cu + .64, 4.38, 6.46, WHITE, buff_sand, None, (3, 4), extra=.15)
    # Clean classical sandstone horizontal pediment cornice & raking pediment cornices + circular oculus with 4 keyblocks!
    cf.box("ashlar", -.22, hw + .22, hall_eaves - .22, hall_eaves + .06, 0.0, .30, buff_sand, "flrtb")
    for a0, a1 in (((-.24, hall_eaves - .04), (hw * .5, hall_ridge + .14)),
                   ((hw * .5, hall_ridge + .14), (hw + .24, hall_eaves - .04))):
        cf.quad("ashlar", [(a0[0], a0[1] - .20, .30), (a1[0], a1[1] - .20, .30),
                           (a1[0], a1[1] + .06, .30), (a0[0], a0[1] + .06, .30)], buff_sand)
        cf.quad("ashlar", [(a0[0], a0[1] + .06, .30), (a1[0], a1[1] + .06, .30),
                           (a1[0], a1[1] + .06, -.10), (a0[0], a0[1] + .06, -.10)], buff_sand)
    oc_a = np.linspace(0, 2 * np.pi, 13)[:-1]
    oc_y = hall_eaves + 1.08
    cf.polygon("ashlar", [(hw * .5 + .58 * np.cos(t), oc_y + .58 * np.sin(t)) for t in oc_a], .03, buff_sand)
    cf.polygon("plain", [(hw * .5 + .48 * np.cos(t), oc_y + .48 * np.sin(t)) for t in oc_a], .055, WHITE)
    cf.polygon("glass", [(hw * .5 + .40 * np.cos(t), oc_y + .40 * np.sin(t)) for t in oc_a], .080, DARK_GLASS, extra=0.0)
    # Side & rear walls of central hall + its own perpendicular dark-slate pitched roof!
    for p0, p1, L, is_rear in ((pt(hw, 0.0), pt(hw, hd), hd, False),
                               (pt(hw, hd), pt(0.0, hd), hw, True),
                               (pt(0.0, hd), pt(0.0, 0.0), hd, False)):
        sf_c = Frame(batch, p0, p1 - p0, base)
        if is_rear:
            sf_c.polygon("brick_red", [(0.0, -1.6), (L, -1.6), (L, hall_eaves), (L * .5, hall_ridge), (0.0, hall_eaves)], 0.0, BOROUGH_BRICK)
        else:
            sf_c.rect("brick_red", 0.0, L, -1.6, hall_eaves, 0.0, BOROUGH_BRICK)
    _poly_roof_ridge(batch, Polygon([pt(0.0, .06), pt(hw, .06), pt(hw, hd), pt(0.0, hd)]),
                     base + hall_eaves, hall_ridge - hall_eaves, back, "slate", SLATE_PURPLE, hip=False)
    # Small dark octagonal ventilation cupola behind the left edge of the pediment (matches Godalming_Borough_Hall photo!).
    cup_c = pt(1.55, 3.60)
    _octagonal_prism(batch, cup_c, base + hall_eaves + .6, base + hall_ridge + .65, .44, .42, "lead", (.24, .24, .25))
    _octagonal_prism(batch, cup_c, base + hall_ridge + .65, base + hall_ridge + 1.45, .48, .02, "clay", (.36, .18, .12))

    # 2. SW LOWER RED-BRICK WING (e13: s=[-8.13, 0.00], t=[1.47, 10.20]): plain dark slate roof parallel to Bridge St!
    sw_eaves, sw_ridge = 6.55, 9.15
    swf = _rect_gable_building(batch, origin, ax_st, back, base, -8.13, 0.00, 1.47, 10.20,
                               sw_eaves, sw_ridge, "brick_red", BOROUGH_BRICK, "slate", SLATE_PURPLE,
                               ridge_along="s", gable_coping=buff_sand, hip=False)
    sw_front = swf["front"]
    sw_w = 8.13
    sw_front.box("ashlar", 0.0, sw_w, 3.45, 3.65, 0.0, .09, buff_sand, "ftb")
    sw_front.box("ashlar", -.10, sw_w + .04, sw_eaves - .22, sw_eaves + .04, 0.0, .24, buff_sand, "flrtb")
    for cu in (2.05, 6.20):
        _sash(sw_front, cu - .64, cu + .64, 4.10, 6.00, WHITE, buff_sand, buff_sand, (3, 4), extra=.20)
        _sash(sw_front, cu - .64, cu + .64, .88, 2.72, WHITE, buff_sand, buff_sand, (3, 3), extra=.05)
    # Central oak door with flat canopy + carved sandstone coat-of-arms plaque above it (matches photo!).
    sw_front.box("ashlar", 3.35, 4.85, 0.0, 2.65, 0.0, .08, buff_sand, "flrt")
    sw_front.rect("wood", 3.52, 4.68, .04, 2.52, .09, (.34, .22, .11))
    sw_front.box("metal", 2.95, 5.25, 2.68, 2.82, 0.0, .68, CHARCOAL, "flrtb")
    sw_front.box("ashlar", 3.65, 4.55, 4.35, 5.45, 0.0, .10, buff_sand, "flrtb")
    # SW gable end (e12, swf["left"], L=8.73 m — matches Geograph 634452!): 2 upper sashes, 2 lower sashes + small circular window!
    sw_end = swf["left"]
    sw_end.box("ashlar", 0.0, 8.73, 3.45, 3.65, 0.0, .08, buff_sand, "ftb")
    for wu in (5.95, 7.55):
        _sash(sw_end, wu - .50, wu + .50, 4.10, 5.85, WHITE, buff_sand, buff_sand, (2, 3), extra=.15)
        _sash(sw_end, wu - .50, wu + .50, .88, 2.65, WHITE, buff_sand, buff_sand, (2, 3), extra=.05)

    # 3. NE LOWER BUFF-STONE & RED-BRICK BANDED WING (e17: s=[8.65, 15.54], t=[1.16, 11.20]): plain dark slate roof!
    ne_eaves, ne_ridge = 6.15, 8.20
    nef = _rect_gable_building(batch, origin, ax_st, back, base, 8.65, 15.54, 1.16, 11.20,
                               ne_eaves, ne_ridge, "stone", ne_stone, "slate", SLATE_PURPLE,
                               ridge_along="s", gable_coping=None, hip=False)
    ne_front = nef["front"]
    ne_w = 6.89
    # Distinctive red-brick horizontal string bands & chequered cornice band between floors (photo detail!).
    ne_front.box("brick_red", 0.0, ne_w, 3.12, 3.55, 0.0, .05, BOROUGH_BRICK, "ftb")
    ne_front.box("ashlar", 0.0, ne_w, 3.55, 3.70, 0.0, .08, buff_sand, "ftb")
    ne_front.box("ashlar", 0.0, ne_w, ne_eaves - .18, ne_eaves + .04, 0.0, .20, buff_sand, "flrtb")
    for bi in range(3):
        cu = ne_w * (bi + .5) / 3.0
        _sash(ne_front, cu - .64, cu + .64, .88, 2.75, WHITE, buff_sand, BOROUGH_BRICK, (2, 3), arched=True, extra=0.0)
        _sash(ne_front, cu - .58, cu + .58, 4.02, 5.75, WHITE, buff_sand, BOROUGH_BRICK, (2, 3), extra=.20)

    # 4. NE PROJECTING GABLED 1-BAY BUFF-STONE END (e19: s=[15.54, 19.47], t=[0.74, 11.20]): small perpendicular stone-coped gable + oculus!
    g_w, g_ridge = 3.93, 7.85
    ngf = _rect_gable_building(batch, origin, ax_st, back, base, 15.54, 19.47, 0.74, 11.20,
                               ne_eaves, g_ridge, "stone", ne_stone, "slate", SLATE_PURPLE,
                               ridge_along="t", gable_coping=buff_sand, hip=False)
    ng_front = ngf["front"]
    ng_front.box("brick_red", 0.0, g_w, 3.12, 3.55, 0.0, .05, BOROUGH_BRICK, "ftb")
    ng_front.box("ashlar", -.08, g_w + .08, ne_eaves - .18, ne_eaves + .04, 0.0, .20, buff_sand, "flrtb")
    _sash(ng_front, g_w * .5 - 1.15, g_w * .5 + 1.15, 4.05, 5.65, WHITE, buff_sand, BOROUGH_BRICK, (3, 3), extra=.15)
    _sash(ng_front, g_w * .5 - .64, g_w * .5 + .64, .88, 2.55, WHITE, buff_sand, BOROUGH_BRICK, (2, 2), extra=.05)
    ng_front.polygon("ashlar", [(g_w * .5 + .38 * np.cos(t), ne_eaves + .76 + .38 * np.sin(t)) for t in oc_a], .03, buff_sand)
    ng_front.polygon("glass", [(g_w * .5 + .26 * np.cos(t), ne_eaves + .76 + .26 * np.sin(t)) for t in oc_a], .065, DARK_GLASS, extra=0.0)

    # 5. LOW SINGLE-STOREY BRICK COURTYARD ANNEX (e21: s=[19.47, 28.05], t=[4.67, 13.00], matches LIDAR 2.5-3.0 m & opens town:15..60 sightline!).
    axf = _rect_gable_building(batch, origin, ax_st, back, base, 19.47, 28.05, 4.67, 13.00,
                               2.95, 4.45, "brick_old", COUNCIL_BRICK, "slate", SLATE_PURPLE,
                               ridge_along="s", gable_coping=None, hip=True)
    _eaves_trim(axf["front"], 8.58, 2.95, CHARCOAL)
    for cu in (2.2, 5.8):
        _sash(axf["front"], cu - .68, cu + .68, .85, 2.25, WHITE, buff_sand, None, (2, 2), extra=.15)

    # 6. REAR WAVERLEY BOROUGH COUNCIL ("The Burys"): strictly disjoint from ALL 5 front wings so ZERO rear windows or roofs ever touch Borough Hall!
    front_union = unary_union([
        Polygon([pt(-8.13, 1.47), pt(0.00, 1.47), pt(0.00, 10.20), pt(-8.13, 10.20)]),
        Polygon([pt(0.00, 0.00), pt(8.65, 0.00), pt(8.65, 11.20), pt(0.00, 11.20)]),
        Polygon([pt(8.65, 1.16), pt(15.54, 1.16), pt(15.54, 11.20), pt(8.65, 11.20)]),
        Polygon([pt(15.54, 0.74), pt(19.47, 0.74), pt(19.47, 11.20), pt(15.54, 11.20)]),
        Polygon([pt(19.47, 4.67), pt(28.05, 4.67), pt(28.05, 13.00), pt(19.47, 13.00)]),
    ])
    rear = poly.difference(front_union.buffer(.12))
    rear_eaves, rear_rise = 5.45, 4.25
    for g in getattr(rear, "geoms", [rear]):
        if g.geom_type != "Polygon" or g.area < 22.0:
            continue
        gp = Polygon(g.exterior).simplify(.18)
        if not gp.exterior.is_ccw:
            gp = Polygon(gp.exterior.coords[::-1])
        gpts = np.array(gp.exterior.coords)[:-1]
        z_fn = _poly_roof_ridge(batch, gp, base + rear_eaves, rear_rise, ax_st, "slate", SLATE_PURPLE, hip=False)
        mid_c = float(((gpts @ back).min() + (gpts @ back).max()) * .5)
        for p, q in zip(gpts, np.roll(gpts, -1, 0)):
            w = float(np.linalg.norm(q - p))
            if w < .3 or front_union.buffer(.55).contains(Point((p + q) * .5)):
                continue
            f = Frame(batch, p, q - p, base)
            zp, zq = float(z_fn(p)[0]) - base, float(z_fn(q)[0]) - base
            dp, dq = float(p @ back - mid_c), float(q @ back - mid_c)
            tops = [(0.0, zp), (w, zq)]
            is_gable = (dp * dq < 0)
            if is_gable:
                tops.insert(1, (w * dp / (dp - dq), rear_eaves + rear_rise))
            f.polygon("brick_old", [(0.0, -1.6), (w, -1.6), *tops[::-1]], 0.0, COUNCIL_BRICK)
            if not is_gable and abs(zp - rear_eaves) < .4 and abs(zq - rear_eaves) < .4:
                _eaves_trim(f, w, rear_eaves, CHARCOAL)
                # Rhythmic roof windows placed DIRECTLY onto the exact z_fn roof plane (never floating or slicing!).
                if w >= 9.0:
                    n_rw = max(2, round(w / 3.6))
                    for ri in range(n_rw):
                        ru = w * (ri + .5) / n_rw
                        p_lo_xy = f.at(ru, 0.0, -1.1)[:2]
                        p_hi_xy = f.at(ru, 0.0, -2.4)[:2]
                        v_lo = float(z_fn(p_lo_xy)[0]) - base
                        v_hi = float(z_fn(p_hi_xy)[0]) - base
                        if v_hi > v_lo + .45:
                            f.quad("plain", [(ru - .60, v_lo + .05, -1.06), (ru + .60, v_lo + .05, -1.06),
                                             (ru + .60, v_hi + .05, -2.36), (ru - .60, v_hi + .05, -2.36)], WHITE)
                            f.quad("glass", [(ru - .50, v_lo + .14, -1.12), (ru + .50, v_lo + .14, -1.12),
                                             (ru + .50, v_hi + .01, -2.26), (ru - .50, v_hi + .01, -2.26)],
                                   (.78, .84, .90), [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)
            if w >= 6.0:
                cols = max(2, round(w / 3.4))
                for ci in range(cols):
                    cu = w * (ci + .5) / cols
                    _sash(f, cu - .82, cu + .82, .65, 2.45, (.34, .035, .04), COUNCIL_BRICK, None, (2, 2), extra=0.0)
                    _sash(f, cu - .72, cu + .72, 3.25, 4.75, CHARCOAL, ASHLAR_TRIM, None, (2, 2), extra=.20)


def _glazed_green_canopy(batch, origin, ax, back, base_z, s0, s1, t0, t1, eaves_h, apex_h, ridge_len=3.2):
    """Open-sided glazed, dark-green-framed truncated-pyramid entrance canopy on slender steel columns (Waitrose Godalming!)."""
    pt = lambda s, t: origin + s * ax + t * back
    c00, c10, c11, c01 = pt(s0, t0), pt(s1, t0), pt(s1, t1), pt(s0, t1)
    sm, tm = (s0 + s1) * .5, (t0 + t1) * .5
    sw, td = s1 - s0, t1 - t0
    rl = min(ridge_len * .5, sw * .32)
    r0, r1 = pt(sm - rl, tm), pt(sm + rl, tm)
    ze, za = base_z + eaves_h, base_z + apex_h

    # 1. Slender dark-green steel columns around the perimeter + crisp dark-green perimeter eaves fascia beam!
    col_edges = [(c00, c10, sw), (c10, c11, td), (c11, c01, sw), (c01, c00, td)]
    for p, q, L in col_edges:
        cf = Frame(batch, p, q - p, base_z)
        _solid_box(cf, "paint", -.12, L + .12, eaves_h - .38, eaves_h + .04, -.14, .14, WAITROSE_GREEN)
        n_col = max(2, round(L / 4.5) + 1)
        for ci in range(n_col):
            cu = L * ci / (n_col - 1)
            _solid_box(cf, "paint", cu - .11, cu + .11, -.6, eaves_h - .36, -.11, .11, WAITROSE_GREEN)

    # 2. Four steep transparent sky-reflecting glazed hipped slopes (`shopglass`) with crisp dark-green steel rafters every ~1.2 m!
    slopes = [
        (c00, c10, r1, r0),  # front (t0, facing Bridge Street!)
        (c11, c01, r0, r1),  # back (t1, toward store)
        (c10, c11, r1, r1),  # right hip triangle
        (c01, c00, r0, r0),  # left hip triangle
    ]
    for a, b_pt, top_b, top_a in slopes:
        is_tri = np.linalg.norm(top_b - top_a) < 1e-3
        if is_tri:
            _outward_tri(batch, "shopglass", [[*a, ze], [*b_pt, ze], [*top_a, za]], (0, 0, 1), (1, 1, 1))
        else:
            _outward_quad(batch, "shopglass", [[*a, ze], [*b_pt, ze], [*top_b, za], [*top_a, za]], (0, 0, 1), (1, 1, 1))
        # Crisp dark-green steel glazing rafters visible from both above and underneath the open glass canopy!
        edge_len = float(np.linalg.norm(b_pt - a))
        n_raf = max(3, round(edge_len / 1.15))
        tan = (b_pt - a) / max(edge_len, 1e-6)
        for ri in range(n_raf + 1):
            frac = ri / n_raf
            lo = a * (1.0 - frac) + b_pt * frac
            hi = top_a if is_tri else (top_a * (1.0 - frac) + top_b * frac)
            rw = .048
            # Upper face & underside face of each steel glazing bar so the green frame reads crisply from street level!
            _outward_quad(batch, "paint",
                          [[*(lo - tan * rw), ze + .04], [*(lo + tan * rw), ze + .04],
                           [*(hi + tan * rw), za + .04], [*(hi - tan * rw), za + .04]],
                          (0, 0, 1), WAITROSE_GREEN)
            _outward_quad(batch, "paint",
                          [[*(lo - tan * rw), ze - .04], [*(lo + tan * rw), ze - .04],
                           [*(hi + tan * rw), za - .04], [*(hi - tan * rw), za - .04]],
                          (0, 0, -1), WAITROSE_GREEN)
        # Two horizontal green glazing purlin bars lying cleanly parallel to the glass slope (8 cm thick).
        for pf in (.35, .68):
            lo_f, hi_f = pf - .025, pf + .025
            p_a0, p_b0 = a * (1.0 - lo_f) + top_a * lo_f, b_pt * (1.0 - lo_f) + top_b * lo_f
            p_a1, p_b1 = a * (1.0 - hi_f) + top_a * hi_f, b_pt * (1.0 - hi_f) + top_b * hi_f
            z_lo, z_hi = ze * (1.0 - lo_f) + za * lo_f, ze * (1.0 - hi_f) + za * hi_f
            _outward_quad(batch, "paint",
                          [[*p_a0, z_lo + .04], [*p_b0, z_lo + .04], [*p_b1, z_hi + .04], [*p_a1, z_hi + .04]],
                          (0, 0, 1), WAITROSE_GREEN)
            _outward_quad(batch, "paint",
                          [[*p_a0, z_lo - .04], [*p_b0, z_lo - .04], [*p_b1, z_hi - .04], [*p_a1, z_hi - .04]],
                          (0, 0, -1), WAITROSE_GREEN)
    # Dark-green ridge beam capping the truncated pyramid!
    if np.linalg.norm(r1 - r0) > .2:
        rf = Frame(batch, r0, r1 - r0, za)
        _solid_box(rf, "paint", -.08, float(np.linalg.norm(r1 - r0)) + .08, -.04, .12, -.09, .09, WAITROSE_GREEN)


def waitrose_godalming(batch, b, ground, height=None):
    """Waitrose, Godalming (Bridge St / Flambard Way): brick & dark-green tiled supermarket with glazed green-framed pyramid canopy visible from Bridge Street."""
    poly, pts = _ccw_pts(b)
    # Local coords: origin = pts[6], ax along e6 (SE->NW car-park front, 46.3 m), back SW into store.
    origin = pts[6]
    ax = (pts[7] - pts[6]) / np.linalg.norm(pts[7] - pts[6])
    back = np.array([-ax[1], ax[0]])
    pt = lambda s, t: origin + s * ax + t * back

    # Car park / Bridge Street ground level is ~39.0 m; Flambard Way slopes up to ~42.4 m at SW end.
    carpark_z = float(height(np.array([pts[7], pts[8], pts[9]])).mean()) if height is not None else ground
    eaves_z = carpark_z + 5.20
    rise = 4.55

    # 1. Cut the projecting north corner bay (e7-e8-e9: s=[46.05, 56.05], t=[-6.70, 0.05]) OUT of the main roof polygon!
    #    That 10.0 m x 6.7 m bay IS Waitrose's iconic open-sided glazed, green-framed pyramid entrance canopy!
    canopy_poly = Polygon([pt(45.95, -7.2), pt(56.25, -7.2), pt(56.25, .15), pt(45.95, .15)])
    main_poly = poly.difference(canopy_poly)
    if main_poly.geom_type != "Polygon":
        main_poly = max((g for g in getattr(main_poly, "geoms", []) if g.geom_type == "Polygon"), key=lambda g: g.area)
    if not main_poly.exterior.is_ccw:
        main_poly = Polygon(main_poly.exterior.coords[::-1])

    # Dark weathered brown-grey clay-tiled hipped roof over the main supermarket (matches Waitrose_Godalming photo!).
    _poly_roof_ridge(batch, main_poly, eaves_z, rise, ax, "tiles", TILE_DARK, hip=True)

    # 2. ICONIC GLAZED, DARK-GREEN-FRAMED TRUNCATED-PYRAMID CANOPY right at the Bridge Street corner (s=[46.1, 56.0], t=[-6.65, 0.0])!
    #    Stands tall (eaves 3.85 m, apex 7.65 m above car park) so every driver on Bridge Street sees it clearly!
    _glazed_green_canopy(batch, origin, ax, back, carpark_z, 46.05, 56.05, -6.65, .05, 3.85, 7.65, ridge_len=3.8)
    # Matching lower glazed green-framed pitched link canopy right beside it over the car-park entrance doors!
    _glazed_green_canopy(batch, origin, ax, back, carpark_z, 37.80, 46.05, -4.15, .05, 3.55, 5.55, ridge_len=4.2)

    # 3. SIGNATURE GLAZED DARK-GREEN-FRAMED ENTRANCE GABLE rising from the dark tiled roof right behind the entrance (s=[36.2, 46.2], t=0)!
    #    Clearly displays the green/white "Waitrose" sign facing Bridge Street & the car park (Waitrose_Godalming photo!).
    gf = Frame(batch, pt(36.2, 0.0), ax, carpark_z)
    gw, ge, gr = 10.0, 5.10, 9.65
    gf.polygon("inside", [(0.0, ge), (gw, ge), (gw * .5, gr)], .04, (.18, .20, .18))
    gf.polygon("glass", [(0.0, ge), (gw, ge), (gw * .5, gr)], .075, (.76, .84, .84), extra=0.0)
    # Vertical dark-green mullions across the glazed gable + raking dark-green bargeboards & dark tiled roof behind it!
    for mu in np.linspace(.9, gw - .9, 7):
        top_v = ge + (gr - ge) * (1.0 - abs(mu - gw * .5) / (gw * .5))
        gf.box("paint", mu - .045, mu + .045, ge, top_v, .07, .12, WAITROSE_GREEN, "flr")
    for a0, a1 in (((-.16, ge - .08), (gw * .5, gr + .10)), ((gw * .5, gr + .10), (gw + .16, ge - .08))):
        gf.quad("paint", [(a0[0], a0[1] - .20, .16), (a1[0], a1[1] - .20, .16), (a1[0], a1[1] + .06, .16), (a0[0], a0[1] + .06, .16)], WAITROSE_GREEN)
    gf.quad("tiles", [(-.16, ge - .08, .12), (gw * .5, gr + .08, .12), (gw * .5, gr + .08, -7.8), (-.16, ge - .08, -7.8)], TILE_DARK)
    gf.quad("tiles", [(gw * .5, gr + .08, .12), (gw + .16, ge - .08, .12), (gw + .16, ge - .08, -7.8), (gw * .5, gr + .08, -7.8)], TILE_DARK)
    # Bold Waitrose sign on the glazed entrance gable facing Bridge Street!
    gf.box("paint", gw * .5 - 2.9, gw * .5 + 2.9, ge + .65, ge + 1.85, .09, .14, WAITROSE_GREEN, "flrtb")
    _draw_sign(gf, "landmark:waitrose", gw * .5, ge + 1.25, .165, 5.4, .82, WHITE)

    # 4. Main supermarket walls around main_poly (warm brick, lit glazed bays, Waitrose-green fascia & overhanging eaves).
    mpts = np.array(main_poly.exterior.coords)[:-1]
    eaves_v = eaves_z - ground
    deck_v = (carpark_z + .2) - ground
    for i, p in enumerate(mpts):
        q = mpts[(i + 1) % len(mpts)]
        w = float(np.linalg.norm(q - p))
        if w < .2:
            continue
        mid = (p + q) * .5
        out = np.array([(q - p)[1], -(q - p)[0]]) / w
        out_ang = float(np.degrees(np.arctan2(out[1], out[0])))
        f = Frame(batch, p, q - p, ground)

        if -55 < out_ang < -30 and w > 18.0:
            # Flambard Way flank (link:86): brick-piered undercroft/retaining base + glazed green-framed upper bays + Waitrose fascia!
            up_deck = (carpark_z + 2.4) - ground
            f.rect("concrete", 0.0, w, -.8, up_deck, -.65, (.24, .24, .23))
            f.box("concrete", 0.0, w, up_deck - .28, up_deck + .12, -.70, .08, (.70, .69, .65), "flrtb")
            n_piers = max(2, round(w / 5.4))
            for pi in range(n_piers + 1):
                pu = min(max(w * pi / n_piers, .35), w - .35)
                f.box("brick_old", pu - .42, pu + .42, -.8, up_deck - .26, -.65, .06, (.92, .74, .62), "flr")
            f.rect("brick_old", 0.0, w, up_deck + .12, eaves_v - .95, 0.0, (.94, .76, .64))
            n_bays = max(2, round(w / 5.4))
            bw = w / n_bays
            for bi in range(n_bays):
                ba, bb = bi * bw + .48, (bi + 1) * bw - .48
                if bb - ba > 1.2:
                    v_lo, v_hi = up_deck + .65, eaves_v - 1.05
                    f.rect("inside", ba + .08, bb - .08, v_lo + .08, v_hi - .08, .025, (.24, .22, .20))
                    f.rect("shopglass", ba + .08, bb - .08, v_lo + .08, v_hi - .08, .052)
                    f.box("paint", ba, bb, v_lo, v_lo + .09, 0.0, .08, WAITROSE_GREEN, "flrtb")
                    f.box("paint", ba, bb, v_hi - .09, v_hi, 0.0, .08, WAITROSE_GREEN, "flrtb")
                    f.box("paint", ba, ba + .09, v_lo, v_hi, 0.0, .08, WAITROSE_GREEN, "flr")
                    f.box("paint", bb - .09, bb, v_lo, v_hi, 0.0, .08, WAITROSE_GREEN, "flr")
                    for mu in np.linspace(ba + 1.2, bb - 1.2, max(1, int((bb - ba) / 1.4))):
                        f.box("paint", mu - .03, mu + .03, v_lo, v_hi, .055, .08, WAITROSE_GREEN, "flr")
            f.box("paint", 0.0, w, eaves_v - .95, eaves_v, 0.0, .14, WAITROSE_GREEN, "flrtb")
            f.box("metal", -.1, w + .1, eaves_v - .12, eaves_v + .06, 0.0, .75, CHARCOAL, "flrtb")
            _draw_sign(f, "landmark:waitrose", w * .38, eaves_v - .48, .165, 8.2, .76, WHITE)
            _draw_sign(f, "landmark:waitrose", w * .76, eaves_v - .48, .165, 6.4, .68, WHITE)
        else:
            # Car-park front (out ~49 deg), Bridge Street flank (out ~138 deg), and rear walls!
            f.rect("brick_old", 0.0, w, -.8, eaves_v - .92, 0.0, (.92, .74, .62))
            f.box("paint", 0.0, w, eaves_v - .92, eaves_v, 0.0, .14, WAITROSE_GREEN, "flrtb")
            f.box("metal", -.05, w + .05, eaves_v - .12, eaves_v + .06, 0.0, .68, CHARCOAL, "flrtb")
            # Long row of warm-lit glazed supermarket shopfront bays along the car-park front (out ~49 deg) & Bridge Street NW side (out ~138 deg)!
            if (35 < out_ang < 65 or 125 < out_ang < 150) and w > 12.0:
                n_bays = max(3, round(w / 4.8))
                bw = w / n_bays
                for bi in range(n_bays):
                    ba, bb = bi * bw + .42, (bi + 1) * bw - .42
                    v_lo = deck_v + .55
                    v_hi = eaves_v - 1.02
                    if bb - ba > 1.2 and v_hi > v_lo + 1.0:
                        f.rect("inside", ba + .08, bb - .08, v_lo + .08, v_hi - .08, .025, (.34, .30, .22))
                        f.rect("shopglass", ba + .08, bb - .08, v_lo + .08, v_hi - .08, .052)
                        f.box("paint", ba, bb, v_lo, v_lo + .09, 0.0, .08, WAITROSE_GREEN, "flrtb")
                        f.box("paint", ba, bb, v_hi - .09, v_hi, 0.0, .08, WAITROSE_GREEN, "flrtb")
                        f.box("paint", ba, ba + .09, v_lo, v_hi, 0.0, .08, WAITROSE_GREEN, "flr")
                        f.box("paint", bb - .09, bb, v_lo, v_hi, 0.0, .08, WAITROSE_GREEN, "flr")
                if 35 < out_ang < 65:
                    _draw_sign(f, "landmark:waitrose", w * .65, eaves_v - .46, .165, 6.8, .68, WHITE)


from landmarks_area import AREA_LANDMARKS, AREA_SIGNS

LANDMARK_SIGNS = {
    "landmark:united_church": ("Godalming\nUnited Church", 1),
    "landmark:st_john": ("ST JOHN THE\nEVANGELIST", 4),
    "landmark:borough_hall": ("Borough Hall", 1),
    "landmark:waverley_bc": ("Waverley\nBorough Council", 4),
    "landmark:waitrose": ("Waitrose", 4),
    "landmark:fire_station": ("GODALMING FIRE STATION", 2),
    **ROUTE_SIGNS,
    **AREA_SIGNS,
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
    **AREA_LANDMARKS,
}
