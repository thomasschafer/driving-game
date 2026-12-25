"""Plain buildings: everything off the main route, and the backs of the buildings on it."""
import random

import mapbox_earcut as earcut
import numpy as np
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import split

from frontage import load as load_world
import houses
from kit import Frame
import modern
from routes import everything, lines as route_lines

_ROUTES = None
_RBOUNDS = None


def _all_routes():
    """Full driven loop from routes.lines(world), loaded once for distance tiering."""
    global _ROUTES, _RBOUNDS
    if _ROUTES is None:
        _ROUTES = everything(route_lines(load_world()))
        _RBOUNDS = _ROUTES.bounds
    return _ROUTES, _RBOUNDS

BLACK = (.018, .018, .02)
SOFFIT = (.36, .35, .33)
TRIMS = ((.86, .85, .81), (.82, .77, .66), (.74, .74, .71), (.20, .22, .20))
DOOR_COLOURS = (
    (.008, .042, .020),  # racing green
    (.014, .026, .075),  # navy
    (.15, .014, .018),   # burgundy
    (.025, .026, .030),  # charcoal
    (.045, .080, .125),  # slate blue
    (.12, .07, .04),     # dark oak
    (.24, .022, .024),   # crimson
)
STONE, BRICK_LINTEL = (.74, .70, .61), (.42, .20, .14)
RENDER_TINTS = (
    (.96, .95, .91),
    (.94, .90, .79),
    (.92, .85, .69),
    (.88, .88, .84),
    (.84, .88, .82),
    (.92, .83, .76),
)


def _route_gap(poly):
    """Fast distance from a building polygon to the driven loop."""
    routes, (rx0, ry0, rx1, ry1) = _all_routes()
    x0, y0, x1, y1 = poly.bounds
    if x1 < rx0 - 235 or x0 > rx1 + 235 or y1 < ry0 - 235 or y0 > ry1 + 235:
        return 999.0
    return float(poly.distance(routes))


def _vary_wall_tint(wall, tint, rng):
    """Give Surrey brick, Bargate stone and colourwashed render realistic warmth and variation."""
    if wall == "render":
        return rng.choice(RENDER_TINTS)
    k = rng.uniform(.86, 1.06)
    if wall == "brick_red":
        return (k * rng.uniform(.96, 1.06), k * rng.uniform(.76, .88), k * rng.uniform(.66, .78))
    if wall == "brick_old":
        return (k * rng.uniform(.94, 1.04), k * rng.uniform(.80, .90), k * rng.uniform(.70, .82))
    if wall == "stone":
        return (k * rng.uniform(.96, 1.05), k * rng.uniform(.86, .94), k * rng.uniform(.72, .80))
    return tuple(c * rng.uniform(.92, 1.05) for c in tint)


def _vary_roof_tint(roof, rng):
    k = rng.uniform(.76, 1.08)
    if roof == "tiles":
        return (k * rng.uniform(.94, 1.05), k * rng.uniform(.80, .94), k * rng.uniform(.70, .86))
    return (k * rng.uniform(.92, 1.02), k * rng.uniform(.94, 1.02), k * rng.uniform(.96, 1.06))


def _add_roof_tri_or_quad(batch, mat, verts, uv, tint):
    """Add a 3- or 4-vertex roof face guaranteed to face upwards (+z)."""
    v = np.asarray(verts, float)
    n = np.cross(v[1] - v[0], v[-1] - v[0])
    size = np.linalg.norm(n)
    if size < 1e-10:
        return
    if n[2] < 0:
        v, n = v[::-1], -n
        uv = uv[::-1]
    n = n / size
    idx = [[0, 1, 2]] if len(v) == 3 else [[0, 1, 2], [0, 2, 3]]
    batch.add(mat, v, [n] * len(v), uv, idx, tint)


def _try_hipped(poly, axis, across, eaves, rise, overhang):
    """For compact near-rectangular 4-corner footprints, return (4 roof faces, ridge_seg) or None."""
    pts = np.array(poly.exterior.coords)[:-1]
    if len(pts) != 4:
        return None
    mrr = poly.minimum_rotated_rectangle
    if mrr.area <= 1e-3 or poly.area / mrr.area < .86:
        return None
    along = pts @ axis
    lat = pts @ across
    length = float(along.max() - along.min())
    width = float(lat.max() - lat.min())
    if width < 4.0 or length < width * 1.05 or rise < .55:
        return None
    am, lm = (along.min() + along.max()) / 2, (lat.min() + lat.max()) / 2
    # Classify the 4 corners into SW, SE, NE, NW relative to (axis, across).
    quads = {}
    for p, a, l in zip(pts, along, lat):
        key = (1 if a >= am else 0, 1 if l >= lm else 0)
        quads[key] = p
    if len(quads) != 4:
        return None
    sw, se, ne, nw = quads[(0, 0)], quads[(1, 0)], quads[(1, 1)], quads[(0, 1)]
    half = width / 2
    hip_d = min(half * .90, length * .28)
    centre = am * axis + lm * across
    r_w = centre - axis * (length / 2 - hip_d)
    r_e = centre + axis * (length / 2 - hip_d)
    drop = overhang * rise / max(half, .5)
    z_e = eaves - drop
    z_r = eaves + rise
    sw_o = sw - axis * overhang - across * overhang
    se_o = se + axis * overhang - across * overhang
    ne_o = ne + axis * overhang + across * overhang
    nw_o = nw - axis * overhang + across * overhang
    slope_s = np.hypot(half + overhang, rise + drop)
    slope_e = np.hypot(hip_d + overhang, rise + drop)
    faces = [
        ([[*sw_o, z_e], [*se_o, z_e], [*r_e, z_r], [*r_w, z_r]], [(0, 0), (length, 0), (length - hip_d, slope_s), (hip_d, slope_s)]),
        ([[*ne_o, z_e], [*nw_o, z_e], [*r_w, z_r], [*r_e, z_r]], [(0, 0), (length, 0), (length - hip_d, slope_s), (hip_d, slope_s)]),
        ([[*se_o, z_e], [*ne_o, z_e], [*r_e, z_r]], [(0, 0), (width, 0), (width / 2, slope_e)]),
        ([[*nw_o, z_e], [*sw_o, z_e], [*r_w, z_r]], [(0, 0), (width, 0), (width / 2, slope_e)]),
    ]
    return faces, (r_w, r_e)


def _window_recessed(f, u, v, ww, wh, trim, sill_col, lintel_col, rng):
    """Background window with 6 cm shadowed frame reveal, projecting sill and header lintel (26 tris)."""
    hw = ww / 2
    u0, u1, v0, v1 = u - hw, u + hw, v, v + wh
    # Glass set at w=0.014 inside a projecting frame & lintel surround so it reads with genuine depth.
    f.rect("glass", u0 + .04, u1 - .04, v0 + .04, v1 - .04, .014, (rng.uniform(.9, 1.1),) * 3,
           [(0, 0), (1, 0), (1, 1), (0, 1)], rng.random())
    # Projecting stone/painted sill casting shadow below.
    f.box("plain", u0 - .055, u1 + .055, v0 - .085, v0 + .01, 0, .095, sill_col, "ftb")
    # Projecting lintel header casting shadow across the top of the glass.
    f.box("plain", u0 - .05, u1 + .05, v1 - .01, v1 + .15, 0, .072, lintel_col, "fb")
    # Deep side jambs (front face + shadowed inner reveal facing the glass).
    jamb = .052
    f.rect("plain", u0, u0 + jamb, v0, v1, .064, trim)
    f.quad("plain", [(u0 + jamb, v0, .064), (u0 + jamb, v0, .014), (u0 + jamb, v1, .014), (u0 + jamb, v1, .064)], tuple(c * .78 for c in trim))
    f.rect("plain", u1 - jamb, u1, v0, v1, .064, trim)
    f.quad("plain", [(u1 - jamb, v0, .014), (u1 - jamb, v0, .064), (u1 - jamb, v1, .064), (u1 - jamb, v1, .014)], tuple(c * .78 for c in trim))
    # Sash meeting rail + central vertical bar.
    mid = v0 + wh * .50
    f.box("plain", u0 + jamb, u1 - jamb, mid - .022, mid + .022, .016, .042, trim, "fb")
    f.rect("plain", u - .016, u + .016, v0 + .03, v1 - .03, .024, trim)


def flank_window(f, u, v, rng):
    """A plain sash in a side wall."""
    _window_recessed(f, u, v, .92, 1.35, TRIMS[0], STONE, BRICK_LINTEL, rng)


def _door(f, u, v_ground, trim, door_col):
    """Recessed painted British front door with stone threshold step, fanlight and small lintel hood (~28 tris)."""
    dw, dh = .96, 2.12
    u0, u1 = u - dw / 2, u + dw / 2
    v0, v1 = v_ground, v_ground + dh
    # Stone step at base.
    f.box("plain", u0 - .10, u1 + .10, v0 - .02, v0 + .10, 0, .20, (.72, .70, .65), "flrt")
    # Door panel + glazed fanlight transom.
    transom = v1 - .34
    f.rect("paint", u0 + .06, u1 - .06, v0 + .10, transom, .015, door_col)
    f.rect("glass", u0 + .06, u1 - .06, transom + .04, v1 - .05, .015, (.95, .95, .95))
    # Outer doorcase jambs and projecting classical lintel hood.
    f.box("plain", u0 - .06, u0 + .06, v0 + .10, v1, 0, .075, trim, "flr")
    f.box("plain", u1 - .06, u1 + .06, v0 + .10, v1, 0, .075, trim, "flr")
    f.box("plain", u0 - .14, u1 + .14, v1, v1 + .14, 0, .22, trim, "flrtb")


def _eaves_gutter(f, w, eaves_v, rise, half, roof_mat, roof_tint, trim):
    """Eaves roof overhang with dark recessed soffit shadow gap, fascia board and black gutter."""
    ov = .20
    drop = ov * min(rise / max(half, .5), 1.1)
    low = eaves_v - drop
    # Overhanging roof skirt + dark soffit underside.
    f.quad(roof_mat, [(0, low, ov), (w, low, ov), (w, eaves_v, 0), (0, eaves_v, 0)], roof_tint, [(0, 0), (w, 0), (w, ov), (0, ov)])
    f.quad("plain", [(0, low - .02, ov), (0, eaves_v - .02, 0), (w, eaves_v - .02, 0), (w, low - .02, ov)], SOFFIT)
    # Fascia board + black gutter.
    f.rect("plain", 0, w, low - .11, low + .01, ov, trim)
    f.box("metal", 0, w, low - .065, low + .01, ov, ov + .085, BLACK, "ftb")


def _chimney(batch, pos_xy, axis, ridge_z, wall, rng):
    """Brick chimney stack with oversailing cap and two terracotta pots (~32 tris)."""
    stack_mat = wall if wall.startswith("brick") else "brick_old"
    w, d, h = rng.uniform(.85, 1.30), .52, rng.uniform(1.0, 1.65)
    f = Frame(batch, pos_xy - axis * (w / 2), axis, ridge_z - .75)
    col = (.86, .80, .75)
    f.box(stack_mat, 0, w, 0, h + .75, -d / 2, d / 2, col, "flrt")
    back = f.shifted(w, 0, -d / 2)
    back.u, back.w = -f.u, -f.w
    back.rect(stack_mat, 0, w, 0, h + .75, 0, col)
    # Oversailing corbelled cap.
    top = h + .75
    f.box(stack_mat, -.07, w + .07, top - .14, top, -d / 2 - .07, d / 2 + .07, (.78, .72, .68), "flrtb")
    back_cap = f.shifted(w + .07, 0, -d / 2 - .07)
    back_cap.u, back_cap.w = -f.u, -f.w
    back_cap.rect(stack_mat, 0, w + .14, top - .14, top, 0, (.78, .72, .68))
    # Two slim square terracotta chimney pots.
    pot_h = rng.uniform(.36, .48)
    for frac in (.30, .70):
        pu = w * frac
        f.box("clay", pu - .09, pu + .09, top, top + pot_h, -.09, .09, (1.02, .78, .66), "flrt")
        bp = f.shifted(pu + .09, 0, -.09)
        bp.u, bp.w = -f.u, -f.w
        bp.rect("clay", 0, .18, top, top + pot_h, 0, (1.02, .78, .66))


def _dormer(batch, eave_pt, along_dir, out_dir, eaves, rise, half, roof_mat, roof_tint, trim, rng):
    """Compact pitched-roof dormer seated cleanly on a steep near-building roof slope (~28 tris)."""
    k = rise / max(half, .5)
    dw, dh = 1.15, 1.05
    inset = .65
    base_z = eaves + inset * k
    # Frame faces outward along out_dir; Frame.u x Frame.v = Frame.w so u = (-out_y, out_x) gives w = out_dir.
    u_dir = np.array([out_dir[1], -out_dir[0]])
    origin = eave_pt - out_dir * inset - u_dir * (dw / 2)
    f = Frame(batch, origin, u_dir, base_z)
    f.rect("plain", 0, dw, 0, dh, 0, trim)
    f.rect("glass", .14, dw - .14, .12, dh - .12, .016, (.95, .95, .95), [(0, 0), (1, 0), (1, 1), (0, 1)], rng.random())
    f.box("plain", .08, dw - .08, .06, .12, 0, .06, trim, "ftb")
    f.rect("plain", dw / 2 - .018, dw / 2 + .018, .12, dh - .12, .022, trim)
    reach = dh / max(k, .25)
    # Side cheeks and pitched mini-roof.
    f.quad(roof_mat, [(0, 0, 0), (0, dh, -reach), (0, dh, 0), (0, dh, 0)], roof_tint)
    f.quad(roof_mat, [(dw, 0, 0), (dw, dh, 0), (dw, dh, -reach), (dw, dh, -reach)], roof_tint)
    peak = dh + dw * .36
    f.quad(roof_mat, [(-.08, dh - .04, .10), (dw / 2, peak, .10), (dw / 2, peak, -peak / max(k, .25)), (-.08, dh - .04, -reach)][::-1], roof_tint)
    f.quad(roof_mat, [(dw + .08, dh - .04, .10), (dw / 2, peak, .10), (dw / 2, peak, -peak / max(k, .25)), (dw + .08, dh - .04, -reach)], roof_tint)
    f.polygon("plain", [(0, dh), (dw, dh), (dw / 2, peak - .04)], .005, trim)


def mass(batch, poly, ground, eaves, ridge, angle, wall, roof, tint, skip=lambda p, q: False, windows=False, seed=0):
    """A plain building: walls, with a ridged/hipped/lean-to roof whose slopes follow any footprint."""
    if windows and seed and houses.build(batch, poly, ground, eaves, ridge, angle, seed):
        return
    rng = random.Random(seed)
    poly = poly if poly.exterior.is_ccw else Polygon(poly.exterior.coords[::-1])
    gap = 0.0 if windows else _route_gap(poly)
    near = windows or gap < 120.0
    mid = not near and gap < 230.0

    axis = np.array([np.cos(angle), np.sin(angle)])
    across = np.array([-axis[1], axis[0]])
    pts = np.array(poly.exterior.coords)[:-1]
    offset = pts @ across
    along_vals = pts @ axis
    middle = (offset.min() + offset.max()) / 2
    half = max((offset.max() - offset.min()) / 2, .5)
    length = float(along_vals.max() - along_vals.min())
    rise = min(ridge - eaves, half * 1.1)

    # Far buildings (>230 m) stay on the fast cheap path with zero extra triangles.
    if not near and not mid:
        z = lambda p: eaves + rise * (1 - np.abs(np.atleast_2d(p) @ across - middle) / half)
        c = np.array(poly.centroid.coords[0])
        c = c + across * (middle - c @ across)
        halves = split(poly, LineString([c - axis * 200, c + axis * 200])) if rise > .4 else MultiPolygon([poly])
        k = rng.uniform(.8, 1.05)
        slope = np.hypot(1, rise / half)
        for g in halves.geoms:
            p = np.array(g.exterior.coords)[:-1]
            side = np.sign(np.array(g.centroid.coords[0]) @ across - middle) or 1
            n = np.array([*(across * side * rise / half), 1.0])
            n /= np.linalg.norm(n)
            t = earcut.triangulate_float64(p, np.array([len(p)], "u4")).reshape(-1, 3)
            v = np.column_stack([p, z(p)])
            face = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
            t[face[:, 2] < 0] = t[face[:, 2] < 0][:, [0, 2, 1]]
            batch.add(roof if rise > .4 else "lead", v, [n] * len(p),
                      np.column_stack([p @ axis, (middle + half * side - p @ across) * side * slope]), t, (k, k * .97, k * .93))
        for p, q in zip(pts, np.roll(pts, -1, 0)):
            if np.linalg.norm(q - p) < .05 or skip(p, q):
                continue
            f = Frame(batch, p, q - p, ground - .6)
            w = np.linalg.norm(q - p)
            tops = [(0, z(p)[0] - ground + .6), (w, z(q)[0] - ground + .6)]
            dp, dq = p @ across - middle, q @ across - middle
            if dp * dq < 0:
                tops.insert(1, (w * dp / (dp - dq), eaves + rise - ground + .6))
            f.polygon(wall, [(0, 0), (w, 0), *tops[::-1]], 0, tint)
        return

    # Mid (120-230 m) and Near (<120 m): authentic Godalming colour variation and footprint-aware roofs.
    wall_tint = _vary_wall_tint(wall, tint, rng)
    # Large modern footprints (>300 m2 or wide >15 m) get flat/shallow metal roofs, parapets & plant (never cottage chimneys/ridges).
    if poly.area > 300.0 or half > 7.5:
        modern.mass_modern(batch, poly, pts, ground, eaves, ridge, angle, wall, wall_tint, skip, near, rng)
        return
    roof_tint = _vary_roof_tint(roof, rng)
    trim = rng.choice(TRIMS)
    sill_col = STONE if wall != "render" else trim
    lintel_col = BRICK_LINTEL if wall in ("stone", "brick_red", "brick_old") else (.70, .66, .57)
    door_col = rng.choice(DOOR_COLOURS)

    # Decide roof geometry from footprint: lean-to, hipped, or ridged gable.
    is_leanto = (rise > .35 and half < 2.35 and (eaves - ground < 4.8 or (poly.area < 40 and length / (2 * half) > 1.7)))
    hip_data = None
    if not is_leanto and rise > .55 and rng.random() < .48:
        hip_data = _try_hipped(poly, axis, across, eaves, rise, .20 if near else 0.0)

    roof_mat = roof if rise > .4 else "lead"
    ridge_seg = None

    if is_leanto:
        # Mono-pitch lean-to roof sloping smoothly across the narrow wing.
        lean_rise = min(rise, 2 * half * .55)
        low_side = -1 if (seed % 2 == 0) else 1
        base_off = offset.min() if low_side < 0 else offset.max()
        z = lambda p: eaves + lean_rise * np.clip(np.abs(np.atleast_2d(p) @ across - base_off) / max(2 * half, .5), 0, 1)
        p = pts
        t = earcut.triangulate_float64(p, np.array([len(p)], "u4")).reshape(-1, 3)
        v = np.column_stack([p, z(p)])
        face = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        t[face[:, 2] < 0] = t[face[:, 2] < 0][:, [0, 2, 1]]
        n = np.array([*(across * low_side * lean_rise / max(2 * half, .5)), 1.0])
        n /= np.linalg.norm(n)
        slope = np.hypot(1, lean_rise / max(2 * half, .5))
        batch.add(roof_mat, v, [n] * len(p), np.column_stack([p @ axis, (p @ across - base_off) * slope]), t, roof_tint)
    elif hip_data is not None:
        faces, ridge_seg = hip_data
        z = lambda p: np.full(len(np.atleast_2d(p)), eaves, float)
        for verts, uv in faces:
            _add_roof_tri_or_quad(batch, roof_mat, verts, uv, roof_tint)
    else:
        z = lambda p: eaves + rise * (1 - np.abs(np.atleast_2d(p) @ across - middle) / half)
        c = np.array(poly.centroid.coords[0])
        c = c + across * (middle - c @ across)
        ridge_line = LineString([c - axis * 200, c + axis * 200])
        halves = split(poly, ridge_line) if rise > .4 else MultiPolygon([poly])
        slope = np.hypot(1, rise / half)
        for g in halves.geoms:
            p = np.array(g.exterior.coords)[:-1]
            side = np.sign(np.array(g.centroid.coords[0]) @ across - middle) or 1
            n = np.array([*(across * side * rise / half), 1.0])
            n /= np.linalg.norm(n)
            t = earcut.triangulate_float64(p, np.array([len(p)], "u4")).reshape(-1, 3)
            v = np.column_stack([p, z(p)])
            face = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
            t[face[:, 2] < 0] = t[face[:, 2] < 0][:, [0, 2, 1]]
            batch.add(roof_mat, v, [n] * len(p),
                      np.column_stack([p @ axis, (middle + half * side - p @ across) * side * slope]), t, roof_tint)
        if rise > .4:
            clipped = poly.intersection(ridge_line)
            if clipped.geom_type == "LineString" and clipped.length > 1.2:
                rc = np.array(clipped.coords)
                ridge_seg = (rc[0], rc[-1])

    # Ridge cap and chimneys on pitched near buildings (and occasional simple chimney on mid buildings).
    if near and ridge_seg is not None and rise > .5:
        r0, r1 = ridge_seg
        r_len = float(np.linalg.norm(r1 - r0))
        if r_len > .8:
            rf = Frame(batch, r0, r1 - r0, eaves + rise)
            rf.box("clay" if roof == "tiles" else "lead", 0, r_len, -.03, .08, -.08, .08, roof_tint, "flrtb")
        if poly.area > 26 and r_len > 2.0:
            ch_dir = (r1 - r0) / r_len
            fracs = (.22, .78) if (r_len > 10.5 and poly.area > 85) else (rng.choice((.24, .50, .76)),)
            for frac in fracs:
                pos = r0 * (1 - frac) + r1 * frac
                if poly.contains(Point(pos)):
                    _chimney(batch, pos, ch_dir, eaves + rise, wall, rng)
    elif mid and ridge_seg is not None and rise > .8 and poly.area > 55 and rng.random() < .25:
        r0, r1 = ridge_seg
        pos = (r0 + r1) * .5
        if poly.contains(Point(pos)):
            _chimney(batch, pos, axis, eaves + rise, wall, rng)

    # Pick one primary ground wall to carry a front door on near windowed buildings.
    edges = [(p, q, float(np.linalg.norm(q - p))) for p, q in zip(pts, np.roll(pts, -1, 0))]
    door_edge = -1
    if windows and eaves - ground >= 2.5:
        valid = [(i, w) for i, (p, q, w) in enumerate(edges) if w >= 3.2 and not skip(p, q)]
        if valid:
            # Prefer a long wall facing closest to the driven loop.
            routes, _ = _all_routes()
            door_edge = max(valid, key=lambda iw: iw[1] - .15 * Point((edges[iw[0]][0] + edges[iw[0]][1]) / 2).distance(routes))[0]

    # Optionally place 1-2 dormers on a steep near building's main eaves wall.
    want_dormer = (near and not is_leanto and hip_data is None and rise > 2.35 and half > 2.6 and length > 6.5 and rng.random() < .35)
    dormer_placed = False

    # Walls, eaves/gutters/bargeboards, recessed windows and front door.
    wall_h = eaves - ground
    levels = max(1, int(wall_h / 2.75))
    ww = rng.uniform(.86, 1.08)
    wh = rng.uniform(1.18, 1.38)
    for idx, (p, q, w) in enumerate(edges):
        if w < .05 or skip(p, q):
            continue
        f = Frame(batch, p, q - p, ground - .6)
        zp, zq = float(z(p)[0]), float(z(q)[0])
        tops = [(0, zp - ground + .6), (w, zq - ground + .6)]
        dp, dq = p @ across - middle, q @ across - middle
        is_gable = (not is_leanto and hip_data is None and rise > .4 and dp * dq < 0)
        if is_gable:
            tops.insert(1, (w * dp / (dp - dq), eaves + rise - ground + .6))
        f.polygon(wall, [(0, 0), (w, 0), *tops[::-1]], 0, wall_tint)

        if near and rise > .4:
            if hip_data is not None:
                # Hipped roofs already extend outward to overhang; add soffit shadow gap, fascia and gutter.
                ov = .20
                drop = ov * min(rise / max(half, .5), 1.1)
                low = eaves - ground + .6 - drop
                f.quad("plain", [(0, low - .02, ov), (0, eaves - ground + .58, 0), (w, eaves - ground + .58, 0), (w, low - .02, ov)], SOFFIT)
                f.rect("plain", 0, w, low - .11, low + .01, ov, trim)
                f.box("metal", 0, w, low - .065, low + .01, ov, ov + .085, BLACK, "ftb")
            elif abs(zp - eaves) < .25 and abs(zq - eaves) < .25 and not is_gable:
                _eaves_gutter(f, w, eaves - ground + .6, rise, half, roof_mat, roof_tint, trim)
                if want_dormer and not dormer_placed and w > 6.0:
                    out_dir = np.array([q[1] - p[1], p[0] - q[0]]) / w
                    n_d = 2 if w > 9.5 else 1
                    for di in range(n_d):
                        frac = (di + .5) / n_d
                        ep = p * (1 - frac) + q * frac
                        if poly.contains(Point(ep - out_dir * 1.0)):
                            _dormer(batch, ep, (q - p) / w, out_dir, eaves, rise, half, roof_mat, roof_tint, trim, rng)
                    dormer_placed = True
            elif is_gable:
                # Slim raking bargeboards along gable roof edges.
                u_peak = w * dp / (dp - dq)
                v_peak = eaves + rise - ground + .6
                for (a0, b0), (a1, b1) in (((0, zp - ground + .6), (u_peak, v_peak)), ((u_peak, v_peak), (w, zq - ground + .6))):
                    f.quad("plain", [(a0, b0 - .14, .10), (a1, b1 - .14, .10), (a1, b1 + .02, .10), (a0, b0 + .02, .10)], trim)

        show_win = (windows and w > 2.7) or (not windows and gap < 60.0 and w > 3.8)
        if show_win:
            cols = max(1, int(w / (3.2 if windows else 3.8)))
            door_slot = (cols // 2) if (idx == door_edge) else -1
            for level in range(levels):
                v = .6 + level * 2.75 + .92
                if v + wh + .18 > min(zp, zq) - ground + .55:
                    continue
                for i in range(cols):
                    u = w * (i + .5) / cols
                    if level == 0 and i == door_slot:
                        _door(f, u, .6, trim, door_col)
                    elif windows or level >= 1 or (i % 2 == 0):
                        _window_recessed(f, u, v, ww, wh, trim, sill_col, lintel_col, rng)
