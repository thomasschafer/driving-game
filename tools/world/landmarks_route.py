"""Photo-matched landmarks along the outer route: Farncombe station & crossing, pubs, inn and village corner shops."""
import random

import mapbox_earcut as earcut
import numpy as np
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import split

import facade
from kit import Frame
import signs as sign_atlas

WHITE = (.90, .89, .85)
CREAM = (.94, .91, .82)
GOLD = (.88, .72, .24)
BLACK = (.022, .024, .028)
CHARCOAL = (.07, .075, .085)
DARK_TIMBER = (.055, .042, .034)
ASHLAR = (.95, .92, .84)
SLATE_DARK = (.11, .13, .17)
SLATE_COL = (.13, .15, .19)
SLATE_PURPLE = (.14, .13, .17)
TILE_DARK = (.16, .19, .21)
TILE_BROWN = (.19, .21, .22)
RED_BRICK = (.96, .74, .62)
BUFF_BRICK = (1.02, .90, .72)
DARK_GLASS = (.04, .045, .055)
FOREST_GREEN = (.012, .085, .034)
BURGUNDY = (.24, .016, .024)
NAVY = (.014, .032, .085)
FOX_BLUE = (.055, .105, .165)
POST_RED = (.42, .014, .016)
TEAL_TRIM = (.02, .16, .20)


ROUTE_SIGNS = {
    "landmark:farncombe_stn": ("Farncombe", 4),
    "landmark:majestic": ("Majestic", 1),
    "landmark:richmond_arms": ("The Richmond Arms", 1),
    "landmark:fox_finch": ("FOX & FINCH", 5),
    "landmark:cricketers": ("THE CRICKETERS", 1),
    "landmark:wakelings": ("C.H. WAKELING Ltd", 1),
    "landmark:post_office": ("Farncombe Post Office", 2),
    "landmark:boots_farn": ("Boots", 1),
    "landmark:cutting_room": ("The Cutting Room", 6),
    "landmark:ecowash": ("Ecowash", 2),
    "landmark:crossing_shop": ("Farncombe Street", 4),
}


def _ccw_pts(b):
    poly = Polygon(b["poly"])
    if not poly.exterior.is_ccw:
        poly = Polygon(poly.exterior.coords[::-1])
    return poly, np.array(poly.exterior.coords)[:-1]


def _edge_ground(height, p, q, fallback):
    if height is None:
        return fallback, fallback
    zs = height(np.array([p, q]))
    return float(zs.min()), float(zs.max())


def _draw_sign(f, key, cx, cy, z, max_w, target_h, colour):
    entry = sign_atlas.get_building_sign(key)
    if entry:
        facade._draw_sign_quad(f, entry, cx, cy, z, max_w, target_h, colour)


def _solid_box(f, mat, u0, u1, v0, v1, w0, w1, tint=(1, 1, 1)):
    """Six-sided box (including back face at w0) for freestanding posts, columns, beams, boards and finials."""
    f.box(mat, u0, u1, v0, v1, w0, w1, tint, "flrtb")
    back = f.shifted(u1, 0.0, w0)
    back.u, back.w = -f.u, -f.w
    back.rect(mat, 0.0, u1 - u0, v0, v1, 0.0, tint)


def _sash(f, u0, u1, v0, v1, trim=WHITE, sill_col=ASHLAR, lintel_col=None, panes=(2, 2), arched=False, extra=0.0, inner_trim=None):
    """Recessed multi-pane window with projecting sill, optional lintel/arch, and crisp glazing bars."""
    w, h = u1 - u0, v1 - v0
    if w < .30 or h < .40:
        return
    bar_col = inner_trim if inner_trim is not None else trim
    f.box("plain", u0 - .05, u1 + .05, v0 - .08, v0 + .01, 0.0, .10, sill_col, "flrtb")
    if lintel_col is not None and not arched:
        f.box("plain", u0 - .06, u1 + .06, v1 - .01, v1 + .16, 0.0, .08, lintel_col, "flrtb")
    if arched:
        r = w * .5
        spring = v1 - min(r * .55, h * .28)
        cx = (u0 + u1) * .5
        arch = [(cx + r * np.cos(t), spring + (v1 - spring) * np.sin(t)) for t in np.linspace(0, np.pi, 9)]
        out_r = r + .12
        out_arch = [(cx + out_r * np.cos(t), spring + (v1 - spring + .12) * np.sin(t)) for t in np.linspace(0, np.pi, 9)]
        f.polygon("plain", [(u0 - .10, v0), (u1 + .10, v0), *out_arch], .022, lintel_col or ASHLAR)
        f.polygon("plain", [(u0, v0), (u1, v0), *arch], .046, trim)
        in_r = max(r - .065, .1)
        in_arch = [(cx + in_r * np.cos(t), spring + max(v1 - spring - .06, .05) * np.sin(t)) for t in np.linspace(0, np.pi, 9)]
        f.polygon("glass", [(u0 + .065, v0 + .06), (u1 - .065, v0 + .06), *in_arch], .070, (.92, .94, .96), extra=extra)
        cols, rows = panes
        for ci in range(1, cols):
            mu = u0 + w * ci / cols
            frac = min(abs(mu - cx) / max(in_r, 1e-4), 1.0)
            top_v = spring + max(v1 - spring - .06, .05) * np.sqrt(max(0.0, 1.0 - frac * frac))
            f.rect("plain", mu - .018, mu + .018, v0 + .06, top_v, .092, bar_col)
        for ri in range(1, rows):
            mv = v0 + (spring - v0) * ri / rows
            f.rect("plain", u0 + .06, u1 - .06, mv - .018, mv + .018, .092, bar_col)
        f.rect("plain", u0 + .06, u1 - .06, spring - .020, spring + .020, .092, bar_col)
    else:
        fw = .062
        # Hollow 4-piece perimeter frame so no backing face sits millimetre-close behind the glass.
        f.box("plain", u0, u1, v0, v0 + fw, 0.0, .072, trim, "flrtb")
        f.box("plain", u0, u1, v1 - fw, v1, 0.0, .072, trim, "flrtb")
        f.box("plain", u0, u0 + fw, v0 + fw, v1 - fw, 0.0, .072, trim, "flr")
        f.box("plain", u1 - fw, u1, v0 + fw, v1 - fw, 0.0, .072, trim, "flr")
        f.rect("glass", u0 + fw, u1 - fw, v0 + fw, v1 - fw, .040, (.94, .96, .98), [(0, 0), (1, 0), (1, 1), (0, 1)], extra)
        cols, rows = panes
        for ci in range(1, cols):
            mu = u0 + w * ci / cols
            f.rect("plain", mu - .016, mu + .016, v0 + fw, v1 - fw, .068, bar_col)
        for ri in range(1, rows):
            mv = v0 + h * ri / rows
            bar = .024 if (rows == 2 and ri == 1) else .016
            f.rect("plain", u0 + fw, u1 - fw, mv - bar, mv + bar, .068, bar_col)


def _chimney(batch, pos_xy, axis, ridge_z, mat="brick_red", tint=RED_BRICK, w=1.05, d=.54, h=1.55, pots=2):
    """Brick chimney stack with corbelled cap and square terracotta pots."""
    f = Frame(batch, np.asarray(pos_xy, float) - axis * (w * .5), axis, ridge_z - .85)
    top = h + .85
    f.box(mat, 0.0, w, 0.0, top, -d * .5, d * .5, tint, "flrt")
    back = f.shifted(w, 0.0, -d * .5)
    back.u, back.w = -f.u, -f.w
    back.rect(mat, 0.0, w, 0.0, top, 0.0, tint)
    cap_t = tuple(c * .90 for c in tint)
    f.box(mat, -.07, w + .07, top - .15, top, -d * .5 - .07, d * .5 + .07, cap_t, "flrtb")
    bc = f.shifted(w + .07, 0.0, -d * .5 - .07)
    bc.u, bc.w = -f.u, -f.w
    bc.rect(mat, 0.0, w + .14, top - .15, top, 0.0, cap_t)
    for i in range(pots):
        pu = w * (i + .5) / pots
        f.box("clay", pu - .09, pu + .09, top, top + .44, -.09, .09, (1.02, .76, .62), "flrt")
        bp = f.shifted(pu + .09, 0.0, -.09)
        bp.u, bp.w = -f.u, -f.w
        bp.rect("clay", 0.0, .18, top, top + .44, 0.0, (1.02, .76, .62))


def _poly_roof_ridge(batch, poly, eaves_z, rise, axis, roof_mat, roof_tint, hip=False):
    """Pitched or hipped roof over an arbitrary CCW polygon. Returns z(xy) callable."""
    pts = np.array(poly.exterior.coords)[:-1]
    across = np.array([-axis[1], axis[0]])
    off = pts @ across
    along = pts @ axis
    mid_c = float((off.min() + off.max()) * .5)
    half = max(float((off.max() - off.min()) * .5), .5)
    lo_a, hi_a = float(along.min()), float(along.max())
    length = max(hi_a - lo_a, 1.0)
    hip_d = min(half * .85, length * .28) if hip else 0.0

    def _add_face(verts, uv):
        v = np.asarray(verts, float)
        n = np.cross(v[1] - v[0], v[-1] - v[0])
        sz = np.linalg.norm(n)
        if sz < 1e-10:
            return
        if n[2] < 0:
            v, n, uv = v[::-1], -n, uv[::-1]
        n = n / sz
        idx = [[0, 1, 2]] if len(v) == 3 else [[0, 1, 2], [0, 2, 3]]
        batch.add(roof_mat, v, [n] * len(v), uv, idx, roof_tint)

    if hip and len(pts) >= 4:
        # Hipped pyramid/ridge over the minimum rotated rectangle matching the polygon cleanly.
        ov = .24
        drop = ov * rise / half
        ze = eaves_z - drop
        zr = eaves_z + rise
        c_sw = (lo_a - ov) * axis + (mid_c - half - ov) * across
        c_se = (hi_a + ov) * axis + (mid_c - half - ov) * across
        c_ne = (hi_a + ov) * axis + (mid_c + half + ov) * across
        c_nw = (lo_a - ov) * axis + (mid_c + half + ov) * across
        r_w = (lo_a + hip_d) * axis + mid_c * across
        r_e = (hi_a - hip_d) * axis + mid_c * across
        sl_s = np.hypot(half + ov, rise + drop)
        sl_e = np.hypot(hip_d + ov, rise + drop)
        _add_face([[*c_sw, ze], [*c_se, ze], [*r_e, zr], [*r_w, zr]], [(0, 0), (length, 0), (length - hip_d, sl_s), (hip_d, sl_s)])
        _add_face([[*c_ne, ze], [*c_nw, ze], [*r_w, zr], [*r_e, zr]], [(0, 0), (length, 0), (length - hip_d, sl_s), (hip_d, sl_s)])
        _add_face([[*c_se, ze], [*c_ne, ze], [*r_e, zr]], [(0, 0), (2 * half, 0), (half, sl_e)])
        _add_face([[*c_nw, ze], [*c_sw, ze], [*r_w, zr]], [(0, 0), (2 * half, 0), (half, sl_e)])
        if np.linalg.norm(r_e - r_w) > .5:
            rf = Frame(batch, r_w, r_e - r_w, zr)
            rf.box("clay" if roof_mat == "tiles" else "lead", 0.0, float(np.linalg.norm(r_e - r_w)), -.04, .09, -.09, .09, roof_tint, "flrtb")
        return lambda p: np.full(len(np.atleast_2d(p)), eaves_z, float)

    z_fn = lambda p: eaves_z + rise * np.clip(1.0 - np.abs(np.atleast_2d(p) @ across - mid_c) / half, 0.0, 1.0)
    c = np.array(poly.centroid.coords[0])
    c = c + across * (mid_c - c @ across)
    rline = LineString([c - axis * 200.0, c + axis * 200.0])
    halves = split(poly.buffer(.20, join_style="mitre"), rline) if rise > .35 else MultiPolygon([poly])
    slope = np.hypot(1.0, rise / half)
    for g in getattr(halves, "geoms", [halves]):
        if g.geom_type != "Polygon" or g.area < .5:
            continue
        p = np.array(g.exterior.coords)[:-1]
        side = np.sign(np.array(g.centroid.coords[0]) @ across - mid_c) or 1.0
        n = np.array([*(across * side * rise / half), 1.0])
        n /= np.linalg.norm(n)
        t = earcut.triangulate_float64(p, np.array([len(p)], "u4")).reshape(-1, 3)
        v = np.column_stack([p, z_fn(p)])
        face = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        t[face[:, 2] < 0] = t[face[:, 2] < 0][:, [0, 2, 1]]
        batch.add(roof_mat, v, [n] * len(p), np.column_stack([p @ axis, (mid_c + half * side - p @ across) * side * slope]), t, roof_tint)
    clipped = poly.intersection(rline)
    if clipped.geom_type == "LineString" and clipped.length > 1.0:
        rc = np.array(clipped.coords)
        rf = Frame(batch, rc[0], rc[-1] - rc[0], eaves_z + rise)
        rf.box("clay" if roof_mat == "tiles" else "lead", 0.0, float(np.linalg.norm(rc[-1] - rc[0])), -.04, .09, -.09, .09, roof_tint, "flrtb")
    return z_fn


def _hanging_pub_sign(f, u, v, w, h, board_col, trim_col, sign_key=None, sign_col=GOLD):
    """Double-sided pub hanging sign on a black wrought-iron bracket."""
    proj = w + .34
    _solid_box(f, "metal", u - .025, u + .025, v + h * .5 + .06, v + h * .5 + .11, 0.0, proj, BLACK)
    # Two-sided diagonal brace under the bracket arm (clean convex quad).
    for sgn in (1, -1):
        u_s = u + .012 * sgn
        pts_d = [(u_s, v + h * .5 - .28, .02), (u_s, v + h * .5 + .06, .28),
                 (u_s, v + h * .5 + .06, .34), (u_s, v + h * .5 - .34, .02)]
        f.quad("metal", pts_d if sgn > 0 else pts_d[::-1], BLACK)
    cw = proj - w * .5 - .08
    # Board hangs parallel to (w, v) so it's readable from both directions along the street.
    _solid_box(f, "paint", u - .04, u + .04, v - h * .5, v + h * .5, cw - w * .5, cw + w * .5, trim_col)
    f.box("paint", u - .056, u + .056, v - h * .44, v + h * .44, cw - w * .44, cw + w * .44, board_col, "lr")
    if sign_key:
        entry = sign_atlas.get_building_sign(sign_key)
        if entry:
            for sign_side in (1, -1):
                sf = f.shifted(u=u + .072 * sign_side, v=0.0, w=cw).turned(sign_side)
                facade._draw_sign_quad(sf, entry, 0.0, v, 0.0, w * .84, h * .34, sign_col)


def _eaves_trim(f, w, eaves_v, trim=WHITE, gutter=True):
    f.box("plain", -.04, w + .04, eaves_v - .14, eaves_v + .02, 0.0, .18, trim, "flrtb")
    if gutter:
        f.box("metal", -.04, w + .04, eaves_v - .10, eaves_v - .02, .18, .26, BLACK, "ftb")


def _paired_stone_window(f, cx, v0, v1, single_w=.64, panes=(2, 3), extra=0.0):
    """Victorian stone-dressed paired window: two multi-pane lights sharing a pale ashlar surround and central stone mullion."""
    gap = .16
    half = single_w + gap * .5
    # Pale ashlar surround (sill, lintel, jambs & central chamfered mullion).
    f.box("ashlar", cx - half - .16, cx + half + .16, v0 - .10, v0 + .02, 0.0, .12, ASHLAR, "flrtb")
    f.box("ashlar", cx - half - .16, cx + half + .16, v1 - .02, v1 + .18, 0.0, .10, ASHLAR, "flrtb")
    f.box("ashlar", cx - half - .15, cx - half, v0, v1, 0.0, .08, ASHLAR, "flr")
    f.box("ashlar", cx + half, cx + half + .15, v0, v1, 0.0, .08, ASHLAR, "flr")
    f.box("ashlar", cx - gap * .5, cx + gap * .5, v0, v1, 0.0, .09, ASHLAR, "flr")
    _sash(f, cx - half, cx - gap * .5, v0, v1, WHITE, ASHLAR, None, panes, extra=extra)
    _sash(f, cx + gap * .5, cx + half, v0, v1, WHITE, ASHLAR, None, panes, extra=extra)


def _rect_gable_building(batch, origin, ax, back, ground, s0, s1, t0, t1, eaves, ridge, wall_mat, wall_tint, roof_mat, roof_tint,
                         ridge_along="s", gable_coping=ASHLAR, hip=False):
    """Clean watertight rectangular wing in local (s along ax, t along back). Returns dict of Frames for N/S/E/W faces."""
    pt = lambda s, t: origin + s * ax + t * back
    # CCW corners: front-left (s0,t0), front-right (s1,t0), back-right (s1,t1), back-left (s0,t1)
    # Wait: ax x back = +z (right-handed), so (s0,t0)->(s1,t0)->(s1,t1)->(s0,t1) is CCW!
    # In Frame(p, q-p): u=(q-p)/|q-p|, w=u x z points to RIGHT of (q-p), i.e. OUTWARD of CCW polygon!
    c00, c10, c11, c01 = pt(s0, t0), pt(s1, t0), pt(s1, t1), pt(s0, t1)
    sw, td = s1 - s0, t1 - t0
    edges = [("front", c00, c10, sw), ("right", c10, c11, td), ("back", c11, c01, sw), ("left", c01, c00, td)]
    gabled = set() if hip else ({"left", "right"} if ridge_along == "s" else {"front", "back"})
    frames = {}
    for tag, p, q, L in edges:
        f = Frame(batch, p, q - p, ground)
        frames[tag] = f
        if tag in gabled:
            f.polygon(wall_mat, [(0.0, -1.2), (L, -1.2), (L, eaves), (L * .5, ridge), (0.0, eaves)], 0.0, wall_tint)
            if gable_coping is not None:
                for a0, a1 in (((-.08, eaves - .04), (L * .5, ridge + .10)), ((L * .5, ridge + .10), (L + .08, eaves - .04))):
                    f.quad("ashlar", [(a0[0], a0[1] - .14, .12), (a1[0], a1[1] - .14, .12),
                                      (a1[0], a1[1] + .02, .12), (a0[0], a0[1] + .02, .12)], gable_coping)
                    f.quad("ashlar", [(a0[0], a0[1] + .02, .12), (a1[0], a1[1] + .02, .12),
                                      (a1[0], a1[1] + .02, -.16), (a0[0], a0[1] + .02, -.16)], gable_coping)
        else:
            f.rect(wall_mat, 0.0, L, -1.2, eaves, 0.0, wall_tint)
    poly = Polygon([c00, c10, c11, c01])
    roof_ax = ax if ridge_along == "s" else back
    _poly_roof_ridge(batch, poly, ground + eaves, ridge - eaves, roof_ax, roof_mat, roof_tint, hip=hip)
    return frames


def farncombe_station(batch, b, ground, height=None):
    """Farncombe Railway Station: low red-brick building with one long dark-tiled roof, stone-dressed paired windows, tall chimneys & canopied SW entrance."""
    poly, pts = _ccw_pts(b)
    # Local coords: origin = pts[0] (NE corner), ax along e0 (NE->SW, 40.3 m), back into platform (SE, 7.44 m).
    v0, v1 = pts[0], pts[1]
    ax = (v1 - v0) / np.linalg.norm(v1 - v0)
    back = np.array([-ax[1], ax[0]])
    pt = lambda s, t: v0 + s * ax + t * back

    # 1. Main low red-brick building (s = 0..34.0 m, t = 0..7.44 m): ONE long continuous dark-brown tiled roof, NO row of cross-gables!
    main_len = 34.0
    eaves_h, ridge_h = 3.55, 6.45
    frames = _rect_gable_building(batch, v0, ax, back, ground, 0.0, main_len, 0.0, 7.44,
                                  eaves_h, ridge_h, "brick_red", RED_BRICK, "tiles", TILE_DARK,
                                  ridge_along="s", gable_coping=ASHLAR, hip=False)

    # Tall corbelled Victorian red-brick chimney stacks along the main tiled roof ridge (matching April 2015 photo!).
    for sc in (10.5, 24.5):
        _chimney(batch, pt(sc, 3.72), ax, ground + ridge_h, "brick_red", RED_BRICK, w=1.08, d=.62, h=2.15, pots=2)

    # Road-facing front (e0, s = 0..34.0 m): stone plinth, string course, corner quoins, rhythmic stone-dressed paired windows & navy doors.
    ff = frames["front"]
    ff.box("ashlar", 0.0, main_len, .78, .96, 0.0, .05, ASHLAR, "ftb")
    ff.box("ashlar", 0.0, main_len, eaves_h - .22, eaves_h - .04, 0.0, .06, ASHLAR, "ftb")
    _eaves_trim(ff, main_len, eaves_h, WHITE)
    for vq in np.arange(.2, eaves_h - .2, .52):
        ql = .40 if int(vq / .52) % 2 == 0 else .24
        ff.box("ashlar", 0.0, ql, vq, min(vq + .40, eaves_h), 0.0, .045, ASHLAR, "frtb")
        ff.box("ashlar", main_len - ql, main_len, vq, min(vq + .40, eaves_h), 0.0, .045, ASHLAR, "fltb")
    for p_u in (4.2, 10.6, 17.0, 23.4, 29.8):
        _paired_stone_window(ff, p_u, 1.00, 2.58, single_w=.66, panes=(2, 3), extra=.08)
    for d_u in (13.8, 26.6):
        ff.box("ashlar", d_u - .72, d_u + .72, 0.0, 2.60, 0.0, .07, ASHLAR, "flrt")
        ff.rect("paint", d_u - .54, d_u + .54, .04, 2.02, .078, NAVY)
        ff.rect("glass", d_u - .50, d_u + .50, 2.08, 2.48, .078, (.90, .94, .98), [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)

    # Stone corner quoins & paired window on NE gable end (left frame) and SW gable end (right frame).
    for g_tag in ("left", "right"):
        gf = frames[g_tag]
        for vq in np.arange(.2, eaves_h - .2, .52):
            ql = .40 if int(vq / .52) % 2 == 0 else .24
            gf.box("ashlar", 0.0, ql, vq, min(vq + .40, eaves_h), 0.0, .045, ASHLAR, "frtb")
            gf.box("ashlar", 7.44 - ql, 7.44, vq, min(vq + .40, eaves_h), 0.0, .045, ASHLAR, "fltb")
    _paired_stone_window(frames["left"], 3.72, 1.00, 2.55, single_w=.62, panes=(2, 3), extra=.1)

    # 2. Small flat-roofed canopied arched entrance & low red-brick parapet wall at the SW end (s = 34.0..44.05 m)!
    ent_h = 3.45
    # Entrance gateway bay (s = 34.0..40.27 m, t = 0..7.44 m) + SW return block (s = 40.27..44.05 m, t = 3.89..7.44 m).
    ent_poly = Polygon([pt(34.0, 0.0), pt(40.27, 0.0), pt(40.27, 3.89), pt(44.05, 3.89), pt(44.05, 7.44), pt(34.0, 7.44)])
    epts = np.array(ent_poly.exterior.coords)[:-1]
    et = earcut.triangulate_float64(epts, np.array([len(epts)], "u4")).reshape(-1, 3)
    ev = np.column_stack([epts, np.full(len(epts), ground + ent_h - .18)])
    eface = np.cross(ev[et[:, 1]] - ev[et[:, 0]], ev[et[:, 2]] - ev[et[:, 0]])
    et[eface[:, 2] < 0] = et[eface[:, 2] < 0][:, [0, 2, 1]]
    batch.add("lead", ev, [[0.0, 0.0, 1.0]] * len(epts), epts, et, (.30, .31, .33))

    for ei in range(len(epts)):
        p, q = epts[ei], epts[(ei + 1) % len(epts)]
        L = float(np.linalg.norm(q - p))
        if L < .2 or ei == 5:  # ei=5 is internal wall against main building
            continue
        ef = Frame(batch, p, q - p, ground)
        ef.rect("brick_red", 0.0, L, -1.2, ent_h, 0.0, RED_BRICK)
        ef.box("ashlar", -.04, L + .04, ent_h - .16, ent_h + .04, -.04, .08, ASHLAR, "flrtb")
        if ei == 0:
            # SW forecourt entrance front (s = 34.0..40.27 m, L = 6.27 m): semicircular stone-arched gateway + projecting flat canopy + "Farncombe" sign!
            au = 2.15
            # Wide semicircular pale-stone archway opening to platform.
            _sash(ef, au - 1.05, au + 1.05, 0.0, 2.72, ASHLAR, ASHLAR, ASHLAR, (1, 1), arched=True, extra=0.0)
            ef.rect("inside", au - .92, au + .92, 0.0, 2.20, .062, (.09, .09, .10))
            # Small flat projecting entrance canopy on brackets over the arched gateway (exact feature in April 2015 photo!).
            _solid_box(ef, "plain", .15, 4.15, 2.86, 3.10, 0.0, 1.45, CREAM)
            _solid_box(ef, "lead", .12, 4.18, 3.10, 3.18, 0.0, 1.48, (.28, .29, .31))
            for bu in (.38, 3.92):
                _solid_box(ef, "wood", bu - .07, bu + .07, 0.0, 2.86, 1.24, 1.38, DARK_TIMBER)
            # Blind pale-stone recessed panel beside the archway (single "Farncombe" sign lives on the flanking parapet wall ei==2).
            ef.box("ashlar", 4.35, L - .28, 1.48, 2.38, 0.0, .06, ASHLAR, "flrtb")
        elif ei == 2:
            # Flanking low brick parapet wall facing forecourt (L = 3.78 m): signature blind triple-arch stone panel + "Farncombe" nameplate!
            ef.box("ashlar", .55, L - .55, 1.45, 2.35, 0.0, .06, ASHLAR, "flrtb")
            for k in range(3):
                bu = .75 + (L - 1.50) * (k + .5) / 3.0
                ef.rect("ashlar", bu - .28, bu + .28, 1.56, 2.24, .078, (.84, .81, .73))
            ef.box("paint", .75, L - .75, 2.55, 3.05, 0.0, .09, NAVY, "flrtb")
            _draw_sign(ef, "landmark:farncombe_stn", L * .5, 2.80, .112, 2.1, .30, WHITE)

    # 3. Platform side (e5, 44.1 m): glazed Victorian iron canopy with crisp white valance + platform doors & paired windows.
    pf = Frame(batch, pts[5], pts[6] - pts[5], ground)
    pw = float(np.linalg.norm(pts[6] - pts[5]))
    _eaves_trim(pf, pw, eaves_h, WHITE)
    c0, c1 = 2.0, pw - 2.0
    pf.quad("glass", [(c0, 2.95, 2.95), (c1, 2.95, 2.95), (c1, 3.52, 0.0), (c0, 3.52, 0.0)], (.86, .90, .94), [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)
    _solid_box(pf, "plain", c0, c1, 2.66, 2.98, 2.90, 2.98, WHITE)
    for pu in np.linspace(c0 + 1.2, c1 - 1.2, 8):
        _solid_box(pf, "metal", pu - .06, pu + .06, 0.0, 2.85, 2.62, 2.74, CHARCOAL)
        _solid_box(pf, "metal", pu - .04, pu + .04, 2.85, 3.02, 0.0, 2.85, CHARCOAL)
    for p_u in np.linspace(6.0, pw - 6.0, 6):
        _paired_stone_window(pf, p_u, 1.00, 2.52, single_w=.60, panes=(2, 3), extra=.05)
    pf.box("paint", pw * .5 - 1.8, pw * .5 + 1.8, 2.68, 3.08, 2.98, 3.06, (.72, .22, .04), "flrtb")
    _draw_sign(pf, "landmark:farncombe_stn", pw * .5, 2.88, 3.085, 3.2, .26, WHITE)


def farncombe_signal_box(batch, b, ground, height=None):
    """Farncombe Victorian LSWR Signal Box beside the level crossing: brick base, timber glazed cabin, hipped slate roof & nameplate."""
    poly, pts = _ccw_pts(b)
    # Long axis along railway (v5->v0 = 12.3 m, out=-42 deg).
    d = pts[0] - pts[5]
    axis = d / np.linalg.norm(d)
    brick_h, cabin_h, rise = 2.95, 5.25, 1.55
    _poly_roof_ridge(batch, poly, ground + cabin_h, rise, axis, "slate", SLATE_COL, hip=True)
    c = np.array(poly.centroid.coords[0])
    _chimney(batch, c - axis * 3.4, axis, ground + cabin_h + rise, "brick_old", (.82, .64, .56), w=.72, d=.46, h=1.05, pots=1)

    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        w = float(np.linalg.norm(q - p))
        if w < .2:
            continue
        f = Frame(batch, p, q - p, ground)
        # Warm dark red-brown brick lower locking-room floor.
        f.rect("brick_old", 0.0, w, -.8, brick_h, 0.0, (.82, .64, .56))
        # Dark timber-clad upper operating floor with crisp white wrap-around signal-box windows.
        f.rect("wood", 0.0, w, brick_h, cabin_h, 0.0, (.10, .08, .07))
        f.box("plain", -.03, w + .03, brick_h - .06, brick_h + .06, 0.0, .06, DARK_TIMBER, "ftb")
        _eaves_trim(f, w, cabin_h, DARK_TIMBER, gutter=True)
        if w >= 3.5:
            # Continuous signal-box glazing across upper cabin (typical 3x3 panes).
            pad = .38
            n_win = max(2, round((w - 2 * pad) / 1.55))
            bw = (w - 2 * pad) / n_win
            for wi in range(n_win):
                _sash(f, pad + wi * bw + .06, pad + (wi + 1) * bw - .06, brick_h + .38, cabin_h - .32,
                      WHITE, DARK_TIMBER, None, (2, 2), extra=0.0)
            # Lower locking-room window.
            _sash(f, w * .5 - .55, w * .5 + .55, 1.05, 2.25, WHITE, ASHLAR, ASHLAR, (2, 2), extra=0.0)
        # Black-and-white "Farncombe" nameplate facing crossing/road (edge 0 and edge 1).
        if i in (0, 1) and w >= 4.2:
            f.box("paint", w * .5 - 1.55, w * .5 + 1.55, brick_h - .26, brick_h + .30, 0.0, .08, BLACK, "flrtb")
            _draw_sign(f, "landmark:farncombe_stn", w * .5, brick_h + .02, .102, 2.8, .36, WHITE)
            # Iconic white timber picket fence along the base facing the crossing.
            _solid_box(f, "plain", 0.0, w, .25, .32, .38, .44, WHITE)
            _solid_box(f, "plain", 0.0, w, .78, .85, .38, .44, WHITE)
            for pu in np.arange(.12, w - .08, .22):
                _solid_box(f, "plain", pu - .04, pu + .04, 0.0, 1.05, .40, .44, WHITE)


def level_crossing_corner(batch, b, ground, height=None):
    """White roughcast 2-storey corner building directly beside Farncombe level crossing (529712419)."""
    poly, pts = _ccw_pts(b)
    # Main Farncombe Street front: edge 1 (15.8 m, out=-89 deg S); level-crossing side: edge 0 (4.9 m, out=-179 deg W).
    d = pts[2] - pts[1]
    axis = d / np.linalg.norm(d)
    eaves_h, rise = 6.35, 2.65
    _poly_roof_ridge(batch, poly, ground + eaves_h, rise, axis, "slate", SLATE_COL, hip=True)
    c = np.array(poly.centroid.coords[0])
    _chimney(batch, c + axis * 4.5, axis, ground + eaves_h + rise, "brick_old", (.86, .74, .66), w=.95, d=.52, h=1.45, pots=2)

    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        w = float(np.linalg.norm(q - p))
        if w < .2:
            continue
        f = Frame(batch, p, q - p, ground)
        f.rect("render", 0.0, w, -.8, eaves_h, 0.0, (.96, .96, .94))
        _eaves_trim(f, w, eaves_h, BLACK, gutter=True)
        if i == 1:
            # Main Farncombe Street front (15.8 m): dark navy fascia wrapping ground floor + 4 multi-pane shop bays + 4 upper casements.
            f.box("paint", 0.0, w, 2.75, 3.35, 0.0, .09, NAVY, "flrtb")
            f.box("paint", 0.0, w, -.8, .50, 0.0, .04, CHARCOAL, "ft")
            for bi in range(4):
                u0, u1 = .45 + bi * (w - .9) / 4, .45 + (bi + 1) * (w - .9) / 4 - .28
                f.rect("inside", u0, u1, .50, 2.72, .025, (.12, .12, .11))
                f.rect("shopglass", u0, u1, .50, 2.72, .052)
                f.box("plain", u0 - .05, u0 + .05, .50, 2.75, 0.0, .075, CHARCOAL, "flr")
                f.box("plain", u1 - .05, u1 + .05, .50, 2.75, 0.0, .075, CHARCOAL, "flr")
                f.box("plain", u0, u1, 1.65, 1.72, .055, .075, CHARCOAL, "ftb")
                cu = (u0 + u1) * .5
                _sash(f, cu - .66, cu + .66, 3.95, 5.45, WHITE, WHITE, None, (2, 2), extra=.25)
            _draw_sign(f, "landmark:crossing_shop", w * .5, 3.05, .112, 5.5, .36, WHITE)
        elif i == 0:
            # Level-crossing west face (4.9 m): wrapping navy fascia, multi-pane ground window, 1 upper casement.
            f.box("paint", 0.0, w, 2.75, 3.35, 0.0, .09, NAVY, "flrtb")
            f.box("paint", 0.0, w, -.8, .50, 0.0, .04, CHARCOAL, "ft")
            _sash(f, w * .5 - .95, w * .5 + .95, .75, 2.45, CHARCOAL, WHITE, None, (3, 2), extra=0.0)
            _sash(f, w * .5 - .65, w * .5 + .65, 3.95, 5.45, WHITE, WHITE, None, (2, 2), extra=.35)
        elif w >= 4.5:
            _sash(f, w * .5 - .62, w * .5 + .62, 3.95, 5.40, WHITE, WHITE, None, (2, 2), extra=.45)


def majestic_wey_inn(batch, b, ground, height=None):
    """Majestic Wine (1 Meadrow, former Wey Inn / Godalming Arms): cream rusticated ground floor, dark clay tile-hung upper, hipped tile roof."""
    poly, pts = _ccw_pts(b)
    # Main Meadrow roundabout facade: edge 7 (17.7 m, out=-95 deg S); Meadrow flank: edge 0 (11.7 m, out=-5 deg E).
    d = pts[0] - pts[7]
    axis = d / np.linalg.norm(d)
    _, z_hi = _edge_ground(height, pts[7], pts[0], ground)
    base = max(ground, z_hi - .15)
    split_h, eaves_h, rise = 3.10, 5.85, 4.65
    _poly_roof_ridge(batch, poly, base + eaves_h, rise, axis, "tiles", TILE_DARK, hip=True)
    c = np.array(poly.centroid.coords[0])
    for off in (-5.6, 5.6):
        _chimney(batch, c + axis * off, axis, base + eaves_h + rise, "brick_old", RED_BRICK, w=1.15, d=.58, h=1.65, pots=2)

    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        w = float(np.linalg.norm(q - p))
        if w < .2:
            continue
        f = Frame(batch, p, q - p, base)
        # Cream rusticated render ground floor + deep weathered brown clay tile-hung upper floor.
        f.rect("render", 0.0, w, -1.6, split_h, 0.0, (.95, .92, .83))
        for rv in (.75, 1.50, 2.25):
            f.box("plain", 0.0, w, rv - .015, rv + .015, 0.0, .022, (.82, .79, .70), "ftb")
        f.rect("tiles", 0.0, w, split_h, eaves_h, 0.0, (.30, .28, .28))
        f.box("plain", 0.0, w, split_h - .08, split_h + .06, 0.0, .06, CREAM, "ftb")
        _eaves_trim(f, w, eaves_h, WHITE, gutter=True)

        if i == 7:
            # Main south facade facing Bridge Road roundabout (17.7 m): 4 rhythmic bays, central Majestic green fascia & doors.
            for bi in range(4):
                cu = w * (bi + .5) / 4.0
                _sash(f, cu - .68, cu + .68, 3.65, 5.05, WHITE, WHITE, None, (3, 2), extra=.15)
                if bi in (0, 3):
                    _sash(f, cu - 1.15, cu + 1.15, .65, 2.48, FOREST_GREEN, CREAM, CREAM, (4, 2), arched=True, extra=0.0, inner_trim=WHITE)
                else:
                    _sash(f, cu - .78, cu + .78, .65, 2.42, FOREST_GREEN, CREAM, CREAM, (3, 2), arched=True, extra=0.0, inner_trim=WHITE)
            # Central dark-green Majestic fascia + recessed entrance doors + hanging pub-style bracket sign.
            f.box("paint", w * .5 - 2.6, w * .5 + 2.6, 2.70, 3.45, 0.0, .10, FOREST_GREEN, "flrtb")
            _draw_sign(f, "landmark:majestic", w * .5, 3.08, .122, 4.6, .48, CREAM)
            f.box("paint", w * .5 - .95, w * .5 + .95, 0.0, 2.48, 0.0, .05, FOREST_GREEN, "flrt")
            f.rect("inside", w * .5 - .82, w * .5 + .82, .12, 2.36, .058, (.08, .08, .08))
            f.rect("shopglass", w * .5 - .82, w * .5 + .82, .12, 2.36, .078)
            f.box("paint", w * .5 - .04, w * .5 + .04, .04, 2.44, .06, .095, FOREST_GREEN, "flr")
            f.box("paint", w * .5 - .86, w * .5 + .86, .88, .96, .06, .095, FOREST_GREEN, "ftb")
            _hanging_pub_sign(f, w * .72, 4.55, .72, .88, FOREST_GREEN, GOLD, "landmark:majestic", CREAM)
        elif i == 0:
            # East flank facing Meadrow (11.7 m): 3 bays matching the front.
            for bi in range(3):
                cu = w * (bi + .5) / 3.0
                _sash(f, cu - .66, cu + .66, 3.65, 5.05, WHITE, WHITE, None, (3, 2), extra=.25)
                _sash(f, cu - .82, cu + .82, .65, 2.40, FOREST_GREEN, CREAM, CREAM, (3, 2), arched=True, extra=0.0, inner_trim=WHITE)
        elif w >= 7.0:
            for bi in range(2):
                cu = w * (bi + .5) / 2.0
                _sash(f, cu - .62, cu + .62, 3.65, 5.00, WHITE, WHITE, None, (2, 2), extra=.35)


def richmond_arms(batch, b, ground, height=None):
    """The Richmond Arms (149 High St / Flambard Way): all-white pub, lower hipped front wing, parapet bay & bracket sign at NW corner, tall chimney & dark brown tile roofs."""
    poly, pts = _ccw_pts(b)
    _, z_hi = _edge_ground(height, pts[0], pts[3], ground)
    base = max(ground, z_hi - .30)
    # Local coords: origin = pts[2] (junction of lower NW wing & taller main front), ax along e2 (NNW->SSE), back into site (ENE).
    origin = pts[2]
    ax = (pts[3] - pts[2]) / np.linalg.norm(pts[3] - pts[2])
    back = np.array([-ax[1], ax[0]])
    pt = lambda s, t: origin + s * ax + t * back
    pub_white = (.97, .97, .95)

    # 1. Taller 2.5-storey white-painted Georgian main block (s = 0.0..8.39 m, t = 0.0..8.65 m): hipped dark-brown tile roof + white dormer!
    main_eaves, main_ridge = 6.35, 9.55
    mf = _rect_gable_building(batch, origin, ax, back, base, 0.0, 8.39, 0.0, 8.65,
                              main_eaves, main_ridge, "render", pub_white, "tiles", TILE_BROWN,
                              ridge_along="s", gable_coping=None, hip=True)
    for tag, L in (("front", 8.39), ("right", 8.65), ("back", 8.39), ("left", 8.65)):
        mf[tag].box("paint", 0.0, L, -1.8, .62, 0.0, .038, BLACK, "ft")
        _eaves_trim(mf[tag], L, main_eaves, WHITE, gutter=(tag in ("front", "right")))

    # Main 3-bay Flambard Way front (e2, 8.39 m): 3 upper sashes, 2 lower sashes + bright crimson door + maroon sign + dormer!
    f2 = mf["front"]
    w2 = 8.39
    for bi in range(3):
        cu = w2 * (bi + .5) / 3.0
        _sash(f2, cu - .56, cu + .56, 3.85, 5.32, WHITE, WHITE, None, (2, 3), extra=.15)
        if bi == 1:
            f2.box("plain", cu - .72, cu + .72, 0.0, 2.38, 0.0, .10, WHITE, "flrt")
            f2.rect("paint", cu - .54, cu + .54, .05, 2.24, .112, (.36, .018, .022))
            f2.box("plain", cu - .92, cu + .92, 2.36, 2.48, 0.0, .42, WHITE, "flrtb")
            f2.box("paint", cu - 1.85, cu + 1.85, 2.66, 3.18, 0.0, .09, BURGUNDY, "flrtb")
            f2.box("paint", cu - 1.88, cu + 1.88, 3.18, 3.24, 0.0, .11, GOLD, "ftb")
            _draw_sign(f2, "landmark:richmond_arms", cu, 2.92, .112, 3.4, .32, CREAM)
        else:
            _sash(f2, cu - .58, cu + .58, .92, 2.38, WHITE, WHITE, None, (2, 3), extra=.05)
    # Single white-boarded pitched-roof attic dormer seated cleanly into the dark-brown tiled roof slope (left-centre bay!).
    du, dw, dh = w2 * .36, 1.42, 1.28
    df = f2.shifted(u=du - dw * .5, v=main_eaves + .36, w=-1.02)
    df.rect("render", 0.0, dw, -.42, dh, 0.0, pub_white)
    _sash(df, .18, dw - .18, .12, dh - .12, WHITE, WHITE, None, (2, 2), extra=.2)
    df.polygon("render", [(0.0, dh), (dw, dh), (dw * .5, dh + .56)], 0.0, pub_white)
    df.quad("tiles", [(-.10, dh - .04, .14), (dw * .5, dh + .60, .14), (dw * .5, dh + .60, -2.8), (-.10, dh - .04, -2.8)], TILE_BROWN)
    df.quad("tiles", [(dw * .5, dh + .60, .14), (dw + .10, dh - .04, .14), (dw + .10, dh - .04, -2.8), (dw * .5, dh + .60, -2.8)], TILE_BROWN)
    df.quad("render", [(0.0, -.42, -2.6), (0.0, -.42, 0.0), (0.0, dh, 0.0), (0.0, dh, -2.6)], (.92, .92, .90))
    df.quad("render", [(dw, -.42, 0.0), (dw, -.42, -2.6), (dw, dh, -2.6), (dw, dh, 0.0)], (.92, .92, .90))
    # South return windows on main block.
    _sash(mf["right"], 2.4 - .60, 2.4 + .60, 3.85, 5.25, WHITE, WHITE, None, (2, 2), extra=.2)
    _sash(mf["right"], 5.8 - .60, 5.8 + .60, 3.85, 5.25, WHITE, WHITE, None, (2, 2), extra=.2)

    # 2. Lower 2-storey ALL-WHITE hipped front/NW wing (s = -5.50..0.0 m, t = -1.42..8.65 m): dark-brown hipped tile roof!
    low_eaves, low_ridge = 5.15, 7.25
    lf = _rect_gable_building(batch, origin, ax, back, base, -5.50, 0.0, -1.42, 8.65,
                              low_eaves, low_ridge, "render", pub_white, "tiles", TILE_BROWN,
                              ridge_along="t", gable_coping=None, hip=True)
    for tag, L in (("front", 5.50), ("right", 10.07), ("back", 5.50), ("left", 10.07)):
        lf[tag].box("paint", 0.0, L, -1.8, .62, 0.0, .038, BLACK, "ft")
        _eaves_trim(lf[tag], L, low_eaves, WHITE, gutter=(tag in ("front", "left")))

    # Flambard Way face of lower white wing (e0, L = 5.50 m): wide 3-part white sash on 1st floor + narrower ground sash!
    f0 = lf["front"]
    _sash(f0, 1.10, 3.95, 2.85, 4.62, WHITE, WHITE, None, (5, 3), extra=.15)
    _sash(f0, .95, 2.15, .78, 2.22, WHITE, WHITE, None, (2, 2), extra=.05)

    # North/High-Street face (e9, lf["left"], L = 10.07 m, u=0 is NE corner t=8.65 -> u=10.07 is NW corner t=-1.42!):
    # THIS SIDE FACES flambard:15..35! Add the iconic projecting white slotted-parapet bay + corner hanging pub sign + windows!
    f9 = lf["left"]
    # Rear/left half of e9 (u = 0.0..3.6 m, before the parapet bay): 1st-floor & ground-floor windows.
    _sash(f9, .95, 2.35, 3.05, 4.45, WHITE, WHITE, None, (3, 2), extra=.2)
    _sash(f9, .95, 2.35, .95, 2.25, WHITE, WHITE, None, (3, 2), extra=.05)
    # Upper window on e9 partly rising above the parapet bay (visible in April 2015 photo!).
    _sash(f9, 6.25, 8.25, 3.72, 4.82, WHITE, WHITE, None, (4, 2), extra=.15)

    # Projecting single-storey white flat-roofed PARAPET BAY along u = 3.60..9.95 m of e9 (projecting 1.55 m out toward flambard:15)!
    bu0, bu1, bproj = 3.60, 9.95, 1.55
    bay_h, par_h = 3.12, 3.78
    # Main bay body (front, left, right walls, black plinth, flat roof deck behind parapet).
    f9.box("render", bu0, bu1, -1.8, bay_h, 0.0, bproj, pub_white, "flr")
    f9.box("paint", bu0 - .02, bu1 + .02, -1.8, .62, 0.0, bproj + .035, BLACK, "flrt")
    # Moulded cornice below parapet + corner piers + slotted pierced balustrade parapet (exact feature in April 2015 photo!).
    f9.box("plain", bu0 - .08, bu1 + .08, bay_h - .12, bay_h + .06, 0.0, bproj + .12, WHITE, "flrtb")
    f9.box("plain", bu0 - .06, bu1 + .06, par_h - .12, par_h + .04, 0.0, bproj + .08, WHITE, "flrtb")
    # Solid parapet backing + front/side slotted balusters (white piers alternating with dark recessed vertical slots!).
    f9.box("render", bu0, bu1, bay_h + .06, par_h - .12, 0.0, bproj - .04, pub_white, "flr")
    f9.quad("lead", [(bu0, bay_h + .08, bproj - .04), (bu1, bay_h + .08, bproj - .04), (bu1, bay_h + .08, 0.0), (bu0, bay_h + .08, 0.0)], (.30, .31, .33))
    # Front parapet slots along u = bu0..bu1.
    n_slots = 10
    for si in range(n_slots):
        su = bu0 + .45 + (bu1 - bu0 - .90) * (si + .5) / n_slots
        f9.rect("plain", su - .08, su + .08, bay_h + .16, par_h - .22, bproj - .015, (.12, .12, .13))
    # Side parapet slots along the NW return (right side of bay, facing Flambard Way — prominent in both photos!).
    for sw_pos in (.38, .82, 1.24):
        f9.quad("plain", [(bu1 + .018, bay_h + .16, sw_pos + .07), (bu1 + .018, bay_h + .16, sw_pos - .07),
                          (bu1 + .018, par_h - .22, sw_pos - .07), (bu1 + .018, par_h - .22, sw_pos + .07)], (.12, .12, .13))
    # Front face of parapet bay (facing flambard:15): central pub door + 2 wide white windows + maroon "The Richmond Arms" fascia!
    bf = f9.shifted(0.0, 0.0, bproj)
    bc = (bu0 + bu1) * .5
    bf.box("plain", bc - .66, bc + .66, 0.0, 2.30, 0.0, .08, WHITE, "flrt")
    bf.rect("paint", bc - .50, bc + .50, .04, 2.18, .092, (.20, .08, .05))
    _sash(bf, bu0 + .45, bc - .92, .82, 2.28, WHITE, WHITE, None, (3, 2), extra=0.0)
    _sash(bf, bc + .92, bu1 - .45, .82, 2.28, WHITE, WHITE, None, (3, 2), extra=0.0)
    bf.box("paint", bc - 1.75, bc + 1.75, 2.46, 2.98, 0.0, .09, BURGUNDY, "flrtb")
    bf.box("paint", bc - 1.78, bc + 1.78, 2.98, 3.04, 0.0, .11, GOLD, "ftb")
    _draw_sign(bf, "landmark:richmond_arms", bc, 2.72, .112, 3.2, .30, CREAM)
    # Prominent maroon hanging pub sign on wrought-iron bracket right at the NW corner above the parapet bay!
    _hanging_pub_sign(f9, bu1 - .18, 4.45, .86, 1.02, BURGUNDY, GOLD, "landmark:richmond_arms", CREAM)

    # 3. Massive exposed red-brick chimney stack rooted deep inside the junction between the lower hipped wing & taller Georgian front!
    _chimney(batch, pt(-.32, -.08), ax, base + 5.65, "brick_red", RED_BRICK, w=1.32, d=.72, h=3.65, pots=3)
    # Secondary rear brick chimney stack visible above the hipped NW wing roof.
    _chimney(batch, pt(-2.2, 6.2), ax, base + low_ridge, "brick_old", RED_BRICK, w=1.05, d=.56, h=1.45, pots=2)

    # 4. Rear white single-storey/2-storey extension closing e3..e8 cleanly (so nothing is blank from flambard:15 or behind!).
    rf = _rect_gable_building(batch, origin, ax, back, base, -.20, 5.95, 8.65, 14.50,
                              3.45, 5.15, "render", pub_white, "tiles", TILE_BROWN,
                              ridge_along="t", gable_coping=None, hip=True)
    for tag, L in (("right", 5.85), ("back", 6.15), ("left", 5.85)):
        rf[tag].box("paint", 0.0, L, -1.8, .62, 0.0, .038, BLACK, "ft")
    _sash(rf["left"], 1.4, 2.8, 1.15, 2.45, WHITE, WHITE, None, (2, 2), extra=.15)
    _sash(rf["back"], 2.0, 3.4, 1.15, 2.45, WHITE, WHITE, None, (2, 2), extra=.15)
    # Rear wall of lower wing (visible on left from flambard:15 along e8!).
    _sash(lf["back"], 1.2, 2.6, 3.05, 4.40, WHITE, WHITE, None, (2, 2), extra=.2)
    _sash(lf["back"], 1.2, 2.6, .95, 2.25, WHITE, WHITE, None, (2, 2), extra=.1)


def fox_and_finch(batch, b, ground, height=None):
    """The Fox & Finch (1 Mill Lane, formerly Red Lion): deep slate-blue painted brick, white dentil cornice, white windows & classical doorway."""
    poly, pts = _ccw_pts(b)
    # Main High Street facade: edge 2 (16.8 m, out=-95 deg S); Mill Lane return: edge 3 (5.7 m, out=16 deg E).
    _, z_hi = _edge_ground(height, pts[2], pts[3], ground)
    base = max(ground, z_hi - .15)
    d = pts[3] - pts[2]
    axis = d / np.linalg.norm(d)
    eaves_h, rise = 6.20, 3.10
    z_fn = _poly_roof_ridge(batch, poly, base + eaves_h, rise, axis, "tiles", TILE_DARK, hip=False)
    c = np.array(poly.centroid.coords[0])
    _chimney(batch, c + axis * 5.2, axis, base + eaves_h + rise - 1.0, "brick_old", RED_BRICK, w=1.05, d=.56, h=2.60, pots=2)

    across = np.array([-axis[1], axis[0]])
    mid_c = float(((pts @ across).min() + (pts @ across).max()) * .5)

    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        w = float(np.linalg.norm(q - p))
        if w < .2:
            continue
        f = Frame(batch, p, q - p, base)
        zp, zq = float(z_fn(p)[0]) - base, float(z_fn(q)[0]) - base
        dp, dq = float(p @ across - mid_c), float(q @ across - mid_c)
        tops = [(0.0, zp), (w, zq)]
        is_gable = (dp * dq < 0 and i != 2)
        if is_gable:
            tops.insert(1, (w * dp / (dp - dq), eaves_h + rise))
        # Rich deep slate-blue painted brick exterior (render tinted to deep slate-blue).
        f.polygon("render", [(0.0, -1.2), (w, -1.2), *tops[::-1]], 0.0, FOX_BLUE)
        f.box("paint", 0.0, w, -1.2, .45, 0.0, .03, BLACK, "ft")
        if not is_gable:
            # Crisp white moulded eaves cornice with dentil blocks.
            f.box("plain", -.04, w + .04, eaves_h - .22, eaves_h + .04, 0.0, .24, WHITE, "flrtb")
            for du in np.arange(.25, w - .2, .45):
                f.box("plain", du - .07, du + .07, eaves_h - .34, eaves_h - .22, 0.0, .14, WHITE, "flrb")

        if i == 2:
            # High Street front (16.8 m): white classical doorcase + "FOX & FINCH" white signboard + wide white multi-pane windows!
            cx = w * .52
            # White pilastered doorcase + black panelled door + white signboard above.
            f.box("plain", cx - .95, cx + .95, 0.0, 2.55, 0.0, .14, WHITE, "flrt")
            f.rect("paint", cx - .58, cx + .58, .05, 2.38, .145, BLACK)
            f.box("plain", cx - 1.45, cx + 1.45, 2.55, 3.05, 0.0, .16, WHITE, "flrtb")
            _draw_sign(f, "landmark:fox_finch", cx, 2.80, .182, 2.6, .30, BLACK)
            # Wide white multi-pane ground-floor pub windows flanking the entrance.
            _sash(f, cx - 4.4, cx - 1.7, .82, 2.32, WHITE, WHITE, None, (5, 2), extra=0.0)
            _sash(f, cx + 1.7, cx + 4.4, .82, 2.32, WHITE, WHITE, None, (5, 2), extra=0.0)
            _sash(f, 1.0, 2.8, .82, 2.32, WHITE, WHITE, None, (3, 2), extra=0.0)
            # First floor: 3 white multi-pane windows + central moulded white square relief panel (photo detail!).
            _sash(f, 1.5, 3.2, 3.85, 5.20, WHITE, WHITE, None, (3, 2), extra=.15)
            f.box("plain", cx - 2.9, cx - 1.4, 3.95, 5.15, 0.0, .09, WHITE, "flrtb")
            f.rect("plain", cx - 2.75, cx - 1.55, 4.10, 5.00, .095, (.82, .82, .80))
            _sash(f, cx - .75, cx + .75, 3.85, 5.20, WHITE, WHITE, None, (3, 2), extra=.15)
            _sash(f, cx + 2.2, cx + 3.8, 3.85, 5.20, WHITE, WHITE, None, (3, 2), extra=.15)
            _hanging_pub_sign(f, w - 1.1, 4.35, .72, .88, NAVY, GOLD, "landmark:fox_finch", WHITE)
        elif i == 3:
            # Mill Lane return (5.7 m).
            _sash(f, w * .5 - .80, w * .5 + .80, .82, 2.32, WHITE, WHITE, None, (3, 2), extra=0.0)
            _sash(f, w * .5 - .75, w * .5 + .75, 3.85, 5.20, WHITE, WHITE, None, (3, 2), extra=.2)
        elif w >= 7.0:
            for bi in range(2):
                cu = w * (bi + .5) / 2.0
                _sash(f, cu - .65, cu + .65, 3.85, 5.15, WHITE, WHITE, None, (2, 2), extra=.3)


def the_cricketers(batch, b, ground, height=None):
    """The Cricketers (37 Nightingale Rd, Farncombe): warm buff Victorian brick pub, hipped slate roof, cream fascia & Fuller's hanging sign."""
    poly, pts = _ccw_pts(b)
    # Main Nightingale Road front: edge 0 (16.6 m, out=-17 deg E). Steep 2.2 m slope across footprint -> anchor to edge 0.
    z_lo, z_hi = _edge_ground(height, pts[0], pts[1], ground)
    base = z_hi - .25
    d = pts[1] - pts[0]
    axis = d / np.linalg.norm(d)
    eaves_h, rise = 5.95, 2.85
    _poly_roof_ridge(batch, poly, base + eaves_h, rise, axis, "slate", SLATE_COL, hip=True)
    c = np.array(poly.centroid.coords[0])
    for off in (-5.2, 5.2):
        _chimney(batch, c + axis * off, axis, base + eaves_h + rise, "brick_old", BUFF_BRICK, w=1.0, d=.54, h=1.55, pots=2)

    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        w = float(np.linalg.norm(q - p))
        if w < .2:
            continue
        f = Frame(batch, p, q - p, base)
        f.rect("brick_old", 0.0, w, -2.6, eaves_h, 0.0, BUFF_BRICK)
        f.box("brick_old", 0.0, w, -2.6, .55, 0.0, .035, (.62, .48, .40), "ft")
        _eaves_trim(f, w, eaves_h, WHITE)

        if i == 0:
            # Nightingale Road front (16.6 m): 4 rhythmic Victorian sash bays, bold cream "THE CRICKETERS" fascia band, Fuller's sign!
            f.box("plain", .4, w - .4, 2.70, 3.38, 0.0, .09, CREAM, "flrtb")
            _draw_sign(f, "landmark:cricketers", w * .5, 3.04, .112, 7.6, .46, BLACK)
            for bi in range(4):
                cu = w * (bi + .5) / 4.0
                _sash(f, cu - .64, cu + .64, 3.85, 5.25, WHITE, ASHLAR, ASHLAR, (3, 2), extra=.15)
                if bi == 1:
                    f.box("plain", cu - .72, cu + .72, 0.0, 2.48, 0.0, .10, WHITE, "flrt")
                    f.rect("paint", cu - .54, cu + .54, .04, 2.34, .105, FOREST_GREEN)
                else:
                    _sash(f, cu - .88, cu + .88, .85, 2.40, WHITE, ASHLAR, ASHLAR, (4, 2), extra=0.0)
            _hanging_pub_sign(f, w * .10, 4.45, .86, 1.04, BLACK, GOLD, "landmark:cricketers", GOLD)
        elif i in (1, 5) and w >= 7.5:
            for bi in range(2):
                cu = w * (bi + .5) / 2.0
                _sash(f, cu - .62, cu + .62, 3.85, 5.20, WHITE, ASHLAR, ASHLAR, (2, 2), extra=.2)
                _sash(f, cu - .72, cu + .72, .85, 2.35, WHITE, ASHLAR, ASHLAR, (3, 2), extra=.1)


def _tudor_timber_wall(f, u0, u1, v0, v1, gable_peak=None):
    """Crisp 1930s black-and-white half-timbering over white stucco, with optional gable braces."""
    w = u1 - u0
    if gable_peak is not None:
        up, vp = gable_peak
        f.polygon("render", [(u0, v0), (u1, v0), (u1, v1), (up, vp), (u0, v1)], 0.0, (.96, .95, .92))
    else:
        f.rect("render", u0, u1, v0, v1, 0.0, (.96, .95, .92))
    # Horizontal timber floor/sill/eaves rails.
    for hv in (v0 + .06, v0 + (v1 - v0) * .50, v1 - .08):
        f.box("wood", u0, u1, hv - .07, hv + .07, 0.0, .045, DARK_TIMBER, "ftb")
    # Rhythmic vertical timber studs.
    n_studs = max(3, round(w / 1.15))
    for si in range(n_studs + 1):
        su = u0 + w * si / n_studs
        f.box("wood", su - .065, su + .065, v0, v1, 0.0, .045, DARK_TIMBER, "flr")
    if gable_peak is not None:
        up, vp = gable_peak
        mid_g = (v1 + vp) * .5
        # Central king-post, collar beam, and diagonal Tudor gable braces.
        f.box("wood", up - .075, up + .075, v1, vp, 0.0, .05, DARK_TIMBER, "flr")
        f.box("wood", u0 + w * .22, u1 - w * .22, mid_g - .065, mid_g + .065, 0.0, .05, DARK_TIMBER, "ftb")
        for su in (u0 + w * .25, u1 - w * .25):
            top_v = v1 + (vp - v1) * (1.0 - abs(su - up) / max(w * .5, .1))
            f.box("wood", su - .06, su + .06, v1, top_v, 0.0, .045, DARK_TIMBER, "flr")
        # Diagonal braces from centre post out to rafters (always outward-facing +w).
        for side in (-1, 1):
            a0 = (up, v1 + .25)
            a1 = (up + side * w * .24, mid_g + .15)
            pts_b = [(a0[0], a0[1] - .06, .048), (a1[0], a1[1] - .06, .048),
                     (a1[0], a1[1] + .06, .048), (a0[0], a0[1] + .06, .048)]
            f.quad("wood", pts_b if side > 0 else pts_b[::-1], DARK_TIMBER)
        # Bargeboards along gable rake.
        for a0, a1 in (((u0 - .12, v1 - .08), (up, vp + .08)), ((up, vp + .08), (u1 + .12, v1 - .08))):
            f.quad("wood", [(a0[0], a0[1] - .18, .14), (a1[0], a1[1] - .18, .14), (a1[0], a1[1] + .04, .14), (a0[0], a0[1] + .04, .14)], DARK_TIMBER)


_TUDOR_SHOPS = {
    529712423: dict(front=0, gable_east=1, fascia=CHARCOAL, stall=CHARCOAL, text=WHITE, sign="landmark:cutting_room"),
    529712424: dict(front=0, gable_east=None, fascia=WHITE, stall=NAVY, text=NAVY, sign="landmark:boots_farn"),
    529712422: dict(front=0, gable_east=None, fascia=(.03, .08, .14), stall=(.03, .08, .14), text=WHITE, sign="landmark:ecowash"),
    529712420: dict(front=3, gable_east=None, fascia=FOREST_GREEN, stall=FOREST_GREEN, text=CREAM, sign=None),
    529712421: dict(front=0, gable_east=None, fascia=BURGUNDY, stall=BURGUNDY, text=CREAM, sign=None),
}


def farncombe_tudor_parade(batch, b, ground, height=None):
    """1930s Tudor-revival black-and-white half-timbered 3-storey parade on Farncombe Street / Station Place (529712420-424)."""
    bid = b["id"]
    cfg = _TUDOR_SHOPS[bid]
    poly, pts = _ccw_pts(b)
    fi = cfg["front"]
    p_f, q_f = pts[fi], pts[(fi + 1) % len(pts)]
    axis = (q_f - p_f) / np.linalg.norm(q_f - p_f)
    shop_h, eaves_h, rise = 3.25, 7.85, 2.75
    _poly_roof_ridge(batch, poly, ground + eaves_h, rise, axis, "tiles", TILE_DARK, hip=False)
    if bid in (529712423, 529712422):
        c = np.array(poly.centroid.coords[0])
        _chimney(batch, c, axis, ground + eaves_h + rise, "brick_red", RED_BRICK, w=1.0, d=.54, h=1.85, pots=2)

    across = np.array([-axis[1], axis[0]])
    mid_c = float(((pts @ across).min() + (pts @ across).max()) * .5)

    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        w = float(np.linalg.norm(q - p))
        if w < .2:
            continue
        f = Frame(batch, p, q - p, ground)
        dp, dq = float(p @ across - mid_c), float(q @ across - mid_c)
        is_gable = (dp * dq < 0 and i != fi)
        u_peak = (w * dp / (dp - dq)) if is_gable else w * .5

        if i == fi:
            # Road-facing Farncombe Street elevation: glazed village shopfront + 2 storeys of crisp Tudor half-timbering!
            f.box("paint", 0.0, w, -.6, .48, 0.0, .05, cfg["stall"], "ft")
            f.box("paint", 0.0, w, shop_h - .58, shop_h + .05, 0.0, .10, cfg["fascia"], "flrtb")
            if cfg["sign"]:
                _draw_sign(f, cfg["sign"], w * .5, shop_h - .26, .122, min(w - .8, 5.2), .36, cfg["text"])
            n_p = max(2, round(w / 2.2))
            for pi in range(n_p):
                u0, u1 = .16 + pi * (w - .32) / n_p, .16 + (pi + 1) * (w - .32) / n_p - .12
                f.rect("inside", u0, u1, .48, shop_h - .60, .025, (.22, .20, .18))
                f.rect("shopglass", u0, u1, .48, shop_h - .60, .052)
                f.box("plain", u0 - .05, u0 + .05, .48, shop_h - .58, 0.0, .072, cfg["stall"], "flr")
            # Upper 2 storeys in black-and-white half-timbering + casement windows.
            _tudor_timber_wall(f, 0.0, w, shop_h, eaves_h)
            _eaves_trim(f, w, eaves_h, DARK_TIMBER)
            cols = max(2, round(w / 2.6))
            for lvl in (0, 1):
                wv0 = shop_h + .52 + lvl * 2.25
                for ci in range(cols):
                    cu = w * (ci + .5) / cols
                    _sash(f, cu - .58, cu + .58, wv0, wv0 + 1.32, WHITE, DARK_TIMBER, None, (2, 2), extra=.25)
        elif i == cfg["gable_east"]:
            # Iconic windowless 1930s Tudor half-timbered east gable end facing the St John's St junction (Sheet 2, tile 7)!
            f.rect("brick_old", 0.0, w, -.6, shop_h, 0.0, (.88, .64, .54))
            f.box("wood", -.04, w + .04, shop_h - .12, shop_h + .08, 0.0, .12, DARK_TIMBER, "flrtb")
            _tudor_timber_wall(f, 0.0, w, shop_h, eaves_h, gable_peak=(u_peak, eaves_h + rise))
            # Extra diagonal Tudor oak braces across the broad upper wall panels (matching 1930s photo).
            for lvl_v0, lvl_v1 in ((shop_h + .12, shop_h + 2.2), (shop_h + 2.35, eaves_h - .12)):
                for a_u, b_u in ((.15, w * .24), (w * .76, w - .15)):
                    f.quad("wood", [(a_u, lvl_v0, .052), (b_u, lvl_v1, .052), (b_u - .11, lvl_v1, .052), (a_u - .11, lvl_v0, .052)], DARK_TIMBER)
        else:
            tops = [(0.0, eaves_h), (w, eaves_h)]
            if is_gable:
                tops.insert(1, (u_peak, eaves_h + rise))
            f.polygon("brick_old", [(0.0, -.6), (w, -.6), *tops[::-1]], 0.0, (.90, .80, .72))


def farncombe_post_office(batch, b, ground, height=None):
    """Farncombe Post Office (nightingale:36): red-brick corner building with road-facing brick gable, teal bargeboards & green/red fascia."""
    poly, pts = _ccw_pts(b)
    # Front facing Nightingale Rd: edge 0 (5.5 m, out=-89 deg S).
    d = pts[1] - pts[0]
    across = d / np.linalg.norm(d)
    axis = np.array([-across[1], across[0]])
    eaves_h, rise = 3.85, 2.55
    z_fn = _poly_roof_ridge(batch, poly, ground + eaves_h, rise, axis, "tiles", TILE_DARK, hip=False)
    mid_c = float(((pts @ across).min() + (pts @ across).max()) * .5)

    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        w = float(np.linalg.norm(q - p))
        if w < .2:
            continue
        f = Frame(batch, p, q - p, ground)
        zp, zq = float(z_fn(p)[0]) - ground, float(z_fn(q)[0]) - ground
        dp, dq = float(p @ across - mid_c), float(q @ across - mid_c)
        tops = [(0.0, zp), (w, zq)]
        is_gable = (dp * dq < 0)
        u_peak = (w * dp / (dp - dq)) if is_gable else w * .5
        if is_gable:
            tops.insert(1, (u_peak, eaves_h + rise))
        f.polygon("brick_red", [(0.0, -.8), (w, -.8), *tops[::-1]], 0.0, RED_BRICK)

        if i == 0:
            # Road-facing red-brick gable with teal-blue bargeboards, green/red fascia, dark awning & round red PO sign!
            for a0, a1 in (((-.14, eaves_h - .12), (u_peak, eaves_h + rise + .08)),
                           ((u_peak, eaves_h + rise + .08), (w + .14, eaves_h - .12))):
                f.quad("paint", [(a0[0], a0[1] - .18, .14), (a1[0], a1[1] - .18, .14), (a1[0], a1[1] + .02, .14), (a0[0], a0[1] + .02, .14)], TEAL_TRIM)
            _sash(f, u_peak - .75, u_peak + .75, 3.90, 5.05, WHITE, ASHLAR, None, (3, 2), extra=.2)
            # Distinctive green + red fascia band (split vertically to avoid z-fighting) and dark projecting canopy.
            f.box("paint", .15, w - .15, 2.68, 3.14, 0.0, .10, FOREST_GREEN, "flrtb")
            f.box("paint", .15, w - .15, 3.14, 3.35, 0.0, .10, POST_RED, "flrtb")
            _draw_sign(f, "landmark:post_office", w * .5, 2.94, .122, w - .6, .34, WHITE)
            f.quad("paint", [(.2, 2.38, .65), (w - .2, 2.38, .65), (w - .2, 2.70, 0.0), (.2, 2.70, 0.0)], CHARCOAL)
            f.rect("inside", .25, w - .25, .42, 2.65, .025, (.14, .12, .10))
            f.rect("shopglass", .25, w - .25, .42, 2.65, .052)
            f.box("paint", .15, w - .15, 0.0, .42, 0.0, .05, CHARCOAL, "ft")
            # Red Post Office door & crisp shopfront mullions matching photo.
            f.box("paint", w * .42, w * .62, .02, 2.28, .054, .085, POST_RED, "flrt")
            f.rect("shopglass", w * .45, w * .59, .85, 2.15, .092)
            for mu in (.25, w * .42, w * .62, w - .25):
                f.box("paint", mu - .04, mu + .04, .42, 2.65, .054, .085, POST_RED, "flr")
            # Round red Post Office projecting sign on left edge.
            _hanging_pub_sign(f, .42, 4.15, .52, .52, POST_RED, WHITE, None, WHITE)
        elif w >= 6.0 and i in (1, 11):
            _sash(f, w * .4 - .58, w * .4 + .58, 1.85, 3.15, WHITE, ASHLAR, None, (2, 2), extra=.3)


def wakelings_butchers(batch, b, ground, height=None):
    """C.H. Wakeling Ltd Family Butchers (nightingale:46): crisp white corner front, forest-green & gold fascia, red-brick flank & tall chimney."""
    poly, pts = _ccw_pts(b)
    # Front facing Nightingale Rd: edge 5 (8.0 m, out=74 deg N); red-brick east flank: edge 4 (7.3 m, out=-16 deg E).
    d = pts[6] - pts[5]
    axis = d / np.linalg.norm(d)
    eaves_h, rise = 5.45, 2.95
    _poly_roof_ridge(batch, poly, ground + eaves_h, rise, axis, "slate", SLATE_DARK, hip=True)
    # Prominent red-brick flank chimney rising right from the east corner of edge 4 (exact detail in Wakeling's 2014 photo!).
    ch_pos = (pts[4] + pts[5]) * .5 + np.array([-.35, -.15])
    _chimney(batch, ch_pos, axis, ground + eaves_h + 1.2, "brick_old", (.88, .66, .56), w=1.05, d=.62, h=1.85, pots=2)

    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        w = float(np.linalg.norm(q - p))
        if w < .2:
            continue
        f = Frame(batch, p, q - p, ground)
        if i == 5:
            # Crisp white-painted main butcher shopfront facing Nightingale Road (8.0 m).
            f.rect("render", 0.0, w, -.8, eaves_h, 0.0, (.96, .96, .94))
            _eaves_trim(f, w, eaves_h, WHITE)
            # Signature dark forest-green fascia with gold "C.H. WAKELING Ltd" lettering.
            f.box("paint", 0.0, w, 2.65, 3.40, 0.0, .12, FOREST_GREEN, "flrtb")
            f.box("paint", 0.0, w, 3.40, 3.48, 0.0, .16, GOLD, "ftb")
            _draw_sign(f, "landmark:wakelings", w * .5, 3.02, .142, w - .7, .42, GOLD)
            # Traditional butcher shopfront with white stallriser & recessed door.
            f.box("plain", 0.0, w, -.8, .58, 0.0, .06, WHITE, "ft")
            f.rect("inside", .28, w * .68, .58, 2.62, .025, (.12, .11, .10))
            f.rect("shopglass", .28, w * .68, .58, 2.62, .052)
            f.box("paint", w * .72, w - .28, .04, 2.55, 0.0, .05, FOREST_GREEN, "flrt")
            f.rect("inside", w * .75, w - .34, .95, 2.35, .058, (.12, .11, .10))
            f.rect("shopglass", w * .75, w - .34, .95, 2.35, .078)
            # Upper white multi-pane casement windows.
            _sash(f, w * .5 - 1.15, w * .5 + 1.15, 3.90, 4.95, WHITE, WHITE, None, (4, 2), extra=.15)
        elif i == 4:
            # Warm weathered red-brick east flank wall with projecting chimney breast & painted Wakeling sign panel!
            f.rect("brick_old", 0.0, w, -.8, eaves_h, 0.0, (.88, .66, .56))
            _eaves_trim(f, w, eaves_h, WHITE)
            f.box("brick_old", w * .5 - .65, w * .5 + .65, -.8, eaves_h + .3, 0.0, .38, (.84, .62, .52), "flr")
            f.box("paint", .35, w * .5 - .78, 1.55, 2.75, 0.0, .06, FOREST_GREEN, "flrtb")
            _draw_sign(f, "landmark:wakelings", (.35 + w * .5 - .78) * .5, 2.15, .082, w * .5 - 1.3, .36, GOLD)
            _sash(f, w * .78 - .48, w * .78 + .48, 3.85, 4.85, WHITE, ASHLAR, None, (2, 2), extra=.25)
        else:
            f.rect("render", 0.0, w, -.8, eaves_h, 0.0, (.93, .92, .88))


ROUTE_LANDMARKS = {
    385030714: farncombe_station,
    1035029314: farncombe_signal_box,
    529712419: level_crossing_corner,
    1016921156: majestic_wey_inn,
    403382375: richmond_arms,
    403382378: fox_and_finch,
    951803312: the_cricketers,
    529712423: farncombe_tudor_parade,
    529712424: farncombe_tudor_parade,
    529712422: farncombe_tudor_parade,
    529712420: farncombe_tudor_parade,
    529712421: farncombe_tudor_parade,
    1016957300: farncombe_post_office,
    1016957304: wakelings_butchers,
}
