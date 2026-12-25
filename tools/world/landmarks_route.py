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
SLATE_COL = (.54, .56, .60)
TILE_DARK = (.68, .44, .34)
TILE_WARM = (.82, .56, .42)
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


def _sash(f, u0, u1, v0, v1, trim=WHITE, sill_col=ASHLAR, lintel_col=None, panes=(2, 2), arched=False, extra=0.0):
    """Recessed multi-pane window with projecting sill, optional lintel/arch, and crisp glazing bars."""
    w, h = u1 - u0, v1 - v0
    if w < .30 or h < .40:
        return
    f.box("plain", u0 - .05, u1 + .05, v0 - .08, v0 + .01, 0.0, .09, sill_col, "flrtb")
    if lintel_col is not None and not arched:
        f.box("plain", u0 - .06, u1 + .06, v1 - .01, v1 + .16, 0.0, .07, lintel_col, "flrtb")
    if arched:
        r = w * .5
        spring = v1 - min(r * .55, h * .28)
        cx = (u0 + u1) * .5
        arch = [(cx + r * np.cos(t), spring + (v1 - spring) * np.sin(t)) for t in np.linspace(0, np.pi, 9)]
        out_r = r + .12
        out_arch = [(cx + out_r * np.cos(t), spring + (v1 - spring + .12) * np.sin(t)) for t in np.linspace(0, np.pi, 9)]
        f.polygon("plain", [(u0 - .10, v0), (u1 + .10, v0), *out_arch], .025, lintel_col or ASHLAR)
        f.polygon("plain", [(u0, v0), (u1, v0), *arch], .042, trim)
        in_r = max(r - .055, .1)
        in_arch = [(cx + in_r * np.cos(t), spring + max(v1 - spring - .05, .05) * np.sin(t)) for t in np.linspace(0, np.pi, 9)]
        f.polygon("plain", [(u0 + .055, v0 + .05), (u1 - .055, v0 + .05), *in_arch], .048, (.08, .085, .095))
        f.polygon("glass", [(u0 + .055, v0 + .05), (u1 - .055, v0 + .05), *in_arch], .055, (.92, .94, .96), extra=extra)
        cols, rows = panes
        for ci in range(1, cols):
            mu = u0 + w * ci / cols
            frac = min(abs(mu - cx) / max(in_r, 1e-4), 1.0)
            top_v = spring + max(v1 - spring - .05, .05) * np.sqrt(max(0.0, 1.0 - frac * frac))
            f.rect("plain", mu - .016, mu + .016, v0 + .05, top_v, .064, trim)
        for ri in range(1, rows):
            mv = v0 + (spring - v0) * ri / rows
            f.rect("plain", u0 + .05, u1 - .05, mv - .016, mv + .016, .064, trim)
        f.rect("plain", u0 + .05, u1 - .05, spring - .018, spring + .018, .064, trim)
    else:
        f.box("plain", u0, u1, v0, v1, 0.0, .055, trim, "flrt")
        f.rect("glass", u0 + .055, u1 - .055, v0 + .055, v1 - .055, .058, (.94, .96, .98), [(0, 0), (1, 0), (1, 1), (0, 1)], extra)
        cols, rows = panes
        for ci in range(1, cols):
            mu = u0 + w * ci / cols
            f.rect("plain", mu - .016, mu + .016, v0 + .05, v1 - .05, .064, trim)
        for ri in range(1, rows):
            mv = v0 + h * ri / rows
            bar = .024 if (rows == 2 and ri == 1) else .015
            f.rect("plain", u0 + .05, u1 - .05, mv - bar, mv + bar, .064, trim)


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
    proj = w + .32
    f.box("metal", u - .025, u + .025, v + h * .5 + .06, v + h * .5 + .11, 0.0, proj, BLACK, "flrtb")
    f.quad("metal", [(u, v + h * .5 - .28, .02), (u, v + h * .5 + .06, .34), (u, v + h * .5 + .06, .28), (u, v + h * .5 - .34, .02)], BLACK)
    cw = proj - w * .5 - .08
    # Board hangs parallel to (w, v) so it's readable from both directions along the street.
    f.box("paint", u - .04, u + .04, v - h * .5, v + h * .5, cw - w * .5, cw + w * .5, trim_col, "flrtb")
    f.box("paint", u - .048, u + .048, v - h * .44, v + h * .44, cw - w * .44, cw + w * .44, board_col, "lr")
    if sign_key:
        entry = sign_atlas.get_building_sign(sign_key)
        if entry:
            # Draw text on both faces of the hanging sign.
            for sign_side in (1, -1):
                sf = f.shifted(u=u + .054 * sign_side, v=0.0, w=cw).turned(sign_side)
                facade._draw_sign_quad(sf, entry, 0.0, v, 0.0, w * .84, h * .34, sign_col)


def _eaves_trim(f, w, eaves_v, trim=WHITE, gutter=True):
    f.box("plain", -.04, w + .04, eaves_v - .14, eaves_v + .02, 0.0, .18, trim, "flrtb")
    if gutter:
        f.box("metal", -.04, w + .04, eaves_v - .10, eaves_v - .02, .18, .26, BLACK, "ftb")


def farncombe_station(batch, b, ground, height=None):
    """Farncombe Railway Station (LSWR Victorian red brick, cream stone quoins & bands, twin cross-gables, chimneys, platform canopy)."""
    poly, pts = _ccw_pts(b)
    # Main Station Road edge: v0 -> v1 (40.3 m, out=142 deg NW); platform edge: v5 -> v6 (44.1 m, out=-38 deg SE).
    v0, v1 = pts[0], pts[1]
    u_dir = (v1 - v0) / np.linalg.norm(v1 - v0)
    axis = u_dir
    across = np.array([-axis[1], axis[0]])
    eaves_h, rise = 3.85, 2.95
    eaves_z = ground + eaves_h
    z_fn = _poly_roof_ridge(batch, poly, eaves_z, rise, axis, "slate", SLATE_COL, hip=False)

    # Three tall Victorian brick chimney stacks along the ridge.
    c = np.array(poly.centroid.coords[0])
    for frac in (-13.0, -1.5, 11.5):
        _chimney(batch, c + axis * frac, axis, eaves_z + rise, "brick_red", RED_BRICK, w=1.05, d=.56, h=1.85, pots=3)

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
        if dp * dq < 0:
            tops.insert(1, (w * dp / (dp - dq), eaves_h + rise))
        f.polygon("brick_red", [(0.0, -.8), (w, -.8), *tops[::-1]], 0.0, RED_BRICK)
        # Signature LSWR horizontal cream stone string courses and corner quoins.
        f.box("ashlar", 0.0, w, .75, .96, 0.0, .05, ASHLAR, "ftb")
        f.box("ashlar", 0.0, w, 2.72, 2.96, 0.0, .05, ASHLAR, "ftb")
        for vq in np.arange(.2, min(zp, zq) - .2, .56):
            ql = .42 if int(vq / .56) % 2 == 0 else .26
            f.box("ashlar", 0.0, ql, vq, min(vq + .44, eaves_h), 0.0, .045, ASHLAR, "frtb")
            f.box("ashlar", w - ql, w, vq, min(vq + .44, eaves_h), 0.0, .045, ASHLAR, "fltb")

        if i == 0:
            # Station Road forecourt facade (40.3 m): twin projecting steep cross-gables + arched windows & navy doors.
            _eaves_trim(f, w, eaves_h, WHITE)
            for gu in (12.0, 27.5):
                gw, gr = 6.2, 3.15
                f.polygon("brick_red", [(gu - gw * .5, eaves_h - .1), (gu + gw * .5, eaves_h - .1), (gu, eaves_h + gr)], .18, RED_BRICK)
                f.box("brick_red", gu - gw * .5, gu + gw * .5, -.8, eaves_h, 0.0, .18, RED_BRICK, "flr")
                # Steep cross-gable slate roof wings & crisp white bargeboards.
                f.quad("slate", [(gu - gw * .5 - .22, eaves_h - .18, .35), (gu, eaves_h + gr + .08, .35),
                                 (gu, eaves_h + gr + .08, -3.6), (gu - gw * .5 - .22, eaves_h - .18, -3.6)], SLATE_COL)
                f.quad("slate", [(gu, eaves_h + gr + .08, .35), (gu + gw * .5 + .22, eaves_h - .18, .35),
                                 (gu + gw * .5 + .22, eaves_h - .18, -3.6), (gu, eaves_h + gr + .08, -3.6)], SLATE_COL)
                for a0, a1 in (((gu - gw * .5 - .16, eaves_h - .15), (gu, eaves_h + gr + .06)),
                               ((gu, eaves_h + gr + .06), (gu + gw * .5 + .16, eaves_h - .15))):
                    f.quad("plain", [(a0[0], a0[1] - .20, .37), (a1[0], a1[1] - .20, .37), (a1[0], a1[1] + .02, .37), (a0[0], a0[1] + .02, .37)], WHITE)
                # Gable circular/arched decorative stone vent.
                _sash(f.shifted(0, 0, .18), gu - .48, gu + .48, eaves_h + .75, eaves_h + 1.85, WHITE, ASHLAR, ASHLAR, (2, 2), arched=True)
            # Rhythmic segmentally arched Victorian windows & navy arched ticket-hall doors.
            n_bays = 10
            for bi in range(n_bays):
                cu = 2.4 + (w - 4.8) * (bi + .5) / n_bays
                w_off = .18 if (abs(cu - 12.0) < 3.0 or abs(cu - 27.5) < 3.0) else 0.0
                fg = f.shifted(0, 0, w_off)
                if bi in (3, 6):
                    # Arched navy station door with glazed fanlight + stone arch.
                    fg.box("ashlar", cu - .72, cu + .72, 0.0, 2.65, 0.0, .06, ASHLAR, "flrt")
                    fg.rect("paint", cu - .56, cu + .56, .04, 2.05, .065, NAVY)
                    fg.rect("glass", cu - .52, cu + .52, 2.10, 2.52, .065, (.92, .95, .98), [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)
                else:
                    _sash(fg, cu - .68, cu + .68, .96, 2.60, WHITE, ASHLAR, ASHLAR, (3, 3), arched=True)
            # South Western Railway / station entrance nameplate above main doors.
            f.box("paint", 17.5, 22.8, 3.05, 3.62, 0.0, .09, NAVY, "flrtb")
            f.box("paint", 17.5, 22.8, 3.05, 3.14, 0.0, .10, (.72, .22, .04), "f")
            _draw_sign(f, "landmark:farncombe_stn", 20.15, 3.36, .10, 4.8, .36, WHITE)
        elif i == 5:
            # Platform side (44.1 m): glazed Victorian iron canopy with crisp white valance + platform doors/windows.
            _eaves_trim(f, w, eaves_h, WHITE)
            c0, c1 = 2.0, w - 2.0
            f.quad("glass", [(c0, 3.05, 2.95), (c1, 3.05, 2.95), (c1, 3.72, 0.0), (c0, 3.72, 0.0)], (.86, .90, .94), [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)
            # White serrated valance fascia + dark-iron columns along platform edge.
            f.box("plain", c0, c1, 2.75, 3.08, 2.90, 2.98, WHITE, "flrtb")
            for pu in np.linspace(c0 + 1.2, c1 - 1.2, 8):
                f.box("metal", pu - .06, pu + .06, 0.0, 2.95, 2.62, 2.74, CHARCOAL, "flr")
                f.box("metal", pu - .04, pu + .04, 2.95, 3.12, 0.0, 2.85, CHARCOAL, "lr")
            for bi in range(10):
                cu = 3.0 + (w - 6.0) * (bi + .5) / 10
                if bi in (3, 6):
                    f.box("ashlar", cu - .68, cu + .68, 0.0, 2.55, 0.0, .05, ASHLAR, "flrt")
                    f.rect("paint", cu - .54, cu + .54, .04, 2.45, .055, NAVY)
                else:
                    _sash(f, cu - .64, cu + .64, .96, 2.55, WHITE, ASHLAR, ASHLAR, (3, 3), arched=True)
            f.box("paint", w * .5 - 1.8, w * .5 + 1.8, 2.78, 3.18, 2.96, 3.04, (.72, .22, .04), "flrtb")
            _draw_sign(f, "landmark:farncombe_stn", w * .5, 2.98, 3.05, 3.2, .26, WHITE)
        elif w > 4.5:
            _sash(f, w * .5 - .65, w * .5 + .65, .96, 2.55, WHITE, ASHLAR, ASHLAR, (3, 3), arched=True)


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
            _draw_sign(f, "landmark:farncombe_stn", w * .5, brick_h + .02, .088, 2.8, .36, WHITE)
            # Iconic white timber picket fence along the base facing the crossing.
            f.box("plain", 0.0, w, .25, .32, .38, .44, WHITE, "flrtb")
            f.box("plain", 0.0, w, .78, .85, .38, .44, WHITE, "flrtb")
            for pu in np.arange(.12, w - .08, .22):
                f.box("plain", pu - .04, pu + .04, 0.0, 1.05, .40, .44, WHITE, "flrt")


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
                f.rect("inside", u0, u1, .50, 2.72, .015, (.12, .12, .11))
                f.rect("shopglass", u0, u1, .50, 2.72, .03)
                f.box("plain", u0 - .05, u0 + .05, .50, 2.75, 0.0, .06, CHARCOAL, "flr")
                f.box("plain", u1 - .05, u1 + .05, .50, 2.75, 0.0, .06, CHARCOAL, "flr")
                f.box("plain", u0, u1, 1.65, 1.72, .032, .055, CHARCOAL, "ftb")
                cu = (u0 + u1) * .5
                _sash(f, cu - .66, cu + .66, 3.95, 5.45, WHITE, WHITE, None, (2, 2), extra=.25)
            _draw_sign(f, "landmark:crossing_shop", w * .5, 3.05, .098, 5.5, .36, WHITE)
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
    split_h, eaves_h, rise = 3.10, 5.85, 3.75
    _poly_roof_ridge(batch, poly, base + eaves_h, rise, axis, "tiles", (.54, .34, .25), hip=True)
    c = np.array(poly.centroid.coords[0])
    for off in (-5.6, 5.6):
        _chimney(batch, c + axis * off, axis, base + eaves_h + rise, "brick_old", RED_BRICK, w=1.15, d=.58, h=1.65, pots=2)

    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        w = float(np.linalg.norm(q - p))
        if w < .2:
            continue
        f = Frame(batch, p, q - p, base)
        # Cream rusticated render ground floor + deep weathered brown-terracotta Surrey clay tile-hung upper floor.
        f.rect("render", 0.0, w, -1.6, split_h, 0.0, (.95, .92, .83))
        for rv in (.75, 1.50, 2.25):
            f.rect("plain", 0.0, w, rv - .015, rv + .015, .012, (.82, .79, .70))
        f.rect("tiles", 0.0, w, split_h, eaves_h, 0.0, (.46, .25, .18))
        f.box("plain", 0.0, w, split_h - .08, split_h + .06, 0.0, .06, CREAM, "ftb")
        _eaves_trim(f, w, eaves_h, WHITE, gutter=True)

        if i == 7:
            # Main south facade facing Bridge Road roundabout (17.7 m): 4 rhythmic bays, central Majestic green fascia & doors.
            for bi in range(4):
                cu = w * (bi + .5) / 4.0
                _sash(f, cu - .68, cu + .68, 3.65, 5.05, WHITE, WHITE, None, (3, 2), extra=.15)
                if bi in (0, 3):
                    _sash(f, cu - 1.15, cu + 1.15, .65, 2.48, FOREST_GREEN, CREAM, None, (4, 2), arched=True, extra=0.0)
                else:
                    _sash(f, cu - .78, cu + .78, .65, 2.42, FOREST_GREEN, CREAM, None, (3, 2), arched=True, extra=0.0)
            # Central dark-green Majestic fascia + recessed entrance doors + hanging pub-style bracket sign.
            f.box("paint", w * .5 - 2.6, w * .5 + 2.6, 2.70, 3.45, 0.0, .10, FOREST_GREEN, "flrtb")
            _draw_sign(f, "landmark:majestic", w * .5, 3.08, .11, 4.6, .48, CREAM)
            f.box("paint", w * .5 - .95, w * .5 + .95, 0.0, 2.48, 0.0, .05, FOREST_GREEN, "flrt")
            f.rect("shopglass", w * .5 - .82, w * .5 + .82, .12, 2.36, .06)
            _hanging_pub_sign(f, w * .72, 4.55, .72, .88, FOREST_GREEN, GOLD, "landmark:majestic", CREAM)
        elif i == 0:
            # East flank facing Meadrow (11.7 m): 3 bays matching the front.
            for bi in range(3):
                cu = w * (bi + .5) / 3.0
                _sash(f, cu - .66, cu + .66, 3.65, 5.05, WHITE, WHITE, None, (3, 2), extra=.25)
                _sash(f, cu - .82, cu + .82, .65, 2.40, FOREST_GREEN, CREAM, None, (3, 2), arched=True, extra=0.0)
        elif w >= 7.0:
            for bi in range(2):
                cu = w * (bi + .5) / 2.0
                _sash(f, cu - .62, cu + .62, 3.65, 5.00, WHITE, WHITE, None, (2, 2), extra=.35)


def richmond_arms(batch, b, ground, height=None):
    """The Richmond Arms (149 High St / Flambard Way): white 3-bay Georgian front with dormer & burgundy door + red-brick left wing."""
    poly, pts = _ccw_pts(b)
    # Edge 0 (5.1 m, WSW) is the stepped-forward red-brick left wing; edge 2 (8.4 m, WSW) is the 3-bay white Georgian main front!
    _, z_hi = _edge_ground(height, pts[0], pts[3], ground)
    base = max(ground, z_hi - .30)
    d = pts[3] - pts[2]
    axis = d / np.linalg.norm(d)
    eaves_h, rise = 6.25, 4.95
    z_fn = _poly_roof_ridge(batch, poly, base + eaves_h, rise, axis, "tiles", TILE_WARM, hip=False)
    # Tall brick chimney stack rooted cleanly into the roof ridge at the junction between the red-brick wing and white front.
    junc = pts[1] + np.array([2.2, -.4])
    _chimney(batch, junc, axis, base + eaves_h + rise - 2.2, "brick_red", RED_BRICK, w=1.25, d=.62, h=4.25, pots=3)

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
        is_gable = (dp * dq < 0 and i not in (0, 2))
        if is_gable:
            tops.insert(1, (w * dp / (dp - dq), eaves_h + rise))

        if i == 0:
            # Stepped-forward unpainted warm red-brick north wing (5.1 m).
            f.polygon("brick_red", [(0.0, -1.8), (w, -1.8), *tops[::-1]], 0.0, RED_BRICK)
            _eaves_trim(f, w, min(zp, zq), WHITE)
            # Large wide multi-pane first-floor window & smaller ground window (matching Geograph 6464041).
            _sash(f, w * .5 - 1.15, w * .5 + 1.15, 3.65, 5.25, WHITE, ASHLAR, ASHLAR, (4, 3), extra=.15)
            _sash(f, w * .5 - .80, w * .5 + .80, .85, 2.35, WHITE, ASHLAR, ASHLAR, (3, 2), extra=.05)
        else:
            # Crisp white-painted Georgian main pub with charcoal/black plinth.
            f.polygon("render", [(0.0, -1.8), (w, -1.8), *tops[::-1]], 0.0, (.97, .97, .95))
            f.box("paint", 0.0, w, -1.8, .55, 0.0, .035, CHARCOAL, "ft")
            if not is_gable and abs(zp - zq) < .35:
                _eaves_trim(f, w, (zp + zq) * .5, WHITE)

            if i == 2:
                # 3-bay white Georgian front facing Flambard Way (8.4 m): burgundy door, burgundy fascia, 3x2 sash grid + roof dormer!
                top_e = (zp + zq) * .5
                for bi in range(3):
                    cu = w * (bi + .5) / 3.0
                    _sash(f, cu - .56, cu + .56, 3.85, 5.25, WHITE, WHITE, None, (2, 2), extra=.15)
                    if bi == 1:
                        # Central bright burgundy/crimson panelled door + white classical doorcase + burgundy fascia board.
                        f.box("plain", cu - .72, cu + .72, 0.0, 2.38, 0.0, .10, WHITE, "flrt")
                        f.rect("paint", cu - .54, cu + .54, .05, 2.24, .105, BURGUNDY)
                        f.box("paint", cu - 1.85, cu + 1.85, 2.52, 3.06, 0.0, .09, BURGUNDY, "flrtb")
                        f.box("paint", cu - 1.88, cu + 1.88, 3.06, 3.12, 0.0, .11, GOLD, "ftb")
                        _draw_sign(f, "landmark:richmond_arms", cu, 2.79, .10, 3.4, .32, CREAM)
                    else:
                        _sash(f, cu - .58, cu + .58, .92, 2.36, WHITE, WHITE, None, (2, 2), extra=.05)
                # Signature single pitched-roof attic dormer seated cleanly into the tiled roof slope!
                du, dw, dh = w * .5, 1.35, 1.25
                df = f.shifted(u=du - dw * .5, v=top_e + .30, w=-1.15)
                df.rect("render", 0.0, dw, -.35, dh, 0.0, (.97, .97, .95))
                _sash(df, .20, dw - .20, .15, dh - .15, WHITE, WHITE, None, (2, 2), extra=.2)
                df.polygon("render", [(0.0, dh), (dw, dh), (dw * .5, dh + .52)], 0.0, (.97, .97, .95))
                df.quad("tiles", [(-.10, dh - .04, .14), (dw * .5, dh + .56, .14), (dw * .5, dh + .56, -2.6), (-.10, dh - .04, -2.6)], TILE_WARM)
                df.quad("tiles", [(dw + .10, dh - .04, .14), (dw * .5, dh + .56, .14), (dw * .5, dh + .56, -2.6), (dw + .10, dh - .04, -2.6)][::-1], TILE_WARM)
                df.quad("render", [(0.0, -.35, 0.0), (0.0, dh, -2.2), (0.0, dh, 0.0), (0.0, -.35, 0.0)], (.92, .92, .90))
                df.quad("render", [(dw, -.35, 0.0), (dw, dh, 0.0), (dw, dh, -2.2), (dw, -.35, 0.0)], (.92, .92, .90))
            elif i == 9:
                # High Street north return (10.0 m): white wall with 3 rhythmic pub windows + hanging pub sign near corner!
                for bu in (w * .22, w * .52, w * .80):
                    _sash(f, bu - .68, bu + .68, 3.75, 5.15, WHITE, WHITE, None, (3, 2), extra=.2)
                _sash(f, w * .22 - .68, w * .22 + .68, .90, 2.35, WHITE, WHITE, None, (3, 2), extra=0.0)
                _sash(f, w * .75 - .85, w * .75 + .85, .90, 2.35, WHITE, WHITE, None, (3, 2), extra=0.0)
                _hanging_pub_sign(f, w - .75, 4.35, .74, .92, BURGUNDY, GOLD, "landmark:richmond_arms", CREAM)
            elif w >= 5.0:
                _sash(f, w * .5 - .60, w * .5 + .60, 3.75, 5.10, WHITE, WHITE, None, (2, 2), extra=.3)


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
            _draw_sign(f, "landmark:fox_finch", cx, 2.80, .17, 2.6, .30, NAVY)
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
            _draw_sign(f, "landmark:cricketers", w * .5, 3.04, .098, 7.6, .46, BLACK)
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
        # Diagonal braces from centre post out to rafters.
        for side in (-1, 1):
            a0 = (up, v1 + .25)
            a1 = (up + side * w * .24, mid_g + .15)
            f.quad("wood", [(a0[0], a0[1] - .06, .048), (a1[0], a1[1] - .06, .048),
                            (a1[0], a1[1] + .06, .048), (a0[0], a0[1] + .06, .048)], DARK_TIMBER)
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
                _draw_sign(f, cfg["sign"], w * .5, shop_h - .26, .11, min(w - .8, 5.2), .36, cfg["text"])
            n_p = max(2, round(w / 2.2))
            for pi in range(n_p):
                u0, u1 = .16 + pi * (w - .32) / n_p, .16 + (pi + 1) * (w - .32) / n_p - .12
                f.rect("inside", u0, u1, .48, shop_h - .60, .015, (.22, .20, .18))
                f.rect("shopglass", u0, u1, .48, shop_h - .60, .03)
                f.box("plain", u0 - .05, u0 + .05, .48, shop_h - .58, 0.0, .06, cfg["stall"], "flr")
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
            # Distinctive green + red fascia band and dark projecting canopy.
            f.box("paint", .15, w - .15, 2.68, 3.35, 0.0, .10, FOREST_GREEN, "flrtb")
            f.box("paint", .15, w - .15, 3.15, 3.35, 0.0, .11, POST_RED, "f")
            _draw_sign(f, "landmark:post_office", w * .5, 2.95, .118, w - .6, .34, WHITE)
            f.quad("paint", [(.2, 2.38, .65), (w - .2, 2.38, .65), (w - .2, 2.70, 0.0), (.2, 2.70, 0.0)], CHARCOAL)
            f.rect("inside", .25, w - .25, .42, 2.65, .015, (.22, .20, .18))
            f.rect("shopglass", .25, w - .25, .42, 2.65, .03)
            f.box("paint", .15, w - .15, 0.0, .42, 0.0, .05, CHARCOAL, "ft")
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
    eaves_h, rise = 5.45, 2.05
    _poly_roof_ridge(batch, poly, ground + eaves_h, rise, axis, "slate", SLATE_COL, hip=True)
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
            _draw_sign(f, "landmark:wakelings", w * .5, 3.02, .13, w - .7, .42, GOLD)
            # Traditional butcher shopfront with white stallriser & recessed door.
            f.box("plain", 0.0, w, -.8, .58, 0.0, .06, WHITE, "ft")
            f.rect("inside", .28, w * .68, .58, 2.62, .015, (.12, .11, .10))
            f.rect("shopglass", .28, w * .68, .58, 2.62, .03)
            f.box("paint", w * .72, w - .28, .04, 2.55, 0.0, .05, FOREST_GREEN, "flrt")
            f.rect("shopglass", w * .75, w - .34, .95, 2.35, .055)
            # Upper white multi-pane casement windows.
            _sash(f, w * .5 - 1.15, w * .5 + 1.15, 3.90, 4.95, WHITE, WHITE, None, (4, 2), extra=.15)
        elif i == 4:
            # Warm weathered red-brick east flank wall with projecting chimney breast & painted Wakeling sign panel!
            f.rect("brick_old", 0.0, w, -.8, eaves_h, 0.0, (.88, .66, .56))
            _eaves_trim(f, w, eaves_h, WHITE)
            f.box("brick_old", w * .5 - .65, w * .5 + .65, -.8, eaves_h + .3, 0.0, .38, (.84, .62, .52), "flr")
            f.box("paint", .35, w * .5 - .78, 1.55, 2.75, 0.0, .05, FOREST_GREEN, "flrtb")
            _draw_sign(f, "landmark:wakelings", (.35 + w * .5 - .78) * .5, 2.15, .058, w * .5 - 1.3, .36, GOLD)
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
