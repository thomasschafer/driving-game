"""Photo-matched landmarks across the rest of Godalming and Farncombe."""
import random

import mapbox_earcut as earcut
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from kit import Frame, polygons
from landmarks import (
    ASHLAR_TRIM,
    DARK_GLASS,
    GOLD_VANE,
    _buttress,
    _decorated_white_bargeboard,
    _glass_polygon,
    _gothic_window,
    _octagonal_prism,
    _outward_quad,
    _outward_tri,
)
from landmarks_route import (
    ASHLAR,
    BLACK,
    BURGUNDY,
    CHARCOAL,
    CREAM,
    DARK_TIMBER,
    FOREST_GREEN,
    GOLD,
    NAVY,
    RED_BRICK,
    SLATE_DARK,
    TILE_BROWN,
    WHITE,
    _ccw_pts,
    _chimney,
    _draw_sign,
    _edge_ground,
    _eaves_trim,
    _hanging_pub_sign,
    _poly_roof_ridge,
    _rect_gable_building,
    _sash,
    _solid_box,
)
from plants import shrub

# Honey-brown Bargate stone tuned to local Godalming photos.
BARGATE_WARM = (1.03, .90, .67)
BARGATE_SHADE = (.92, .80, .60)
STATION_ROOF = (.26, .20, .20)
STATION_RED = (.62, .05, .05)
CLOISTER_TILE = (.42, .24, .19)
CLOISTER_BRICK = (.72, .50, .40)
WEATHERED_OAK = (.22, .18, .14)
SHINGLE_GREY = (.62, .58, .50)
BUSBRIDGE_TILE = (.28, .22, .19)
BANDSTAND_LEAD = (.21, .23, .26)
CHARTERHOUSE_CRIMSON = (.44, .04, .05)

AREA_SIGNS = {
    "landmark:godalming_stn": ("Godalming", 4),
    "landmark:charterhouse_arms": ("THE CHARTERHOUSE", 1),
    "landmark:the_star": ("THE STAR", 1),
    "landmark:rose_crown": ("THE ROSE & CROWN", 1),
    "landmark:inn_lake": ("Inn on\nthe Lake", 1),
    "landmark:three_lions": ("THE THREE\nLIONS", 1),
    "landmark:white_hart": ("THE WHITE HART", 1),
    "landmark:farncombe_boats": ("Farncombe\nBoat House", 1),
    "landmark:godalming_college": ("GODALMING COLLEGE", 4),
    "landmark:broadwater_school": ("BROADWATER SCHOOL", 4),
}


def _quoins(f, w, v0, v1, step=.50, col=ASHLAR_TRIM):
    """Alternating pale-ashlar corner quoins on both ends of a Bargate-stone wall."""
    v = v0
    row = 0
    while v < v1 - .15:
        ql = .44 if row % 2 == 0 else .26
        top = min(v + step * .78, v1)
        f.box("ashlar", 0.0, ql, v, top, 0.0, .048, col, "frtb")
        f.box("ashlar", w - ql, w, v, top, 0.0, .048, col, "fltb")
        v += step
        row += 1


def _stone_chimney(batch, pos_xy, ax, z_ridge, h=1.85, w=1.10, d=.62, pots=2):
    """Bargate-stone Victorian chimney stack with red-brick corbelled top and terracotta pots."""
    f = Frame(batch, np.asarray(pos_xy, float) - ax * (w * .5), ax, z_ridge - .8)
    top = h + .8
    brick_h = .48
    _solid_box(f, "stone", 0.0, w, 0.0, top - brick_h, -d * .5, d * .5, BARGATE_WARM)
    _solid_box(f, "brick_red", -.06, w + .06, top - brick_h, top, -d * .5 - .06, d * .5 + .06, RED_BRICK)
    for i in range(pots):
        pu = w * (i + .5) / pots
        _solid_box(f, "clay", pu - .09, pu + .09, top, top + .46, -.09, .09, (1.02, .76, .62))


def _scalloped_valance(f, u0, u1, v_bot, v_top, w_pos, col=CREAM):
    """Victorian scalloped/serrated station canopy valance board facing outwards."""
    _solid_box(f, "plain", u0, u1, v_bot + .10, v_top, w_pos - .03, w_pos + .03, col)
    n_teeth = max(6, int((u1 - u0) / .38))
    step = (u1 - u0) / n_teeth
    for i in range(n_teeth):
        tu = u0 + (i + .5) * step
        f.box("plain", tu - step * .32, tu + step * .32, v_bot, v_bot + .11, w_pos - .025, w_pos + .025, col, "f")


# ---------------------------------------------------------------------------
# 2. Godalming Railway Station (385030710) and platform canopies
# ---------------------------------------------------------------------------

def godalming_station(batch, b, ground, height=None):
    """Godalming Railway Station (1859, Bargate stone): tall 2.5-storey central gabled stationmaster's house with scalloped white bargeboards & red porch, flanking stone wings, booking-hall canopy and tall stone chimneys."""
    poly, pts = _ccw_pts(b)
    # Local right-handed frame: origin = SE corner on Station Approach (pts[0]), ax = NNE along Station Approach, back = WNW into station & platform.
    origin = pts[0]
    p_plat_sw = pts[20]
    p_plat_ne = pts[16]
    ax = (p_plat_ne - p_plat_sw) / np.linalg.norm(p_plat_ne - p_plat_sw)
    back = np.array([-ax[1], ax[0]])
    pt = lambda s, t: origin + s * ax + t * back
    _, z_hi = _edge_ground(height, pts[4], pts[13], ground)
    base = max(ground, z_hi - .18)

    # 1. SW low painted-render & Bargate-stone annex/shed (s = 0.0..4.5 m, t = 0.0..6.4 m) with navy doors (Photo 1 & 3).
    f_sw = _rect_gable_building(batch, origin, ax, back, base, 0.0, 4.5, 0.0, 6.4,
                                3.15, 4.75, "render", (.78, .77, .72), "lead", (.52, .54, .56),
                                ridge_along="s", gable_coping=None, hip=True)
    for tag, du in (("front", 2.25), ("back", 2.25)):
        f_sw[tag].box("paint", du - .72, du + .72, 0.0, 2.35, 0.0, .05, NAVY, "flrt")
        _sash(f_sw[tag], du - 1.75, du - .95, 1.05, 2.25, WHITE, ASHLAR, None, (1, 2), extra=0.0)
        _sash(f_sw[tag], du + .95, du + 1.75, 1.05, 2.25, WHITE, ASHLAR, None, (1, 2), extra=0.0)
    _stone_chimney(batch, pt(4.2, 3.2), ax, base + 4.75, h=1.85, w=.95, d=.56, pots=2)

    # 2. SW projecting single-storey Bargate-stone wing (s = 4.5..9.6 m, t = -2.25..6.4 m, eaves 3.35 m, hip/ridge 5.05 m).
    f_w1 = _rect_gable_building(batch, origin, ax, back, base, 4.5, 9.6, -2.25, 6.4,
                                3.35, 5.15, "stone", BARGATE_WARM, "slate", STATION_ROOF,
                                ridge_along="t", gable_coping=None, hip=True)
    _quoins(f_w1["front"], 5.1, .1, 3.35)
    _sash(f_w1["front"], .85, 2.25, .95, 2.45, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (3, 3), extra=.05)
    f_w1["front"].box("ashlar", 2.95, 4.15, 0.0, 2.55, 0.0, .06, ASHLAR_TRIM, "flrt")
    f_w1["front"].rect("brick_old", 3.12, 3.98, 0.0, 2.42, .065, (.92, .80, .58))
    # Bright red platform door on the back of this wing (exact detail in Photo 1!).
    f_w1["back"].box("ashlar", 1.85, 3.15, 0.0, 2.45, 0.0, .06, ASHLAR_TRIM, "flrt")
    f_w1["back"].rect("paint", 2.02, 2.98, .04, 2.34, .072, STATION_RED)

    # 3. Stepped 1.5-storey Bargate-stone lean-to wing sloping up cleanly into the Stationmaster's House (matches Photo 3!).
    mw = 6.9
    m_lo, m_hi = 3.85, 6.25
    # Front wall (s = 9.6..16.5, t = -1.25) stepping from m_lo at s=9.6 up to m_hi at s=16.5.
    mf = Frame(batch, pt(9.6, -1.25), ax, base)
    mf.polygon("stone", [(0.0, -1.0), (mw, -1.0), (mw, m_hi), (0.0, m_lo)], 0.0, BARGATE_WARM)
    _quoins(mf, mw, .1, m_lo)
    # Scalloped white lean-to eaves bargeboard running up the raking slope (Photo 3 signature detail!).
    mf.quad("plain", [(-.15, m_lo - .26, .34), (mw + .10, m_hi - .26, .34), (mw + .10, m_hi + .06, .34), (-.15, m_lo + .06, .34)], WHITE)
    mf.quad("plain", [(-.15, m_lo - .26, 0.0), (mw + .10, m_hi - .26, 0.0), (mw + .10, m_hi - .26, .34), (-.15, m_lo - .26, .34)], (.82, .81, .78))
    _sash(mf, 3.6, 4.9, 2.55, 4.15, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (2, 2), extra=.10)
    _sash(mf, 3.8, 4.7, .95, 1.85, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (1, 1), extra=.05)
    # Platform-side wall & lean-to roof slope.
    mb = Frame(batch, pt(16.5, 6.4), -ax, base)
    mb.polygon("stone", [(0.0, -1.0), (mw, -1.0), (mw, m_lo), (0.0, m_hi)], 0.0, BARGATE_WARM)
    _sash(mb, 2.2, 3.8, 2.75, 4.25, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (2, 2), extra=.10)
    ml = Frame(batch, pt(9.6, 6.4), -back, base)
    ml.rect("stone", 0.0, 7.65, -1.0, m_lo, 0.0, BARGATE_WARM)
    _outward_quad(batch, "slate", [[*pt(9.45, -1.55), base + m_lo], [*pt(16.6, -1.55), base + m_hi],
                                   [*pt(16.6, 6.6), base + m_hi], [*pt(9.45, 6.6), base + m_lo]],
                  np.array([*-ax * .4, .9]), STATION_ROOF)
    _stone_chimney(batch, pt(11.4, 5.2), ax, base + 6.4, h=1.85, w=1.02, d=.58, pots=2)

    # 4. HERO 2.5-storey Central Gabled Stationmaster's House (s = 16.5..22.6 m, t = -2.85..6.4 m, eaves 5.65 m, steep ridge 10.95 m!).
    hw = 6.1
    f_hero = _rect_gable_building(batch, origin, ax, back, base, 16.5, 22.6, -2.85, 6.4,
                                  5.65, 10.95, "stone", BARGATE_WARM, "slate", STATION_ROOF,
                                  ridge_along="t", gable_coping=None, hip=False)
    for tag in ("front", "back"):
        gf = f_hero[tag]
        _decorated_white_bargeboard(gf, hw, 5.65, 10.95, ov_w=.42)
        _quoins(gf, hw, .1, 5.65)
        gf.box("ashlar", -.05, hw + .05, 3.35, 3.62, 0.0, .09, ASHLAR_TRIM, "flrtb")
        # 2nd-floor gable sash, 1st-floor wide 3-light mullioned casement, ground-floor 3-light window!
        _sash(gf, hw * .5 - .68, hw * .5 + .68, 6.75, 8.55, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (2, 2), extra=.15)
        _sash(gf, hw * .5 - 1.18, hw * .5 + 1.18, 3.95, 5.75, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (3, 3), extra=.10)
        if tag == "front":
            # Iconic projecting gabled timber porch with BRIGHT RED DOOR, dark-timber frame & side glazed windows (Photo 3!).
            pu, pw_p, pd_p = 2.45, 2.15, 1.38
            gf.box("stone", pu - pw_p * .5, pu + pw_p * .5, -.6, .68, 0.0, pd_p, BARGATE_WARM, "flr")
            gf.box("wood", pu - pw_p * .5, pu + pw_p * .5, .68, 2.28, 0.0, pd_p, DARK_TIMBER, "flr")
            # Glazed side windows in the timber porch.
            gf.quad("glass", [(pu - pw_p * .5 - .02, .85, .20), (pu - pw_p * .5 - .02, .85, pd_p - .18),
                              (pu - pw_p * .5 - .02, 2.08, pd_p - .18), (pu - pw_p * .5 - .02, 2.08, .20)], DARK_GLASS, [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)
            gf.quad("glass", [(pu + pw_p * .5 + .02, .85, pd_p - .18), (pu + pw_p * .5 + .02, .85, .20),
                              (pu + pw_p * .5 + .02, 2.08, .20), (pu + pw_p * .5 + .02, 2.08, pd_p - .18)], DARK_GLASS, [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)
            # Red arched door + dark timber outer frame & scalloped red gable board!
            gf.box("wood", pu - .66, pu + .66, 0.0, 2.26, pd_p, pd_p + .05, DARK_TIMBER, "flrt")
            gf.rect("paint", pu - .54, pu + .54, .04, 2.14, pd_p + .062, STATION_RED)
            gf.rect("glass", pu - .36, pu + .36, 1.15, 1.98, pd_p + .072, DARK_GLASS, [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)
            gf.polygon("paint", [(pu - pw_p * .5, 2.25), (pu + pw_p * .5, 2.25), (pu, 3.35)], pd_p + .01, STATION_RED)
            gf.quad("slate", [(pu - pw_p * .5 - .16, 2.20, pd_p + .16), (pu, 3.40, pd_p + .16), (pu, 3.40, -.05), (pu - pw_p * .5 - .16, 2.20, -.05)], STATION_ROOF)
            gf.quad("slate", [(pu, 3.40, pd_p + .16), (pu + pw_p * .5 + .16, 2.20, pd_p + .16), (pu + pw_p * .5 + .16, 2.20, -.05), (pu, 3.40, -.05)], STATION_ROOF)
            _sash(gf, 3.75, 5.45, .85, 2.55, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (3, 2), extra=.05)
        else:
            _sash(gf, hw * .5 - 1.15, hw * .5 + 1.15, .95, 2.65, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (3, 2), extra=0.0)
    _stone_chimney(batch, pt(19.55, 1.8), ax, base + 10.95, h=2.15, w=1.22, d=.68, pots=3)

    # 5. NE Booking Hall & Ticket Office (s = 22.6..30.0 m, t = -0.45..6.4 m, eaves 3.75 m, ridge 7.35 m) + Entrance Canopy!
    bw = 7.4
    f_book = _rect_gable_building(batch, origin, ax, back, base, 22.6, 30.0, -.45, 6.4,
                                  3.75, 7.35, "stone", BARGATE_WARM, "slate", STATION_ROOF,
                                  ridge_along="s", gable_coping=ASHLAR_TRIM, hip=False)
    bf = f_book["front"]
    # Projecting Victorian entrance canopy with scalloped cream valance, brackets & "Godalming" sign (Photo 3!).
    can_d = 2.65
    bf.quad("lead", [(0.0, 3.45, can_d), (bw, 3.45, can_d), (bw, 3.75, 0.0), (0.0, 3.75, 0.0)], (.30, .32, .34))
    _scalloped_valance(bf, -.10, bw + .10, 2.98, 3.48, can_d, CREAM)
    bf.box("paint", bw * .5 - 1.65, bw * .5 + 1.65, 3.08, 3.46, can_d + .02, can_d + .07, NAVY, "flrtb")
    _draw_sign(bf, "landmark:godalming_stn", bw * .5, 3.27, can_d + .085, 2.8, .26, WHITE)
    for cu in (.45, bw * .5, bw - .45):
        _solid_box(bf, "metal", cu - .05, cu + .05, 2.65, 3.45, 0.0, can_d - .05, CHARCOAL)
    # Framed double-glazed Victorian station entrance doors with transom & mullions.
    bf.box("ashlar", bw * .5 - 1.18, bw * .5 + 1.18, 0.0, 2.68, 0.0, .08, ASHLAR_TRIM, "flrt")
    bf.rect("inside", bw * .5 - .96, bw * .5 + .96, .04, 2.54, .085, (.08, .08, .09))
    bf.rect("shopglass", bw * .5 - .96, bw * .5 + .96, .04, 2.54, .105)
    bf.box("paint", bw * .5 - .96, bw * .5 + .96, 2.02, 2.10, .09, .12, CHARCOAL, "ftb")
    bf.box("paint", bw * .5 - .04, bw * .5 + .04, .04, 2.54, .09, .12, CHARCOAL, "flr")
    bf.box("paint", bw * .5 - .96, bw * .5 + .96, .04, .58, .09, .12, NAVY, "ft")
    _sash(bf, .65, 2.15, .95, 2.45, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (3, 2), extra=0.0)
    _sash(bf, bw - 2.15, bw - .65, .95, 2.45, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (3, 2), extra=0.0)
    _stone_chimney(batch, pt(24.8, 3.0), ax, base + 7.35, h=1.85, w=1.08, d=.60, pots=2)

    # 6. NE Gabled Stone Cross-Wing (s = 30.0..35.8 m, t = -2.35..6.4 m, eaves 3.75 m, ridge 7.85 m) with ashlar coping & circular oculus!
    nw_w = 5.8
    f_ne = _rect_gable_building(batch, origin, ax, back, base, 30.0, 35.8, -2.35, 6.4,
                                3.75, 7.85, "stone", BARGATE_WARM, "slate", STATION_ROOF,
                                ridge_along="t", gable_coping=ASHLAR_TRIM, hip=False)
    for tag in ("front", "back"):
        nf = f_ne[tag]
        _quoins(nf, nw_w, .1, 3.75)
        _sash(nf, nw_w * .5 - 1.15, nw_w * .5 + 1.15, .95, 2.55, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (3, 2), extra=0.0)
        oc_a = np.linspace(0, 2 * np.pi, 11)[:-1]
        nf.polygon("ashlar", [(nw_w * .5 + .55 * np.cos(t), 5.35 + .55 * np.sin(t)) for t in oc_a], .03, ASHLAR_TRIM)
        nf.polygon("stone", [(nw_w * .5 + .38 * np.cos(t), 5.35 + .38 * np.sin(t)) for t in oc_a], .055, BARGATE_SHADE)


def godalming_station_canopy(batch, b, ground, height=None):
    """Victorian scalloped-valance platform canopy (1039919869) & Platform 1 glazed waiting shelter (1039919868)."""
    poly, pts = _ccw_pts(b)
    bid = b["id"]
    mrr = poly.minimum_rotated_rectangle
    c = np.array((mrr if mrr.exterior.is_ccw else Polygon(mrr.exterior.coords[::-1])).exterior.coords)[:-1]
    if np.linalg.norm(c[1] - c[0]) < np.linalg.norm(c[2] - c[1]):
        c = np.roll(c, -1, 0)
    ax = (c[1] - c[0]) / np.linalg.norm(c[1] - c[0])
    across = (c[2] - c[1]) / np.linalg.norm(c[2] - c[1])
    L = float(np.linalg.norm(c[1] - c[0]))
    W = float(np.linalg.norm(c[2] - c[1]))
    base = ground

    if bid == 1039919869:
        # Platform 2 Victorian canopy: keep strictly on the WNW platform side (inset from ESE Station Approach edge c[0]->c[1]!).
        z_lo, z_hi = base + 3.25, base + 3.95
        # Determine which long edge (0->1 or 2->3) is further WNW (smaller x = platform/track side).
        mid01_x = (c[0][0] + c[1][0]) * .5
        mid23_x = (c[2][0] + c[3][0]) * .5
        if mid01_x < mid23_x:
            p_track0, p_track1, p_bldg0, p_bldg1 = c[0], c[1], c[3], c[2]
            in_dir = across
        else:
            p_track0, p_track1, p_bldg0, p_bldg1 = c[2], c[3], c[1], c[0]
            in_dir = -across
        inset = min(W * .42, 3.0) if W > 4.2 else 0.0
        b0, b1 = p_bldg0 - in_dir * inset, p_bldg1 - in_dir * inset
        _outward_quad(batch, "slate", [[*p_track0, z_lo], [*p_track1, z_lo], [*b1, z_hi], [*b0, z_hi]], (0, 0, 1), STATION_ROOF)
        _outward_quad(batch, "plain", [[*p_track0, z_lo - .04], [*b0, z_hi - .04], [*b1, z_hi - .04], [*p_track1, z_lo - .04]], (0, 0, -1), (.76, .75, .71))
        vf = Frame(batch, p_track0, p_track1 - p_track0, z_lo)
        _scalloped_valance(vf, 0.0, float(np.linalg.norm(p_track1 - p_track0)), -.44, .04, 0.0, CREAM)
        n_col = max(3, round(L / 6.2))
        tr_ax = (p_track1 - p_track0) / max(L, 1e-6)
        for i in range(n_col):
            col_xy = (p_track0 + b0) * .5 + tr_ax * (L * (i + .5) / n_col)
            cf = Frame(batch, col_xy, tr_ax, base)
            _solid_box(cf, "metal", -.08, .08, -.2, 3.55, -.08, .08, NAVY)
            _solid_box(cf, "metal", -.04, .04, 3.15, 3.55, -(W - inset) * .42, (W - inset) * .42, CHARCOAL)
    else:
        # Platform 1 modern glazed waiting shelter & brick hut (Photo 2!).
        z_top = base + 2.65
        _outward_quad(batch, "lead", [[*c[0], z_top], [*c[1], z_top], [*c[2], z_top + .22], [*c[3], z_top + .22]], (0, 0, 1), (.38, .42, .48))
        # Enclosed glazed waiting room on first third of shelter + open glazed canopy along rest.
        for p, q in ((c[0], c[1]), (c[2], c[3])):
            sf = Frame(batch, p, q - p, base)
            el = float(np.linalg.norm(q - p))
            sf.box("paint", 0.0, el, 2.42, 2.68, -.06, .06, NAVY, "flrtb")
            for pu in np.linspace(.5, el - .5, max(3, round(el / 4.2))):
                _solid_box(sf, "metal", pu - .06, pu + .06, 0.0, 2.45, -.06, .06, (.68, .72, .76))
            # Glazed waiting booth on SW third.
            sf.rect("plain", .3, el * .36, .0, .95, .02, (.76, .78, .80))
            sf.rect("glass", .3, el * .36, .95, 2.38, .03, DARK_GLASS, [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)
            sf.box("paint", el * .55 - 1.3, el * .55 + 1.3, 2.44, 2.74, .04, .09, NAVY, "flrtb")
            _draw_sign(sf, "landmark:godalming_stn", el * .55, 2.59, .105, 2.2, .22, WHITE)


# ---------------------------------------------------------------------------
# 3. Phillips Memorial Cloister (954369783) & The Bandstand (154802922)
# ---------------------------------------------------------------------------

def phillips_memorial_cloister(batch, b, ground, height=None):
    """Phillips Memorial Cloister (Hugh Thackeray Turner, 1913): L-shaped brick/Bargate-stone & oak-columned cloister, 3-arched east arcade wall, south oak pergola and central octagonal lily pond."""
    poly, pts = _ccw_pts(b)
    # Right-handed frame from SW corner pts[2]=(-248.77,217.89): ax = ENE along south edge (+13.3 deg), back = NNW along west edge (+103.3 deg).
    origin = pts[2]
    ax = (pts[0] - pts[1]) / np.linalg.norm(pts[0] - pts[1])
    back = np.array([-ax[1], ax[0]])
    pt = lambda s, t: origin + s * ax + t * back
    base = ground - .04

    W_total = 20.06   # s: 0..20.06 (W -> E)
    D_total = 23.60   # t: 0..23.60 (S -> N)
    w_west = 3.89     # width of West cloister wing
    w_north = 3.36    # depth of North cloister wing (t = 20.24..23.60)
    eaves = 2.48
    ridge = 4.55

    # 1. Outer solid weathered Surrey brick & Bargate-stone perimeter walls (West wall s=0, North wall t=D_total, and gabled SW end t=0).
    wf_out = Frame(batch, pt(0.0, D_total), -back, base)
    wf_out.rect("brick_old", 0.0, D_total, -.6, eaves, 0.0, CLOISTER_BRICK)
    wf_out.rect("stone", 0.0, D_total, -.6, .62, .015, BARGATE_SHADE)
    wf_in = Frame(batch, pt(.34, 0.0), back, base)
    wf_in.rect("brick_old", 0.0, D_total - .34, -.2, eaves, 0.0, CLOISTER_BRICK)

    nf_out = Frame(batch, pt(W_total, D_total), -ax, base)
    nf_out.rect("brick_old", 0.0, W_total, -.6, eaves, 0.0, CLOISTER_BRICK)
    nf_out.rect("stone", 0.0, W_total, -.6, .62, .015, BARGATE_SHADE)
    nf_in = Frame(batch, pt(.34, D_total - .34), ax, base)
    nf_in.rect("brick_old", 0.0, W_total - .34, -.2, eaves, 0.0, CLOISTER_BRICK)

    # Gabled SW pavilion end facing the Parish Church (s = 0..w_west at t = 0) & NE gable end (t = D_total-w_north..D_total at s = W_total).
    sw_g = Frame(batch, pt(0.0, 0.0), ax, base)
    sw_g.polygon("brick_old", [(0.0, -.6), (w_west, -.6), (w_west, eaves), (w_west * .5, ridge), (0.0, eaves)], 0.0, CLOISTER_BRICK)
    sw_g.rect("stone", 0.0, w_west, -.6, .65, .018, BARGATE_SHADE)
    ne_g = Frame(batch, pt(W_total, D_total - w_north), back, base)
    ne_g.polygon("brick_old", [(0.0, -.6), (w_north, -.6), (w_north, eaves), (w_north * .5, ridge), (0.0, eaves)], 0.0, CLOISTER_BRICK)

    # 2. Steep pitched Surrey red-brown clay tile roofs over the L-shaped cloister (clean mitred NW corner!).
    ov = .22
    rm_w = w_west * .5
    rm_n = D_total - w_north * .5
    # West wing outer slope (facing west) & inner slope (facing courtyard).
    _outward_quad(batch, "tiles", [[*pt(-ov, -ov), base + eaves - .12], [*pt(-ov, D_total + ov), base + eaves - .12],
                                   [*pt(rm_w, rm_n), base + ridge], [*pt(rm_w, -ov), base + ridge]],
                  np.array([*-ax, .8]), CLOISTER_TILE)
    _outward_quad(batch, "tiles", [[*pt(w_west + ov, -ov), base + eaves - .12], [*pt(rm_w, -ov), base + ridge],
                                   [*pt(rm_w, rm_n), base + ridge], [*pt(w_west + ov, D_total - w_north - ov), base + eaves - .12]],
                  np.array([*ax, .8]), CLOISTER_TILE)
    # North wing outer slope (facing north) & inner slope (facing courtyard).
    _outward_quad(batch, "tiles", [[*pt(-ov, D_total + ov), base + eaves - .12], [*pt(W_total + ov, D_total + ov), base + eaves - .12],
                                   [*pt(W_total + ov, rm_n), base + ridge], [*pt(rm_w, rm_n), base + ridge]],
                  np.array([*back, .8]), CLOISTER_TILE)
    _outward_quad(batch, "tiles", [[*pt(W_total + ov, D_total - w_north - ov), base + eaves - .12], [*pt(w_west + ov, D_total - w_north - ov), base + eaves - .12],
                                   [*pt(rm_w, rm_n), base + ridge], [*pt(W_total + ov, rm_n), base + ridge]],
                  np.array([*-back, .8]), CLOISTER_TILE)
    # Clay ridge caps along both wings.
    for r0, r1 in ((pt(rm_w, -ov), pt(rm_w, rm_n)), (pt(rm_w, rm_n), pt(W_total + ov, rm_n))):
        rf = Frame(batch, r0, r1 - r0, base + ridge)
        rf.box("clay", 0.0, float(np.linalg.norm(r1 - r0)), -.04, .09, -.09, .09, CLOISTER_TILE, "flrtb")

    # 3. Inner courtyard weathered oak colonnade (paired/spaced slender oak posts with flared carved capitals & timber beam!).
    # Along West wing inner face (s = w_west - .18, t = 2.6..D_total - w_north) and North wing inner face (t = D_total - w_north + .18, s = w_west..W_total - .4).
    beam_w = Frame(batch, pt(w_west - .18, 0.0), back, base)
    _solid_box(beam_w, "wood", 0.0, D_total - w_north + .2, eaves - .24, eaves, -.12, .12, WEATHERED_OAK)
    for tc in np.linspace(3.4, D_total - w_north - .2, 8):
        _solid_box(beam_w, "wood", tc - .10, tc + .10, 0.0, eaves - .44, -.10, .10, WEATHERED_OAK)
        _solid_box(beam_w, "wood", tc - .24, tc + .24, eaves - .44, eaves - .24, -.18, .18, WEATHERED_OAK)

    beam_n = Frame(batch, pt(w_west - .2, D_total - w_north + .18), ax, base)
    _solid_box(beam_n, "wood", 0.0, W_total - w_west, eaves - .24, eaves, -.12, .12, WEATHERED_OAK)
    for sc in np.linspace(2.2, W_total - w_west - 1.2, 6):
        _solid_box(beam_n, "wood", sc - .10, sc + .10, 0.0, eaves - .44, -.10, .10, WEATHERED_OAK)
        _solid_box(beam_n, "wood", sc - .24, sc + .24, eaves - .44, eaves - .24, -.18, .18, WEATHERED_OAK)

    # 4. ICONIC EAST 3-ARCHED OPEN BRICK-AND-STONE ARCADE WALL + GABLED TERMINAL PIER (right side of April 2015 photo!).
    arc_t0, arc_t1 = 5.4, D_total - w_north
    arc_len = arc_t1 - arc_t0
    arc_h = 3.55
    af = Frame(batch, pt(W_total - .45, arc_t0), back, base)
    n_arch = 3
    bay = arc_len / n_arch
    for i in range(n_arch):
        u0, u1 = i * bay, (i + 1) * bay
        pier = .62
        r = (bay - 2 * pier) * .5
        cu = (u0 + u1) * .5
        spr = 1.85
        arch = [(cu + r * np.cos(t), spr + min(r, arc_h - spr - .45) * np.sin(t)) for t in np.linspace(0, np.pi, 9)]
        for depth_w, sgn in ((.22, 1), (-.22, -1)):
            g = af.shifted(0.0, 0.0, depth_w) if sgn > 0 else af.shifted(arc_len, 0.0, depth_w)
            if sgn < 0:
                g.u, g.w = -af.u, -af.w
            for sh in ([(u0, -.4), (cu - r, -.4), (cu - r, spr), (u0, spr)],
                       [(cu + r, -.4), (u1, -.4), (u1, spr), (cu + r, spr)],
                       [(u0, spr), *arch[::-1], (u1, spr), (u1, arc_h), (u0, arc_h)]):
                pts_s = sh if sgn > 0 else [(arc_len - a, z) for a, z in sh][::-1]
                g.polygon("brick_old", pts_s, 0.0, CLOISTER_BRICK)
        # Inner soffit of arch.
        for a0, a1 in zip(arch[:-1], arch[1:]):
            af.quad("brick_old", [(a0[0], a0[1], .22), (a1[0], a1[1], .22), (a1[0], a1[1], -.22), (a0[0], a0[1], -.22)][::-1], (.62, .44, .36))
    # Steep narrow red clay-tile coping roof along the top of the East arcade wall!
    _outward_quad(batch, "tiles", [[*pt(W_total - .85, arc_t0), base + arc_h - .10], [*pt(W_total - .85, arc_t1), base + arc_h - .10],
                                   [*pt(W_total - .45, arc_t1), base + arc_h + .52], [*pt(W_total - .45, arc_t0), base + arc_h + .52]], np.array([*-ax, 1.0]), CLOISTER_TILE)
    _outward_quad(batch, "tiles", [[*pt(W_total - .05, arc_t1), base + arc_h - .10], [*pt(W_total - .05, arc_t0), base + arc_h - .10],
                                   [*pt(W_total - .45, arc_t0), base + arc_h + .52], [*pt(W_total - .45, arc_t1), base + arc_h + .52]], np.array([*ax, 1.0]), CLOISTER_TILE)
    # Tall gabled brick-and-stone terminal buttress pier at the SE end of the East arcade (t = 3.2..5.4 m)!
    _rect_gable_building(batch, origin, ax, back, base, W_total - 1.55, W_total + .15, 3.4, 5.5,
                         2.85, 4.45, "brick_old", CLOISTER_BRICK, "tiles", CLOISTER_TILE, ridge_along="s", gable_coping=None, hip=False)

    # 5. Open weathered oak PERGOLA closing the South front facing the Parish Church (s = 3.9..18.5, t = 3.6..6.2)!
    pf = Frame(batch, pt(w_west, 4.2), ax, base)
    p_len = 14.6
    for row_w in (0.0, -2.1):
        _solid_box(pf, "wood", 0.0, p_len, 2.28, 2.46, row_w - .09, row_w + .09, WEATHERED_OAK)
        for pu in np.linspace(.5, p_len - .5, 6):
            if abs(pu - p_len * .5) < 1.1:
                continue  # Central garden walkway opening!
            _solid_box(pf, "wood", pu - .09, pu + .09, -.2, 2.30, row_w - .09, row_w + .09, WEATHERED_OAK)
    for ru in np.linspace(.15, p_len - .15, 16):
        _solid_box(pf, "wood", ru - .05, ru + .05, 2.46, 2.60, -2.55, .45, WEATHERED_OAK)

    # 6. Courtyard cobble floor (using ashlar/stone paving following terrain height so check_world.mjs stays within 1.5 cm!) + sunken OCTAGONAL LILY POND!
    court_pts = [pt(w_west, 4.2), pt(W_total - .6, 4.2), pt(W_total - .6, D_total - w_north), pt(w_west, D_total - w_north)]
    czs = height(np.array(court_pts)) + .018 if height is not None else np.full(4, base + .02)
    _outward_quad(batch, "stone", [[*c, float(z)] for c, z in zip(court_pts, czs)], (0, 0, 1), (.80, .78, .73))
    # Low rustic timber rail fence along the south front lawn edge + park information board on the left (April 2015 photo!).
    ff = Frame(batch, pt(w_west, 1.4), ax, base)
    for pu in np.linspace(.4, 14.8, 9):
        if abs(pu - 7.3) < 1.2:
            continue
        _solid_box(ff, "wood", pu - .06, pu + .06, -.2, .72, -.06, .06, WEATHERED_OAK)
    _solid_box(ff, "wood", .4, 6.0, .54, .64, -.04, .04, WEATHERED_OAK)
    _solid_box(ff, "wood", 8.6, 14.8, .54, .64, -.04, .04, WEATHERED_OAK)
    pond_c = pt(11.6, 12.2)
    pond_z = float(height(np.array([pond_c]))[0]) if height is not None else base
    ang0 = float(np.arctan2(ax[1], ax[0])) + np.pi / 8
    _octagonal_prism(batch, pond_c, pond_z - .1, pond_z + .54, 3.45, 3.45, "ashlar", ASHLAR_TRIM, ang0, sides=8)
    p_dirs = [np.array([np.cos(ang0 + i * np.pi / 4), np.sin(ang0 + i * np.pi / 4)]) for i in range(8)]
    p_ring = [pond_c + 2.95 * d for d in p_dirs]
    for i in range(8):
        p0, p1 = p_ring[i], p_ring[(i + 1) % 8]
        o0, o1 = pond_c + 3.45 * p_dirs[i], pond_c + 3.45 * p_dirs[(i + 1) % 8]
        _outward_tri(batch, "water", [[*pond_c, pond_z + .38], [*p0, pond_z + .38], [*p1, pond_z + .38]], (0, 0, 1), (1, 1, 1))
        _outward_quad(batch, "ashlar", [[*o0, pond_z + .54], [*o1, pond_z + .54], [*p1, pond_z + .54], [*p0, pond_z + .54]], (0, 0, 1), ASHLAR_TRIM)


def godalming_bandstand(batch, b, ground, height=None):
    """Godalming Bandstand (Phillips Memorial Park, 154802922): octagonal Bargate-stone plinth with steps, 8 black cast-iron columns & railings, cream fascia and ogee ribbed dark-lead dome."""
    poly, pts = _ccw_pts(b)
    centre = np.array(poly.centroid.coords[0])
    base = ground - .05
    r_plinth = 4.35
    r_col = 4.02
    r_eave = 4.58
    z_deck = base + .58
    z_fascia = base + 3.18
    z_roof0 = base + 3.55
    ang0 = np.pi / 8  # Flat face directly South towards the park path!
    dirs = [np.array([np.cos(ang0 + i * np.pi / 4), np.sin(ang0 + i * np.pi / 4)]) for i in range(8)]

    # 1. Octagonal Bargate-stone plinth + pale stone coping + octagonal paved deck + 3 stone entrance steps on South face (i=5)!
    _octagonal_prism(batch, centre, base - .3, z_deck - .06, r_plinth, r_plinth, "stone", BARGATE_WARM, ang0, sides=8)
    _octagonal_prism(batch, centre, z_deck - .06, z_deck, r_plinth + .06, r_plinth + .06, "ashlar", ASHLAR_TRIM, ang0, sides=8)
    for i in range(8):
        p0, p1 = centre + r_plinth * dirs[i], centre + r_plinth * dirs[(i + 1) % 8]
        _outward_tri(batch, "pavers", [[*centre, z_deck], [*p0, z_deck], [*p1, z_deck]], (0, 0, 1), (.86, .84, .78))
    # Three stone entrance steps projecting south (face i=5: dirs[5]->dirs[6], facing south!).
    s_p0, s_p1 = centre + r_plinth * dirs[5], centre + r_plinth * dirs[6]
    sf = Frame(batch, s_p0, s_p1 - s_p0, base)
    sw = float(np.linalg.norm(s_p1 - s_p0))
    for k in range(3):
        sf.box("ashlar", .15, sw - .15, k * .19, (k + 1) * .19, 0.0, (.95 - k * .28), ASHLAR_TRIM, "flrt")

    # 2. Eight slender black cast-iron columns + decorative iron balustrades on 7 sides (open at South steps i=5)!
    for i in range(8):
        cp = centre + r_col * dirs[i]
        _octagonal_prism(batch, cp, z_deck, z_fascia, .11, .09, "metal", CHARCOAL, 0.0, sides=6)
        _octagonal_prism(batch, cp, z_deck, z_deck + .32, .16, .13, "metal", CHARCOAL, 0.0, sides=6)
        if i == 5:
            continue  # Open steps entrance!
        p0, p1 = centre + r_col * dirs[i], centre + r_col * dirs[(i + 1) % 8]
        rf = Frame(batch, p0, p1 - p0, z_deck)
        rl = float(np.linalg.norm(p1 - p0))
        _solid_box(rf, "metal", .10, rl - .10, .84, .90, -.03, .03, CHARCOAL)
        _solid_box(rf, "metal", .10, rl - .10, .14, .19, -.03, .03, CHARCOAL)
        for bu in np.linspace(.28, rl - .28, 7):
            _solid_box(rf, "metal", bu - .02, bu + .02, .14, .88, -.02, .02, CHARCOAL)

    # 3. Cream-painted octagonal eaves fascia + underside soffit + delicate dark iron roof-edge cresting!
    _octagonal_prism(batch, centre, z_fascia, z_roof0, r_eave - .18, r_eave, "plain", CREAM, ang0, sides=8)
    for i in range(8):
        p0, p1 = centre + (r_eave - .18) * dirs[i], centre + (r_eave - .18) * dirs[(i + 1) % 8]
        _outward_tri(batch, "plain", [[*centre, z_fascia + .02], [*p1, z_fascia + .02], [*p0, z_fascia + .02]], (0, 0, -1), (.85, .83, .76))
        # Dark iron fascia cornice cresting ring.
        c0, c1 = centre + r_eave * dirs[i], centre + r_eave * dirs[(i + 1) % 8]
        cf = Frame(batch, c0, c1 - c0, z_roof0)
        cl = float(np.linalg.norm(c1 - c0))
        _solid_box(cf, "metal", 0.0, cl, -.02, .10, -.03, .03, CHARCOAL)

    # 4. Iconic curved ogee/bell-domed dark-lead octagonal roof with 8 standing-seam ribs & sculpted finial!
    dome_rings = [
        (z_roof0, r_eave + .04),
        (z_roof0 + .35, r_eave * .84),
        (z_roof0 + .82, r_eave * .68),
        (z_roof0 + 1.38, r_eave * .46),
        (z_roof0 + 1.82, r_eave * .18),
        (z_roof0 + 2.08, .08),
    ]
    for (z0, r0), (z1, r1) in zip(dome_rings[:-1], dome_rings[1:]):
        _octagonal_prism(batch, centre, z0, z1, r0, r1, "lead", BANDSTAND_LEAD, ang0, sides=8)
        # Raised dark standing-seam lead ribs along all 8 octagonal arris edges (matches Geograph 4763804!).
        for d_rib in dirs:
            tan = np.array([-d_rib[1], d_rib[0]]) * .045
            a0, a1 = centre + d_rib * (r0 + .035), centre + d_rib * (r1 + .035)
            _outward_quad(batch, "metal", [[*(a0 - tan), z0], [*(a0 + tan), z0], [*(a1 + tan), z1], [*(a1 - tan), z1]], np.array([*d_rib, .4]), CHARCOAL)
    # Sculpted dark-lead urn/ball finial at apex.
    top_z = dome_rings[-1][0]
    _octagonal_prism(batch, centre, top_z - .05, top_z + .30, .20, .08, "metal", CHARCOAL, 0.0, sides=6)
    _octagonal_prism(batch, centre, top_z + .30, top_z + .52, .16, .16, "metal", CHARCOAL, 0.0, sides=6)
    _octagonal_prism(batch, centre, top_z + .52, top_z + .98, .10, .01, "metal", CHARCOAL, 0.0, sides=6)


# ---------------------------------------------------------------------------
# 4. St John the Baptist, Busbridge (401296575) + Lutyens War Memorial Cross
# ---------------------------------------------------------------------------

def _rose_window(f, cx, cy, r, w_pos=.05):
    """Circular Gothic stone-traceried rose window (Busbridge South Transept gable)."""
    ang = np.linspace(0, 2 * np.pi, 13)[:-1]
    f.polygon("ashlar", [(cx + (r + .18) * np.cos(t), cy + (r + .18) * np.sin(t)) for t in ang], w_pos, ASHLAR_TRIM)
    _glass_polygon(f, [(cx + r * np.cos(t), cy + r * np.sin(t)) for t in ang], w_pos + .035, (.10, .14, .22), extra=0.0)
    # Inner stone tracery quatrefoil ring + 4 spokes.
    ri = r * .46
    for a0, a1 in zip(ang, np.roll(ang, -1)):
        p0, p1 = (cx + ri * np.cos(a0), cy + ri * np.sin(a0)), (cx + ri * np.cos(a1), cy + ri * np.sin(a1))
        q0, q1 = (cx + (ri - .09) * np.cos(a0), cy + (ri - .09) * np.sin(a0)), (cx + (ri - .09) * np.cos(a1), cy + (ri - .09) * np.sin(a1))
        f.quad("ashlar", [(p0[0], p0[1], w_pos + .06), (p1[0], p1[1], w_pos + .06), (q1[0], q1[1], w_pos + .06), (q0[0], q0[1], w_pos + .06)], ASHLAR_TRIM)
    for k in range(4):
        a = k * np.pi / 2 + np.pi / 4
        dx, dy = np.cos(a), np.sin(a)
        nx, ny = -dy * .04, dx * .04
        f.quad("ashlar", [(cx + ri * dx - nx, cy + ri * dy - ny, w_pos + .06), (cx + r * dx - nx, cy + r * dy - ny, w_pos + .06),
                          (cx + r * dx + nx, cy + r * dy + ny, w_pos + .06), (cx + ri * dx + nx, cy + ri * dy + ny, w_pos + .06)], ASHLAR_TRIM)


def _lutyens_cross(batch, pos_xy, ax, base_z):
    """Sir Edwin Lutyens's Portland-stone War Memorial Cross (1922) in Busbridge churchyard."""
    c = np.asarray(pos_xy, float)
    ang = float(np.arctan2(ax[1], ax[0])) + np.pi / 8
    # Three-stepped octagonal Portland-stone base plinth.
    _octagonal_prism(batch, c, base_z - .5, base_z + .28, 1.15, 1.12, "ashlar", ASHLAR_TRIM, ang, sides=8)
    _octagonal_prism(batch, c, base_z + .28, base_z + .56, .88, .85, "ashlar", ASHLAR_TRIM, ang, sides=8)
    _octagonal_prism(batch, c, base_z + .56, base_z + .84, .62, .58, "ashlar", ASHLAR_TRIM, ang, sides=8)
    # Tall square/octagonal tapered stone pedestal + slender Lutyens cross shaft + cross arms!
    _octagonal_prism(batch, c, base_z + .84, base_z + 1.55, .36, .30, "ashlar", ASHLAR_TRIM, ang, sides=8)
    _octagonal_prism(batch, c, base_z + 1.55, base_z + 4.45, .17, .12, "ashlar", ASHLAR_TRIM, ang, sides=8)
    cf = Frame(batch, c, ax, base_z)
    _solid_box(cf, "ashlar", -.62, .62, 3.85, 4.10, -.12, .12, ASHLAR_TRIM)
    _solid_box(cf, "ashlar", -.13, .13, 4.05, 4.78, -.12, .12, ASHLAR_TRIM)


def busbridge_church(batch, b, ground, height=None):
    """St John the Baptist, Busbridge (George Gilbert Scott, 1865): Bargate stone, steep dark clay-tile roof, central weathered oak-shingled broach spire, gabled south transept with Burne-Jones lancets & rose window, dark-oak south porch, and Lutyens War Memorial Cross."""
    poly, pts = _ccw_pts(b)
    # Right-handed frame from SW corner pts[1]=(784.41,-931.96): ax = WNW->ESE along South wall (e1, 30.84 m), back = SSW->NNE across nave (10.66 m).
    origin = pts[1]
    ax = (pts[2] - pts[1]) / np.linalg.norm(pts[2] - pts[1])
    back = np.array([-ax[1], ax[0]])
    pt = lambda s, t: origin + s * ax + t * back
    _, z_hi = _edge_ground(height, pts[1], pts[2], ground)
    base = max(ground, z_hi - .35)

    # 1. Main Bargate-stone Nave (s = 0.0..17.6 m, t = 0.0..10.66 m, eaves 4.65 m, steep clay-tile ridge 11.75 m).
    f_nave = _rect_gable_building(batch, origin, ax, back, base, 0.0, 17.6, 0.0, 10.66,
                                  4.65, 11.75, "stone", BARGATE_WARM, "tiles", BUSBRIDGE_TILE,
                                  ridge_along="s", gable_coping=ASHLAR_TRIM, hip=False)
    # West gable stone cross & paired tall lancets.
    wf = f_nave["left"]
    _solid_box(wf, "ashlar", 5.25, 5.41, 11.75, 12.70, -.05, .10, ASHLAR_TRIM)
    _solid_box(wf, "ashlar", 5.02, 5.64, 12.28, 12.42, -.05, .10, ASHLAR_TRIM)
    _gothic_window(wf, 5.33, 2.25, 2.55, 5.45, lights=3, tracery=True, segs=4)

    # South nave wall (facing Brighton Road): open dark-oak gabled South Porch + paired 2-light Gothic tracery windows!
    sn = f_nave["front"]
    _buttress(sn, .55, -.8, 4.25)
    _buttress(sn, 11.4, -.8, 4.25)
    for wu in (8.6, 13.8):
        _gothic_window(sn, wu, 1.35, 1.95, 2.95, lights=2, tracery=True, segs=4)
    # Dark-oak open timber-framed gabled South Porch at s = 3.6 m (Photo bus_Busbridge_Church_2012.jpg & 2298971!).
    pu, pw, pd = 3.85, 2.85, 2.45
    sn.box("stone", pu - pw * .5, pu + pw * .5, -.8, .95, 0.0, pd, BARGATE_WARM, "flr")
    for su in (pu - pw * .5 + .10, pu + pw * .5 - .10):
        _solid_box(sn, "wood", su - .11, su + .11, .95, 2.75, pd - .22, pd, DARK_TIMBER)
        _solid_box(sn, "wood", su - .09, su + .09, .95, 2.75, .05, .25, DARK_TIMBER)
    sn.box("wood", pu - pw * .5, pu + pw * .5, 2.60, 2.82, 0.0, pd + .06, DARK_TIMBER, "flrtb")
    sn.polygon("wood", [(pu - pw * .5, 2.75), (pu + pw * .5, 2.75), (pu, 4.55)], pd - .02, (.16, .12, .09))
    sn.quad("tiles", [(pu - pw * .5 - .22, 2.68, pd + .22), (pu, 4.62, pd + .22), (pu, 4.62, -.1), (pu - pw * .5 - .22, 2.68, -.1)], BUSBRIDGE_TILE)
    sn.quad("tiles", [(pu, 4.62, pd + .22), (pu + pw * .5 + .22, 2.68, pd + .22), (pu + pw * .5 + .22, 2.68, -.1), (pu, 4.62, -.1)], BUSBRIDGE_TILE)
    sn.box("ashlar", pu - .88, pu + .88, 0.0, 2.48, 0.0, .09, ASHLAR_TRIM, "flrt")
    sn.rect("wood", pu - .72, pu + .72, .05, 2.34, .11, (.10, .06, .04))

    # 2. Projecting Gabled South Transept (s = 16.8..22.6 m, t = -1.6..10.66 m, eaves 5.05 m, gable peak 10.75 m)!
    tw = 5.8
    f_tr = _rect_gable_building(batch, origin, ax, back, base, 16.8, 22.6, -1.6, 10.66,
                                5.05, 10.75, "stone", BARGATE_WARM, "tiles", BUSBRIDGE_TILE,
                                ridge_along="t", gable_coping=ASHLAR_TRIM, hip=False)
    tr_f = f_tr["front"]
    # Heavy stepped Bargate-stone corner buttresses framing the South Transept gable (exact match to Busbridge_Church_01!).
    _buttress(tr_f, .35, -.8, 4.85, w=.68, proj=.62)
    _buttress(tr_f, tw - .35, -.8, 4.85, w=.68, proj=.62)
    # Two tall narrow Burne-Jones stained-glass lancets + circular stone-traceried ROSE WINDOW above them!
    _gothic_window(tr_f, tw * .5 - .85, 1.35, .95, 3.65, lights=1, segs=4)
    _gothic_window(tr_f, tw * .5 + .85, 1.35, .95, 3.65, lights=1, segs=4)
    _rose_window(tr_f, tw * .5, 6.55, .88, .05)

    # 3. Lower Chancel (s = 22.6..30.84 m, t = .4..10.2 m, eaves 4.25 m, ridge 9.85 m) + North Vestry (t = 10.2..13.3 m)!
    f_ch = _rect_gable_building(batch, origin, ax, back, base, 22.6, 30.84, .4, 10.2,
                                4.25, 9.85, "stone", BARGATE_WARM, "tiles", BUSBRIDGE_TILE,
                                ridge_along="s", gable_coping=ASHLAR_TRIM, hip=False)
    cs = f_ch["front"]
    _buttress(cs, 4.1, -.8, 3.9, w=.58, proj=.54)
    _buttress(cs, 7.8, -.8, 3.9, w=.58, proj=.54)
    for wu in (2.1, 6.0):
        _gothic_window(cs, wu, 1.35, .92, 2.55, lights=1, segs=4)
    # East gable with 3-light Burne-Jones East Window & stone apex cross!
    ef = f_ch["right"]
    _gothic_window(ef, 4.9, 1.85, 2.65, 4.85, lights=3, tracery=True, segs=4)
    _solid_box(ef, "ashlar", 4.82, 4.98, 9.85, 10.75, -.05, .10, ASHLAR_TRIM)
    _solid_box(ef, "ashlar", 4.60, 5.20, 10.35, 10.48, -.05, .10, ASHLAR_TRIM)
    # North organ chamber / vestry wing covering the NE footprint extension.
    _rect_gable_building(batch, origin, ax, back, base, 19.2, 30.84, 10.0, 13.3,
                         3.65, 6.85, "stone", BARGATE_SHADE, "tiles", BUSBRIDGE_TILE,
                         ridge_along="s", gable_coping=None, hip=True)

    # 4. ICONIC CENTRAL WEATHERED OAK-SHINGLED BELFRY & OCTAGONAL BROACH SPIRE (bus_...Spire.JPG)!
    # Root z_turret0 deep inside the roof crossing (base + 7.0) so zero sky gap ever shows beside the transept gable!
    sc = pt(19.7, 5.33)
    th = 1.78
    z_turret0, z_turret1 = base + 7.0, base + 15.1
    z_spire_top = base + 23.6
    tc = [sc - ax * th - back * th, sc + ax * th - back * th, sc + ax * th + back * th, sc - ax * th + back * th]
    for p0, p1 in zip(tc, tc[1:] + tc[:1]):
        tf = Frame(batch, p0, p1 - p0, z_turret0)
        L = 2 * th
        tf.rect("slate", 0.0, L, 0.0, z_turret1 - z_turret0, 0.0, SHINGLE_GREY)
        # Trefoil-headed dark timber-louvred belfry opening on every face!
        tf.box("wood", L * .5 - .68, L * .5 + .68, 5.05, 7.15, 0.0, .06, DARK_TIMBER, "flrtb")
        tf.rect("plain", L * .5 - .54, L * .5 + .54, 5.15, 7.02, .07, (.06, .06, .07))
        for lv in np.linspace(5.35, 6.75, 5):
            tf.rect("wood", L * .5 - .54, L * .5 + .54, lv - .04, lv + .04, .082, (.44, .40, .34))
        tf.rect("wood", L * .5 - .04, L * .5 + .04, 5.15, 7.02, .085, DARK_TIMBER)
    # Octagonal oak-shingled broach spire + 4 corner broach hips!
    ang8 = float(np.arctan2(ax[1], ax[0])) + np.pi / 8
    r_base = th * 1.06
    _octagonal_prism(batch, sc, z_turret1, z_spire_top, r_base, .06, "slate", SHINGLE_GREY, ang8, sides=8)
    oct_dirs = [np.array([np.cos(ang8 + i * np.pi / 4), np.sin(ang8 + i * np.pi / 4)]) for i in range(8)]
    b_ring = [sc + r_base * d for d in oct_dirs]
    broach_z = z_turret1 + 2.4
    for ci, oi in ((0, 4), (1, 6), (2, 0), (3, 2)):
        cp = tc[ci]
        oa, ob = b_ring[oi], b_ring[(oi + 1) % 8]
        apex = (oa + ob) * .5 * .72 + sc * .28
        out = cp - sc
        out = out / np.linalg.norm(out)
        _outward_tri(batch, "slate", [[*cp, z_turret1], [*oa, z_turret1], [*apex, broach_z]], np.array([out[0], out[1], .4]), SHINGLE_GREY)
        _outward_tri(batch, "slate", [[*ob, z_turret1], [*cp, z_turret1], [*apex, broach_z]], np.array([out[0], out[1], .4]), SHINGLE_GREY)
    # Gilded weathercock finial at 25.4 m above ground!
    fin = Frame(batch, sc - ax * .03, ax, z_spire_top - .1)
    _solid_box(fin, "metal", 0.0, .06, 0.0, 1.85, -.03, .03, CHARCOAL)
    _solid_box(fin, "paint", -.35, .42, 1.35, 1.72, -.025, .025, GOLD_VANE)

    # 5. Sir Edwin Lutyens's War Memorial Cross & churchyard headstones facing Brighton Road!
    cross_xy = pt(8.2, -5.6)
    cross_z = float(height(np.array([cross_xy]))[0]) if height is not None else base
    _lutyens_cross(batch, cross_xy, ax, cross_z)
    for hs_s, hs_t, hs_h, is_cross in ((4.2, -4.4, 1.05, False), (11.8, -4.8, 1.35, True), (15.0, -4.5, .95, False), (24.5, -3.6, 1.25, True)):
        hxy = pt(hs_s, hs_t)
        hz = float(height(np.array([hxy]))[0]) if height is not None else base
        hf = Frame(batch, hxy, ax, hz)
        if is_cross:
            _solid_box(hf, "ashlar", -.14, .14, -.1, hs_h, -.07, .07, (.78, .75, .68))
            _solid_box(hf, "ashlar", -.34, .34, hs_h - .42, hs_h - .22, -.07, .07, (.78, .75, .68))
        else:
            _solid_box(hf, "ashlar", -.26, .26, -.1, hs_h, -.05, .05, (.76, .74, .68))


# ---------------------------------------------------------------------------
# 5. Local Pubs: Charterhouse Arms, The Star, Rose & Crown, Inn on the Lake, Three Lions
# ---------------------------------------------------------------------------

def _broad_roof(batch, poly, eaves, rise, material, tint, depth=4.2, overhang=.22):
    """Pitched/hipped roof following arbitrary or concave polygons cleanly without ridge overshoot."""
    from college import broad_roof
    broad_roof(batch, poly, eaves, rise, material, tint, depth=depth, overhang=overhang)


def _quoin_window(f, u0, u1, v0, v1, trim=CHARCOAL, surround=WHITE, panes=(2, 2), extra=.10):
    """Victorian white-quoined segmental-arched window surround (signature of The Charterhouse Arms!)."""
    w = u1 - u0
    # Bold white quoined side jambs & cambered arched white lintel header.
    f.box("plain", u0 - .18, u0 + .02, v0 - .04, v1 + .06, 0.0, .055, surround, "flrt")
    f.box("plain", u1 - .02, u1 + .18, v0 - .04, v1 + .06, 0.0, .055, surround, "flrt")
    cx = (u0 + u1) * .5
    f.polygon("plain", [(u0 - .22, v1 - .02), (u1 + .22, v1 - .02), (u1 + .22, v1 + .14),
                        (cx, v1 + .28), (u0 - .22, v1 + .14)], .055, surround)
    _sash(f, u0, u1, v0, v1, trim, surround, None, panes, extra=extra)


def charterhouse_arms(batch, b, ground, height=None):
    """The Charterhouse Arms (Deanery Rd / Chalk Rd, 419752052): warm red brick, crisp white quoins & arched window surrounds, hipped slate roof, crimson fascia and low Bargate-stone terrace wall."""
    poly, pts = _ccw_pts(b)
    _, z_hi = _edge_ground(height, pts[0], pts[1], ground)
    base = max(ground, z_hi - .18)
    # Main front along e0 (pts[0] -> pts[1], L=19.66 m, out=-109.5 deg SSW facing Deanery Road).
    d0 = pts[1] - pts[0]
    ax = d0 / np.linalg.norm(d0)
    back = np.array([-ax[1], ax[0]])
    eaves_h, rise = 6.05, 2.55

    # Split footprint conceptually: main 2-storey corner pub (left 13.4 m) + single-storey east wing (right 6.2 m) matching photo!
    main_poly = Polygon([pts[0], pts[0] + ax * 13.4, pts[0] + ax * 13.4 + back * 10.6, pts[6], pts[7], pts[8]])
    _broad_roof(batch, main_poly, base + eaves_h, rise, "slate", SLATE_DARK, depth=4.0, overhang=.22)
    # Single-storey east extension roof along right 6.2 m of e0.
    _rect_gable_building(batch, pts[0], ax, back, base, 13.2, 19.66, 0.0, 5.2,
                         3.25, 4.95, "brick_red", RED_BRICK, "slate", SLATE_DARK, ridge_along="s", gable_coping=None, hip=True)
    # Tall red-brick chimney stack on the main pub roof.
    c_main = np.array(main_poly.centroid.coords[0])
    _seated_chimney(batch, main_poly, c_main - ax * 4.5 + back * 2.5, ax, base + eaves_h, rise, 4.0, "brick_red", RED_BRICK, w=1.08, d=.58, h=1.85, pots=2)

    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        w = float(np.linalg.norm(q - p))
        if w < .2:
            continue
        f = Frame(batch, p, q - p, base)
        if i == 0:
            # Deanery Road front (19.66 m): left 13.4 m = 2-storey red brick with white quoins & crimson "THE CHARTERHOUSE" fascia!
            mw = 13.4
            f.rect("brick_red", 0.0, mw, -1.2, eaves_h, 0.0, RED_BRICK)
            # Alternating crisp white corner quoins on left & right of main 2-storey block!
            for vq in np.arange(.1, eaves_h - .2, .48):
                ql = .36 if int(vq / .48) % 2 == 0 else .22
                f.box("plain", 0.0, ql, vq, min(vq + .38, eaves_h), 0.0, .05, WHITE, "frtb")
                f.box("plain", mw - ql, mw, vq, min(vq + .38, eaves_h), 0.0, .05, WHITE, "fltb")
            _eaves_trim(f, mw, eaves_h, CHARCOAL)
            # Signature bold crimson fascia signboard ("THE CHARTERHOUSE" in gold lettering!).
            f.box("paint", .15, mw - .15, 2.75, 3.35, 0.0, .10, CHARTERHOUSE_CRIMSON, "flrtb")
            _draw_sign(f, "landmark:charterhouse_arms", mw * .5, 3.05, .122, 8.8, .38, GOLD)
            # 3 bays of tall dark-framed windows inside bold white quoined cambered surrounds (exact photo match!).
            for bi in range(3):
                cu = 1.9 + bi * 4.2
                _quoin_window(f, cu - .72, cu + .72, .88, 2.52, CHARCOAL, WHITE, (2, 2), extra=0.0)
                _quoin_window(f, cu - .68, cu + .68, 3.85, 5.38, CHARCOAL, WHITE, (2, 2), extra=.15)
            # Right single-storey extension window & white door.
            _sash(f, 14.5, 16.3, 1.05, 2.38, WHITE, WHITE, None, (3, 2), extra=.1)
            _sash(f, 17.2, 18.8, 1.05, 2.38, CHARCOAL, WHITE, None, (2, 2), extra=.1)
            # Low Bargate-stone front terrace wall (kept tight at w=0.85 inside the forecourt clear of road!).
            f.box("stone", .2, mw - .2, -.6, .78, .65, 1.05, BARGATE_WARM, "flrt")
        elif i == 8:
            # Splayed SW corner facing Chalk Road (3.39 m): white corner pilasters, vertical crimson sign panel & dark pub entrance!
            f.rect("brick_red", 0.0, w, -1.2, eaves_h, 0.0, RED_BRICK)
            f.box("plain", 0.0, .34, 0.0, eaves_h, 0.0, .055, WHITE, "fr")
            f.box("plain", w - .34, w, 0.0, eaves_h, 0.0, .055, WHITE, "fl")
            _eaves_trim(f, w, eaves_h, CHARCOAL)
            f.box("paint", .34, w - .34, 2.75, 3.35, 0.0, .10, CHARTERHOUSE_CRIMSON, "flrtb")
            f.box("paint", .55, w - .55, 3.65, 5.45, 0.0, .09, CHARTERHOUSE_CRIMSON, "flrtb")
            _draw_sign(f, "landmark:charterhouse_arms", w * .5, 4.55, .112, w - 1.3, .28, GOLD)
            f.box("paint", .65, w - .65, 0.0, 2.48, 0.0, .06, CHARCOAL, "flrt")
            f.rect("wood", .82, w - .82, .05, 2.35, .07, DARK_TIMBER)
        elif i == 7:
            # Chalk Road flank (9.76 m): 3 bays of white-quoined windows + wrapping crimson fascia!
            f.rect("brick_red", 0.0, w, -1.2, eaves_h, 0.0, RED_BRICK)
            _eaves_trim(f, w, eaves_h, CHARCOAL)
            f.box("paint", 0.0, w, 2.75, 3.35, 0.0, .10, CHARTERHOUSE_CRIMSON, "flrtb")
            for bi in range(3):
                cu = w * (bi + .5) / 3.0
                _quoin_window(f, cu - .56, cu + .56, 3.85, 5.32, CHARCOAL, WHITE, (2, 2), extra=.2)
                if bi == 1:
                    f.box("paint", cu - .72, cu + .72, 0.0, 2.48, 0.0, .08, CHARCOAL, "flrt")
                    f.rect("wood", cu - .55, cu + .55, .05, 2.34, .09, DARK_TIMBER)
                else:
                    _quoin_window(f, cu - .56, cu + .56, .88, 2.48, CHARCOAL, WHITE, (2, 2), extra=0.0)
        elif i in (3, 6):
            f.rect("brick_red", 0.0, w, -1.2, eaves_h, 0.0, RED_BRICK)
            _eaves_trim(f, w, eaves_h, CHARCOAL)


def the_star_pub(batch, b, ground, height=None):
    """The Star (17 Church St, 403694872): crisp white-painted 2-storey cottage pub, steep dark brown clay-tile roof, flower boxes under 3 upper casements, dark-framed pub front and gold-star hanging sign."""
    poly, pts = _ccw_pts(b)
    _, z_hi = _edge_ground(height, pts[0], pts[1], ground)
    base = max(ground, z_hi - .12)
    # Church Street front: e0 (pts[0]->pts[1], L=9.10 m, out=+0.8 deg East).
    d = pts[1] - pts[0]
    axis = d / np.linalg.norm(d)
    eaves_h, rise = 5.35, 3.65
    _broad_roof(batch, poly, base + eaves_h, rise, "tiles", TILE_BROWN, depth=3.6, overhang=.24)
    c = np.array(poly.centroid.coords[0])
    _seated_chimney(batch, poly, c + np.array([3.5, .5]), axis, base + eaves_h, rise, 3.6, "brick_old", RED_BRICK, w=1.02, d=.56, h=1.65, pots=2)

    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        w = float(np.linalg.norm(q - p))
        if w < .2:
            continue
        f = Frame(batch, p, q - p, base)
        f.rect("render", 0.0, w, -1.0, eaves_h, 0.0, (.97, .97, .95))
        _eaves_trim(f, w, eaves_h, BLACK)

        if i == 0:
            # Church Street front (9.10 m, exact match to Geograph 1380429!):
            f.box("paint", 0.0, w, -1.0, .38, 0.0, .035, CHARCOAL, "ft")
            # 3 white multi-pane 1st-floor casement windows with dark flower boxes & flowering greenery!
            for bi in range(3):
                cu = w * (bi + .5) / 3.0
                _sash(f, cu - .66, cu + .66, 3.60, 4.86, WHITE, WHITE, None, (3, 2), extra=.15)
                f.box("wood", cu - .72, cu + .72, 3.26, 3.55, 0.0, .24, DARK_TIMBER, "flrtb")
                f.box("hedge", cu - .68, cu + .68, 3.52, 3.68, .02, .26, (.18, .34, .14), "flrt")
                f.box("paint", cu - .58, cu + .58, 3.60, 3.74, .05, .25, (.74, .16, .34), "flrt")
            # High-contrast dark charcoal signboard with crisp gold "THE STAR" lettering!
            f.box("paint", w * .5 - 1.65, w * .5 + 1.65, 2.72, 3.16, 0.0, .06, CHARCOAL, "flrtb")
            _draw_sign(f, "landmark:the_star", w * .5, 2.94, .082, 2.9, .30, GOLD)
            # Ground floor: left dark-framed pub bay & recessed porch door + right 3-light pub window & right door!
            f.box("paint", .35, 3.45, 2.38, 2.62, 0.0, .22, CHARCOAL, "flrtb")
            _sash(f, .50, 2.10, .75, 2.32, WHITE, CHARCOAL, None, (3, 2), extra=0.0)
            f.box("paint", 2.25, 3.35, 0.0, 2.38, 0.0, .06, CHARCOAL, "flrt")
            f.rect("wood", 2.40, 3.20, .04, 2.25, .07, DARK_TIMBER)
            _sash(f, 4.35, 6.25, .75, 2.32, WHITE, CHARCOAL, CHARCOAL, (3, 2), extra=0.0)
            f.box("wood", 4.35, 6.25, .45, .72, 0.0, .22, DARK_TIMBER, "flrtb")
            f.box("paint", 7.35, 8.55, 0.0, 2.38, 0.0, .06, CHARCOAL, "flrt")
            f.rect("wood", 7.50, 8.40, .04, 2.25, .07, DARK_TIMBER)
            # Iconic hanging gold-star pub sign on wrought-iron bracket at top left!
            _hanging_pub_sign(f, 1.45, 4.65, .76, .92, FOREST_GREEN, GOLD, "landmark:the_star", GOLD)
        elif w >= 8.0 and i in (2, 8):
            for bi in range(min(3, int(w / 4.5))):
                cu = w * (bi + .5) / min(3, int(w / 4.5))
                _sash(f, cu - .58, cu + .58, 3.65, 4.88, WHITE, WHITE, None, (2, 2), extra=.3)


def rose_and_crown_pub(batch, b, ground, height=None):
    """The Rose & Crown (4 Mill Lane, 403382370): crisp white-painted pub, deep navy plinth & window frames, projecting right bay window & black hood, arched wall plaque and hanging Rose & Crown sign."""
    poly, pts = _ccw_pts(b)
    _, z_hi = _edge_ground(height, pts[13], pts[0], ground)
    base = max(ground, z_hi - .12)
    # Mill Lane front: e13 (pts[13]->pts[0], L=10.97 m, out=-100.0 deg S).
    d = pts[0] - pts[13]
    axis = d / np.linalg.norm(d)
    eaves_h, rise = 5.55, 2.75
    _broad_roof(batch, poly, base + eaves_h, rise, "slate", SLATE_DARK, depth=3.6, overhang=.22)
    c = np.array(poly.centroid.coords[0])
    _seated_chimney(batch, poly, c + axis * 3.2, axis, base + eaves_h, rise, 3.6, "brick_old", RED_BRICK, w=.96, d=.52, h=1.55, pots=2)

    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        w = float(np.linalg.norm(q - p))
        if w < .2:
            continue
        f = Frame(batch, p, q - p, base)
        f.rect("render", 0.0, w, -1.0, eaves_h, 0.0, (.97, .97, .95))
        f.box("paint", 0.0, w, -1.0, .52, 0.0, .04, NAVY, "ft")
        _eaves_trim(f, w, eaves_h, BLACK)

        if i == 13:
            # Mill Lane main facade (10.97 m, exact match to September 2015 photo!):
            # Right projecting pub bay window + recessed pub door under bold black flat hood (u = 6.2..10.4)!
            f.box("paint", 6.15, 10.45, 2.55, 2.90, 0.0, .58, BLACK, "flrtb")
            # Recessed door (u = 6.3..7.4) + projecting ground-floor navy-framed bay window (u = 7.5..10.3)!
            f.box("paint", 6.35, 7.45, 0.0, 2.52, 0.0, .06, NAVY, "flrt")
            f.rect("wood", 6.50, 7.30, .04, 2.38, .07, DARK_TIMBER)
            f.box("render", 7.55, 10.25, -.6, .82, 0.0, .48, (.97, .97, .95), "flr")
            f.box("paint", 7.52, 10.28, -.6, .48, 0.0, .50, NAVY, "flrt")
            f.box("paint", 7.52, 10.28, .80, 2.55, 0.0, .48, NAVY, "flr")
            f.rect("inside", 7.68, 10.12, .90, 2.44, .49, (.09, .09, .10))
            f.rect("shopglass", 7.68, 10.12, .90, 2.44, .515)
            for mu in (8.45, 9.35):
                f.box("paint", mu - .04, mu + .04, .85, 2.52, .48, .54, NAVY, "flr")
            # Projecting white 1st-floor canted bay window directly above (u = 7.4..10.1, v = 3.25..5.15)!
            f.box("render", 7.45, 10.15, 3.20, 5.20, 0.0, .42, (.97, .97, .95), "flrb")
            _sash(f.shifted(0.0, 0.0, .42), 7.62, 9.98, 3.45, 4.98, NAVY, NAVY, NAVY, (3, 2), extra=.15)
            # Left bays: 2 navy-framed ground sashes + 2 upper sashes + arched black Rose & Crown wall plaque!
            for cu in (1.45, 4.35):
                _sash(f, cu - .52, cu + .52, .98, 2.28, NAVY, NAVY, None, (2, 2), extra=0.0)
                _sash(f, cu - .52, cu + .52, 3.55, 4.92, NAVY, NAVY, None, (2, 2), extra=.15)
            # Arched black & red Rose & Crown wall plaque between upper left windows + "THE ROSE & CROWN" sign!
            f.box("paint", 2.42, 3.38, 3.45, 4.78, 0.0, .06, BLACK, "flrtb")
            f.rect("paint", 2.66, 3.14, 3.85, 4.42, .072, (.55, .04, .05))
            f.box("plain", 1.85, 4.05, 2.75, 3.12, 0.0, .05, CREAM, "flrtb")
            _draw_sign(f, "landmark:rose_crown", 2.95, 2.94, .072, 2.0, .24, CHARCOAL)
            # Hanging Rose & Crown pub sign on black iron bracket at top right!
            _hanging_pub_sign(f, 10.2, 4.45, .82, .96, BLACK, (.55, .04, .05), "landmark:rose_crown", GOLD)
        elif i in (0, 12) and w >= 6.0:
            for cu in (w * .33, w * .67):
                _sash(f, cu - .50, cu + .50, 3.55, 4.85, NAVY, NAVY, None, (2, 2), extra=.2)


def _sides(batch, poly, whole, base):
    """A frame for each wall of one part of a building, with its width and whether it's on the outside of the whole."""
    ring = np.array((poly if poly.exterior.is_ccw else poly.reverse()).exterior.coords)
    for p, q in zip(ring[:-1], ring[1:]):
        w = float(np.linalg.norm(q - p))
        if w > .25:
            f = Frame(batch, p, q - p, base)
            yield f, w, not whole.buffer(-.05).contains(Point(f.at(w / 2, 0, .4)[:2]))


def _seated_chimney(batch, poly, pos, axis, eaves_z, rise, depth, mat, tint, **size):
    """A chimney on a broad roof, moved inside the walls if need be, and standing on whatever height the roof has reached there."""
    inner = poly.buffer(-1.3)
    at = Point(pos)
    at = at if inner.contains(at) else shapely.ops.nearest_points(inner, at)[0]
    _chimney(batch, np.array(at.coords[0]), axis, eaves_z + rise * min(1.0, poly.exterior.distance(at) / depth), mat, tint, **size)


def inn_on_the_lake(batch, b, ground, height=None):
    """The Inn on the Lake: a white Regency house with a low hipped slate roof towards the road (Geograph 1459694), and red-brick wings over cream ground floors behind it (Geograph 2050455)."""
    poly, pts = _ccw_pts(b)
    base = max(ground, _edge_ground(height, pts[0], pts[2], ground)[1] - .35)
    corner, along_, deep = pts[3], pts[2] - pts[3], pts[4] - pts[3]
    along_, deep = along_ / np.linalg.norm(along_), deep / np.linalg.norm(deep)
    front = Polygon([corner, corner + along_ * 12.4, corner + along_ * 12.4 + deep * 10.2, corner + deep * 10.2]).buffer(.05, join_style="mitre")
    house, wings = poly.intersection(front), polygons(poly.difference(front))
    tall, white = 6.7, (.97, .97, .94)
    _broad_roof(batch, house, base + tall, 2.3, "slate", SLATE_DARK, depth=4.9, overhang=.5)
    for spot in (corner + along_ * 3.4 + deep * 5, corner + along_ * 9.6 + deep * 6):
        _seated_chimney(batch, house, spot, along_, base + tall, 2.3, 4.9, "render", white, w=1.2, d=.6, h=2.0, pots=3)
    for f, w, outside in _sides(batch, house, poly, base):
        f.rect("render", 0, w, -1.8, tall, 0, white), f.box("plain", -.4, w + .4, tall - .16, tall, 0, .48, WHITE, "fb")
        if not outside or w < 6:
            continue
        # Three bays, the middle one of the road front with a bow window under a tented canopy, and the sign above it.
        road = abs(f.u[:2] @ along_) > .9
        for k, cu in enumerate((w * .18, w * .5, w * .82)):
            if road and k == 1:
                for a0, a1 in ((-1.5, -.75), (-.75, .75), (.75, 1.5)):
                    out0, out1 = (.05 if abs(a0) > 1 else .85), (.05 if abs(a1) > 1 else .85)
                    f.quad("render", [(cu + a0, -1.2, out0), (cu + a1, -1.2, out1), (cu + a1, .55, out1), (cu + a0, .55, out0)], white)
                    f.quad("glass", [(cu + a0, .55, out0), (cu + a1, .55, out1), (cu + a1, 2.6, out1), (cu + a0, 2.6, out0)], (.8, .84, .88), [(0, 0), (1, 0), (1, 1), (0, 1)], extra=.02)
                    f.quad("lead", [(cu + a0 * 1.12, 2.6, out0 + .18), (cu + a1 * 1.12, 2.6, out1 + .18), (cu + a1 * .7, 3.15, 0), (cu + a0 * .7, 3.15, 0)], (.5, .55, .55))
                for u, out in ((-1.5, .05), (-.75, .85), (0, .85), (.75, .85), (1.5, .05)):
                    f.box("plain", cu + u - .05, cu + u + .05, .55, 2.6, out - .02, out + .05, WHITE, "flr")
                f.box("plain", cu - 1.5, cu + 1.5, 3.75, 5.15, 0, .08, (.90, .90, .86), "flrtb"), f.box("plain", cu - 1.58, cu + 1.58, 5.15, 5.24, 0, .10, CHARCOAL, "ftb")
                _draw_sign(f, "landmark:inn_lake", cu, 4.45, .102, 2.7, .84, CHARCOAL)
            else:
                _sash(f, cu - .62, cu + .62, .75, 2.75, CHARCOAL, WHITE, None, (3, 4), extra=.05), _sash(f, cu - .6, cu + .6, 3.85, 5.5, CHARCOAL, WHITE, None, (3, 3), extra=.15)
    low = 5.0
    for wing in wings:
        if wing.area < 8:
            continue
        _broad_roof(batch, wing, base + low, 3.3, "tiles", CLOISTER_TILE, depth=4.4, overhang=.35)
        _seated_chimney(batch, wing, wing.representative_point().coords[0], along_, base + low, 3.3, 4.4, "brick_red", RED_BRICK, w=1.08, d=.56, h=1.65, pots=2)
        for f, w, outside in _sides(batch, wing, poly, base):
            f.rect("render", 0, w, -1.8, 2.75, 0, CREAM), f.rect("brick_red", 0, w, 2.75, low, 0, RED_BRICK), f.box("plain", 0, w, 2.7, 2.82, 0, .05, WHITE, "ftb")
            if not outside:
                continue
            _eaves_trim(f, w, low, WHITE)
            n = max(1, round(w / 4.3)) if w > 3 else 0
            for k in range(n):
                cu = w * (k + .5) / n
                _sash(f, cu - .7, cu + .7, .7, 2.35, WHITE, CREAM, None, (3, 2), extra=0.0)
                # Half dormers break through the eaves over every other window.
                if k % 2 == 0 and w > 7:
                    f.polygon("tiles", [(cu - 1.25, low - .1), (cu + 1.25, low - .1), (cu, low + 1.75)], .05, (.80, .58, .46))
                    for sgn in (-1, 1):
                        _outward_tri(batch, "tiles", [f.at(cu + sgn * 1.45, low - .2, .22), f.at(cu, low + 1.9, .22), f.at(cu, low + 1.9, -2.4)], f.u * sgn + f.v, CLOISTER_TILE)
                    _sash(f, cu - .62, cu + .62, 3.45, 5.15, CHARCOAL, WHITE, None, (2, 3), extra=.2)
                else:
                    _sash(f, cu - .62, cu + .62, 3.2, 4.55, CHARCOAL, WHITE, None, (2, 2), extra=.2)


def three_lions_pub(batch, b, ground, height=None):
    """The Three Lions: a whitewashed cottage pub with a black plinth, a tall gable beside a range with its roof along the road, and a low extension with a black boarded gable (Geograph 1457559)."""
    poly, pts = _ccw_pts(b)
    base = max(ground, _edge_ground(height, pts[0], pts[6], ground)[1] - .18)
    a = (pts[6] - pts[5]) / np.linalg.norm(pts[6] - pts[5])
    back, white = np.array([-a[1], a[0]]), (.97, .97, .95)
    def wing(origin, wide, deep, eaves, ridge, along_road, roof, tint):
        frames = _rect_gable_building(batch, origin, a, back, base, 0, wide, 0, deep, eaves, ridge, "render", white, roof, tint, ridge_along="s" if along_road else "t", gable_coping=None)
        for f, w in ((frames["front"], wide), (frames["right"], deep), (frames["left"], deep), (frames["back"], wide)):
            f.box("paint", 0, w, -1.0, .42, 0, .035, BLACK, "ft")
        for tag in ("left", "right") if along_road else ("front", "back"):
            f, w = frames[tag], deep if along_road else wide
            for u0, v0, u1, v1 in ((-.15, eaves - .12, w / 2, ridge + .08), (w / 2, ridge + .08, w + .15, eaves - .12)):
                f.quad("plain", [(u0, v0 - .2, .14), (u1, v1 - .2, .14), (u1, v1 + .05, .14), (u0, v0 + .05, .14)], BLACK)
        for tag in ("front", "back") if along_road else ("left", "right"):
            _eaves_trim(frames[tag], wide if along_road else deep, eaves, BLACK)
        return frames["front"]
    gable = wing(pts[5], 5.4, 8.8, 4.3, 7.5, False, "tiles", CLOISTER_TILE)
    range_ = wing(pts[5] + a * 5.4, 4.95, 5.5, 4.5, 7.0, True, "tiles", CLOISTER_TILE)
    low = wing(pts[1], 5.05, 7.4, 2.9, 4.7, False, "slate", SLATE_DARK)
    built = unary_union([Polygon([o, o + a * w, o + a * w + back * d, o + back * d]) for o, w, d in ((pts[5], 5.4, 8.8), (pts[5] + a * 5.4, 4.95, 5.5), (pts[1], 5.05, 7.4))])
    for rest in polygons(poly.difference(built.buffer(.05))):
        if rest.area > 6:
            _broad_roof(batch, rest, base + 3.4, 2.2, "tiles", CLOISTER_TILE, depth=3.0, overhang=.2)
            for f, w, outside in _sides(batch, rest, poly, base):
                f.rect("render", 0, w, -1.0, 3.4, 0, white)
                if outside and w > 3:
                    _sash(f, w / 2 - .6, w / 2 + .6, 1.0, 2.2, CHARCOAL, WHITE, None, (2, 2), extra=.1)
    _chimney(batch, pts[5] + a * 5.5 + back * 2.7, a, base + 7.2, "brick_red", RED_BRICK, w=1.05, d=.6, h=1.7, pots=3)
    # The tall gable, with a window under its point and one beside the door.
    _sash(gable, 1.9, 3.5, 3.0, 4.2, CHARCOAL, BLACK, None, (3, 2), extra=.15), _sash(gable, .6, 2.2, .8, 2.1, CHARCOAL, BLACK, None, (3, 2), extra=0.0)
    gable.box("paint", 3.3, 4.35, 0, 2.1, 0, .06, BLACK, "flrt")
    # The range, with its name in gold letters over the bar windows.
    range_.box("paint", .3, 4.6, 2.35, 2.55, 0, .35, BLACK, "flrtb"), _sash(range_, .5, 4.4, .8, 2.2, CHARCOAL, BLACK, None, (6, 2), extra=0.0)
    _draw_sign(range_, "landmark:three_lions", 2.45, 3.4, .03, 3.2, .62, GOLD)
    _hanging_pub_sign(range_, 4.6, 4.0, .78, 1.05, BURGUNDY, WHITE, "landmark:three_lions", WHITE)
    low.polygon("wood", [(-.1, 2.75), (5.15, 2.75), (2.52, 4.78)], .05, (.05, .045, .04)), low.box("paint", 1.2, 3.8, .9, 2.2, 0, .05, BLACK, "flrtb")
    # Hanging baskets in full flower.
    rng = random.Random(b["id"])
    for f, u in ((gable, .25), (gable, 2.8), (gable, 4.9), (range_, 1.4), (range_, 3.6), (low, .5), (low, 4.5)):
        at = f.at(u, 2.35, .45)
        shrub(batch, "red", at[:2], at[2] - .35, .7, .62, rng, cards=7)


# ---------------------------------------------------------------------------
# 6. Catteshall Mill, Farncombe Boat House, Godalming Wharf, Town Bridge & Catteshall Lock
# ---------------------------------------------------------------------------

def catteshall_mill_tower(batch, b, ground, height=None):
    """Catteshall Mill 3-storey Victorian red-brick tower (403943772): dentil brick frieze, stone-coped parapet, rooftop glazed lantern, arched industrial windows and 3-storey stair window (Geograph 5535835 & 1377185)."""
    poly, pts = _ccw_pts(b)
    base = ground - .10
    # It stands on the river bank, below the road, so it's taller than it looks from there.
    wall_h = max(10.65, b["ridge"] - base)
    # Flat roof behind stone-coped brick parapet + white glazed rooftop clerestory lantern!
    c = np.array(poly.centroid.coords[0])
    t = earcut.triangulate_float64(pts, np.array([len(pts)], "u4")).reshape(-1, 3)
    v = np.column_stack([pts, np.full(len(pts), base + wall_h - .35)])
    face = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    t[face[:, 2] < 0] = t[face[:, 2] < 0][:, [0, 2, 1]]
    batch.add("lead", v, [[0.0, 0.0, 1.0]] * len(pts), pts, t, (.34, .35, .37))
    # Glazed rooftop lantern (4.8 m x 2.6 m x 1.55 m tall).
    ax_l = (pts[1] - pts[0]) / np.linalg.norm(pts[1] - pts[0])
    perp_l = np.array([-ax_l[1], ax_l[0]])
    _rect_gable_building(batch, c - ax_l * 2.4 - perp_l * 1.3, ax_l, perp_l, base + wall_h - .35,
                         0.0, 4.8, 0.0, 2.6, 1.15, 1.75, "glass", (.85, .90, .94), "glass", (.85, .90, .94),
                         ridge_along="s", gable_coping=None, hip=False)

    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        w = float(np.linalg.norm(q - p))
        if w < .2:
            continue
        f = Frame(batch, p, q - p, base)
        f.rect("brick_red", 0.0, w, -1.0, wall_h, 0.0, RED_BRICK)
        # Signature corbelled sawtooth/dentil brick frieze + pale stone parapet coping!
        f.box("brick_red", -.06, w + .06, wall_h - 1.35, wall_h - 1.05, 0.0, .14, (.88, .66, .54), "flrtb")
        for du in np.arange(.25, w - .2, .45):
            f.box("brick_red", du - .10, du + .10, wall_h - 1.55, wall_h - 1.35, 0.0, .16, (.86, .64, .52), "flrb")
        f.box("ashlar", -.08, w + .08, wall_h - .12, wall_h + .14, -.12, .16, ASHLAR_TRIM, "flrtb")

        if i in (0, 2):
            # Wide 11.3 m faces (facing Catteshall Road & river): 4 bays x 3 floors of wide arched white industrial multi-pane windows (Geograph 1377185)!
            for bi in range(4):
                cu = w * (bi + .5) / 4.0
                for lv0, lv1 in ((.85, 2.85), (3.95, 5.95), (7.05, 8.95)):
                    _sash(f, cu - .92, cu + .92, lv0, lv1, WHITE, RED_BRICK, RED_BRICK, (4, 3), arched=True, extra=.15)
        else:
            # Narrow 9.8 m end walls: GIANT 3-STOREY TALL ARCHED INDUSTRIAL STAIRCASE WINDOW (Geograph 5535835 right side)!
            _sash(f, w * .5 - 1.45, w * .5 + 1.45, .95, 9.15, WHITE, RED_BRICK, RED_BRICK, (4, 9), arched=True, extra=.10)


def catteshall_mill_range(batch, b, ground, height=None):
    """Catteshall Mill single-storey red-brick range (403943774): dark-slate roof, road-facing brick gable and broad buff-brick arches over white doors & windows (Geograph 5535835)."""
    poly, pts = _ccw_pts(b)
    _, z_hi = _edge_ground(height, pts[0], pts[2], ground)
    base = max(ground, z_hi - .18)
    d = pts[1] - pts[0]
    axis = d / np.linalg.norm(d)
    eaves_h, rise = 3.45, 2.85
    _broad_roof(batch, poly, base + eaves_h, rise, "slate", SLATE_DARK, depth=4.2, overhang=.22)
    buff_arch = (.94, .85, .64)

    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        w = float(np.linalg.norm(q - p))
        if w < .2:
            continue
        f = Frame(batch, p, q - p, base)
        f.rect("brick_red", 0.0, w, -1.0, eaves_h, 0.0, RED_BRICK)
        _eaves_trim(f, w, eaves_h, CHARCOAL)
        if i == 0:
            # The end by Catteshall Road (Geograph 5535835): brick parapet gable + broad yellow-buff-brick arches!
            f.polygon("brick_red", [(0.0, eaves_h - .05), (9.4, eaves_h - .05), (4.7, eaves_h + 3.4)], .04, RED_BRICK)
            for a0, a1 in (((-.08, eaves_h - .05), (4.7, eaves_h + 3.47)), ((4.7, eaves_h + 3.47), (9.48, eaves_h - .05))):
                f.quad("ashlar", [(a0[0], a0[1], .08), (a1[0], a1[1], .08), (a1[0], a1[1] + .16, .08), (a0[0], a0[1] + .16, .08)], ASHLAR_TRIM)
            for sgn in (-1, 1):
                _outward_tri(batch, "slate", [f.at(4.7 + sgn * 4.7, eaves_h - .05, 0), f.at(4.7, eaves_h + 3.4, 0), f.at(4.7, eaves_h + 3.4, -5.5)], f.u * sgn + f.v, SLATE_DARK)
            # A broad arch of yellow brick over the door and another over the window.
            for cu in (2.4, 6.6):
                bow = [(cu + np.cos(t) * 1.7, 2.45 + np.sin(t) * .75) for t in np.linspace(np.pi, 0, 9)]
                for (x0, y0), (x1, y1) in zip(bow[:-1], bow[1:]):
                    f.quad("brick_old", [(x0, y0, .05), (x1, y1, .05), (x1, y1 + .36, .05), (x0, y0 + .36, .05)], buff_arch)
            f.box("paint", 1.75, 3.05, 0.0, 2.35, 0.0, .06, WHITE, "flrt")
            _sash(f, 5.7, 7.5, .95, 2.45, WHITE, buff_arch, buff_arch, (3, 3), arched=True, extra=.10)
            for cu in (11.2, 13.9):
                _sash(f, cu - .78, cu + .78, 1.05, 2.40, WHITE, buff_arch, buff_arch, (3, 2), arched=True, extra=.10)
        elif i == 1:
            for cu in (w * .2, w * .5, w * .8):
                _sash(f, cu - .72, cu + .72, 1.05, 2.35, WHITE, buff_arch, buff_arch, (3, 2), arched=True, extra=.10)
        elif w >= 10.0:
            for bi in range(3):
                cu = w * (bi + .5) / 3.0
                _sash(f, cu - .75, cu + .75, 1.05, 2.35, WHITE, buff_arch, buff_arch, (3, 2), arched=True, extra=.15)


def _narrowboat(batch, centre_xy, ax, water_z, hull_col, cabin_col, roof_col=(.38, .12, .10), length=12.5, beam=2.05):
    """Compact traditional painted English canal narrowboat (~60 tris) moored on the Wey Navigation."""
    f = Frame(batch, np.asarray(centre_xy, float) - ax * (length * .5), ax, water_z)
    hb = beam * .5
    # Black/dark hull with pointed bow & stern decks.
    _solid_box(f, "paint", 1.8, length - 1.8, -.15, .52, -hb, hb, hull_col)
    # Tapered bow & stern triangles.
    for x_base, x_tip in ((length - 1.8, length), (1.8, 0.0)):
        _outward_tri(batch, "paint", [f.at(x_base, .52, -hb), f.at(x_base, .52, hb), f.at(x_tip, .62, 0.0)], (0, 0, 1), hull_col)
        for sgn in (-1, 1):
            _outward_quad(batch, "paint", [f.at(x_base, -.15, sgn * hb), f.at(x_tip, -.05, 0.0), f.at(x_tip, .62, 0.0), f.at(x_base, .52, sgn * hb)],
                          f.w * sgn, hull_col)
    # Painted cabin superstructure + red/green cabin roof + white-trimmed brass portholes/windows!
    c0, c1 = 2.6, length - 2.9
    _solid_box(f, "paint", c0, c1, .52, 1.55, -(hb - .14), hb - .14, cabin_col)
    _solid_box(f, "paint", c0 - .05, c1 + .05, 1.55, 1.68, -(hb - .22), hb - .22, roof_col)
    for wu in np.linspace(c0 + 1.0, c1 - 1.0, 4):
        for sgn in (-1, 1):
            if sgn < 0:
                sf = f.shifted(length, 0.0, sgn * (hb - .12))
                sf.u, sf.w = -f.u, -f.w
                u_m = length - wu
            else:
                sf = f.shifted(0.0, 0.0, sgn * (hb - .12))
                u_m = wu
            sf.rect("glass", u_m - .36, u_m + .36, .88, 1.32, .02, DARK_GLASS, [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)


def farncombe_boathouse(batch, b, ground, height=None):
    """Farncombe Boat House (Catteshall Rd, 258076739): white timber-clad canal-side boathouse, dark workshop with lifebuoy rings, timber mooring deck and moored traditional narrowboats (Geograph 7272640)."""
    poly, pts = _ccw_pts(b)
    base = ground
    # Long canal-side axis along e9/e10 (NE->SW, ~39 m, out=130 deg NW toward the navigation channel!).
    d = pts[10] - pts[9]
    axis = d / np.linalg.norm(d)
    eaves_h, rise = 3.25, 1.25
    _poly_roof_ridge(batch, poly, base + eaves_h, rise, axis, "lead", (.28, .30, .33), hip=False)

    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        w = float(np.linalg.norm(q - p))
        if w < .2:
            continue
        f = Frame(batch, p, q - p, base)
        # Concrete canal-bank plinth + crisp white timber-clad boathouse walls + black eaves fascia (Geograph 7272640!).
        f.rect("concrete", 0.0, w, -1.2, .75, 0.0, (.68, .66, .62))
        wall_col = (.96, .96, .94) if i in (7, 9, 10) else (.26, .18, .13)
        wall_mat = "render" if i in (7, 9, 10) else "wood"
        f.rect(wall_mat, 0.0, w, .75, eaves_h, 0.0, wall_col)
        _eaves_trim(f, w, eaves_h, BLACK)
        if i in (7, 9, 10) and w >= 12.0:
            n_w = max(3, int(w / 4.2))
            for wi in range(n_w):
                cu = w * (wi + .5) / n_w
                _sash(f, cu - .56, cu + .56, 1.45, 2.55, WHITE, WHITE, None, (2, 2), extra=.1)
            if i == 10:
                f.box("paint", w * .5 - 2.2, w * .5 + 2.2, 2.65, 3.22, 0.0, .08, NAVY, "flrtb")
                _draw_sign(f, "landmark:farncombe_boats", w * .5, 2.94, .102, 4.0, .48, WHITE)
        elif i == 1:
            # Dark timber boat-yard end facing Catteshall Road with two orange-and-white lifebuoy rings (Geograph 7272640!).
            ang = np.linspace(0, 2 * np.pi, 11)[:-1]
            for lu in (w * .36, w * .64):
                f.polygon("paint", [(lu + .34 * np.cos(t), 2.15 + .34 * np.sin(t)) for t in ang], .04, (.85, .28, .08))
                f.polygon("plain", [(lu + .18 * np.cos(t), 2.15 + .18 * np.sin(t)) for t in ang], .06, (.26, .18, .13))

    # Three moored painted narrowboats ("Viking", "Saxon", "Roman") alongside the boathouse on the Wey Navigation!
    out_water = np.array([axis[1], -axis[0]])  # Points SE/NW? Check: e9/e10 has out ~130 deg NW!
    # pts[10]->pts[0] goes SW, so (-axis[1], axis[0]) is SE; (axis[1], -axis[0]) is NW (into the navigation water!).
    boat_ax = -axis
    water_z = base - .65
    for k, (off_s, off_w, hcol, ccol, rcol) in enumerate((
        (6.0, 3.2, NAVY, NAVY, (.42, .14, .10)),
        (19.5, 3.3, FOREST_GREEN, FOREST_GREEN, (.38, .12, .10)),
        (32.5, 3.2, BLACK, BURGUNDY, (.28, .22, .18)),
    )):
        bxy = pts[9] + axis * off_s + out_water * off_w
        wz = float(height.water(np.array([bxy]))[0]) if height is not None and hasattr(height, "water") else water_z
        _narrowboat(batch, bxy, boat_ax, wz, hcol, ccol, rcol, length=11.5, beam=2.0)


def godalming_wharf_building(batch, b, ground, height=None):
    """Godalming Wharf historic warehouse (952336130): dark weatherboarded timber & red-brick wharf building with steep hipped dark clay-tile roof and moored narrowboats (Geograph 629169)."""
    poly, pts = _ccw_pts(b)
    base = ground
    d = pts[2] - pts[1]
    axis = d / np.linalg.norm(d)
    eaves_h, rise = 3.45, 3.25
    _broad_roof(batch, poly, base + eaves_h, rise, "tiles", TILE_BROWN, depth=3.4, overhang=.24)
    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        w = float(np.linalg.norm(q - p))
        if w < .2:
            continue
        f = Frame(batch, p, q - p, base)
        f.rect("brick_old", 0.0, w, -.8, 1.35, 0.0, (.78, .56, .46))
        f.rect("wood", 0.0, w, 1.35, eaves_h, 0.0, (.14, .09, .06))
        _eaves_trim(f, w, eaves_h, DARK_TIMBER)
        if w >= 12.0:
            # Wide timber wharf loading doors + warehouse windows.
            for du in (w * .32, w * .68):
                f.box("wood", du - 1.15, du + 1.15, 0.0, 2.55, 0.0, .06, (.11, .07, .05), "flrt")
            _sash(f, w * .5 - .65, w * .5 + .65, 1.45, 2.65, WHITE, DARK_TIMBER, None, (2, 2), extra=0.0)
    # Two moored narrowboats floating cleanly in the Godalming Wharf water basin (+9 m NE of the warehouse)!
    out_basin = np.array([axis[1], -axis[0]])
    for off_s, hcol, ccol in ((5.0, FOREST_GREEN, FOREST_GREEN), (17.5, BLACK, BURGUNDY)):
        bxy = pts[1] + axis * off_s + out_basin * 9.0
        wz = float(height.water(np.array([bxy]))[0]) if height is not None and hasattr(height, "water") else base - 1.25
        _narrowboat(batch, bxy, axis, wz, hcol, ccol, (.32, .12, .10), length=11.0, beam=2.0)


def river_features(batch, layout, height, tile):
    """Custom riverside landmarks: Town Bridge Georgian brick arches & stone cutwaters (Geograph 8171198) and Catteshall Lock timber gates & narrowboats (Geograph 751623)."""
    rails = []
    # 1. Town Bridge (Bridge Road over River Wey, centre (302.8, 244.5), spans tile (1, 0) & (1, 1)):
    #    Add Georgian pale-stone triangular cutwaters, brick arch soffits, circular brick spandrel roundels & pale-stone string course!
    tb_p0 = np.array([298.8, 228.5])
    tb_p1 = np.array([306.8, 260.5])
    tb_mid = (tb_p0 + tb_p1) * .5
    if tile.buffer(35).contains(Point(tb_mid)):
        with batch.whole(tb_mid):
            ax = (tb_p1 - tb_p0) / np.linalg.norm(tb_p1 - tb_p0)
            side_v = np.array([ax[1], -ax[0]])  # Points ESE (downstream); -side_v points WNW (upstream)
            L = float(np.linalg.norm(tb_p1 - tb_p0))
            br = min(height.bridges, key=lambda b: b.path.distance(Point(tb_mid))) if getattr(height, "bridges", None) else None
            deck_z = float(br.height(np.array([tb_mid]))[0]) if br is not None else float(height(np.array([tb_mid]))[0])
            water_z = float(height.water(np.array([tb_mid]))[0]) if hasattr(height, "water") else deck_z - 3.35
            h_spandrel = max(2.2, deck_z - water_z + .12)
            half_w = (br.half + .04) if br is not None else 5.45
            ang_r = np.linspace(0, 2 * np.pi, 13)[:-1]
            for sgn in (1, -1):
                p_a = tb_p0 + side_v * (sgn * half_w) if sgn > 0 else tb_p1 + side_v * (sgn * half_w)
                d_f = ax if sgn > 0 else -ax
                f = Frame(batch, p_a, d_f, water_z)
                # Pale-stone string course / cornice band running full length below the red-brick parapet (Geograph 8171198!).
                f.box("ashlar", 0.0, L, h_spandrel - .18, h_spandrel + .12, 0.0, .30, ASHLAR_TRIM, "flrtb")
                # Three semicircular Georgian brick arches & dark recessed arch shadows + two triangular pale-stone cutwaters + brick roundels!
                span = L / 3.0
                for ai in range(3):
                    cu = (ai + .5) * span
                    ar = span * .38
                    arch_h = min(ar * .48, max(.9, h_spandrel - 1.05))
                    arch = [(cu + ar * np.cos(t), .65 + arch_h * np.sin(t)) for t in np.linspace(0, np.pi, 11)]
                    # Dark recessed arch void + raised red-brick voussoir ring.
                    f.polygon("inside", [(cu - ar, -.5), (cu + ar, -.5), *arch], .06, (.03, .035, .04))
                    o_arch = [(cu + (ar + .42) * np.cos(t), .65 + (arch_h + .40) * np.sin(t)) for t in np.linspace(0, np.pi, 11)]
                    for a0, a1, b0, b1 in zip(arch[:-1], arch[1:], o_arch[:-1], o_arch[1:]):
                        f.quad("brick_red", [(a0[0], a0[1], .12), (a1[0], a1[1], .12), (b1[0], b1[1], .12), (b0[0], b0[1], .12)], (.86, .52, .42))
                    if ai < 2:
                        # Triangular projecting pale-stone cutwater pier rising from the river + circular brick roundel directly above!
                        pu = (ai + 1) * span
                        cw_h = max(.95, h_spandrel - 1.55)
                        f.quad("ashlar", [(pu - .62, -.6, 0.0), (pu, -.6, 1.02), (pu, cw_h, 1.02), (pu - .62, cw_h, 0.0)], ASHLAR_TRIM)
                        f.quad("ashlar", [(pu, -.6, 1.02), (pu + .62, -.6, 0.0), (pu + .62, cw_h, 0.0), (pu, cw_h, 1.02)], ASHLAR_TRIM)
                        _outward_tri(batch, "ashlar", [f.at(pu - .64, cw_h, 0.0), f.at(pu, cw_h, 1.04), f.at(pu, cw_h + .78, .08)], f.w + f.v - f.u * .5, ASHLAR_TRIM)
                        _outward_tri(batch, "ashlar", [f.at(pu, cw_h, 1.04), f.at(pu + .64, cw_h, 0.0), f.at(pu, cw_h + .78, .08)], f.w + f.v + f.u * .5, ASHLAR_TRIM)
                        # Circular brick roundel above the cutwater (exact signature detail in Geograph 8171198!).
                        ry = min(h_spandrel - .58, cw_h + .95)
                        f.polygon("brick_red", [(pu + .52 * np.cos(t), ry + .52 * np.sin(t)) for t in ang_r], .14, (.82, .46, .36))
                        f.polygon("ashlar", [(pu + .34 * np.cos(t), ry + .34 * np.sin(t)) for t in ang_r], .17, (.70, .66, .58))

    # 2. Catteshall Lock (Wey Navigation, OSM lock line (1012.6, 616.5) -> (1033.1, 637.1), tile (3, 2)):
    #    Brick lock chamber walls, heavy black-and-white oak balance-beam lock gates, footbridge, mooring bollards & moored narrowboat!
    lk_p0 = np.array([1012.6, 616.5])
    lk_p1 = np.array([1033.1, 637.1])
    lk_mid = (lk_p0 + lk_p1) * .5
    if tile.buffer(35).contains(Point(lk_mid)):
        with batch.whole(lk_mid):
            ax = (lk_p1 - lk_p0) / np.linalg.norm(lk_p1 - lk_p0)
            perp = np.array([-ax[1], ax[0]])
            L = float(np.linalg.norm(lk_p1 - lk_p0))
            bank_z = float(height(np.array([lk_mid + perp * 4.5]))[0])
            half_w = 2.75
            # Weathered brick & pale-stone-coped lock chamber walls along both sides of the lock.
            for sgn in (1, -1):
                p_start = lk_p0 + perp * (sgn * half_w)
                rails.append(LineString([p_start, p_start + ax * L]))
                wf = Frame(batch, p_start, ax, bank_z)
                _solid_box(wf, "brick_old", 0.0, L, -1.8, .22, -.28, .28, (.78, .58, .48))
                _solid_box(wf, "ashlar", -.04, L + .04, .22, .34, -.32, .32, ASHLAR_TRIM)
                # White-topped wooden mooring bollards along the towpath.
                for bu in (3.0, 14.5, 26.0):
                    _solid_box(wf, "wood", bu - .12, bu + .12, .20, .82, sgn * .85 - .12, sgn * .85 + .12, DARK_TIMBER)
                    _solid_box(wf, "plain", bu - .13, bu + .13, .82, .92, sgn * .85 - .13, sgn * .85 + .13, WHITE)
            # Upper & lower pairs of heavy dark-oak mitred lock gates with long WHITE-TIPPED BLACK BALANCE BEAMS (Geograph 751623!).
            for gu in (2.4, L - 2.4):
                gc = lk_p0 + ax * gu
                gf = Frame(batch, gc, perp, bank_z)
                # Gate leaves spanning across the chamber (v = -1.6..0.95).
                _solid_box(gf, "wood", -half_w, half_w, -1.6, .95, -.14, .14, (.08, .07, .06))
                # Iconic long black oak balance beams with bright WHITE counterweighted tips extending onto both banks!
                _solid_box(gf, "wood", -half_w - 2.6, -.10, .88, 1.14, -.13, .13, (.06, .06, .06))
                _solid_box(gf, "plain", -half_w - 2.6, -half_w - 1.4, .87, 1.15, -.14, .14, WHITE)
                _solid_box(gf, "wood", .10, half_w + 2.6, .88, 1.14, -.13, .13, (.06, .06, .06))
                _solid_box(gf, "plain", half_w + 1.4, half_w + 2.6, .87, 1.15, -.14, .14, WHITE)
                # Cast-iron paddle gear racks & small white gate heel-posts!
                for hu in (-half_w + .15, half_w - .15):
                    _solid_box(gf, "plain", hu - .16, hu + .16, .25, 1.32, -.16, .16, WHITE)
                _solid_box(gf, "metal", -.9, -.75, .95, 1.75, -.08, .08, CHARCOAL)
                _solid_box(gf, "metal", .75, .9, .95, 1.75, -.08, .08, CHARCOAL)
            # Narrow wooden lock-gate footbridge at the lower gate.
            bf = Frame(batch, lk_p0 + ax * (L - 1.5), perp, bank_z)
            _solid_box(bf, "wood", -half_w - .4, half_w + .4, .32, .44, -.45, .45, WEATHERED_OAK)
            _solid_box(bf, "wood", -half_w - .4, half_w + .4, 1.25, 1.35, .40, .48, WEATHERED_OAK)
            # Moored traditional narrowboat waiting just upstream of Catteshall Lock!
            _narrowboat(batch, lk_p0 - ax * 10.5, ax, bank_z - .95, NAVY, FOREST_GREEN, (.40, .14, .10), length=12.0, beam=2.05)

    return rails


# ---------------------------------------------------------------------------
# 7. Westbrook House (The Meath), Godalming College & Broadwater School
# ---------------------------------------------------------------------------

def westbrook_house_meath(batch, b, ground, height=None):
    """Westbrook House / The Meath (Westbrook Rd, 385030712): grand 3-storey cream-stucco neoclassical mansion with quoined twin projecting pavilions, Diocletian thermal windows and stone balconies (Geograph 2892395)."""
    poly, pts = _ccw_pts(b)
    _, z_hi = _edge_ground(height, pts[26], pts[27], ground)
    base = max(ground, z_hi - .35)
    # Main Georgian south facade facing Westbrook Road & lawn: e26 (pts[26]->pts[27], L=38.40 m, out=-85.2 deg S!).
    d = pts[27] - pts[26]
    axis = d / np.linalg.norm(d)
    eaves_h, rise = 9.85, 2.85
    _broad_roof(batch, poly, base + eaves_h, rise, "slate", SLATE_DARK, depth=5.0, overhang=.18)
    # Tall cream-stucco Regency chimney stacks with terracotta pots.
    c = np.array(poly.centroid.coords[0])
    for off in (-12.0, 4.0, 14.0):
        _seated_chimney(batch, poly, c + axis * off, axis, base + eaves_h, rise, 5.0, "render", (.96, .93, .83), w=1.18, d=.62, h=1.85, pots=3)

    stucco = (.98, .94, .82)
    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        w = float(np.linalg.norm(q - p))
        if w < .2:
            continue
        f = Frame(batch, p, q - p, base)
        f.rect("render", 0.0, w, -1.6, eaves_h, 0.0, stucco)
        # Classical projecting cornice & solid parapet band all round the mansion!
        f.box("plain", -.08, w + .08, eaves_h - .78, eaves_h - .52, 0.0, .26, (.98, .97, .92), "flrtb")
        f.box("plain", -.04, w + .04, eaves_h - .12, eaves_h + .08, 0.0, .14, (.98, .97, .92), "flrtb")

        if i == 26:
            # Grand 38.4 m South neoclassical elevation facing Westbrook Road lawn (Geograph 2892395!):
            # Two projecting rusticated/quoined 3-storey end pavilions at u = [4.0..11.5] and u = [25.0..32.5]!
            for pu0, pu1 in ((4.0, 11.5), (25.0, 32.5)):
                pm = (pu0 + pu1) * .5
                f.box("render", pu0, pu1, -1.4, eaves_h + .45, 0.0, .75, stucco, "flrt")
                f.box("plain", pu0 - .12, pu1 + .12, eaves_h - .45, eaves_h - .15, .75, 1.02, WHITE, "flrtb")
                # Alternating crisp white rusticated quoins on both pavilion corners!
                for vq in np.arange(.2, eaves_h - .5, .52):
                    ql = .48 if int(vq / .52) % 2 == 0 else .28
                    f.box("plain", pu0, pu0 + ql, vq, min(vq + .40, eaves_h), .75, .82, WHITE, "frtb")
                    f.box("plain", pu1 - ql, pu1, vq, min(vq + .40, eaves_h), .75, .82, WHITE, "fltb")
                pf = f.shifted(0.0, 0.0, .75)
                # Top floor: iconic semicircular Diocletian thermal window!
                _sash(pf, pm - 1.25, pm + 1.25, 6.75, 8.45, WHITE, WHITE, WHITE, (3, 2), arched=True, extra=.15)
                # 1st floor: Venetian/tripartite window behind a projecting stone-balustraded balcony!
                _sash(pf, pm - 1.15, pm + 1.15, 3.65, 5.75, WHITE, WHITE, WHITE, (3, 3), extra=.15)
                pf.box("plain", pm - 1.55, pm + 1.55, 3.25, 3.50, 0.0, .72, WHITE, "flrtb")
                pf.box("plain", pm - 1.50, pm + 1.50, 4.18, 4.30, .62, .72, WHITE, "flrtb")
                for bu in np.linspace(pm - 1.40, pm + 1.40, 7):
                    pf.box("plain", bu - .06, bu + .06, 3.50, 4.20, .64, .70, WHITE, "flr")
                # Ground floor: tall glazed French doors!
                _sash(pf, pm - 1.15, pm + 1.15, .45, 2.75, WHITE, WHITE, WHITE, (3, 3), extra=0.0)
            # Recessed 4-bay classical centre between the two pavilions (u = 11.5..25.0)!
            for bi in range(4):
                cu = 11.5 + 13.5 * (bi + .5) / 4.0
                _sash(f, cu - .62, cu + .62, .65, 2.65, WHITE, WHITE, None, (2, 3), extra=.05)
                _sash(f, cu - .62, cu + .62, 3.65, 5.65, WHITE, WHITE, None, (2, 3), extra=.15)
                _sash(f, cu - .56, cu + .56, 6.85, 8.15, WHITE, WHITE, None, (2, 2), extra=.20)
        elif w >= 12.0:
            n_b = max(2, min(4, round(w / 6.0)))
            for bi in range(n_b):
                cu = w * (bi + .5) / n_b
                _sash(f, cu - .58, cu + .58, .85, 2.55, WHITE, WHITE, None, (1, 2), extra=.15)
                _sash(f, cu - .58, cu + .58, 3.75, 5.55, WHITE, WHITE, None, (1, 2), extra=.25)
                _sash(f, cu - .55, cu + .55, 6.85, 8.15, WHITE, WHITE, None, (1, 1), extra=.25)


def godalming_college_main(batch, b, ground, height=None):
    """Godalming College 1930s Neo-Georgian main building (Tuesley Lane, 158722399): 3-storey red-brick facade with central stone-pedimented pavilion, oculi, flanking 2-storey hipped wings and large white Georgian sashes (Geograph 1976990)."""
    poly, pts = _ccw_pts(b)
    base = ground - .15
    # Main long facade: e3 (47.2 m, out=71.7 deg ENE facing Tuesley Lane) & e1 (45.6 m, out=-109.5 deg WSW).
    d = pts[0] - pts[3]
    axis = d / np.linalg.norm(d)
    eaves_h, rise = 10.25, 3.45
    _poly_roof_ridge(batch, poly, base + eaves_h, rise, axis, "tiles", TILE_BROWN, hip=True)
    # Tall square red-brick boiler chimney on the right wing (Geograph 1976990!).
    _seated_chimney(batch, poly, pts[0] - axis * 6.5 - np.array([-axis[1], axis[0]]) * 6.0, axis, base + eaves_h, rise, 6.0, "brick_red", RED_BRICK, w=1.45, d=1.45, h=3.45, pots=0)

    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        w = float(np.linalg.norm(q - p))
        if w < .2:
            continue
        f = Frame(batch, p, q - p, base)
        f.rect("brick_red", 0.0, w, -1.2, eaves_h, 0.0, RED_BRICK)
        # Pale-stone classical cornice & coping parapet.
        f.box("ashlar", -.06, w + .06, eaves_h - .55, eaves_h - .30, 0.0, .20, ASHLAR_TRIM, "flrtb")
        f.box("ashlar", -.04, w + .04, eaves_h - .08, eaves_h + .12, 0.0, .14, ASHLAR_TRIM, "flrtb")

        if i in (1, 3):
            # Grand 46 m Neo-Georgian elevation with central stone-and-brick pedimented entrance pavilion (Geograph 1976990!):
            cx = w * .5
            pw = 8.4
            f.box("brick_red", cx - pw * .5, cx + pw * .5, -1.0, eaves_h + .2, 0.0, .42, RED_BRICK, "flr")
            f.polygon("brick_red", [(cx - pw * .5 - .2, eaves_h), (cx + pw * .5 + .2, eaves_h), (cx, eaves_h + 2.45)], .42, RED_BRICK)
            for a0, a1 in (((cx - pw * .5 - .25, eaves_h - .05), (cx, eaves_h + 2.55)), ((cx, eaves_h + 2.55), (cx + pw * .5 + .25, eaves_h - .05))):
                f.quad("ashlar", [(a0[0], a0[1] - .20, .54), (a1[0], a1[1] - .20, .54), (a1[0], a1[1] + .06, .54), (a0[0], a0[1] + .06, .54)], ASHLAR_TRIM)
            pf = f.shifted(0.0, 0.0, .42)
            # Stone-dressed entrance doorway + arched central 2nd-floor window flanked by two circular stone oculi!
            pf.box("ashlar", cx - 1.65, cx + 1.65, 0.0, 3.15, 0.0, .12, ASHLAR_TRIM, "flrt")
            pf.rect("inside", cx - 1.15, cx + 1.15, .04, 2.75, .13, (.08, .08, .09))
            _sash(pf, cx - 1.15, cx + 1.15, 3.85, 5.85, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (3, 3), extra=.15)
            _sash(pf, cx - 1.05, cx + 1.05, 6.75, 9.15, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (3, 3), arched=True, extra=.15)
            oc_a = np.linspace(0, 2 * np.pi, 11)[:-1]
            for ou in (cx - 2.65, cx + 2.65):
                pf.polygon("ashlar", [(ou + .68 * np.cos(t), 7.95 + .68 * np.sin(t)) for t in oc_a], .04, ASHLAR_TRIM)
                _glass_polygon(pf, [(ou + .50 * np.cos(t), 7.95 + .50 * np.sin(t)) for t in oc_a], .07, DARK_GLASS, extra=0.0)
            pf.box("paint", cx - 2.6, cx + 2.6, 3.15, 3.65, .06, .12, NAVY, "flrtb")
            _draw_sign(pf, "landmark:godalming_college", cx, 3.40, .14, 4.8, .32, WHITE)
            # Rhythmic rows of large white multi-pane Georgian classroom windows on both wings (4 bays each side x 3 floors)!
            for side_u0, side_u1 in ((1.8, cx - pw * .5 - .8), (cx + pw * .5 + .8, w - 1.8)):
                n_b = 4
                for bi in range(n_b):
                    cu = side_u0 + (side_u1 - side_u0) * (bi + .5) / n_b
                    for lv0, lv1 in ((.85, 2.85), (3.85, 5.95), (6.95, 9.05)):
                        _sash(f, cu - .95, cu + .95, lv0, lv1, WHITE, ASHLAR_TRIM, ASHLAR_TRIM, (3, 3), extra=.15)
        else:
            n_b = max(3, int(w / 5.2))
            for bi in range(n_b):
                cu = w * (bi + .5) / n_b
                for lv0, lv1 in ((.85, 2.75), (3.85, 5.85), (6.95, 8.95)):
                    _sash(f, cu - .88, cu + .88, lv0, lv1, WHITE, ASHLAR_TRIM, None, (3, 3), extra=.2)


def broadwater_school(batch, b, ground, height=None):
    """Broadwater School (Summers Rd, Farncombe, 154777558): 1950s/60s 3-storey red-brick secondary school with continuous white classroom window ribbons, 4-storey stair tower and blue doors (Geograph 831843)."""
    poly, pts = _ccw_pts(b)
    base = ground - .15
    eaves_h = 8.65
    # Low-poly clean flat/parapet roof over the 6,107 m2 multi-wing campus so it stays well under 6,000 tris!
    sp = poly.simplify(.6)
    if not sp.exterior.is_ccw:
        sp = Polygon(sp.exterior.coords[::-1])
    spts = np.array(sp.exterior.coords)[:-1]
    t = earcut.triangulate_float64(spts, np.array([len(spts)], "u4")).reshape(-1, 3)
    v = np.column_stack([spts, np.full(len(spts), base + eaves_h)])
    face = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    t[face[:, 2] < 0] = t[face[:, 2] < 0][:, [0, 2, 1]]
    batch.add("lead", v, [[0.0, 0.0, 1.0]] * len(spts), spts, t, (.32, .33, .35))

    # Central 4-storey red-brick stair & lift tower rising above the campus (Geograph 831843!).
    c = np.array(sp.centroid.coords[0])
    tf = Frame(batch, c - [4.5, 3.5], (1, 0), base + eaves_h - .5)
    _solid_box(tf, "brick_red", 0.0, 9.0, 0.0, 4.2, -3.5, 3.5, RED_BRICK)
    _solid_box(tf, "ashlar", -.1, 9.1, 4.2, 4.45, -3.6, 3.6, ASHLAR_TRIM)

    for i, p in enumerate(spts):
        q = spts[(i + 1) % len(spts)]
        w = float(np.linalg.norm(q - p))
        if w < .4:
            continue
        f = Frame(batch, p, q - p, base)
        f.rect("brick_red", 0.0, w, -1.0, eaves_h, 0.0, RED_BRICK)
        f.box("plain", -.04, w + .04, eaves_h - .22, eaves_h + .08, 0.0, .14, WHITE, "ftb")
        # Signature 1960s continuous horizontal white-framed classroom window ribbons across 3 floors!
        if w >= 9.0:
            for lv0, lv1 in ((.95, 2.45), (3.55, 5.15), (6.25, 7.85)):
                f.rect("plain", .8, w - .8, lv0 - .08, lv1 + .08, .025, WHITE)
                f.rect("glass", .92, w - .92, lv0, lv1, .042, (.76, .82, .88), [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)
                f.rect("plain", .92, w - .92, lv0 + (lv1 - lv0) * .62 - .03, lv0 + (lv1 - lv0) * .62 + .03, .054, WHITE)
                # Sparse crisp white vertical mullions every ~2.6 m (keeps triangle count lean!).
                for mu in np.arange(2.2, w - 1.5, 2.8):
                    f.rect("plain", mu - .035, mu + .035, lv0, lv1, .055, WHITE)
            # Bright blue school double doors + sign on the long Summers Road north-east wing!
            out_dir = np.array([(q - p)[1], -(q - p)[0]]) / w
            if out_dir[1] > .4 and w > 30.0:
                f.box("paint", w * .5 - 1.4, w * .5 + 1.4, 0.0, 2.55, 0.0, .06, NAVY, "flrt")
                f.box("paint", w * .5 - 3.6, w * .5 + 3.6, 2.75, 3.35, 0.0, .08, NAVY, "flrtb")
                _draw_sign(f, "landmark:broadwater_school", w * .5, 3.05, .10, 6.8, .36, WHITE)


AREA_LANDMARKS = {
    385030710: godalming_station,
    1039919869: godalming_station_canopy,
    1039919868: godalming_station_canopy,
    954369783: phillips_memorial_cloister,
    154802922: godalming_bandstand,
    401296575: busbridge_church,
    419752052: charterhouse_arms,
    403694872: the_star_pub,
    403382370: rose_and_crown_pub,
    401690802: inn_on_the_lake,
    1034175625: three_lions_pub,
    403943772: catteshall_mill_tower,
    403943774: catteshall_mill_range,
    258076739: farncombe_boathouse,
    952336130: godalming_wharf_building,
    385030712: westbrook_house_meath,
    158722399: godalming_college_main,
    154777558: broadwater_school,
}
