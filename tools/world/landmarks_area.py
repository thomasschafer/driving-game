"""Photo-matched landmarks across the rest of Godalming and Farncombe."""
import mapbox_earcut as earcut
import numpy as np
from shapely.geometry import Point, Polygon

from kit import Frame
from landmarks import (
    ASHLAR_TRIM,
    BARGATE,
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
    SLATE_COL,
    SLATE_DARK,
    TILE_BROWN,
    TILE_DARK,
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
        # Platform 2 Victorian canopy with scalloped cream valance on the track-facing edge only (never poking out onto Station Approach!).
        z_lo, z_hi = base + 3.25, base + 3.95
        # Keep canopy strictly over the platform side (inset 0.6 m from the SE building edge c[2]->c[3] if wider than 4 m).
        inset = min(W * .35, 2.4) if W > 4.5 else 0.0
        c2_in, c3_in = c[2] - across * inset, c[3] - across * inset
        _outward_quad(batch, "slate", [[*c[0], z_lo], [*c[1], z_lo], [*c2_in, z_hi], [*c3_in, z_hi]], (0, 0, 1), STATION_ROOF)
        _outward_quad(batch, "plain", [[*c[0], z_lo - .04], [*c3_in, z_hi - .04], [*c2_in, z_hi - .04], [*c[1], z_lo - .04]], (0, 0, -1), (.76, .75, .71))
        vf = Frame(batch, c[0], c[1] - c[0], z_lo)
        _scalloped_valance(vf, 0.0, float(np.linalg.norm(c[1] - c[0])), -.44, .04, 0.0, CREAM)
        n_col = max(3, round(L / 6.2))
        for i in range(n_col):
            col_xy = (c[0] + c3_in) * .5 + ax * (L * (i + .5) / n_col)
            cf = Frame(batch, col_xy, ax, base)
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


AREA_LANDMARKS = {
    385030710: godalming_station,
    1039919869: godalming_station_canopy,
    1039919868: godalming_station_canopy,
    954369783: phillips_memorial_cloister,
    154802922: godalming_bandstand,
    401296575: busbridge_church,
}
