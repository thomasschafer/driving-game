"""Charterhouse, modelled on photos: Bargate stone with pale dressings, steep roofs with gabled dormers, spired towers, and Giles Gilbert Scott's Memorial Chapel. Also other grand houses and old schools with roofs too broad for a single ridge."""
import mapbox_earcut as earcut
import numpy as np
import shapely
from shapely.geometry import Polygon

from kit import Frame, polygons
from landmarks import (
    ASHLAR_TRIM,
    DARK_GLASS,
    _clock_dial,
    _glass_polygon,
    _gothic_window,
    _octagonal_prism,
    _outward_quad,
    _outward_tri,
)
from streets import seeded

# Honey-brown Bargate stone, pale Bath-stone dressings, and deep weathered clay tiles / patterned slate.
STONE, SMALL_STONE = (1.04, .90, .66), (.93, .81, .61)
CLAY, CHAPEL_ROOF = (.32, .22, .20), (.29, .22, .19)
FOUNDER_SLATE, LEAD, IRON = (.64, .66, .70), (.46, .49, .53), (.08, .085, .095)
DARK_LOUVRE = (.07, .07, .08)

# The school's grounds, and its towers from photos & LIDAR: (x, y, height, width, kind).
# Kinds: "founders" (slate pavilion + fleche + 4 pinnacles), "clock" (clay pyramid + gabled clocks),
# "pavilion" (clay pyramid + lucarnes + attached chimney), "turret" (slender clay spirelet), "flat" (crenellated).
GROUNDS = Polygon([(-1190, 1150), (-1010, 1090), (-560, 1085), (-470, 1150), (-520, 1330), (-560, 1460), (-1190, 1500)])
TOWERS = {
    151308932: ((-752.5, 1227.5, 28.0, 5.6, "pavilion"), (-726.5, 1235.5, 20.0, 4.2, "turret")),
    151308949: ((-695.5, 1200.5, 40.5, 6.4, "founders"),),
    151308939: ((-619.5, 1175.5, 26.5, 5.4, "pavilion"),),
    151308948: ((-664.5, 1156.5, 28.5, 5.6, "pavilion"),),
    151308952: ((-718.5, 1149.5, 27.5, 5.4, "clock"),),
    151308935: ((-1052.5, 1437.5, 24.0, 5.0, "flat"),),
}
CHAPEL = 151308945
OLD_CHAPEL = 151308952
# Core Victorian quad buildings around Founder's Court, Scholars' Court and Memorial Chapel.
HERO_RANGES = {151308932, 151308949, 151308939, 151308948, 151308952, 151308945, 151308928, 151308936, 151308950, 151308931, 151308934, 151308926, 151308933}
# Built since the 1990s, in other materials.
MODERN = (1030933016, 1030933070, 1030933071, 1030933072, 1030933075, 151308942, 151308943, 1040187599, 1040187598)


def belongs(bid, poly):
    return GROUNDS.contains(poly.centroid) and bid not in MODERN


def broad_roof(batch, poly, eaves, rise, material, tint, depth=4.6, overhang=.25):
    """A roof that climbs from every wall to a flat top, for outlines of any shape."""
    while depth > 1.2 and poly.buffer(-depth, join_style="mitre").is_empty:
        depth *= .8
    outer = poly.buffer(overhang, join_style="mitre")
    low = eaves - overhang * rise / depth
    height = lambda c: np.minimum(low + (shapely.distance(shapely.points(c), outer.exterior)) * rise / depth, eaves + rise)
    levels = [outer, *(poly.buffer(-depth * k, join_style="mitre") for k in (.33, .66, 1))]
    for big, small in zip(levels[:-1], levels[1:]):
        for g in polygons(big.difference(small)):
            rings = [shapely.get_coordinates(r)[:-1] for r in (g.exterior, *g.interiors)]
            c = np.concatenate(rings)
            t = earcut.triangulate_float64(c, np.cumsum([len(r) for r in rings]).astype("u4")).reshape(-1, 3)
            v = np.column_stack([c, height(c)])
            for tri in t:
                p = v[tri]
                n = np.cross(p[1] - p[0], p[2] - p[0])
                size = np.linalg.norm(n)
                if size < 1e-4:
                    continue
                if n[2] < 0:
                    p, n = p[::-1], -n
                n /= size
                u = np.array([-n[1], n[0]])
                u = u / max(np.linalg.norm(u), 1e-6) if abs(n[2]) < .999 else np.array([1.0, 0])
                batch.add(material, p, [n] * 3, np.column_stack([p[:, :2] @ u, p[:, 2] / max(np.sqrt(1 - n[2] ** 2), .2)]), [[0, 1, 2]], tint)
    for g in polygons(levels[-1]):
        c = shapely.get_coordinates(g.exterior)[:-1]
        t = earcut.triangulate_float64(c, np.array([len(c)], "u4")).reshape(-1, 3)
        a, b, d = c[t[:, 0]], c[t[:, 1]], c[t[:, 2]]
        back = (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0]) < 0
        t[back] = t[back][:, [0, 2, 1]]
        batch.add("lead", np.column_stack([c, np.full(len(c), eaves + rise)]), [[0, 0, 1]] * len(c), c, t, (.72, .74, .78))


def mullioned(f, u, v, wide, tall, rng, detailed=True):
    """Leaded lights between stone mullions, in a pale ashlar surround."""
    f.rect("ashlar", u - wide / 2 - .15, u + wide / 2 + .15, v - .12, v + tall + .14, .03, ASHLAR_TRIM)
    f.rect("glass", u - wide / 2, u + wide / 2, v, v + tall, .048, (.8, .85, .9), [(0, 0), (1, 0), (1, 1), (0, 1)], rng.choice((.02, .05, .28, .56)))
    lights = max(2, min(3 if detailed else 2, round(wide / .65)))
    for k in range(1, lights):
        x = u - wide / 2 + wide * k / lights
        f.rect("ashlar", x - .045, x + .045, v, v + tall, .085, ASHLAR_TRIM)
    if tall > 1.45:
        f.rect("ashlar", u - wide / 2, u + wide / 2, v + tall * .62 - .045, v + tall * .62 + .045, .085, ASHLAR_TRIM)


def gable(batch, f, u, wide, eaves, rise, tint, roof, rng, detailed=True):
    """A gabled dormer flush with the wall, with a window, pale ashlar coping and apex finial."""
    top = eaves + rise
    f.polygon("stone", [(u - wide / 2, eaves - .1), (u + wide / 2, eaves - .1), (u, top)], .04, tint)
    for a, b in (((u - wide / 2 - .10, eaves - .15), (u, top + .10)), ((u, top + .10), (u + wide / 2 + .10, eaves - .15))):
        f.quad("ashlar", [(*a, .10), (*b, .10), (b[0], b[1] + .22, .10), (a[0], a[1] + .22, .10)], ASHLAR_TRIM)
    reach = rise * 1.05
    for side in (-1, 1):
        corners = [f.at(u + side * (wide / 2 + .12), eaves - .12, .12), f.at(u, top + .06, .12), f.at(u, top + .06, -reach)]
        long = float(np.hypot(wide / 2, rise))
        _outward_tri(batch, roof, corners, f.u * side + f.v, CLAY, [(0, 0), (0, long), (reach, long)])
    if detailed and wide >= 3.2:
        _gothic_window(f, u, eaves - .35, min(1.5, wide * .38), min(2.1, rise * .62), 2, segs=4)
        f.box("ashlar", u - .07, u + .07, top + .08, top + .62, -.02, .10, ASHLAR_TRIM, "flr")
    else:
        mullioned(f, u, eaves - .45, wide * .36, min(1.45, rise * .52), rng, detailed=False)


def _finial(batch, xy, z0, h=2.4):
    """Slender wrought-iron spire finial with small cross-bar."""
    f = Frame(batch, np.asarray(xy, float) - [.03, 0], (1, 0), z0)
    f.box("metal", 0, .06, 0, h, -.03, .03, IRON, "flr")
    f.box("metal", -.28, .34, h * .65, h * .71, -.025, .025, IRON, "flrtb")


def _lancet_slit(f, u, v0, w, h, recess=0.0, pad=.09, transom_n=0):
    """Tall narrow pointed lancet window with normalised dark leaded glass and pale ashlar frame."""
    r = w * .5
    spring = v0 + h - min(r * 1.6, h * .18)
    top = v0 + h
    pts_l = [(u - r + r * (1 - np.cos(t)), spring + (top - spring) * np.sin(t)) for t in np.linspace(0, np.pi / 2, 4)]
    pts_r = [(u + r - r * (1 - np.cos(t)), spring + (top - spring) * np.sin(t)) for t in np.linspace(np.pi / 2, 0, 4)][1:]
    arch = pts_l + pts_r
    if pad > 0:
        out_l = [(u - (r + pad) + (r + pad) * (1 - np.cos(t)), spring + (top - spring + pad * 1.2) * np.sin(t)) for t in np.linspace(0, np.pi / 2, 4)]
        out_r = [(u + (r + pad) - (r + pad) * (1 - np.cos(t)), spring + (top - spring + pad * 1.2) * np.sin(t)) for t in np.linspace(np.pi / 2, 0, 4)][1:]
        f.polygon("ashlar", [(u - r - pad, v0 - .06), (u + r + pad, v0 - .06), *(out_l + out_r)[::-1]], recess + .02, ASHLAR_TRIM)
    _glass_polygon(f, [(u - r, v0), (u + r, v0), *arch[::-1]], recess + .052, DARK_GLASS, extra=0.0)
    for k in range(1, transom_n + 1):
        tv = v0 + (spring - v0) * k / (transom_n + 1)
        f.rect("metal", u - r, u + r, tv - .02, tv + .02, recess + .068, IRON)


def _lucarne(batch, f, u, v_base, w_roof, w_base, h_luc, roof_mat, roof_tint):
    """Small triangular projecting dormer/lucarne on a steep pyramidal tower roof."""
    hw = w_base * .5
    top_v = v_base + h_luc
    # Front stone gablet + dark louvre slit + pitched roof sides sloping back into pyramid.
    f.polygon("ashlar", [(u - hw, v_base), (u + hw, v_base), (u, top_v)], w_roof + .08, ASHLAR_TRIM)
    f.rect("plain", u - hw * .42, u + hw * .42, v_base + .12, v_base + h_luc * .62, w_roof + .10, DARK_LOUVRE)
    back_w = w_roof - h_luc * .72
    for side in (-1, 1):
        corners = [f.at(u + side * (hw + .08), v_base - .05, w_roof + .12), f.at(u, top_v + .06, w_roof + .12), f.at(u, top_v + .04, back_w)]
        _outward_tri(batch, roof_mat, corners, f.u * side + f.v, roof_tint)


def _attached_chimney(batch, pos_xy, ax, z_bot, z_top, w=1.05, d=.68):
    """Tall Victorian Bargate-stone & ashlar chimney stack rising beside a tower roof."""
    f = Frame(batch, np.asarray(pos_xy, float) - ax * (w * .5), ax, z_bot)
    h = z_top - z_bot
    f.box("stone", 0, w, 0, h - .45, -d * .5, d * .5, STONE, "flrt")
    back = f.shifted(w, 0, -d * .5)
    back.u, back.w = -f.u, -f.w
    back.rect("stone", 0, w, 0, h - .45, 0, STONE)
    f.box("ashlar", -.08, w + .08, h - .45, h, -d * .5 - .08, d * .5 + .08, ASHLAR_TRIM, "flrtb")
    bc = f.shifted(w + .08, 0, -d * .5 - .08)
    bc.u, bc.w = -f.u, -f.w
    bc.rect("ashlar", 0, w + .16, h - .45, h, 0, ASHLAR_TRIM)
    for frac in (.30, .70):
        pu = w * frac
        f.box("ashlar", pu - .11, pu + .11, h, h + .48, -.11, .11, ASHLAR_TRIM, "flrt")


def founders_tower(batch, at, ground, tall, wide, turn):
    """Founder's Tower: Bargate stone with stepped buttresses, paired Gothic belfry lancets, 4 tall crocketed corner pinnacles, steep silver-grey patterned slate roof, lantern deck and slender central fleche."""
    at = np.asarray(at, float)
    d = np.array([np.cos(turn), np.sin(turn)])
    n = np.array([-d[1], d[0]])
    body = 24.8
    pav_top = 33.0
    fleche_top = tall - 1.4
    top_hw = 1.05

    for way, out in ((d, -n), (n, d), (-d, n), (-n, -d)):
        f = Frame(batch, at + out * (wide * .5) - way * (wide * .5), way, ground)
        f.rect("stone", 0, wide, -.8, body, 0, STONE)
        # Clasping corner buttresses stepping back in two stages, dressed with ashlar quoins.
        for bu in (.36, wide - .36):
            f.box("stone", bu - .38, bu + .38, -.8, body * .56, 0, .34, STONE, "flrt")
            f.box("ashlar", bu - .40, bu + .40, body * .56, body * .56 + .20, 0, .36, ASHLAR_TRIM, "flrtb")
            f.box("ashlar", bu - .30, bu + .30, -.4, body, 0, .14, ASHLAR_TRIM, "flr")
        # Horizontal ashlar string courses and corbelled crenellated parapet.
        for v in (9.6, 16.0, body - .85):
            f.box("ashlar", -.08, wide + .08, v, v + .26, 0, .16, ASHLAR_TRIM, "flrtb")
        f.box("ashlar", -.10, wide + .10, body - .15, body + .62, -.24, .18, ASHLAR_TRIM, "flrtb")
        # Crenellation merlons along parapet top.
        for mu in np.linspace(1.1, wide - 1.1, 4):
            f.box("ashlar", mu - .28, mu + .28, body + .62, body + 1.05, -.22, .16, ASHLAR_TRIM, "flrt")
        # Middle stage Gothic traceried 2-light window.
        _gothic_window(f, wide * .5, 10.6, wide * .34, 4.4, lights=2, tracery=True, segs=4)
        # Upper belfry stage: grand pale-ashlar outer arch framing paired tall dark louvred lancets with central stone pier + oculus!
        _gothic_window(f, wide * .5, 16.8, wide * .56, 6.0, lights=2, tracery=True, segs=4)
        for lu in (wide * .37, wide * .63):
            f.rect("plain", lu - .36, lu + .36, 17.0, 20.6, .085, DARK_LOUVRE)
            for lv in np.linspace(17.4, 20.2, 6):
                f.rect("ashlar", lu - .36, lu + .36, lv - .04, lv + .04, .095, ASHLAR_TRIM)
        f.box("ashlar", wide * .5 - .14, wide * .5 + .14, 16.8, 21.1, .07, .14, ASHLAR_TRIM, "flr")
        # Steep silver-grey patterned slate pavilion slope rising to truncated lantern deck.
        hw = wide * .5 - .22
        _outward_quad(batch, "slate", [
            [*f.at(.22, body + .35, -.22)], [*f.at(wide - .22, body + .35, -.22)],
            [*f.at(wide * .5 + top_hw, pav_top, -(wide * .5 - top_hw))],
            [*f.at(wide * .5 - top_hw, pav_top, -(wide * .5 - top_hw))],
        ], np.array([*out, .38]), FOUNDER_SLATE, [(0, 0), (wide, 0), (wide * .7, 8.8), (wide * .3, 8.8)])
        # Pale ashlar/lead hip rib along the left arris of this roof slope.
        p_bot = f.at(.22, body + .35, -.22)
        p_top = f.at(wide * .5 - top_hw, pav_top, -(wide * .5 - top_hw))
        rib_u = np.array([way[0], way[1], 0.0]) * .10
        _outward_quad(batch, "ashlar", [p_bot - rib_u, p_bot + rib_u, p_top + rib_u * .6, p_top - rib_u * .6], np.array([*(out - way), .4]), ASHLAR_TRIM)
        # Small gabled lucarne dormer midway up the steep slate pavilion roof.
        _lucarne(batch, f, wide * .5, body + 2.6, -.95, 1.35, 1.9, "slate", FOUNDER_SLATE)
        # Lantern cresting rail around the truncated crown at pav_top.
        lf = Frame(batch, at + out * top_hw - way * top_hw, way, ground + pav_top)
        lf.box("ashlar", -.06, 2 * top_hw + .06, -.10, .42, -.12, .10, ASHLAR_TRIM, "flrtb")

    # Four tall slender crocketed octagonal pale-ashlar corner pinnacles (the signature Founder's Tower silhouette!).
    for a in (1, -1):
        for b in (1, -1):
            c = at + (d * a + n * b) * (wide * .5 - .28)
            _octagonal_prism(batch, c, ground + body, ground + body + 3.0, .46, .40, "ashlar", ASHLAR_TRIM, sides=6)
            _octagonal_prism(batch, c, ground + body + 3.0, ground + body + 7.2, .45, .03, "ashlar", ASHLAR_TRIM, sides=6)
            _finial(batch, c, ground + body + 7.1, h=1.05)

    # Central slender octagonal grey-slate spirelet / fleche rising above the lantern deck + tall weathervane finial!
    _octagonal_prism(batch, at, ground + pav_top, ground + pav_top + 1.5, 1.05, .96, "ashlar", ASHLAR_TRIM, sides=8)
    _octagonal_prism(batch, at, ground + pav_top + 1.5, ground + fleche_top, .96, .04, "slate", FOUNDER_SLATE, sides=8)
    _finial(batch, at, ground + fleche_top - .1, h=2.8)


def tower(batch, at, ground, tall, wide, kind, turn):
    """One of Charterhouse's Victorian towers, tailored by kind: founders, clock, pavilion, turret, or flat."""
    if kind == "founders":
        founders_tower(batch, at, ground, tall, wide, turn)
        return
    at = np.asarray(at, float)
    d = np.array([np.cos(turn), np.sin(turn)])
    n = np.array([-d[1], d[0]])
    has_spire = kind != "flat"
    body = tall * (.62 if has_spire else 1.0)
    roof_top = tall - 1.4

    for fi, (way, out) in enumerate(((d, -n), (n, d), (-d, n), (-n, -d))):
        f = Frame(batch, at + out * (wide * .5) - way * (wide * .5), way, ground)
        f.rect("stone", 0, wide, -.8, body, 0, STONE)
        # Pale ashlar corner quoins & stepped lower buttresses.
        for bu in (.26, wide - .26):
            f.box("ashlar", bu - .26, bu + .26, -.4, body, 0, .06, ASHLAR_TRIM, "flr")
        for v in (body * .36, body * .68, body - .32):
            f.box("ashlar", -.06, wide + .06, v, v + .24, 0, .14, ASHLAR_TRIM, "flrtb")
        if kind == "clock":
            # Paired tall louvred belfry arches below the tiled spire + projecting gabled WHITE CLOCK DORMER on roof!
            for u in (wide * .34, wide * .66):
                _lancet_slit(f, u, body * .71, wide * .22, body * .22, recess=.02, pad=.10)
            _gothic_window(f, wide * .5, body * .42, wide * .34, body * .19, 2, segs=4)
        elif kind == "pavilion":
            # Triple narrow arched upper windows + larger pointed 2-light window below (matches Sutton & Verites photos!).
            for u in (wide * .26, wide * .50, wide * .74):
                _lancet_slit(f, u, body * .73, wide * .15, body * .17, recess=.02, pad=.07)
            _gothic_window(f, wide * .5, body * .42, wide * .32, body * .20, 2, segs=4)
        else:
            for u in (wide * .35, wide * .65):
                _lancet_slit(f, u, body * .73, wide * .20, body * .17, recess=.02, pad=.08)
            _gothic_window(f, wide * .5, body * .45, wide * .26, body * .16, 1, segs=4)

        if has_spire:
            # Steep weathered dark clay-tile pyramidal spire roof.
            p0 = f.at(-.25, body - .10, .25)
            p1 = f.at(wide + .25, body - .10, .25)
            apex = np.array([at[0], at[1], ground + roof_top])
            _outward_tri(batch, "tiles", [p0, p1, apex], np.array([*out, .35]), CLAY, [(0, 0), (wide, 0), (wide * .5, tall - body)])
            if kind == "clock":
                # Projecting gabled white clock face dormer seated cleanly on the lower slope!
                cw = 1.65
                ch = 2.05
                cv = body + .35
                f.box("ashlar", wide * .5 - cw * .5, wide * .5 + cw * .5, cv, cv + ch * .65, -.55, .28, ASHLAR_TRIM, "flr")
                f.polygon("ashlar", [(wide * .5 - cw * .55, cv + ch * .62), (wide * .5 + cw * .55, cv + ch * .62), (wide * .5, cv + ch + .35)], .28, ASHLAR_TRIM)
                _clock_dial(f, wide * .5, cv + ch * .44, .56, .31)
                for side in (-1, 1):
                    _outward_tri(batch, "tiles", [f.at(wide * .5 + side * cw * .56, cv + ch * .60, .32), f.at(wide * .5, cv + ch + .38, .32), f.at(wide * .5, cv + ch + .35, -1.2)], f.u * side + f.v, CLAY)
            elif kind == "pavilion" and fi in (0, 2):
                _lucarne(batch, f, wide * .5, body + 1.8, -.68, 1.15, 1.6, "tiles", CLAY)
        else:
            # Flat crenellated parapet on Central Dining Room tower.
            f.box("ashlar", -.08, wide + .08, body - .10, body + .45, -.20, .14, ASHLAR_TRIM, "flrtb")
            for mu in np.linspace(.9, wide - .9, 3):
                f.box("ashlar", mu - .28, mu + .28, body + .45, body + .85, -.18, .12, ASHLAR_TRIM, "flrt")

    if has_spire:
        _finial(batch, at, ground + roof_top - .2, h=2.0)
        if kind == "pavilion":
            # Tall attached Bargate-stone chimney rising beside one slope of the pyramidal roof (seen in 2005 & 2025 photos!).
            ch_xy = at + n * (wide * .46) + d * (wide * .22)
            _attached_chimney(batch, ch_xy, d, ground + body - 1.0, ground + body + (roof_top - body) * .68, w=1.05, d=.68)


def chapel(batch, poly, ground, eaves, ridge):
    """Giles Gilbert Scott's Memorial Chapel (1922-27): tall plain Bargate-stone bays separated by paired pale-ashlar buttress piers framing razor-thin lancets under triangular gablets, grand West & East recessed triple-lancet fronts between stout octagonal turrets, and low gabled corner porches."""
    box = poly.minimum_rotated_rectangle
    c = np.array(shapely.orient_polygons(box, exterior_cw=False).exterior.coords)[:-1]
    # Orient so edge 0->1 is the long SOUTH wall (going ENE), edge 1->2 is EAST, edge 2->3 is NORTH, edge 3->0 is WEST!
    if np.linalg.norm(c[1] - c[0]) < np.linalg.norm(c[2] - c[1]):
        c = np.roll(c, -1, 0)
    # Ensure edge 0->1 goes generally East (+x) so 3->0 is West and 1->2 is East.
    if (c[1] - c[0])[0] < 0:
        c = np.roll(c, 2, 0)

    ax = (c[1] - c[0]) / np.linalg.norm(c[1] - c[0])       # WSW -> ENE along nave (~61.8 m)
    perp = (c[2] - c[1]) / np.linalg.norm(c[2] - c[1])     # SSE -> NNW across nave (~15.8 m)
    length = float(np.linalg.norm(c[1] - c[0]))
    wide = float(np.linalg.norm(c[2] - c[1]))
    tall = max(eaves - ground, 17.2)
    peak = max(ridge - ground, tall + 9.2)
    # Inset main nave slightly from the outer porch/plinth ends so the turrets & porches sit within the footprint cleanly.
    end_in = 2.4
    side_in = 0.7
    sw = c[0] + ax * end_in + perp * side_in
    se = c[1] - ax * end_in + perp * side_in
    ne = c[2] - ax * end_in - perp * side_in
    nw = c[3] + ax * end_in - perp * side_in
    nave_len = float(np.linalg.norm(se - sw))
    nave_w = float(np.linalg.norm(ne - se))

    # 1. Main steep weathered dark-brown clay tile nave roof + ridge cap.
    r_w = (sw + nw) * .5
    r_e = (se + ne) * .5
    ov = .18
    slope_len = float(np.hypot(nave_w * .5 + ov, peak - tall))
    _outward_quad(batch, "tiles", [[*(sw - perp * ov), ground + tall], [*(se - perp * ov), ground + tall], [*r_e, ground + peak], [*r_w, ground + peak]],
                  np.array([*-perp, .6]), CHAPEL_ROOF, [(0, 0), (nave_len, 0), (nave_len, slope_len), (0, slope_len)])
    _outward_quad(batch, "tiles", [[*(ne + perp * ov), ground + tall], [*(nw + perp * ov), ground + tall], [*r_w, ground + peak], [*r_e, ground + peak]],
                  np.array([*perp, .6]), CHAPEL_ROOF, [(0, 0), (nave_len, 0), (nave_len, slope_len), (0, slope_len)])
    rf = Frame(batch, r_w, ax, ground + peak)
    rf.box("clay", -.1, nave_len + .1, -.04, .12, -.10, .10, CHAPEL_ROOF, "flrtb")

    # 2. North & South side elevations: 6 plain Bargate-stone wall bays divided by 5 tall twin-pier lancet gablet bays!
    for p, q, out_v in ((sw, se, -perp), (ne, nw, perp)):
        f = Frame(batch, p, q - p, ground)
        L = float(np.linalg.norm(q - p))
        # Tall plain honey-brown Bargate-stone nave wall.
        f.rect("stone", 0, L, -.8, tall, 0, STONE)
        # Pale ashlar gallery/clerestory cornice & pierced parapet frieze along top of wall.
        f.box("ashlar", 0, L, tall - 2.15, tall - 1.85, 0, .18, ASHLAR_TRIM, "flrtb")
        f.box("ashlar", 0, L, tall - .38, tall + .18, 0, .24, ASHLAR_TRIM, "flrtb")
        # Low projecting Bargate-stone & ashlar aisle plinth along the middle bays.
        f.box("stone", 4.5, L - 4.5, -.8, 2.75, 0, .65, SMALL_STONE, "flr")
        f.box("ashlar", 4.4, L - 4.4, 2.72, 3.05, 0, .72, ASHLAR_TRIM, "flrtb")

        # 6 bays -> 5 iconic Giles Gilbert Scott twin-piered lancet buttress gablets!
        n_bays = 6
        bay_w = L / n_bays
        for bi in range(n_bays):
            bu0, bu1 = bi * bay_w, (bi + 1) * bay_w
            bm = (bu0 + bu1) * .5
            # Small dark gallery slits tucked beneath the cornice in each plain bay, and low 3-light plinth window.
            for su in (bm - 1.4, bm, bm + 1.4):
                f.rect("plain", su - .16, su + .16, tall - 1.55, tall - .55, .04, DARK_LOUVRE)
            if 1 <= bi <= 4:
                f.box("ashlar", bm - 1.05, bm + 1.05, 1.35, 2.45, .65, .71, ASHLAR_TRIM, "flrtb")
                f.rect("glass", bm - .90, bm + .90, 1.45, 2.35, .725, DARK_GLASS, [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)
                for mu in (bm - .32, bm + .32):
                    f.rect("ashlar", mu - .04, mu + .04, 1.45, 2.35, .74, ASHLAR_TRIM)

            if bi == 0:
                continue
            # Projecting twin-piered ashlar buttress bay at u = bu0!
            u = bu0
            proj = .72
            pier_w = .56
            slit_w = .66
            # Left & right tall slender pale-ashlar buttress piers rising full height to the gablet!
            for sgn in (-1, 1):
                pu = u + sgn * (slit_w * .5 + pier_w * .5)
                f.box("ashlar", pu - pier_w * .5, pu + pier_w * .5, -.8, tall + .35, 0, proj, ASHLAR_TRIM, "flr")
            # Razor-thin super-tall recessed dark leaded lancet slit between the twin piers!
            _lancet_slit(f, u, 3.35, slit_w, tall - 3.65, recess=.04, pad=0.0, transom_n=5)
            # Pointed triangular Bargate-stone & pale-ashlar coped gablet rising ABOVE the eaves!
            gw = slit_w + 2 * pier_w + .26
            g_top = tall + 2.55
            f.polygon("stone", [(u - gw * .5, tall - .05), (u + gw * .5, tall - .05), (u, g_top)], proj, STONE)
            for a0, a1 in (((u - gw * .5 - .08, tall - .10), (u, g_top + .12)), ((u, g_top + .12), (u + gw * .5 + .08, tall - .10))):
                f.quad("ashlar", [(a0[0], a0[1] - .18, proj + .06), (a1[0], a1[1] - .18, proj + .06), (a1[0], a1[1] + .04, proj + .06), (a0[0], a0[1] + .04, proj + .06)], ASHLAR_TRIM)
            # Back roof of the gablet tying cleanly into the main chapel roof slope.
            reach = 3.2
            for sgn in (-1, 1):
                _outward_tri(batch, "tiles", [f.at(u + sgn * gw * .5, tall - .05, proj), f.at(u, g_top + .06, proj), f.at(u, g_top + .04, -reach)], f.u * sgn + f.v, CHAPEL_ROOF)

    # 3. West Front (nw -> sw) and East Front (se -> ne): grand recessed pointed arch with tall triple lancets, oculus, gable & stout corner turrets!
    for end_name, p, q in (("W", nw, sw), ("E", se, ne)):
        f = Frame(batch, p, q - p, ground)
        W = float(np.linalg.norm(q - p))
        cx = W * .5
        # Main Bargate-stone facade + tall triangular gable above the parapet.
        f.polygon("stone", [(0, -.8), (W, -.8), (W, tall), (cx, peak + .25), (0, tall)], 0, STONE)
        # Pale ashlar gable coping + apex stone cross finial.
        for a0, a1 in (((-.12, tall - .06), (cx, peak + .32)), ((cx, peak + .32), (W + .12, tall - .06))):
            f.quad("ashlar", [(a0[0], a0[1] - .20, .14), (a1[0], a1[1] - .20, .14), (a1[0], a1[1] + .04, .14), (a0[0], a0[1] + .04, .14)], ASHLAR_TRIM)
        f.box("ashlar", cx - .09, cx + .09, peak + .25, peak + 1.20, -.04, .14, ASHLAR_TRIM, "flr")
        f.box("ashlar", cx - .32, cx + .32, peak + .72, peak + .88, -.04, .14, ASHLAR_TRIM, "flrtb")
        # Horizontal pale-ashlar arcade parapet frieze across the facade between the corner turrets.
        f.box("ashlar", 1.2, W - 1.2, tall - 1.15, tall - .85, 0, .20, ASHLAR_TRIM, "flrtb")
        f.box("ashlar", 1.2, W - 1.2, tall - .22, tall + .12, 0, .22, ASHLAR_TRIM, "flrtb")
        for su in np.linspace(2.2, W - 2.2, 12):
            f.rect("plain", su - .12, su + .12, tall - .82, tall - .24, .05, DARK_LOUVRE)
        # Small paired slit lancet high in the upper gable.
        _lancet_slit(f, cx - .28, tall + 2.2, .38, 2.35, recess=.02, pad=.07)
        _lancet_slit(f, cx + .28, tall + 2.2, .38, 2.35, recess=.02, pad=.07)

        # Monumental recessed pointed-arch pale-ashlar surround containing THREE super-tall narrow lancets + small oculus!
        aw = min(W * .54, 7.6)
        a_v0, a_h = 3.8, tall - 5.2
        r = aw * .5
        sp = a_v0 + a_h - r * 1.15
        top_a = a_v0 + a_h
        # Outer stepped pale-ashlar arch surround.
        o_l = [(cx - (r + .55) + (r + .55) * (1 - np.cos(t)), sp + (top_a - sp + .60) * np.sin(t)) for t in np.linspace(0, np.pi / 2, 6)]
        o_r = [(cx + (r + .55) - (r + .55) * (1 - np.cos(t)), sp + (top_a - sp + .60) * np.sin(t)) for t in np.linspace(np.pi / 2, 0, 6)][1:]
        f.polygon("ashlar", [(cx - r - .55, a_v0 - .15), (cx + r + .55, a_v0 - .15), *(o_l + o_r)[::-1]], .04, ASHLAR_TRIM)
        # Recessed Bargate-stone backing inside the great pointed arch.
        i_l = [(cx - r + r * (1 - np.cos(t)), sp + (top_a - sp) * np.sin(t)) for t in np.linspace(0, np.pi / 2, 6)]
        i_r = [(cx + r - r * (1 - np.cos(t)), sp + (top_a - sp) * np.sin(t)) for t in np.linspace(np.pi / 2, 0, 6)][1:]
        f.polygon("stone", [(cx - r, a_v0), (cx + r, a_v0), *(i_l + i_r)[::-1]], .075, STONE)
        # Three tall very narrow dark leaded lancets inside the great arch!
        for k, du in enumerate((-1.42, 0.0, 1.42)):
            lh = (a_h - 3.0) if k == 1 else (a_h - 3.6)
            _lancet_slit(f, cx + du, a_v0 + .55, .94, lh, recess=.085, pad=.09, transom_n=5)
        # Small circular stone-rimmed oculus above the middle lancet.
        oc_y = a_v0 + a_h - 1.55
        oc_a = np.linspace(0, 2 * np.pi, 11)[:-1]
        f.polygon("ashlar", [(cx + .68 * np.cos(t), oc_y + .68 * np.sin(t)) for t in oc_a], .085, ASHLAR_TRIM)
        _glass_polygon(f, [(cx + .50 * np.cos(t), oc_y + .50 * np.sin(t)) for t in oc_a], .112, DARK_GLASS, extra=0.0)

        if end_name == "W":
            # Recessed round-arched West Doorway raised cleanly above the sloped lawn, with pale ashlar surround and dark oak double doors.
            dw, dh = 2.6, 3.2
            dv0 = 1.15
            dr = dw * .5
            dspr = dv0 + dh - dr * .85
            d_arch = [(cx + dr * np.cos(t), dspr + dr * .85 * np.sin(t)) for t in np.linspace(0, np.pi, 9)]
            do_arch = [(cx + (dr + .42) * np.cos(t), dspr + (dr * .85 + .44) * np.sin(t)) for t in np.linspace(0, np.pi, 9)]
            f.polygon("ashlar", [(cx - dr - .42, dv0 - .8), (cx + dr + .42, dv0 - .8), *do_arch], .05, ASHLAR_TRIM)
            f.polygon("wood", [(cx - dr, dv0 - .5), (cx + dr, dv0 - .5), *d_arch], .11, (.06, .04, .03))

        # Two stout square-to-octagonal Bargate-stone corner turrets with ashlar quoins, slatted lantern drums & low dark-slate pyramid caps!
        for tu in (0.15, W - 0.15):
            tc = f.at(tu, 0)[:2]
            _octagonal_prism(batch, tc, ground - .8, ground + tall, 1.38, 1.32, "stone", STONE, sides=8)
            # Alternating pale-ashlar vertical ribs/quoins up the turret face.
            for qv in np.arange(1.6, tall - .6, 1.25):
                f.box("ashlar", tu - .42, tu + .42, qv, qv + .55, 1.28, 1.38, ASHLAR_TRIM, "f")
            _octagonal_prism(batch, tc, ground + tall - .25, ground + tall + .15, 1.44, 1.44, "ashlar", ASHLAR_TRIM, sides=8)
            # Pale-ashlar octagonal upper lantern drum with narrow dark vertical louvre slits!
            _octagonal_prism(batch, tc, ground + tall + .15, ground + tall + 3.15, 1.28, 1.24, "ashlar", ASHLAR_TRIM, sides=8)
            for si in range(8):
                ang = si * np.pi / 4 + np.pi / 8
                od = np.array([np.cos(ang), np.sin(ang)])
                ud = np.array([-od[1], od[0]])
                tf = Frame(batch, tc + od * 1.18, ud, ground + tall + .65)
                tf.rect("plain", -.14, .14, 0, 2.0, .02, DARK_LOUVRE)
            # Low stubby dark-slate pyramidal turret cap (exact match to photos!).
            _octagonal_prism(batch, tc, ground + tall + 3.15, ground + tall + 4.35, 1.32, .05, "slate", (.20, .22, .25), sides=8)

    # 4. Low gabled Bargate-stone & pale-ashlar corner entrance porches flanking the West & East ends (raised cleanly above the sloped ground!).
    for corner_xy, sign_x, sign_y in ((sw, -1, -1), (nw, -1, 1), (se, 1, -1), (ne, 1, 1)):
        pc = corner_xy + ax * (sign_x * 1.5) + perp * (sign_y * 2.0)
        p_lift = 1.15 if sign_x < 0 else 0.25
        pw, pd, pe, pr = 6.2, 3.2, 3.45 + p_lift, 4.95 + p_lift
        p_sw = pc - ax * (pw * .5) - perp * (pd * .5)
        p_se = pc + ax * (pw * .5) - perp * (pd * .5)
        p_ne = pc + ax * (pw * .5) + perp * (pd * .5)
        p_nw = pc - ax * (pw * .5) + perp * (pd * .5)
        for tag, a, b in (("S", p_sw, p_se), ("E", p_se, p_ne), ("N", p_ne, p_nw), ("W", p_nw, p_sw)):
            pf = Frame(batch, a, b - a, ground)
            pl = float(np.linalg.norm(b - a))
            if tag in ("E", "W"):
                pf.polygon("stone", [(0, -.8), (pl, -.8), (pl, pe), (pl * .5, pr), (0, pe)], 0, SMALL_STONE)
                for a0, a1 in (((-.08, pe - .05), (pl * .5, pr + .08)), ((pl * .5, pr + .08), (pl + .08, pe - .05))):
                    pf.quad("ashlar", [(a0[0], a0[1] - .14, .10), (a1[0], a1[1] - .14, .10), (a1[0], a1[1] + .02, .10), (a0[0], a0[1] + .02, .10)], ASHLAR_TRIM)
                pf.box("ashlar", pl * .5 - .95, pl * .5 + .95, p_lift - .6, p_lift + 2.45, 0, .12, ASHLAR_TRIM, "flrt")
                pf.rect("inside", pl * .5 - .72, pl * .5 + .72, p_lift - .4, p_lift + 2.25, .13, (.05, .05, .05))
            else:
                pf.rect("stone", 0, pl, -.8, pe, 0, SMALL_STONE)
                pf.box("ashlar", 0, pl, pe - .18, pe + .05, 0, .10, ASHLAR_TRIM, "flrtb")
                pf.box("ashlar", pl * .5 - .95, pl * .5 + .95, p_lift + 1.25, p_lift + 2.25, 0, .06, ASHLAR_TRIM, "flrtb")
                pf.rect("glass", pl * .5 - .82, pl * .5 + .82, p_lift + 1.35, p_lift + 2.15, .075, DARK_GLASS, [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)
        pm_w, pm_e = (p_sw + p_nw) * .5, (p_se + p_ne) * .5
        _outward_quad(batch, "tiles", [[*p_sw, ground + pe], [*p_se, ground + pe], [*pm_e, ground + pr], [*pm_w, ground + pr]], np.array([*-perp, 1.0]), CHAPEL_ROOF)
        _outward_quad(batch, "tiles", [[*p_ne, ground + pe], [*p_nw, ground + pe], [*pm_w, ground + pr], [*pm_e, ground + pr]], np.array([*perp, 1.0]), CHAPEL_ROOF)


def build(batch, bid, poly, pts, ground, eaves, ridge, angle, stone=True):
    """A range of Charterhouse, or with stone=False a grand brick house or an old village school."""
    rng = seeded("college", bid)
    if bid == CHAPEL:
        chapel(batch, poly, ground, max(eaves, ground + 17.2), max(ridge, ground + 26.4))
        return
    is_hero = (not stone) or (bid in HERO_RANGES)
    tall = float(np.clip(eaves - ground, 3.4, 11.5))
    climb = float(np.clip(ridge - eaves, 2.4, 6.2 if bid in TOWERS or poly.area > 600 else 5.2))
    wall, tint, roof = ("stone", STONE, "tiles") if stone else (rng.choice(("brick_red", "brick_red", "brick_old")), (.96, .78, .68), rng.choice(("tiles", "tiles", "slate")))
    broad_roof(batch, poly, ground + tall, climb, roof, CLAY if roof == "tiles" else (.72, .74, .78))
    storeys = max(1, round(tall / 3.5))
    for p, q in zip(pts, np.roll(pts, -1, 0)):
        w = float(np.linalg.norm(q - p))
        if w < .08:
            continue
        f = Frame(batch, p, q - p, ground)
        f.rect(wall, 0, w, -.6, tall, 0, tint)
        if w < 1.6:
            continue
        trim = "ashlar"
        f.box(trim, 0, w, .55, .70, 0, .07, ASHLAR_TRIM, "ft")
        f.box(trim, 0, w, tall - .3, tall, 0, .14, ASHLAR_TRIM, "ftb")
        for u in (0, w - .34):
            f.rect(trim, u, u + .34, -.3, tall - .3, .025, ASHLAR_TRIM)

        # Old Chapel (151308952): stepped Bargate-stone buttresses crowned by slender ashlar pinnacles & tall Gothic windows!
        if bid == OLD_CHAPEL and w > 12.0:
            n_b = max(4, round(w / 4.4))
            for i in range(n_b):
                _gothic_window(f, w * (i + .5) / n_b, tall * .24, min(1.8, w / n_b - 1.4), tall * .58, 2, tracery=True, segs=4)
                if i:
                    bu = w * i / n_b
                    f.box("stone", bu - .34, bu + .34, -.6, tall, 0, .48, STONE, "flrt")
                    pc = f.at(bu, 0, .28)[:2]
                    _octagonal_prism(batch, pc, ground + tall, ground + tall + 2.4, .24, .03, "ashlar", ASHLAR_TRIM, sides=6)
            continue
        if bid == OLD_CHAPEL and 7.5 < w <= 12.0:
            # West gable of Old Chapel: twin pointed Gothic windows under a circular rose oculus (matches 2005 photo!).
            for wu in (w * .34, w * .66):
                _gothic_window(f, wu, tall * .24, 1.75, tall * .56, 2, segs=4)
            oc_a = np.linspace(0, 2 * np.pi, 11)[:-1]
            f.polygon("ashlar", [(w * .5 + .85 * np.cos(t), tall + 1.2 + .85 * np.sin(t)) for t in oc_a], .04, ASHLAR_TRIM)
            _glass_polygon(f, [(w * .5 + .64 * np.cos(t), tall + 1.2 + .64 * np.sin(t)) for t in oc_a], .07, DARK_GLASS, extra=0.0)
            continue

        n = max(1, int(w / (3.8 if is_hero else 5.2)))
        for level in range(storeys):
            v = level * tall / storeys + (1.05 if level == 0 else .85)
            high = min(tall / storeys - 1.45, 2.25)
            if high < .8 or w < 2.6:
                continue
            for i in range(n):
                mullioned(f, w * (i + .5) / n, v, min(1.85, w / n - 1.0), high, rng, detailed=is_hero)
        if climb > 3 and w > 7.5:
            m = max(1, round(w / (9.5 if is_hero else 13.0)))
            for i in range(m):
                gable(batch, f, w * (i + .5) / m, min(4.0, w / m * .55), tall, min(climb * .85, 3.9), tint if stone else STONE, "tiles", rng, detailed=is_hero)

    # Tall grouped Victorian Bargate-stone & pale-ashlar chimneys standing prominently above the ridges.
    line = poly.buffer(-3.0, join_style="mitre")
    for g in polygons(line):
        for s in np.arange(rng.uniform(3, 8), g.exterior.length, 14 if is_hero else 22):
            at = np.array(g.exterior.interpolate(s).coords[0])
            ax = np.array([np.cos(angle), np.sin(angle)])
            _attached_chimney(batch, at, ax, ground + tall - .5, ground + tall + climb + 2.35, w=1.45, d=.76)

    for x, y, high, wide, kind in TOWERS.get(bid, ()):
        tower(batch, (x, y), ground, high, wide, kind, angle)


def far_outline(batch, home, ground, looks):
    """Add Charterhouse's iconic towers and tall Memorial Chapel silhouette to far.glb so they read on the hillside skyline."""
    from far import face
    bid = home["id"]
    if bid not in TOWERS and bid != CHAPEL:
        return
    stone_col = (.31, .25, .17)
    slate_col = (.20, .22, .25)
    clay_col = (.18, .11, .09)
    ashlar_col = (.46, .43, .36)

    if bid == CHAPEL:
        poly = Polygon(home["poly"])
        box = poly.minimum_rotated_rectangle
        c = np.array(shapely.orient_polygons(box, exterior_cw=False).exterior.coords)[:-1]
        if np.linalg.norm(c[1] - c[0]) < np.linalg.norm(c[2] - c[1]):
            c = np.roll(c, -1, 0)
        eaves, ridge = max(home["eaves"], ground + 17.2), max(home["ridge"], ground + 26.4)
        a, b, d, e = c
        r0, r1 = (e + a) * .5, (b + d) * .5
        for p, q in ((a, b), (b, d), (d, e), (e, a)):
            face(batch, [[*p, ground - 1], [*q, ground - 1], [*q, eaves], [*p, eaves]], stone_col)
        for p, q, end, start in ((a, b, r1, r0), (d, e, r0, r1)):
            face(batch, [[*p, eaves], [*q, eaves], [*end, ridge], [*start, ridge]], clay_col)
        for p, q, top in ((b, d, r1), (e, a, r0)):
            face(batch, [[*p, eaves], [*q, eaves], [*top, ridge]], stone_col)
        # 4 corner turrets sticking above the eaves parapet.
        for corner in c:
            hw = 1.15
            sq = [corner + [-hw, -hw], corner + [hw, -hw], corner + [hw, hw], corner + [-hw, hw]]
            for p, q in zip(sq, sq[1:] + sq[:1]):
                face(batch, [[*p, eaves - .5], [*q, eaves - .5], [*q, eaves + 3.2], [*p, eaves + 3.2]], ashlar_col)
                face(batch, [[*p, eaves + 3.2], [*q, eaves + 3.2], [*corner, eaves + 4.4]], slate_col)
        return

    ang = home["ridge_angle"]
    dx, dy = np.cos(ang), np.sin(ang)
    for x, y, tall, wide, kind in TOWERS[bid]:
        hw = wide * .5
        at = np.array([x, y])
        u, v = np.array([dx, dy]) * hw, np.array([-dy, dx]) * hw
        sq = [at - u - v, at + u - v, at + u + v, at - u + v]
        body = ground + (24.4 if kind == "founders" else tall * (.62 if kind != "flat" else 1.0))
        top = ground + tall
        for p, q in zip(sq, sq[1:] + sq[:1]):
            face(batch, [[*p, ground - 1], [*q, ground - 1], [*q, body], [*p, body]], stone_col)
            if kind == "founders":
                # Steep grey-slate pavilion + central fleche.
                face(batch, [[*p, body], [*q, body], [*at, top]], slate_col)
            elif kind != "flat":
                face(batch, [[*p, body], [*q, body], [*at, top]], clay_col)
        if kind == "founders":
            # 4 corner ashlar pinnacles so Founder's Tower silhouette is unmistakable from afar!
            for corner in sq:
                phw = .45
                psq = [corner + [-phw, -phw], corner + [phw, -phw], corner + [phw, phw], corner + [-phw, phw]]
                for p, q in zip(psq, psq[1:] + psq[:1]):
                    face(batch, [[*p, body], [*q, body], [*corner, body + 6.4]], ashlar_col)
