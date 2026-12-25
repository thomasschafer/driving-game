"""Modern and large-footprint buildings: supermarkets, retail warehouses, offices, flat blocks and civic halls."""
import random

import mapbox_earcut as earcut
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import split

import details
from facade import BLACK, CREAM, WHITE, _draw_sign_quad
from kit import Frame
import signs as sign_atlas

# Linear RGB palettes.
DARK_METAL = (.075, .080, .090)
MID_METAL = (.24, .26, .29)
SILVER_CLAD = (.54, .56, .59)
SLATE_CLAD = (.19, .22, .26)
CONCRETE_LIGHT = (.72, .71, .67)
CONCRETE_MID = (.52, .51, .48)
ROOF_MEMBRANE = (.32, .33, .35)
METAL_ROOF = (.48, .51, .55)
TIMBER_CLAD = (.115, .076, .048)
STONE_TRIM = (.76, .72, .62)
WAITROSE_GREEN = (.012, .13, .052)
HOMEBASE_GREEN = (.012, .10, .034)
OFFICE_NAVY = (.014, .035, .095)

MODERN_BRICK_TINTS = (
    (.96, .84, .70),
    (1.02, .88, .72),
    (.92, .76, .64),
    (.88, .82, .72),
)
RENDER_LIGHT = (
    (.95, .94, .90),
    (.92, .90, .84),
    (.88, .88, .85),
)

def _office_glass_alpha(rng):
    return details.glass_alpha(rng, "office")


def _add_flat_cap(batch, mat, pts, z, tint):
    """Flat horizontal roof surface facing +z."""
    t = earcut.triangulate_float64(pts, np.array([len(pts)], "u4")).reshape(-1, 3)
    v = np.column_stack([pts, np.full(len(pts), z, float)])
    face = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    t[face[:, 2] < 0] = t[face[:, 2] < 0][:, [0, 2, 1]]
    batch.add(mat, v, [[0.0, 0.0, 1.0]] * len(pts), pts, t, tint)


def _add_up_face(batch, mat, verts, uv, tint):
    v = np.asarray(verts, float)
    n = np.cross(v[1] - v[0], v[-1] - v[0])
    sz = np.linalg.norm(n)
    if sz < 1e-10:
        return
    if n[2] < 0:
        v, n, uv = v[::-1], -n, uv[::-1]
    n = n / sz
    idx = [[0, 1, 2]] if len(v) == 3 else [[0, 1, 2], [0, 2, 3]]
    batch.add(mat, v, [n] * len(v), uv, idx, tint)


def _rooftop_plant(batch, poly, z_roof, axis, rng, large=False, rooflights=False):
    """HVAC air-handling units, plant enclosure and optional flush skylights seated inside a flat/shallow roof."""
    inset = poly.buffer(-2.2)
    if inset.is_empty:
        inset = poly.buffer(-1.2)
    if inset.is_empty:
        return
    # Use the largest interior polygon for placement.
    if inset.geom_type != "Polygon":
        polys = [g for g in getattr(inset, "geoms", ()) if g.geom_type == "Polygon"]
        if not polys:
            return
        inset = max(polys, key=lambda g: g.area)

    across = np.array([-axis[1], axis[0]])
    c = np.array(inset.centroid.coords[0])
    # Collect candidate positions spread along the building axis.
    n_units = 3 if (large and poly.area > 1200) else (2 if poly.area > 450 else 1)
    offsets = np.linspace(-0.28, 0.28, n_units) if n_units > 1 else [0.0]
    mrr = poly.minimum_rotated_rectangle
    mc = np.array(mrr.exterior.coords)[:-1]
    span_a = float((mc @ axis).max() - (mc @ axis).min())
    span_b = float((mc @ across).max() - (mc @ across).min())

    for k, frac in enumerate(offsets):
        pos = c + axis * (frac * span_a) + across * (rng.uniform(-0.15, 0.15) * span_b)
        if not inset.contains(Point(pos)):
            pos = c
        if not inset.contains(Point(pos)):
            continue
        pw = rng.uniform(2.2, 3.8) if large else rng.uniform(1.6, 2.6)
        pd = rng.uniform(1.6, 2.4) if large else rng.uniform(1.2, 1.8)
        ph = rng.uniform(1.2, 1.85) if large else rng.uniform(0.95, 1.45)
        f = Frame(batch, pos - axis * (pw * 0.5), axis, z_roof)
        col = SILVER_CLAD if k % 2 == 0 else MID_METAL
        f.box("metal", 0.0, pw, 0.0, ph, -pd * 0.5, pd * 0.5, col, "flrt")
        back = f.shifted(pw, 0.0, -pd * 0.5)
        back.u, back.w = -f.u, -f.w
        back.rect("metal", 0.0, pw, 0.0, ph, 0.0, col)
        # Dark intake louvre band on front and back of the AHU.
        f.rect("metal", pw * 0.14, pw * 0.86, ph * 0.28, ph * 0.78, pd * 0.5 + 0.015, DARK_METAL)
        back.rect("metal", pw * 0.14, pw * 0.86, ph * 0.28, ph * 0.78, 0.015, DARK_METAL)

    if rooflights and poly.area > 500:
        for side in (-0.22, 0.22):
            pos = c + across * (side * span_b)
            if not inset.contains(Point(pos)):
                continue
            rw = min(6.0, span_a * 0.30)
            rd = 1.6
            f = Frame(batch, pos - axis * (rw * 0.5), axis, z_roof)
            f.box("metal", 0.0, rw, 0.0, 0.24, -rd * 0.5, rd * 0.5, DARK_METAL, "flr")
            f.quad("glass", [(0.06, 0.25, -rd * 0.45), (rw - 0.06, 0.25, -rd * 0.45),
                             (rw - 0.06, 0.25, rd * 0.45), (0.06, 0.25, rd * 0.45)][::-1],
                   (.75, .82, .88), [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)


def flat_parapet_roof(batch, poly, pts, z_roof, parapet_h, parapet_mat, parapet_tint, coping_col,
                      axis, rng, plant=True, rooflights=False, large=False, skip_party=None):
    """Flat membrane roof behind a perimeter parapet wall with metal coping and rooftop plant."""
    _add_flat_cap(batch, "lead", pts, z_roof, ROOF_MEMBRANE)
    n = len(pts)
    for i in range(n):
        p, q = pts[i], pts[(i + 1) % n]
        w = float(np.linalg.norm(q - p))
        if w < 0.08 or (skip_party and skip_party[i]):
            continue
        f = Frame(batch, p, q - p, z_roof)
        if parapet_h > 0.08:
            f.rect(parapet_mat, 0.0, w, 0.0, parapet_h, 0.0, parapet_tint)
            # Inner parapet face so roof looks solid from higher viewpoints.
            f.quad(parapet_mat, [(w, 0.0, -0.26), (0.0, 0.0, -0.26), (0.0, parapet_h, -0.26), (w, parapet_h, -0.26)],
                   tuple(c * 0.85 for c in parapet_tint))
        f.box("metal", -0.02, w + 0.02, parapet_h, parapet_h + 0.09, -0.30, 0.06, coping_col, "flrtb")
    if plant:
        _rooftop_plant(batch, poly, z_roof, axis, rng, large=large, rooflights=rooflights)
    elif rng.random() < 0.45:
        c = np.array(poly.centroid.coords[0])
        details.roof_vent(batch, c, z_roof, rng)


def shallow_metal_roof(batch, poly, pts, z_eaves, rise_max, axis, across, parapet_h, parapet_mat, parapet_tint,
                       coping_col, rng, plant=True, rooflights=True, skip_party=None):
    """Shallow standing-seam metal roof (<= 7 deg) behind a perimeter parapet for supermarkets and retail sheds."""
    offset = pts @ across
    middle = float((offset.min() + offset.max()) * 0.5)
    half = max(float((offset.max() - offset.min()) * 0.5), 1.0)
    rise = min(rise_max, max(0.65, half * 0.085))
    z_fn = lambda p: z_eaves + rise * (1.0 - np.abs(np.atleast_2d(p) @ across - middle) / half)

    c = np.array(poly.centroid.coords[0])
    c = c + across * (middle - c @ across)
    ridge_line = LineString([c - axis * 200.0, c + axis * 200.0])
    halves = split(poly, ridge_line)
    slope = float(np.hypot(1.0, rise / half))
    for g in halves.geoms:
        p = np.array(g.exterior.coords)[:-1]
        side = np.sign(np.array(g.centroid.coords[0]) @ across - middle) or 1.0
        n = np.array([*(across * side * rise / half), 1.0])
        n /= np.linalg.norm(n)
        t = earcut.triangulate_float64(p, np.array([len(p)], "u4")).reshape(-1, 3)
        v = np.column_stack([p, z_fn(p)])
        face = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        t[face[:, 2] < 0] = t[face[:, 2] < 0][:, [0, 2, 1]]
        batch.add("lead", v, [n] * len(p),
                  np.column_stack([p @ axis, (middle + half * side - p @ across) * side * slope]), t, METAL_ROOF)

    # Perimeter parapet wall rising slightly above the shallow metal eave edge.
    n_pts = len(pts)
    for i in range(n_pts):
        p, q = pts[i], pts[(i + 1) % n_pts]
        w = float(np.linalg.norm(q - p))
        if w < 0.08 or (skip_party and skip_party[i]):
            continue
        zp = float(z_fn(p)[0])
        zq = float(z_fn(q)[0])
        top_z = max(zp, zq) + parapet_h
        f = Frame(batch, p, q - p, z_eaves)
        f.rect(parapet_mat, 0.0, w, 0.0, top_z - z_eaves, 0.0, parapet_tint)
        f.quad(parapet_mat, [(w, 0.0, -0.26), (0.0, 0.0, -0.26), (0.0, top_z - z_eaves, -0.26), (w, top_z - z_eaves, -0.26)],
               tuple(c * 0.85 for c in parapet_tint))
        f.box("metal", -0.02, w + 0.02, top_z - z_eaves, top_z - z_eaves + 0.10, -0.30, 0.07, coping_col, "flrtb")

    if plant:
        _rooftop_plant(batch, poly, z_eaves + rise * 0.65, axis, rng, large=True, rooflights=rooflights)


def _curtain_wall_band(f, u0, u1, v0, v1, rng, mullion_step=1.65, frame_col=DARK_METAL):
    """Horizontal ribbon glazing or curtain-wall band with crisp aluminium mullions and office-blind variety."""
    w = u1 - u0
    if w < 0.6 or v1 - v0 < 0.5:
        return
    cols = max(1, round(w / mullion_step))
    cw = w / cols
    f.box("metal", u0, u1, v0 - 0.05, v0 + 0.04, 0.0, 0.08, frame_col, "ftb")
    f.box("metal", u0, u1, v1 - 0.04, v1 + 0.05, 0.0, 0.08, frame_col, "ftb")
    for i in range(cols):
        a = u0 + i * cw
        b = a + cw
        alpha = _office_glass_alpha(rng)
        f.rect("glass", a + 0.03, b - 0.03, v0 + 0.03, v1 - 0.03, 0.025,
               (rng.uniform(0.86, 0.98),) * 3, [(0, 0), (1, 0), (1, 1), (0, 1)], alpha)
        f.box("metal", a - 0.035, a + 0.035, v0, v1, 0.02, 0.085, frame_col, "flr")
    f.box("metal", u1 - 0.035, u1 + 0.035, v0, v1, 0.02, 0.085, frame_col, "flr")


def _cladding_ribs(f, u0, u1, v0, v1, step, col):
    """Slim vertical architectural seams/ribs across profiled metal cladding."""
    if u1 - u0 < step:
        return
    n = max(1, int((u1 - u0) / step))
    for i in range(1, n):
        u = u0 + (u1 - u0) * i / n
        f.box("metal", u - 0.03, u + 0.03, v0, v1, 0.0, 0.045, col, "flr")


def _roller_shutter(f, u0, u1, v0, v1, col=MID_METAL):
    """Industrial/service bay grey roller shutter door with horizontal slats and steel jambs."""
    f.box("metal", u0 - 0.08, u0 + 0.04, v0, v1, 0.0, 0.08, DARK_METAL, "flr")
    f.box("metal", u1 - 0.04, u1 + 0.08, v0, v1, 0.0, 0.08, DARK_METAL, "flr")
    f.box("metal", u0 - 0.08, u1 + 0.08, v1, v1 + 0.14, 0.0, 0.10, DARK_METAL, "flrtb")
    f.rect("metal", u0 + 0.04, u1 - 0.04, v0, v1, 0.015, col)
    slat = tuple(c * 0.74 for c in col)
    for sv in np.arange(v0 + 0.35, v1 - 0.20, 0.38):
        f.rect("metal", u0 + 0.06, u1 - 0.06, sv - 0.02, sv, 0.025, slat)


def _boarding(f, u0, u1, v0, v1, w, col=TIMBER_CLAD):
    """Horizontal cedar boards, weathered unevenly, with the shadow line under each."""
    rows = max(2, round((v1 - v0) / 0.34))
    step = (v1 - v0) / rows
    f.box("wood", u0, u1, v0, v1, 0.0, w, tuple(c * 0.42 for c in col), "flrtb")
    for r in range(rows):
        tone = 0.86 + 0.34 * ((r * 7 + int(u0 * 3)) % 5) / 4
        f.rect("wood", u0, u1, v0 + r * step + 0.035, v0 + (r + 1) * step, w + 0.012, tuple(c * tone for c in col))


def _undercroft_carpark(f, u0, u1, v_top, rng, pier_step=5.4):
    """Open-sided concrete-pillared undercroft car park deck beneath a supermarket or flat block."""
    w = u1 - u0
    if w < 4.5 or v_top < 2.2:
        return
    depth = 3.2
    # A back wall, ceiling, ends and floor, in a surface that's still drawn far away, so that nobody can see through.
    f.rect("plain", u0, u1, -0.6, v_top, -depth, (.10, .10, .105))
    f.quad("plain", [(u0, 0.0, 0.0), (u1, 0.0, 0.0), (u1, 0.0, -depth), (u0, 0.0, -depth)], (.12, .12, .125))
    f.quad("plain", [(u0, v_top, -depth), (u1, v_top, -depth), (u1, v_top, 0.0), (u0, v_top, 0.0)], (.36, .36, .35))
    f.quad("plain", [(u0, -0.6, 0.0), (u0, -0.6, -depth), (u0, v_top, -depth), (u0, v_top, 0.0)], (.16, .16, .16))
    f.quad("plain", [(u1, -0.6, -depth), (u1, -0.6, 0.0), (u1, v_top, 0.0), (u1, v_top, -depth)], (.16, .16, .16))
    # Subtle strip luminaires inside the undercroft ceiling.
    n_bays = max(2, round(w / pier_step))
    bw = w / n_bays
    for i in range(n_bays):
        cu = u0 + (i + 0.5) * bw
        f.quad("lamp", [(cu - 0.55, v_top - 0.04, -1.6), (cu + 0.55, v_top - 0.04, -1.6),
                        (cu + 0.55, v_top - 0.04, -1.35), (cu - 0.55, v_top - 0.04, -1.35)], (.75, .78, .80))
    # Rhythmic concrete columns along the front edge + deep concrete transfer beam above.
    for i in range(n_bays + 1):
        pu = u0 + i * bw
        a = max(u0, pu - 0.24)
        b = min(u1, pu + 0.24)
        f.box("concrete", a, b, -0.6, v_top, -0.35, 0.08, CONCRETE_LIGHT, "flr")
        f.box("paint", a - 0.02, b + 0.02, 0.0, 0.55, -0.36, 0.10, (.22, .22, .23), "flrt")
    f.box("concrete", u0, u1, v_top - 0.28, v_top + 0.18, -0.40, 0.12, CONCRETE_LIGHT, "flrtb")
    # Low safety crash barrier / railing across the parking bays.
    for i in range(n_bays):
        a = u0 + i * bw + 0.26
        b = u0 + (i + 1) * bw - 0.26
        if i == n_bays // 2 and n_bays >= 3:
            continue  # Leave central vehicle entry opening clear!
        f.box("brick_old", a, b, -0.6, 0.95, -0.10, 0.06, (.88, .78, .68), "f")
        f.box("concrete", a, b, 0.95, 1.03, -0.12, 0.09, CONCRETE_MID, "ftb")
        # Galvanised louvres above the wall, which is all that shows of the car park from the pavement.
        for v in np.arange(1.12, v_top - 0.42, 0.24):
            f.quad("metal", [(a, v, 0.02), (b, v, 0.02), (b, v + 0.17, -0.09), (a, v + 0.17, -0.09)], (.045, .05, .055))


def build_supermarket(batch, bid, poly, pts, info, tags, ground, eaves, ridge, angle):
    """Waitrose (with undercroft car park), Homebase DIY shed, Co-op, Jewson and trade warehouses."""
    rng = random.Random(bid * 31 + 17)
    name = tags.get("name", "")
    shop = tags.get("shop", "")
    is_waitrose = (bid == 301054186) or ("Waitrose" in name)
    is_homebase = (bid == 154801264) or ("Homebase" in name)
    is_trade = shop in ("trade", "car_repair") or tags.get("building") in ("industrial", "warehouse") or bid in (1034603990, 402531509, 1016921167)

    # Align roof axis along the longest rectangle side.
    mrr = poly.minimum_rotated_rectangle
    mc = np.array(mrr.exterior.coords)[:-1]
    e0, e1 = mc[1] - mc[0], mc[2] - mc[1]
    long_e = e0 if np.linalg.norm(e0) >= np.linalg.norm(e1) else e1
    axis = long_e / max(float(np.linalg.norm(long_e)), 1e-6)
    across = np.array([-axis[1], axis[0]])

    if is_waitrose:
        wall_h = 7.4
        fascia_col = WAITROSE_GREEN
        parapet_mat, parapet_tint = "metal", DARK_METAL
    elif is_homebase:
        wall_h = 6.6
        fascia_col = HOMEBASE_GREEN
        parapet_mat, parapet_tint = "metal", HOMEBASE_GREEN
    elif is_trade:
        wall_h = float(np.clip(eaves - ground, 5.2, 7.6))
        fascia_col = (.02, .05, .14) if "Jewson" in name else (.045, .060, .080)
        parapet_mat, parapet_tint = "metal", fascia_col
    else:
        wall_h = float(np.clip(eaves - ground, 4.4, 6.8))
        fascia_col = (.008, .085, .15) if "Co-op" in name else ((.16, .01, .03) if "Majestic" in name else OFFICE_NAVY)
        parapet_mat, parapet_tint = "metal", DARK_METAL

    z_eaves = ground + wall_h
    if poly.area > 600:
        shallow_metal_roof(batch, poly, pts, z_eaves, 1.35, axis, across, 0.55,
                           parapet_mat, parapet_tint, DARK_METAL, rng,
                           plant=True, rooflights=True, skip_party=info["party"])
    else:
        flat_parapet_roof(batch, poly, pts, z_eaves, 0.55, parapet_mat, parapet_tint,
                          DARK_METAL, axis, rng, plant=True, rooflights=False, large=False, skip_party=info["party"])

    sign = sign_atlas.get_building_sign(f"suburb:{bid}")
    primary_front = info["front_idxs"][0] if info["front_idxs"] else -1
    front_set = set(info["front_idxs"])
    ret_set = set(info["return_idxs"])
    # For huge free-standing retail boxes, dress every long exterior edge (not just the single closest one).
    dress_all = poly.area > 600

    for idx, (p, q, w, mid, out) in enumerate(info["edges"]):
        if w < 0.08:
            continue
        f = Frame(batch, p, q - p, ground)
        if info["party"][idx]:
            f.rect("brick_old", 0.0, w, -0.6, wall_h, 0.0, (.90, .82, .74))
            continue

        dressed = dress_all or (idx in front_set) or (idx in ret_set)

        if is_waitrose:
            # Ground-level undercroft car park on long road-facing walls, brick + cedar cladding + green fascia above!
            if w >= 8.0 and (idx in front_set or idx in ret_set or w >= 16.0):
                deck_h = 2.85
                _undercroft_carpark(f, 0.0, w, deck_h, rng, pier_step=5.4)
                # Upper retail deck: warm brick piers + vertical cedar timber cladding + clerestory glazing.
                f.rect("brick_old", 0.0, w, deck_h + 0.18, wall_h - 1.15, 0.0, (.96, .82, .70))
                n_bays = max(2, round(w / 5.4))
                bw = w / n_bays
                for bi in range(n_bays):
                    ba, bb = bi * bw + 0.45, (bi + 1) * bw - 0.45
                    if bi % 2 == 0:
                        _boarding(f, ba, bb, deck_h + 0.35, wall_h - 1.25, 0.06)
                    else:
                        _curtain_wall_band(f, ba, bb, deck_h + 0.85, wall_h - 1.35, rng, mullion_step=1.5)
                # Crisp deep Waitrose-green upper fascia band + cantilevered metal eaves canopy.
                f.box("paint", 0.0, w, wall_h - 1.15, wall_h, 0.0, 0.14, WAITROSE_GREEN, "flrtb")
                f.box("metal", 0.0, w, wall_h - 0.12, wall_h + 0.05, 0.0, 0.65, DARK_METAL, "flrtb")
                if sign and (idx == primary_front or w >= 18.0):
                    _draw_sign_quad(f, sign, w * 0.5, wall_h - 0.58, 0.15, min(w * 0.48, 8.0), 0.78, WHITE)
            else:
                f.rect("brick_old", 0.0, w, -0.6, 2.85, 0.0, (.92, .80, .70))
                _boarding(f, 0.0, w, 2.85, wall_h - 1.15, 0.03)
                f.box("paint", 0.0, w, wall_h - 1.15, wall_h, 0.0, 0.12, WAITROSE_GREEN, "flrtb")
                f.box("metal", 0.0, w, wall_h - 0.12, wall_h + 0.05, 0.0, 0.55, DARK_METAL, "flrtb")
        elif is_homebase or is_trade:
            # Modern UK retail warehouse / trade shed: brick/concrete plinth + profiled metal cladding + fascia + loading/entrance bays.
            plinth = 2.15
            f.rect("brick_old", 0.0, w, -0.6, plinth, 0.0, (.90, .78, .68))
            f.box("concrete", 0.0, w, plinth - 0.06, plinth + 0.08, 0.0, 0.06, CONCRETE_LIGHT, "ftb")
            clad_col = SILVER_CLAD if is_homebase else SLATE_CLAD
            rib_col = MID_METAL if is_homebase else DARK_METAL
            fascia_h = 1.20 if is_homebase else 0.90
            f.rect("metal", 0.0, w, plinth + 0.08, wall_h - fascia_h, 0.0, clad_col)
            _cladding_ribs(f, 0.0, w, plinth + 0.08, wall_h - fascia_h, 2.8, rib_col)
            f.box("paint", 0.0, w, wall_h - fascia_h, wall_h, 0.0, 0.12, fascia_col, "flrtb")

            if dressed and w >= 8.0:
                if idx == primary_front or (is_homebase and w >= 28.0):
                    # Glazed main retail entrance & showroom bay with projecting steel canopy.
                    ent_w = min(w * 0.48, 16.0)
                    eu0, eu1 = (w - ent_w) * 0.5, (w + ent_w) * 0.5
                    f.rect("inside", eu0, eu1, 0.10, 3.6, 0.02, (.22, .21, .19))
                    f.rect("shopglass", eu0, eu1, 0.10, 3.6, 0.04)
                    n_m = max(3, round(ent_w / 2.2))
                    for mi in range(n_m + 1):
                        mu = eu0 + ent_w * mi / n_m
                        f.box("metal", mu - 0.05, mu + 0.05, 0.0, 3.65, 0.0, 0.09, DARK_METAL, "flr")
                    f.box("metal", eu0 - 0.8, eu1 + 0.8, 3.60, 3.85, 0.0, 1.85, DARK_METAL, "flrtb")
                    if eu0 > 3.0:
                        _curtain_wall_band(f, 1.6, eu0 - 1.2, wall_h - fascia_h - 1.25, wall_h - fascia_h - 0.25, rng, mullion_step=2.6)
                    if w - eu1 > 3.0:
                        _curtain_wall_band(f, eu1 + 1.2, w - 1.6, wall_h - fascia_h - 1.25, wall_h - fascia_h - 0.25, rng, mullion_step=2.6)
                    if sign:
                        _draw_sign_quad(f, sign, w * 0.5, wall_h - fascia_h * 0.5, 0.13, min(w * 0.44, 9.0), 0.84, WHITE)
                elif w >= 12.0:
                    # Flank elevation: rhythmic high clerestory glazing + roller-shutter loading bays!
                    _curtain_wall_band(f, 1.8, w - 1.8, wall_h - fascia_h - 1.35, wall_h - fascia_h - 0.25, rng, mullion_step=2.6)
                    n_doors = min(3, max(1, int(w / 14.0)))
                    for di in range(n_doors):
                        du = w * (di + 0.5) / n_doors
                        _roller_shutter(f, du - 1.8, du + 1.8, 0.0, 3.25)
        else:
            # Medium supermarket / showroom (Co-op, Majestic, etc.): brick upper + full glazed retail ground + bold fascia.
            fh0, fh1 = min(wall_h - 0.90, 3.05), min(wall_h - 0.10, 3.85)
            f.rect("brick_old", 0.0, w, -0.6, wall_h, 0.0, (.94, .84, .74))
            if w >= 4.0:
                f.box("paint", 0.0, w, fh0, fh1, 0.0, 0.10, fascia_col, "flrtb")
            if dressed and w >= 4.0:
                f.box("paint", 0.0, w, 0.0, 0.42, 0.0, 0.06, DARK_METAL, "ft")
                n_p = max(2, round(w / 2.2))
                for i in range(n_p):
                    u0, u1 = w * i / n_p + 0.10, w * (i + 1) / n_p - 0.10
                    f.rect("inside", u0, u1, 0.42, fh0 - 0.04, 0.015, (.22, .20, .18))
                    f.rect("shopglass", u0, u1, 0.42, fh0 - 0.04, 0.03)
                    f.box("metal", u0 - 0.05, u0 + 0.04, 0.42, fh0, 0.0, 0.06, DARK_METAL, "flr")
                if sign and idx == primary_front:
                    _draw_sign_quad(f, sign, w * 0.5, (fh0 + fh1) * 0.5, 0.11, min(w - 1.0, 7.5), 0.44, WHITE)


def build_modern_office(batch, bid, poly, pts, info, tags, ground, eaves, ridge, angle):
    """Contemporary Surrey office block, care home, library or institutional hall: flat parapet roof, ribbon glazing/curtain walling & plant."""
    rng = random.Random(bid * 43 + 7)
    name = tags.get("name", "")
    is_curtain = (bid in (153234879, 155616730, 385030719)) or (tags.get("office") in ("company", "it", "yes") and poly.area < 450)
    is_white = "White House" in name

    rel_eaves = max(eaves - ground, 5.8 if poly.area > 350 else 5.2)
    if "building:levels" in tags:
        try:
            rel_eaves = max(rel_eaves, int(tags["building:levels"]) * 3.15)
        except ValueError:
            pass
    if bid == 1468544518:  # Pepperpot House LIDAR e=1.0 dropout
        rel_eaves = max(rel_eaves, 6.6)
    levels = max(2, min(4, round(rel_eaves / 3.15)))
    wall_h = levels * 3.15
    storey = wall_h / levels

    mrr = poly.minimum_rotated_rectangle
    mc = np.array(mrr.exterior.coords)[:-1]
    e0, e1 = mc[1] - mc[0], mc[2] - mc[1]
    long_e = e0 if np.linalg.norm(e0) >= np.linalg.norm(e1) else e1
    axis = long_e / max(float(np.linalg.norm(long_e)), 1e-6)

    if is_white:
        wall_mat, wall_tint = "render", (.95, .94, .90)
    elif is_curtain:
        wall_mat, wall_tint = "concrete", CONCRETE_LIGHT
    else:
        wall_mat = rng.choices(("brick_red", "brick_old"), (.55, .45))[0]
        wall_tint = rng.choice(MODERN_BRICK_TINTS)

    flat_parapet_roof(batch, poly, pts, ground + wall_h, 0.58, wall_mat, wall_tint,
                      DARK_METAL, axis, rng, plant=True, rooflights=False, large=(poly.area > 500), skip_party=info["party"])

    sign = sign_atlas.get_building_sign(f"suburb:{bid}")
    primary_front = info["front_idxs"][0] if info["front_idxs"] else -1

    for idx, (p, q, w, mid, out) in enumerate(info["edges"]):
        if w < 0.08:
            continue
        f = Frame(batch, p, q - p, ground)
        if info["party"][idx]:
            f.rect(wall_mat, 0.0, w, -0.6, wall_h, 0.0, wall_tint)
            continue

        f.rect(wall_mat, 0.0, w, -0.6, wall_h, 0.0, wall_tint)
        if w < 2.6:
            continue

        # Dress all exterior walls >= 2.6 m wide so corners & flanks never show bare brick slabs.
        # Concrete floor spandrel bands + continuous ribbon windows (or curtain walling).
        for lvl in range(levels):
            v0 = lvl * storey
            if lvl > 0:
                f.box("concrete", 0.0, w, v0 - 0.10, v0 + 0.14, 0.0, 0.07, CONCRETE_LIGHT, "ftb")
            # Primary entrance lobby on ground floor of main front.
            if lvl == 0 and idx == primary_front and w >= 5.5:
                ent_w = min(4.2, w * 0.34)
                eu0, eu1 = (w - ent_w) * 0.5, (w + ent_w) * 0.5
                f.box("metal", eu0 - 0.10, eu1 + 0.10, 0.0, 2.75, 0.0, 0.08, DARK_METAL, "flrt")
                f.rect("inside", eu0, eu1, 0.08, 2.68, 0.02, (.24, .23, .21))
                f.rect("shopglass", eu0, eu1, 0.08, 2.68, 0.05)
                f.box("metal", (eu0 + eu1) * 0.5 - 0.04, (eu0 + eu1) * 0.5 + 0.04, 0.08, 2.68, 0.04, 0.09, DARK_METAL, "flr")
                f.box("metal", eu0 - 0.45, eu1 + 0.45, 2.75, 2.95, 0.0, 1.25, DARK_METAL, "flrtb")
                if sign:
                    _draw_sign_quad(f, sign, w * 0.5, 2.85, 1.26, min(ent_w + 0.4, 4.4), 0.24, WHITE)
                # Flanking ribbon windows either side of lobby.
                if eu0 > 2.2:
                    _curtain_wall_band(f, 0.75, eu0 - 0.55, 0.92, storey - 0.48, rng, mullion_step=1.65)
                if w - eu1 > 2.2:
                    _curtain_wall_band(f, eu1 + 0.55, w - 0.75, 0.92, storey - 0.48, rng, mullion_step=1.65)
            else:
                pad = 0.65 if is_curtain else 0.95
                if w - 2 * pad < 1.2:
                    continue
                if is_curtain:
                    _curtain_wall_band(f, pad, w - pad, v0 + 0.68, v0 + storey - 0.36, rng, mullion_step=1.55)
                else:
                    # Brick-piered ribbon bays (classic 1980s-2010s Surrey office / NHS block like Berkley House).
                    n_bays = max(1, round((w - 2 * pad) / 5.2))
                    bw = (w - 2 * pad) / n_bays
                    for bi in range(n_bays):
                        ba = pad + bi * bw + (0.28 if n_bays > 1 else 0.0)
                        bb = pad + (bi + 1) * bw - (0.28 if n_bays > 1 else 0.0)
                        _curtain_wall_band(f, ba, bb, v0 + 0.90, v0 + storey - 0.52, rng, mullion_step=1.55)


def build_modern_flats(batch, bid, poly, pts, info, tags, ground, eaves, ridge, angle):
    """Contemporary Surrey apartment block: flat parapet roof, optional zinc penthouse, balconies & undercroft bays."""
    rng = random.Random(bid * 41 + 3)
    close = info["d_route"] < 34.0
    rel_eaves = max(eaves - ground, 6.2)
    if "building:levels" in tags:
        try:
            rel_eaves = max(rel_eaves, int(tags["building:levels"]) * 2.95)
        except ValueError:
            pass
    rel_ridge = max(ridge - ground, rel_eaves + 0.4)
    levels = max(2, min(5, round(rel_eaves / 2.95)))
    wall_h = levels * 2.95
    storey = wall_h / levels

    mrr = poly.minimum_rotated_rectangle
    mc = np.array(mrr.exterior.coords)[:-1]
    e0, e1 = mc[1] - mc[0], mc[2] - mc[1]
    long_e = e0 if np.linalg.norm(e0) >= np.linalg.norm(e1) else e1
    axis = long_e / max(float(np.linalg.norm(long_e)), 1e-6)

    wall_mat = rng.choices(("brick_old", "brick_red", "render"), (.48, .40, .12))[0]
    wall_tint = rng.choice(RENDER_LIGHT) if wall_mat == "render" else rng.choice(MODERN_BRICK_TINTS)
    top_render = (levels >= 3 and wall_mat != "render" and rng.random() < 0.65)
    trim = DARK_METAL if rng.random() < 0.70 else (.86, .86, .83)

    # Flat parapet roof (zero cottage ridges, zero domestic chimneys!).
    flat_parapet_roof(batch, poly, pts, ground + wall_h, 0.52,
                      "render" if top_render else wall_mat,
                      (.94, .93, .89) if top_render else wall_tint,
                      DARK_METAL, axis, rng, plant=(poly.area > 360), rooflights=False, large=False, skip_party=info["party"])

    # Tall riverside blocks with LIDAR ridge well above eaves (e.g. 951676317, 951676328, 154756445): recessed zinc penthouse!
    if rel_ridge - wall_h >= 2.6 and levels >= 3 and poly.area > 450:
        pent = poly.buffer(-1.6)
        if not pent.is_empty:
            if pent.geom_type != "Polygon":
                polys = [g for g in getattr(pent, "geoms", ()) if g.geom_type == "Polygon"]
                pent = max(polys, key=lambda g: g.area) if polys else None
            if pent is not None and pent.area > 90:
                pent = pent.simplify(0.20)
                if not pent.exterior.is_ccw:
                    pent = Polygon(pent.exterior.coords[::-1])
                ppts = np.array(pent.exterior.coords)[:-1]
                ph = min(3.1, max(2.4, rel_ridge - wall_h - 0.6))
                pz0 = ground + wall_h
                _add_flat_cap(batch, "lead", ppts, pz0 + ph, ROOF_MEMBRANE)
                for p0, p1 in zip(ppts, np.roll(ppts, -1, 0)):
                    pw = float(np.linalg.norm(p1 - p0))
                    if pw < 0.3:
                        continue
                    pf = Frame(batch, p0, p1 - p0, pz0)
                    pf.rect("metal", 0.0, pw, 0.0, ph, 0.0, SLATE_CLAD)
                    pf.box("metal", -0.02, pw + 0.02, ph, ph + 0.14, -0.18, 0.18, DARK_METAL, "flrtb")
                    if pw > 3.2:
                        _curtain_wall_band(pf, 0.8, pw - 0.8, 0.25, ph - 0.35, rng, mullion_step=1.8)

    front_set = set(info["front_idxs"])
    primary_front = info["front_idxs"][0] if info["front_idxs"] else -1
    has_undercroft = (poly.area > 750 and levels >= 4)

    for idx, (p, q, w, mid, out) in enumerate(info["edges"]):
        if w < 0.08:
            continue
        f = Frame(batch, p, q - p, ground)
        if info["party"][idx]:
            f.rect(wall_mat, 0.0, w, -0.6, wall_h, 0.0, wall_tint)
            continue

        # Split brick lower levels + crisp cream render top storey (contemporary Surrey apartment styling).
        if top_render:
            tv = storey * (levels - 1)
            f.rect(wall_mat, 0.0, w, -0.6, tv, 0.0, wall_tint)
            f.rect("render", 0.0, w, tv, wall_h, 0.0, (.94, .93, .89))
        else:
            f.rect(wall_mat, 0.0, w, -0.6, wall_h, 0.0, wall_tint)

        if w < 2.8:
            continue

        # Concrete floor bands across every visible face.
        for lvl in range(1, levels):
            fv = lvl * storey
            f.box("concrete", 0.0, w, fv - 0.07, fv + 0.07, 0.0, 0.055, CONCRETE_LIGHT, "ftb")

        cols = max(1, round(w / 3.6))
        entry_col = cols // 2 if idx == primary_front else -1
        use_undercroft_here = (has_undercroft and idx != primary_front and w >= 12.0)
        if use_undercroft_here:
            _undercroft_carpark(f, 0.5, w - 0.5, storey - 0.12, rng, pier_step=5.0)

        for lvl in range(levels):
            if lvl == 0 and use_undercroft_here:
                continue
            v_floor = lvl * storey
            lvl_trim = DARK_METAL if (top_render and lvl == levels - 1) else trim
            for ci in range(cols):
                cu = w * (ci + 0.5) / cols
                if lvl == 0 and ci == entry_col:
                    ew = min(2.35, w / cols - 0.45)
                    u0, u1 = cu - ew * 0.5, cu + ew * 0.5
                    f.box("metal", u0 - 0.06, u1 + 0.06, 0.0, 2.42, 0.0, 0.06, DARK_METAL, "flrt")
                    f.rect("inside", u0, u1, 0.08, 2.36, 0.02, (.22, .21, .19))
                    f.rect("shopglass", u0, u1, 0.08, 2.36, 0.045)
                    f.box("metal", cu - 0.03, cu + 0.03, 0.08, 2.36, 0.045, 0.075, DARK_METAL, "flr")
                    f.box("metal", u0 - 0.28, u1 + 0.28, 2.42, 2.58, 0.0, 1.05, DARK_METAL, "flrtb")
                    details.wall_light(f, u0 - 0.20, 2.05, style="modern")
                    details.wall_light(f, u1 + 0.20, 2.05, style="modern")
                    continue

                want_balcony = (lvl >= 1 and (idx in front_set or w >= 10.0) and close and (ci % 2 == 0 or cols == 1) and w / cols >= 2.8)
                bw = min(2.30, w / cols - 0.65)
                u0, u1 = cu - bw * 0.5, cu + bw * 0.5
                if want_balcony:
                    # Tall French-door glazing behind projecting glass-and-steel balcony.
                    win_v0, win_v1 = v_floor + 0.14, v_floor + min(2.22, storey - 0.36)
                    f.box("metal", u0 + 0.06, u1 - 0.06, win_v0, win_v1, 0.0, 0.05, lvl_trim, "flrtb")
                    f.rect("glass", u0 + 0.12, u1 - 0.12, win_v0 + 0.05, win_v1 - 0.05, 0.052,
                           (rng.uniform(0.92, 1.06),) * 3, [(0, 0), (1, 0), (1, 1), (0, 1)], details.glass_alpha(rng, "residential"))
                    f.box("metal", cu - 0.025, cu + 0.025, win_v0 + 0.04, win_v1 - 0.04, 0.045, 0.065, lvl_trim, "flr")
                    proj = 0.92
                    f.box("concrete", u0 - 0.08, u1 + 0.08, v_floor - 0.06, v_floor + 0.12, 0.0, proj, CONCRETE_LIGHT, "flrtb")
                    rail_v = v_floor + 1.08
                    f.box("metal", u0 - 0.04, u1 + 0.04, rail_v - 0.03, rail_v + 0.02, proj - 0.04, proj, DARK_METAL, "flrtb")
                    for su in (u0 - 0.04, u1 + 0.04):
                        f.box("metal", su - 0.02, su + 0.02, rail_v - 0.03, rail_v + 0.02, 0.0, proj, DARK_METAL, "flrtb")
                        f.box("metal", su - 0.02, su + 0.02, v_floor + 0.12, rail_v, proj - 0.04, proj, DARK_METAL, "flr")
                    f.rect("glass", u0, u1, v_floor + 0.16, rail_v - 0.05, proj - 0.02, (.35, .42, .48),
                           [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)
                else:
                    ww = min(2.05, w / cols - 0.72)
                    wh = min(1.42, storey - 0.95)
                    wu0, wu1 = cu - ww * 0.5, cu + ww * 0.5
                    wv0, wv1 = v_floor + 0.80, v_floor + 0.80 + wh
                    f.box("plain", wu0 - 0.05, wu1 + 0.05, wv0 - 0.07, wv0 + 0.01, 0.0, 0.08, CONCRETE_LIGHT, "ftb")
                    f.box("metal", wu0, wu1, wv0, wv1, 0.0, 0.05, lvl_trim, "flrt")
                    f.rect("glass", wu0 + 0.05, wu1 - 0.05, wv0 + 0.05, wv1 - 0.05, 0.052,
                           (rng.uniform(0.92, 1.06),) * 3, [(0, 0), (1, 0), (1, 1), (0, 1)], details.glass_alpha(rng, "residential"))
                    f.box("metal", cu - 0.02, cu + 0.02, wv0 + 0.05, wv1 - 0.05, 0.045, 0.062, lvl_trim, "flr")


def build_modern_townhouse(batch, bid, poly, pts, info, cluster, ground, eaves, ridge, angle):
    """Contemporary 3-storey flat/parapet townhouse (e.g. Flambard Way riverside terrace)."""
    crng = random.Random(cluster["id"] * 53 + 11)
    hrng = random.Random(bid * 37 + 5)
    wall_h = float(np.clip(eaves - ground, 8.4, 10.2))
    storey = wall_h / 3.0
    brick_tint = crng.choice(MODERN_BRICK_TINTS)
    brick_mat = "brick_old" if crng.random() < 0.55 else "brick_red"
    trim = DARK_METAL

    mrr = poly.minimum_rotated_rectangle
    mc = np.array(mrr.exterior.coords)[:-1]
    e0, e1 = mc[1] - mc[0], mc[2] - mc[1]
    long_e = e0 if np.linalg.norm(e0) >= np.linalg.norm(e1) else e1
    axis = long_e / max(float(np.linalg.norm(long_e)), 1e-6)

    flat_parapet_roof(batch, poly, pts, ground + wall_h, 0.42, "render", (.95, .94, .90),
                      DARK_METAL, axis, hrng, plant=False, skip_party=info["party"])

    front_set = set(info["front_idxs"])
    primary_front = info["front_idxs"][0] if info["front_idxs"] else -1

    for idx, (p, q, w, mid, out) in enumerate(info["edges"]):
        if w < 0.08:
            continue
        f = Frame(batch, p, q - p, ground)
        if info["party"][idx]:
            f.rect(brick_mat, 0.0, w, -0.6, wall_h, 0.0, brick_tint)
            continue

        # Warm brick lower two floors, crisp white render top floor, concrete band courses.
        f.rect(brick_mat, 0.0, w, -0.6, storey * 2.0, 0.0, brick_tint)
        f.rect("render", 0.0, w, storey * 2.0, wall_h, 0.0, (.95, .94, .90))
        f.box("concrete", 0.0, w, storey * 2.0 - 0.06, storey * 2.0 + 0.07, 0.0, 0.055, CONCRETE_LIGHT, "ftb")

        if idx not in front_set and idx not in info["return_idxs"]:
            continue
        if w < 2.6:
            continue

        # Ground floor: integral dark garage door + contemporary front door with flat metal canopy.
        if idx == primary_front and w >= 4.2:
            gw = min(2.35, w * 0.48)
            _roller_shutter(f, 0.35, 0.35 + gw, 0.0, 2.15, DARK_METAL)
            du0, du1 = w - 1.30, w - 0.35
            f.box("metal", du0 - 0.05, du1 + 0.05, 0.0, 2.18, 0.0, 0.05, DARK_METAL, "flrt")
            f.rect("paint", du0, du1, 0.05, 2.14, 0.035, hrng.choice((DARK_METAL, (.04, .09, .14), (.12, .06, .04))))
            f.rect("glass", du0 + 0.25, du1 - 0.25, 0.85, 1.90, 0.045, (.92, .95, .98), [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)
            f.box("metal", du0 - 0.22, du1 + 0.22, 2.22, 2.34, 0.0, 0.65, DARK_METAL, "flrtb")
            details.letterbox(f, (du0 + du1) * 0.5, 0.88, brass=False)
            details.house_number(f, du0 - 0.14, 1.60, str((bid % 20) + 1), dark=True)
            details.wall_light(f, du0 - 0.14, 1.92, style="modern")
            if info["party_left"]:
                details.party_drainpipe(f, 0.08, 0.0, wall_h - 0.10, hopper=False)
            if hrng.random() < 0.40:
                details.burglar_alarm(f, w - 0.36, wall_h - 0.55, hrng)

        # 1st & 2nd floor tall dark-grey contemporary windows + Juliet balcony on 1st floor.
        for lvl in (1, 2):
            v0 = lvl * storey
            cols = 2 if w >= 4.8 else 1
            for ci in range(cols):
                cu = w * (ci + 0.5) / cols
                ww = min(1.55, w / cols - 0.65)
                if lvl == 1 and ci == 0 and idx == primary_front:
                    # Tall French window with glass Juliet balcony rail.
                    wv0, wv1 = v0 + 0.16, v0 + storey - 0.45
                    f.box("metal", cu - ww * 0.5, cu + ww * 0.5, wv0, wv1, 0.0, 0.05, trim, "flrt")
                    f.rect("glass", cu - ww * 0.5 + 0.05, cu + ww * 0.5 - 0.05, wv0 + 0.05, wv1 - 0.05, 0.052,
                           (hrng.uniform(0.92, 1.06),) * 3, [(0, 0), (1, 0), (1, 1), (0, 1)], hrng.uniform(0.02, 0.98))
                    f.box("metal", cu - 0.02, cu + 0.02, wv0 + 0.05, wv1 - 0.05, 0.045, 0.065, trim, "flr")
                    f.box("metal", cu - ww * 0.55, cu + ww * 0.55, v0 + 1.05, v0 + 1.10, 0.0, 0.16, DARK_METAL, "flrtb")
                    f.rect("glass", cu - ww * 0.52, cu + ww * 0.52, v0 + 0.20, v0 + 1.05, 0.14, (.35, .42, .48),
                           [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)
                else:
                    wv0, wv1 = v0 + 0.78, v0 + storey - 0.55
                    f.box("metal", cu - ww * 0.5, cu + ww * 0.5, wv0, wv1, 0.0, 0.05, trim, "flrtb")
                    f.rect("glass", cu - ww * 0.5 + 0.05, cu + ww * 0.5 - 0.05, wv0 + 0.05, wv1 - 0.05, 0.052,
                           (hrng.uniform(0.92, 1.06),) * 3, [(0, 0), (1, 0), (1, 1), (0, 1)], hrng.uniform(0.02, 0.98))
                    f.box("metal", cu - 0.02, cu + 0.02, wv0 + 0.05, wv1 - 0.05, 0.045, 0.065, trim, "flr")


def build_historic_club(batch, bid, poly, pts, info, tags, ground, eaves, ridge, angle):
    """Grand Victorian/Edwardian 3-storey brick club/civic building (11 Wharf St Conservative Club)."""
    rng = random.Random(bid * 19 + 3)
    rel_eaves = max(eaves - ground, 8.4)
    rel_ridge = max(ridge - ground, rel_eaves + 2.4)
    wall_h = rel_eaves
    storey = wall_h / 3.0
    wall_mat, wall_tint = "brick_red", (.96, .76, .66)

    mrr = poly.minimum_rotated_rectangle
    mc = np.array(mrr.exterior.coords)[:-1]
    e0, e1 = mc[1] - mc[0], mc[2] - mc[1]
    long_e = e0 if np.linalg.norm(e0) >= np.linalg.norm(e1) else e1
    axis = long_e / max(float(np.linalg.norm(long_e)), 1e-6)
    across = np.array([-axis[1], axis[0]])

    # Shallow slate roof behind a crisp stone-coped brick parapet.
    shallow_metal_roof(batch, poly, pts, ground + wall_h, 2.2, axis, across, 0.55,
                       wall_mat, wall_tint, STONE_TRIM, rng, plant=False, rooflights=False, skip_party=info["party"])

    sign = sign_atlas.get_building_sign(f"suburb:{bid}")
    primary_front = info["front_idxs"][0] if info["front_idxs"] else -1

    for idx, (p, q, w, mid, out) in enumerate(info["edges"]):
        if w < 0.08:
            continue
        f = Frame(batch, p, q - p, ground)
        f.rect(wall_mat, 0.0, w, -0.6, wall_h, 0.0, wall_tint)
        if info["party"][idx] or w < 3.0:
            continue
        # Stone plinth, belt courses and eaves cornice.
        f.box("ashlar", 0.0, w, -0.6, 0.65, 0.0, 0.04, STONE_TRIM, "ft")
        for lvl in (1, 2):
            f.box("ashlar", 0.0, w, lvl * storey - 0.08, lvl * storey + 0.08, 0.0, 0.06, STONE_TRIM, "ftb")
        f.box("ashlar", -0.04, w + 0.04, wall_h - 0.14, wall_h + 0.06, 0.0, 0.18, STONE_TRIM, "flrtb")

        cols = max(1, round(w / 3.0))
        for lvl in range(3):
            v0 = lvl * storey + 0.72
            wh = min(1.52 if lvl < 2 else 1.25, storey - 0.95)
            for ci in range(cols):
                cu = w * (ci + 0.5) / cols
                if lvl == 0 and idx == primary_front and ci == cols // 2:
                    # Classical stone entrance portico.
                    pw = min(2.2, w / cols - 0.4)
                    f.box("ashlar", cu - pw * 0.5, cu + pw * 0.5, -0.6, 0.20, 0.0, 0.65, STONE_TRIM, "flrt")
                    for su in (cu - pw * 0.42, cu + pw * 0.42):
                        f.box("ashlar", su - 0.14, su + 0.14, 0.20, 2.55, 0.35, 0.60, STONE_TRIM, "flr")
                    f.box("ashlar", cu - pw * 0.58, cu + pw * 0.58, 2.55, 2.88, 0.0, 0.72, STONE_TRIM, "flrtb")
                    f.rect("paint", cu - 0.62, cu + 0.62, 0.20, 2.45, 0.02, (.012, .025, .07))
                    if sign:
                        _draw_sign_quad(f, sign, cu, 2.72, 0.73, pw, 0.24, (.04, .04, .04))
                    continue
                ww = min(1.06, w / cols - 0.70)
                u0, u1 = cu - ww * 0.5, cu + ww * 0.5
                f.box("ashlar", u0 - 0.08, u1 + 0.08, v0 - 0.09, v0 + 0.01, 0.0, 0.09, STONE_TRIM, "ftb")
                f.box("ashlar", u0 - 0.10, u1 + 0.10, v0 + wh, v0 + wh + 0.22, 0.0, 0.08, STONE_TRIM, "flrtb")
                f.box("plain", u0, u1, v0, v0 + wh, 0.0, 0.04, WHITE, "flrt")
                f.rect("glass", u0 + 0.05, u1 - 0.05, v0 + 0.05, v0 + wh - 0.05, 0.042,
                       (rng.uniform(0.92, 1.06),) * 3, [(0, 0), (1, 0), (1, 1), (0, 1)], rng.uniform(0.02, 0.98))
                mid_v = v0 + wh * 0.5
                f.rect("plain", u0 + 0.05, u1 - 0.05, mid_v - 0.022, mid_v + 0.022, 0.048, WHITE)
                f.rect("plain", cu - 0.016, cu + 0.016, v0 + 0.05, v0 + wh - 0.05, 0.048, WHITE)


def mass_modern(batch, poly, pts, ground, eaves, ridge, angle, wall, tint, skip, near, rng):
    """Cheap modern flat-roofed parapet building for large footprints (>300 m2) handled by mass.py (zero chimneys!)."""
    wall_h = max(eaves - ground, 4.2)
    mrr = poly.minimum_rotated_rectangle
    mc = np.array(mrr.exterior.coords)[:-1]
    e0, e1 = mc[1] - mc[0], mc[2] - mc[1]
    long_e = e0 if np.linalg.norm(e0) >= np.linalg.norm(e1) else e1
    axis = long_e / max(float(np.linalg.norm(long_e)), 1e-6)
    across = np.array([-axis[1], axis[0]])

    wall_mat = wall if wall != "stone" else "brick_old"
    if ridge - eaves > 1.8 and poly.area > 700:
        shallow_metal_roof(batch, poly, pts, ground + wall_h, 1.3, axis, across, 0.50,
                           wall_mat, tint, DARK_METAL, rng, plant=near, rooflights=False)
    else:
        flat_parapet_roof(batch, poly, pts, ground + wall_h, 0.48, wall_mat, tint,
                          DARK_METAL, axis, rng, plant=near, rooflights=False, large=(poly.area > 600))

    levels = max(1, min(4, round(wall_h / 3.1)))
    storey = wall_h / levels
    for p, q in zip(pts, np.roll(pts, -1, 0)):
        w = float(np.linalg.norm(q - p))
        if w < 0.08 or skip(p, q):
            continue
        f = Frame(batch, p, q - p, ground)
        f.rect(wall_mat, 0.0, w, -0.6, wall_h, 0.0, tint)
        if near and w > 4.2:
            for lvl in range(levels):
                v0 = lvl * storey
                if lvl > 0:
                    f.box("concrete", 0.0, w, v0 - 0.07, v0 + 0.07, 0.0, 0.04, CONCRETE_LIGHT, "ftb")
                _curtain_wall_band(f, 0.85, w - 0.85, v0 + 0.88, v0 + storey - 0.52, rng, mullion_step=2.4)
