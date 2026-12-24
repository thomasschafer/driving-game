"""Cheap building wear and life details: alarms, lights, letterboxes, numbers, pipes, boards, dishes and roof fittings."""
import numpy as np

from kit import Frame
import signs as sign_atlas

BLACK = (.018, .018, .020)
DARK_GREY = (.08, .085, .095)
WHITE = (.88, .88, .85)
BRASS = (.76, .62, .26)
CHROME = (.64, .66, .68)
WARM_GLOW = (1.0, .86, .58)

# Pre-selected vertex alphas for src/world/materials.ts glass shader:
#   curtain = fract(a*3.7) >= 0.35 (width from fract(a*7.3))
#   blind   = fract(a*5.9) >= 0.70 (drop  from fract(a*11.1))
#   colour  = fract(a*17.0)
_BARE_ALPHAS = (0.02, 0.05, 0.08, 0.28, 0.33, 0.56, 0.60, 0.83)
_CURTAIN_ALPHAS = (0.11, 0.14, 0.17, 0.21, 0.24, 0.38, 0.42, 0.46, 0.64, 0.69, 0.74, 0.92, 0.96)
_BLIND_ALPHAS = (0.30, 0.31, 0.58, 0.59, 0.85, 0.86)
_BOTH_ALPHAS = (0.125, 0.155, 0.49, 0.50, 0.665, 0.98)

ALARM_COLOURS = (
    (.88, .88, .85),   # white bell box
    (.88, .66, .04),   # yellow ADT-style box
    (.04, .09, .22),   # dark navy box
    (.52, .54, .58),   # silver-grey box
)

AGENT_PALETTES = (
    ((.012, .028, .15), WHITE),         # navy & white
    ((.88, .70, .06), (.012, .028, .15)),  # yellow & navy
    ((.32, .014, .018), WHITE),         # crimson & white
    ((.008, .055, .026), (.88, .84, .68)),  # racing green & cream
)


def glass_alpha(rng, mode="residential"):
    """Pick a vertex alpha in (0, 1) giving varied curtains, blinds and bare rooms in the glass shader."""
    if mode == "office":
        return rng.choice(_BLIND_ALPHAS) if rng.random() < 0.45 else rng.choice(_BARE_ALPHAS)
    r = rng.random()
    if r < 0.28:
        return rng.choice(_BARE_ALPHAS)
    if r < 0.70:
        return rng.choice(_CURTAIN_ALPHAS)
    if r < 0.90:
        return rng.choice(_BLIND_ALPHAS)
    return rng.choice(_BOTH_ALPHAS)


def burglar_alarm(f, u, v, rng):
    """British hexagonal/pentagonal burglar alarm bell box with tiny bottom strobe lens (~12 tris)."""
    col = rng.choice(ALARM_COLOURS)
    strobe = (.86, .32, .03) if col[0] > 0.4 else (.08, .36, .82)
    f.box("paint", u - 0.10, u + 0.10, v - 0.11, v + 0.13, 0.0, 0.075, col, "flrtb")
    f.box("paint", u - 0.055, u + 0.055, v - 0.16, v - 0.11, 0.01, 0.068, strobe, "flrb")


def wall_light(f, u, v, style="lantern"):
    """Exterior wall-mounted coach lantern or modern up/down sconce beside an entrance (~14 tris)."""
    if style == "modern":
        f.box("metal", u - 0.045, u + 0.045, v - 0.10, v + 0.10, 0.0, 0.09, DARK_GREY, "flrtb")
        f.rect("lantern", u - 0.036, u + 0.036, v - 0.115, v - 0.095, 0.075, WARM_GLOW)
        f.rect("lantern", u - 0.036, u + 0.036, v + 0.095, v + 0.115, 0.075, WARM_GLOW)
    else:
        f.box("metal", u - 0.03, u + 0.03, v - 0.02, v + 0.06, 0.0, 0.14, BLACK, "flrt")
        f.box("metal", u - 0.085, u + 0.085, v + 0.08, v + 0.14, 0.05, 0.21, BLACK, "flrtb")
        f.box("lantern", u - 0.062, u + 0.062, v - 0.09, v + 0.08, 0.07, 0.19, WARM_GLOW, "flr")
        f.box("metal", u - 0.068, u + 0.068, v - 0.12, v - 0.09, 0.065, 0.195, BLACK, "flrb")


def letterbox(f, cx, v, brass=True):
    """Horizontal brass or chrome letterplate mounted across a residential door (~6 tris)."""
    col = BRASS if brass else CHROME
    f.box("metal", cx - 0.115, cx + 0.115, v - 0.030, v + 0.030, 0.024, 0.044, col, "flrtb")


def house_number(f, u, v, num_str, dark=True):
    """Crisp enamel or brass house-number plaque next to a front door (~4 tris)."""
    entry = sign_atlas.get_house_number(num_str)
    if entry is None:
        return
    bg = BLACK if dark else WHITE
    fg = WHITE if dark else BLACK
    f.box("paint", u - 0.085, u + 0.085, v - 0.058, v + 0.058, 0.0, 0.018, bg, "f")
    s0, t0, s1, t1 = entry["uv"]
    th = 0.076
    tw = min(0.145, th * entry["aspect"])
    th = tw / entry["aspect"]
    f.quad("sign", [(u - tw * 0.5, v - th * 0.5, 0.022), (u + tw * 0.5, v - th * 0.5, 0.022),
                    (u + tw * 0.5, v + th * 0.5, 0.022), (u - tw * 0.5, v + th * 0.5, 0.022)],
           fg, [(s0, t0), (s1, t0), (s1, t1), (s0, t1)])


def party_drainpipe(f, u, v0, v1, hopper=False):
    """Cast-iron or black uPVC downpipe at a party wall with wall clips and optional hopper (~16 tris)."""
    if v1 - v0 < 1.2:
        return
    f.box("metal", u - 0.032, u + 0.032, v0 + 0.12, v1, 0.02, 0.082, BLACK, "flr")
    # Small angled drainage shoe at ground level.
    f.box("metal", u - 0.036, u + 0.036, v0, v0 + 0.14, 0.02, 0.14, BLACK, "flrt")
    # Two slim fixing clips along the pipe.
    for frac in (0.35, 0.72):
        cv = v0 + (v1 - v0) * frac
        f.box("metal", u - 0.050, u + 0.050, cv - 0.02, cv + 0.02, 0.0, 0.09, BLACK, "f")
    if hopper:
        f.box("lead", u - 0.11, u + 0.11, v1 - 0.22, v1 + 0.02, 0.0, 0.16, (.32, .34, .36), "flrtb")


def satellite_dish(f, u, v):
    """Compact dark-grey British satellite dish mounted on an upper wall (~14 tris)."""
    f.box("metal", u - 0.02, u + 0.02, v - 0.06, v + 0.06, 0.0, 0.22, DARK_GREY, "flrtb")
    ang = np.linspace(0, 2 * np.pi, 7)[:-1]
    pts = [(u + 0.22 * np.cos(t), v + 0.11 + 0.17 * np.sin(t)) for t in ang]
    f.polygon("metal", pts, 0.25, DARK_GREY)
    f.box("metal", u - 0.015, u + 0.015, v + 0.02, v + 0.05, 0.25, 0.42, DARK_GREY, "flrtb")


def estate_agent_board(f, u, v, rng, kind="wall"):
    """British FOR SALE / TO LET / SOLD board on a timber post or angled wall bracket (~20 tris)."""
    bg, fg = rng.choice(AGENT_PALETTES)
    label = rng.choice(("TO\nLET", "FOR\nSALE")) if kind == "wall" else rng.choice(("FOR\nSALE", "FOR\nSALE", "SOLD"))
    entry = sign_atlas.get_agent_sign(label)
    if entry is None:
        return
    s0, t0, s1, t1 = entry["uv"]
    bw, bh = (0.76, 0.56) if kind == "wall" else (0.64, 0.52)

    if kind == "post":
        # Timber post standing 0.52 m forward of the wall with double-sided flag board.
        pz = 0.52
        f.box("wood", u - 0.032, u + 0.032, -0.3, v + bh * 0.5 + 0.08, pz - 0.032, pz + 0.032, WHITE, "flrt")
        f.box("paint", u + 0.03, u + 0.03 + bw, v - bh * 0.5, v + bh * 0.5, pz - 0.016, pz + 0.016, bg, "flrtb")
        # Front lettering (+w) and rear lettering (-w).
        cx = u + 0.03 + bw * 0.5
        th = min(bh * 0.72, (bw * 0.84) / entry["aspect"])
        tw = th * entry["aspect"]
        f.quad("sign", [(cx - tw * 0.5, v - th * 0.5, pz + 0.020), (cx + tw * 0.5, v - th * 0.5, pz + 0.020),
                        (cx + tw * 0.5, v + th * 0.5, pz + 0.020), (cx - tw * 0.5, v + th * 0.5, pz + 0.020)],
               fg, [(s0, t0), (s1, t0), (s1, t1), (s0, t1)])
        f.quad("sign", [(cx + tw * 0.5, v - th * 0.5, pz - 0.020), (cx - tw * 0.5, v - th * 0.5, pz - 0.020),
                        (cx - tw * 0.5, v + th * 0.5, pz - 0.020), (cx + tw * 0.5, v + th * 0.5, pz - 0.020)],
               fg, [(s0, t0), (s1, t0), (s1, t1), (s0, t1)])
    else:
        # Commercial projecting V-board mounted flat-angled on a 1st-floor High Street wall.
        f.box("metal", u - 0.02, u + 0.02, v - bh * 0.45, v + bh * 0.45, 0.0, 0.14, BLACK, "flr")
        f.box("paint", u - bw * 0.5, u + bw * 0.5, v - bh * 0.5, v + bh * 0.5, 0.12, 0.16, bg, "flrtb")
        th = min(bh * 0.72, (bw * 0.84) / entry["aspect"])
        tw = th * entry["aspect"]
        f.quad("sign", [(u - tw * 0.5, v - th * 0.5, 0.165), (u + tw * 0.5, v - th * 0.5, 0.165),
                        (u + tw * 0.5, v + th * 0.5, 0.165), (u - tw * 0.5, v + th * 0.5, 0.165)],
               fg, [(s0, t0), (s1, t0), (s1, t1), (s0, t1)])


def tv_aerial(batch, pos_xy, axis, z_base, rng):
    """Lightweight UK rooftop Yagi TV aerial clamped to a chimney stack (~18 tris)."""
    ang = rng.uniform(0.0, np.pi)
    d = np.array([np.cos(ang), np.sin(ang)])
    f = Frame(batch, pos_xy, d, z_base)
    col = (.32, .34, .36)
    mh = rng.uniform(1.15, 1.55)
    # Slim vertical mast.
    f.box("metal", -0.015, 0.015, 0.0, mh, -0.015, 0.015, col, "flr")
    # Horizontal boom + 3 slim cross-elements.
    f.box("metal", -0.45, 0.48, mh - 0.04, mh - 0.01, -0.014, 0.014, col, "ftb")
    for eu, span in ((-0.42, 0.30), (0.0, 0.24), (0.36, 0.18)):
        f.box("metal", eu - 0.012, eu + 0.012, mh - 0.04, mh - 0.01, -span, span, col, "ft")


def roof_vent(batch, pos_xy, z_surface, rng):
    """Short soil vent stack / flue terminal with weather cowl (~14 tris)."""
    f = Frame(batch, pos_xy, np.array([1.0, 0.0]), z_surface - 0.10)
    vh = rng.uniform(0.45, 0.68)
    f.box("metal", -0.055, 0.055, 0.0, vh, -0.055, 0.055, BLACK, "flrt")
    f.box("metal", -0.085, 0.085, vh, vh + 0.05, -0.085, 0.085, DARK_GREY, "flrtb")


def velux_rooflight(batch, eave_pt, along_dir, out_dir, eaves, rise, half, rng):
    """Flush pitched-roof Velux skylight sitting on a close residential or High Street roof slope (~12 tris)."""
    k = rise / max(half, 0.5)
    if k < 0.25 or half < 2.0:
        return
    inset = min(half * 0.55, rng.uniform(1.1, 1.9))
    rw = rng.uniform(0.78, 0.98)
    rh = rng.uniform(0.95, 1.18)
    # Depth along slope projects horizontally by rh / sqrt(1 + k^2) and vertically by rh * k / sqrt(1 + k^2).
    cos_a = 1.0 / np.hypot(1.0, k)
    sin_a = k * cos_a
    dz = rh * sin_a
    dh = rh * cos_a
    if inset + dh > half * 0.92:
        return

    z0 = eaves + inset * k
    z1 = z0 + dz
    p_bot = eave_pt - out_dir * inset
    p_top = eave_pt - out_dir * (inset + dh)
    # Offset slightly proud of roof tiles along the roof normal so there is never z-fighting.
    rn = np.array([out_dir[0] * sin_a, out_dir[1] * sin_a, cos_a])
    lift = rn * 0.055
    glass_lift = rn * 0.072

    hw = rw * 0.5
    u_vec = np.array([along_dir[0], along_dir[1], 0.0])
    c0 = np.array([p_bot[0], p_bot[1], z0]) - u_vec * hw
    c1 = np.array([p_bot[0], p_bot[1], z0]) + u_vec * hw
    c2 = np.array([p_top[0], p_top[1], z1]) + u_vec * hw
    c3 = np.array([p_top[0], p_top[1], z1]) - u_vec * hw

    def _add(mat, pts3, tint, extra=1.0):
        v = np.asarray(pts3, float)
        n = np.cross(v[1] - v[0], v[3] - v[0])
        if n[2] < 0:
            v, n = v[::-1], -n
        n = n / max(np.linalg.norm(n), 1e-9)
        batch.add(mat, v, [n] * 4, [(0, 0), (1, 0), (1, 1), (0, 1)], [[0, 1, 2], [0, 2, 3]], tint, extra)

    _add("metal", [c0 + lift, c1 + lift, c2 + lift, c3 + lift], DARK_GREY)
    # Inset reflective glass pane inside the dark flashing frame.
    g0 = c0 + u_vec * 0.07 + (c3 - c0) * 0.07 + glass_lift
    g1 = c1 - u_vec * 0.07 + (c2 - c1) * 0.07 + glass_lift
    g2 = c2 - u_vec * 0.07 - (c2 - c1) * 0.07 + glass_lift
    g3 = c3 + u_vec * 0.07 - (c3 - c0) * 0.07 + glass_lift
    _add("glass", [g0, g1, g2, g3], (.88, .92, .96), extra=0.0)
