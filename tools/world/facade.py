"""Street fronts: walls with real window openings, shopfronts with rooms behind the glass, and roofs."""
import random
from dataclasses import dataclass, field

import mapbox_earcut as earcut
import numpy as np
from shapely.geometry import Polygon, box as shapely_box

import details
from interiors import room
from kit import Frame
import signs as sign_atlas

WHITE, CREAM, BLACK = (.86, .85, .81), (.80, .74, .60), (.018, .018, .02)
STONE_LIGHT, GOLD = (.78, .73, .62), (.92, .74, .22)
VALID_WINDOWS = ("sash", "sash2", "casement", "leaded", "bow", "oriel", "arched")
VALID_LINTELS = ("arch", "keystone", "stone", "cornice", "shaped", "none")
VALID_TOPS = ("eaves", "parapet", "gable", "dutch", "pediment")
VALID_CORNICES = ("none", "dentil", "brackets", "balustrade")
VALID_PANELS = (None, "oval", "arches", "pilasters")


@dataclass
class Style:
    wall: str = "brick_old"
    tint: tuple = (1, 1, 1)
    floors: int = 1                 # Storeys above the ground floor (0 = low eaves directly over shopfront).
    bays: int = 0                   # Windows across; 0 picks from the width.
    window: str = "sash"            # sash, sash2, casement, leaded, bow, oriel or arched
    size: tuple = (1.0, 1.55)
    trim: tuple = WHITE
    lintel: str = "arch"            # arch, keystone, stone, cornice, shaped or none
    top: str = "eaves"              # eaves, parapet, gable, dutch or pediment
    gables: int = 1
    roof: str = "tiles"
    dormers: int = 0
    string: bool = False            # Projecting course between storeys.
    cornice: str = "none"           # none, dentil, brackets or balustrade
    timber: bool = False
    tile_hung: bool | int = False   # Clay tile-hanging on upper floor(s).
    diaper: bool = False            # Chequered Flemish-bond brickwork with dark vitrified headers.
    quoins: bool | str = False      # Alternating corner quoins: True/"stone" or "brick".
    panels: str | None = None       # Moulded wall panels between 1st-floor windows: oval, arches or pilasters.
    band: dict | None = None        # Contrasting wall band: dict(wall, tint, v0, v1).
    pediment: dict | None = None    # Triangular pediment over all or part of front: u0, u1, rise, crest, open_bed.
    centre_window: dict | None = None  # Tall feature window + optional porch & balcony: pos, width, porch, balcony.
    ground_piers: dict | None = None   # Classical/historic ground floor: kind ("bank"|"hotel"), plinth, ...
    shop: dict | None = field(default_factory=dict)
    shop_span: tuple | None = None  # Optional (u0_frac, u1_frac) for a partial-width shopfront.
    arch: float | dict | None = None   # Position (0..1) or dict for a coach arch.
    awning: dict | None = None      # Canvas awning or tiled pentice canopy.
    hanging_sign: dict | None = None   # Projecting sign on wrought-iron bracket.
    clock: dict | None = None          # Projecting double-faced High Street bracket clock.
    hopper: bool = False            # Cast-iron downpipe and lead rainwater hopper(s).
    lettering: str | dict | None = None
    chimneys: int = 1
    sign_edge: int | None = None    # Which side of its outline carries the name, if it has several fronts.
    gable_timber: bool = False      # Vertical timber framing in gable peaks.
    gable_window: str | None = None # Optional gable window style ("wide").


def _arched_window(f, u0, u1, v0, v1, trim, rng, double_door=False):
    """Round-headed multi-pane window with semicircular fanlight and optional balcony doors at base."""
    depth, w, h = .14, u1 - u0, v1 - v0
    r = w / 2
    cx, spring = (u0 + u1) / 2, v1 - r
    frame, bar = .06, .022
    back, room_id = -depth, rng.random()
    # Reveal sides & sill.
    for side, u in ((1, u0), (-1, u1)):
        g = f.shifted(u, 0, 0).turned(side)
        g.rect("plain", *((0, depth) if side > 0 else (-depth, 0)), v0, spring, 0, tuple(c * .92 for c in trim))
    f.box("plain", u0 - .07, u1 + .07, v0 - .08, v0, -depth, .07, trim, "flrtb")
    # Curved arch head reveal and white frame rim.
    segs = 10
    angles = np.linspace(0, np.pi, segs + 1)
    arc = [(cx + r * np.cos(t), spring + r * np.sin(t)) for t in angles]
    for p, q in zip(arc[:-1], arc[1:]):
        f.quad("plain", [(p[0], p[1], -depth), (p[0], p[1], 0), (q[0], q[1], 0), (q[0], q[1], -depth)], tuple(c * .88 for c in trim))
    # Glass polygon covering rectangular shaft (normalized 0..1 UVs) + semicircular arch head.
    f.rect("glass", u0, u1, v0, spring, back - .012, (rng.uniform(.92, 1.08),) * 3,
           [(0, 0), (1, 0), (1, 1), (0, 1)], details.glass_alpha(rng, "residential"))
    f.polygon("glass", [(u0, spring), (u1, spring), *arc], back - .012, (rng.uniform(.92, 1.08),) * 3, 0.0)
    # Outer vertical jambs and sill rail.
    for a, b, c, d in ((u0, u0 + frame, v0, spring), (u1 - frame, u1, v0, spring), (u0, u1, v0, v0 + frame * 1.2)):
        f.box("plain", a, b, c, d, back, back + .045, trim, "flrt")
    # Spring-line transom & white impost blocks.
    f.box("plain", u0 + frame, u1 - frame, spring - .03, spring + .03, back, back + .045, trim, "ftb")
    for side_u in (u0 - .14, u1 + .02):
        f.box("plain", side_u, side_u + .12, spring - .05, spring + .06, 0, .055, trim, "flrtb")
    # Radial fanlight bars and inner semicircular ring.
    inner_r = r * .52
    for t in np.linspace(np.pi / 5, 4 * np.pi / 5, 4):
        p0 = (cx + inner_r * np.cos(t), spring + inner_r * np.sin(t))
        p1 = (cx + (r - .02) * np.cos(t), spring + (r - .02) * np.sin(t))
        dx, dy = -(p1[1] - p0[1]), p1[0] - p0[0]
        L = max(np.hypot(dx, dy), 1e-6)
        nx, ny = dx / L * .014, dy / L * .014
        f.quad("plain", [(p0[0] - nx, p0[1] - ny, back + .025), (p0[0] + nx, p0[1] + ny, back + .025),
                         (p1[0] + nx, p1[1] + ny, back + .025), (p1[0] - nx, p1[1] - ny, back + .025)], trim)
    inner_arc = [(cx + inner_r * np.cos(t), spring + inner_r * np.sin(t)) for t in np.linspace(0, np.pi, 9)]
    for p, q in zip(inner_arc[:-1], inner_arc[1:]):
        dx, dy = -(q[1] - p[1]), q[0] - p[0]
        L = max(np.hypot(dx, dy), 1e-6)
        nx, ny = dx / L * .016, dy / L * .016
        f.quad("plain", [(p[0] - nx, p[1] - ny, back + .025), (q[0] - nx, q[1] - ny, back + .025),
                         (q[0] + nx, q[1] + ny, back + .025), (p[0] + nx, p[1] + ny, back + .025)], trim)
    # Multi-pane glazing grid down the tall shaft.
    across = max(3, round(w / .35))
    up = max(4, round((spring - v0) / .38))
    if double_door:
        split_v = v0 + (spring - v0) * .42
        f.box("plain", u0, u1, split_v - .06, split_v + .06, back, back + .055, trim, "ftb")
        f.box("plain", cx - .035, cx + .035, v0 + frame, split_v, back, back + .045, trim, "flr")
    for i in range(1, across):
        u = u0 + w * i / across
        f.box("plain", u - bar / 2, u + bar / 2, v0 + frame, spring, back, back + .024, trim, "f")
    for j in range(1, up):
        v = v0 + (spring - v0) * j / up
        f.box("plain", u0 + frame, u1 - frame, v - bar / 2, v + bar / 2, back, back + .024, trim, "f")
    # Rubbed-brick arch surround and bold white keystone at the crown.
    outer_r = r + .24
    for t0, t1 in zip(angles[:-1], angles[1:]):
        f.quad("brick_red", [
            (cx + r * np.cos(t0), spring + r * np.sin(t0), .005),
            (cx + outer_r * np.cos(t0), spring + outer_r * np.sin(t0), .005),
            (cx + outer_r * np.cos(t1), spring + outer_r * np.sin(t1), .005),
            (cx + r * np.cos(t1), spring + r * np.sin(t1), .005),
        ], (1.08, .72, .56))
    f.box("plain", cx - .09, cx + .09, v1 - .02, v1 + .28, 0, .055, trim, "flrtb")


def _bay_window(f, u0, u1, v0, v1, kind, trim, roof_mat, rng):
    """Projecting 3-facet canted bow or oriel window standing proud of the wall."""
    w, h = u1 - u0, v1 - v0
    proj = .38 if kind == "bow" else .44
    side_u = min(.32, w * .24)
    a, b = u0 + side_u, u1 - side_u
    # Underside plinth or corbelled brackets.
    f.quad("plain", [(u0, v0, 0), (u1, v0, 0), (b, v0, proj), (a, v0, proj)], tuple(c * .85 for c in trim))
    f.box("plain", a - .04, b + .04, v0 - .10, v0, proj - .06, proj + .04, trim, "flrtb")
    if kind == "oriel":
        for bu in (a + .08, b - .08):
            f.box("plain", bu - .06, bu + .06, v0 - .34, v0 - .04, 0, proj * .82, trim, "flrb")
    # Three canted glass + frame facets.
    facets = [((u0, 0), (a, proj)), ((a, proj), (b, proj)), ((b, proj), (u1, 0))]
    room_id = details.glass_alpha(rng, "residential")
    for (p0, w0), (p1, w1) in facets:
        seg_w = np.hypot(p1 - p0, w1 - w0)
        if seg_w < .12:
            continue
        du, dw = (p1 - p0) / seg_w, (w1 - w0) / seg_w
        # Build a local sub-frame aligned with this angled facet.
        sub = Frame.__new__(Frame)
        sub.batch, sub.v = f.batch, f.v
        sub.u = du * f.u + dw * f.w
        sub.w = np.cross(sub.u, sub.v)
        sub.o = f.at(p0, v0, w0)
        sub.rect("glass", .04, seg_w - .04, .05, h - .05, -.02, (rng.uniform(.92, 1.08),) * 3, [(0, 0), (1, 0), (1, 1), (0, 1)], room_id)
        for x0, x1, y0, y1 in ((0, .05, 0, h), (seg_w - .05, seg_w, 0, h), (0, seg_w, 0, .06), (0, seg_w, h - .06, h)):
            sub.box("plain", x0, x1, y0, y1, -.02, .035, trim, "flrtb")
        # Transom and mullion(s).
        sub.box("plain", .05, seg_w - .05, h * .65, h * .69, -.02, .03, trim, "ftb")
        if seg_w > .6:
            sub.box("plain", seg_w / 2 - .022, seg_w / 2 + .022, .06, h - .06, -.02, .03, trim, "flr")
    # Roof cap: lead hipped cap for bow, crisp pitched pediment hood for oriel.
    if kind == "oriel":
        peak = v1 + .46
        mc = (u0 + u1) / 2
        f.polygon("plain", [(u0 - .05, v1), (u1 + .05, v1), (mc, peak)], proj + .06, trim)
        f.quad(roof_mat, [(u0 - .06, v1, proj + .08), (mc, peak, proj + .08), (mc, peak, 0), (u0 - .06, v1, 0)][::-1], (.75, .75, .74))
        f.quad(roof_mat, [(mc, peak, proj + .08), (u1 + .06, v1, proj + .08), (u1 + .06, v1, 0), (mc, peak, 0)][::-1], (.75, .75, .74))
    else:
        top_v = v1 + .22
        f.quad("lead", [(a, v1, proj + .04), (b, v1, proj + .04), (u1, top_v, 0), (u0, top_v, 0)])
        f.quad("lead", [(u0, v1, 0), (a, v1, proj + .04), (u0, top_v, 0), (u0, top_v, 0)])
        f.quad("lead", [(b, v1, proj + .04), (u1, v1, 0), (u1, top_v, 0), (u1, top_v, 0)])


def window(f, u0, u1, v0, v1, kind, trim, rng, roof_mat="slate"):
    """Joinery and glass inside an opening, set back from the wall face."""
    if kind == "arched":
        _arched_window(f, u0, u1, v0, v1, trim, rng)
        return
    if kind in ("bow", "oriel"):
        _bay_window(f, u0, u1, v0, v1, kind, trim, roof_mat, rng)
        return
    depth, w, h = .13, u1 - u0, v1 - v0
    for side, u in ((1, u0), (-1, u1)):
        g = f.shifted(u, 0, 0).turned(side)
        g.rect("plain", *((0, depth) if side > 0 else (-depth, 0)), v0, v1, 0, tuple(c * .92 for c in trim))
    f.quad("plain", [(u0, v1, -depth), (u0, v1, 0), (u1, v1, 0), (u1, v1, -depth)][::-1], trim)
    # Deeper stone/painted projecting sill with slight eared overhang.
    f.box("plain", u0 - .065, u1 + .065, v0 - .085, v0, -depth, .07, trim, "flrtb")
    frame, bar = .052, .019
    back, room_id = -depth, details.glass_alpha(rng, "residential")
    open_sash = (kind in ("sash", "sash2") and v0 > 2.5 and h > 1.0 and rng.random() < 0.15)
    open_h = rng.uniform(0.24, 0.36) if open_sash else 0.0
    if open_sash:
        # Dark recessed interior aperture beneath the raised lower sash.
        f.rect("inside", u0 + frame, u1 - frame, v0 + frame, v0 + frame + open_h, back - .04, (.012, .013, .016))
        f.rect("glass", u0, u1, v0 + frame + open_h, v1, back - .012, (rng.uniform(.9, 1.1),) * 3, [(0, 0), (1, 0), (1, 1), (0, 1)], room_id)
        f.box("plain", u0 + frame, u1 - frame, v0 + frame + open_h - .01, v0 + frame + open_h + .04, back - .01, back + .045, trim, "ftb")
    else:
        f.rect("glass", u0, u1, v0, v1, back - .012, (rng.uniform(.9, 1.1),) * 3, [(0, 0), (1, 0), (1, 1), (0, 1)], room_id)
    for a, b, c, d in ((u0, u0 + frame, v0, v1), (u1 - frame, u1, v0, v1), (u0, u1, v0, v0 + frame * 1.25), (u0, u1, v1 - frame, v1)):
        f.box("plain", a, b, c, d, back, back + .045, trim, "flrtb")
    if kind in ("sash", "sash2"):
        mid = v0 + h * .5 + (open_h * 0.55 if open_sash else 0.0)
        f.box("plain", u0 + frame, u1 - frame, mid - .024, mid + .024, back, back + .055, trim, "ftb")
        if kind == "sash2":
            across = 2 if w > .75 else 1
            rows = []
        else:
            across, up = (3 if w > .92 else 2), (2 if h > 1.15 else 1)
            bot_v = v0 + frame + open_h
            rows = [bot_v + (mid - bot_v) * i / up for i in range(1, up)] + [mid + (v1 - mid) * i / up for i in range(1, up)]
    elif kind == "leaded":
        across, up = max(3, round(w / .34)), max(2, round(h / .36))
        rows, bar = [v0 + h * i / up for i in range(1, up)], .015
    else:
        across, up = max(2, round(w / .52)), 2 if h < 1.1 else 3
        rows = [v0 + h * i / up for i in range(1, up)]
    bar_v0 = v0 + frame + open_h
    for i in range(1, across):
        u = u0 + w * i / across
        wide = .028 if kind == "casement" else bar / 2
        f.box("plain", u - wide, u + wide, bar_v0, v1 - frame, back, back + .024, trim, "flr" if kind == "casement" else "f")
    for v in rows:
        f.box("plain", u0 + frame, u1 - frame, v - bar / 2, v + bar / 2, back, back + .022, trim, "f")


def surround(f, u0, u1, v0, v1, style):
    if style.window in ("bow", "oriel", "arched"):
        return
    if style.lintel in ("arch", "keystone"):
        arch_mat = "brick_red" if style.wall == "stone" else style.wall
        f.quad(arch_mat, [(u0 - .02, v1, .005), (u1 + .02, v1, .005), (u1 + .12, v1 + .23, .005), (u0 - .12, v1 + .23, .005)], (1.10, .72, .56),
               [(0, u0), (0, u1), (.23, u1 + .1), (.23, u0 - .1)])
    if style.lintel == "keystone":
        c = (u0 + u1) / 2
        f.box("plain", c - .075, c + .075, v1 - .015, v1 + .28, 0, .05, style.trim, "flrtb")
    elif style.lintel == "stone":
        f.box("plain", u0 - .09, u1 + .09, v1, v1 + .17, 0, .035, (.68, .63, .53), "flrtb")
    elif style.lintel == "shaped":
        c = (u0 + u1) / 2
        f.box("plain", u0 - .10, u1 + .10, v1, v1 + .15, 0, .04, style.trim, "flrtb")
        f.box("plain", c - .09, c + .09, v1 + .12, v1 + .24, 0, .045, style.trim, "flrt")
    elif style.lintel == "cornice":
        col = STONE_LIGHT if (style.wall in ("stone", "ashlar") or style.cornice == "balustrade") else style.trim
        # Classical architrave jambs + projecting cornice hood.
        f.box("plain", u0 - .14, u0, v0 - .06, v1 + .14, 0, .045, col, "flr")
        f.box("plain", u1, u1 + .14, v0 - .06, v1 + .14, 0, .045, col, "flr")
        f.box("plain", u0 - .14, u1 + .14, v1, v1 + .14, 0, .045, col, "fb")
        f.box("plain", u0 - .22, u1 + .22, v1 + .14, v1 + .24, 0, .14, col, "flrtb")


def _draw_sign_quad(f, sign_entry, cx, cy, z, max_w, target_h, colour):
    """Draw a sign quad from an atlas entry centred at (cx, cy, z)."""
    length = min(max_w, target_h * sign_entry["aspect"])
    tall = length / sign_entry["aspect"]
    s0, t0, s1, t1 = sign_entry["uv"]
    f.quad("sign", [(cx - length / 2, cy - tall / 2, z), (cx + length / 2, cy - tall / 2, z),
                    (cx + length / 2, cy + tall / 2, z), (cx - length / 2, cy + tall / 2, z)],
           colour, [(s0, t0), (s1, t0), (s1, t1), (s0, t1)])


def shopfront(f, u0, u1, height, shop, rng, sign):
    """Timber, stone or metal shopfront: pilasters, fascia, stallriser, glazing and recessed door(s)."""
    paint, w = shop["paint"], u1 - u0
    stall_col = shop.get("stall_colour", paint)
    sill = shop.get("sill", .46)
    fascia_hide = shop.get("fascia_hide", False)
    arcade = shop.get("arcade", False)
    fascia = .18 if (fascia_hide or arcade) else shop.get("fascia_h", .56)
    thick = .11
    head = height - fascia - .08
    trade = shop.get("trade", "")

    if arcade:
        # Recessed shopfront behind timber/painted arcade posts (e.g. 1663 WHSmith half).
        posts = shop.get("posts", 2)
        inset = .55
        f.box("paint", u0, u1, head, height, -.05, thick, paint, "fb")
        f.box("brick_old", u0 - .04, u1 + .04, height, height + .14, 0, thick + .10, (1.02, .78, .66), "flrtb")
        f.quad("lead", [(u0 - .04, height + .14, thick + .10), (u1 + .04, height + .14, thick + .10), (u1 + .04, height + .22, 0), (u0 - .04, height + .22, 0)])
        if sign:
            _draw_sign_quad(f, sign, (u0 + u1) / 2, head + (height - head) / 2, thick + .007, w - 1.2, (height - head) * .68, shop["text"])
        f.quad("plain", [(u0, head, -inset), (u1, head, -inset), (u1, head, thick), (u0, head, thick)], (.68, .66, .62))
        for i in range(posts):
            pu = u0 + w * (i + 1) / (posts + 1)
            f.box("paint", pu - .09, pu + .09, .24, head, -.06, .08, paint, "flr")
            f.box("plain", pu - .11, pu + .11, 0, .24, -.08, .10, (.52, .50, .46), "flrt")
        room(f, u0 + .06, u1 - .06, 0, head, -inset - .04, rng, trade)
        frame_col = shop.get("inner_paint", WHITE)
        f.box("paint", u0 + .06, u1 - .06, 0, .28, -inset - .04, -inset + .04, frame_col, "ft")
        f.rect("shopglass", u0 + .06, u1 - .06, .28, head, -inset)
        n = max(3, round(w / 1.4))
        for i in range(n + 1):
            u = u0 + .06 + (w - .12) * i / n
            f.box("paint", u - .03, u + .03, .28, head, -inset - .02, -inset + .04, frame_col, "flr")
        return

    # Outer pilasters with plinth bases and decorative top console brackets.
    pw = min(.22, w * .07)
    for a, b in ((u0, u0 + pw), (u1 - pw, u1)):
        f.box("paint", a, b, 0, head + .04, -.02, thick, paint, "flr")
        f.box("paint", a - .02, b + .02, 0, .24, -.02, thick + .035, paint, "flrt")
        # Console bracket / corbel flanking the fascia.
        f.box("paint", a - .02, b + .02, head - .06, height - .02, -.02, thick + .08, paint, "flrtb")
    if not fascia_hide:
        f.box("paint", u0 + pw, u1 - pw, head, height - .02, -.05, thick, shop["fascia"], "fb")
        f.box("paint", u0 - .04, u1 + .04, height - .02, height + .10, -.02, thick + .17, paint, "flrtb")
        f.quad("lead", [(u0 - .02, height + .10, thick + .17), (u1 + .02, height + .10, thick + .17), (u1 + .02, height + .16, 0), (u0 - .02, height + .16, 0)])
        if sign:
            _draw_sign_quad(f, sign, (u0 + u1) / 2, head + (fascia - .02) / 2, thick + .007, w - 2 * pw - .35, fascia * .70, shop["text"])

    glass_w = -.04
    room(f, u0 + .06, u1 - .06, 0, head, glass_w - .02, rng, trade)

    if shop.get("folding"):
        # Multi-panel folding glazed doors with low terrace rail (e.g. The Jack Phillips).
        n = max(4, round((w - 2 * pw) / .85))
        f.rect("shopglass", u0 + pw, u1 - pw, .10, head, glass_w)
        f.box("paint", u0 + pw, u1 - pw, 0, .14, glass_w - .04, glass_w + .04, paint, "ft")
        for i in range(n + 1):
            u = u0 + pw + (w - 2 * pw) * i / n
            f.box("paint", u - .035, u + .035, .10, head, glass_w - .03, glass_w + .04, paint, "flr")
        # Metal handrail along the front terrace.
        f.box("metal", u0 + pw, u1 - pw, .92, .97, .48, .53, (.35, .36, .38), "flrtb")
        for i in range(max(2, round(w / 2.2)) + 1):
            u = u0 + pw + (w - 2 * pw) * i / max(2, round(w / 2.2))
            f.box("metal", u - .02, u + .02, 0, .95, .49, .53, (.35, .36, .38), "flr")
        return

    double = shop.get("double", False) and w > 4.2
    door = 1.48 if double else min(1.02, w * .34)
    at = u0 + pw + (w - 2 * pw - door) * shop.get("door", rng.choice((.0, .5, 1.0)))
    lobby = .72 if shop.get("splayed") else .52
    arched = shop.get("arched", False)

    for a, b in ((u0 + pw, at), (at + door, u1 - pw)):
        if b - a < .25:
            continue
        f.box("paint", a, b, 0, sill, glass_w - .06, glass_w + .06, stall_col, "ft")
        # Recessed panel moulding on the stallriser.
        if sill > .36 and b - a > .7:
            f.box("paint", a + .10, b - .10, .10, sill - .08, glass_w + .05, glass_w + .075, tuple(c * .86 for c in stall_col), "flrtb")
        f.box("paint", a, b, sill, sill + .055, glass_w - .06, thick - .01, paint, "ftb")
        f.rect("shopglass", a, b, sill + .055, head, glass_w)
        n = max(1, round((b - a) / shop.get("pane", 1.5)))
        for i in range(n + 1):
            u = a + (b - a) * i / n
            f.box("paint", max(a, u - .026), min(b, u + .026), sill + .055, head, glass_w - .03, glass_w + .042, paint, "flr")
        if arched:
            # Round-arched spandrel top over each shop window bay (e.g. Coral).
            for i in range(n):
                ba, bb = a + (b - a) * i / n, a + (b - a) * (i + 1) / n
                bw = bb - ba
                if bw < .5:
                    continue
                rad, bc, sp = bw / 2, (ba + bb) / 2, head - min(.48, bw * .32)
                pts = [(bc + rad * np.cos(t), sp + min(.45, rad * .65) * np.sin(t)) for t in np.linspace(0, np.pi, 9)]
                f.polygon("paint", [(ba, sp), *pts[::-1], (bb, sp), (bb, head), (ba, head)], glass_w + .045, paint)
        elif shop.get("transom", True):
            f.box("paint", a, b, head - .50, head - .455, glass_w - .03, glass_w + .035, paint, "ftb")

    # Recessed lobby cheeks (straight or splayed) and door(s).
    splay = .24 if shop.get("splayed") else 0.0
    for side, u in ((1, at), (-1, at + door)):
        if splay:
            u_in = u + side * splay
            pts = [(u, .08, glass_w), (u_in, .08, glass_w - lobby), (u_in, head, glass_w - lobby), (u, head, glass_w)]
            f.quad("shopglass", pts if side > 0 else pts[::-1])
        else:
            g = f.shifted(u, 0, glass_w).turned(side)
            g.rect("shopglass", *((0, lobby) if side > 0 else (-lobby, 0)), .08, head, 0)
    da, db = at + splay, at + door - splay
    dw = db - da
    d = f.shifted(da, 0, glass_w - lobby)
    d_head = min(2.15, head - .15)
    for a_, b_, c_, e_ in ((0, .09, 0, d_head), (dw - .09, dw, 0, d_head), (.09, dw - .09, 0, .24), (.09, dw - .09, d_head - .09, d_head), (.09, dw - .09, .96, 1.04)):
        d.box("paint", a_, b_, c_, e_, -.02, .025, paint, "flrtb")
    if double:
        d.box("paint", dw / 2 - .035, dw / 2 + .035, 0, d_head, -.02, .025, paint, "flr")
        d.box("metal", dw / 2 - .10, dw / 2 - .07, .85, 1.32, .03, .06, (.75, .72, .58), "flrtb")
        d.box("metal", dw / 2 + .07, dw / 2 + .10, .85, 1.32, .03, .06, (.75, .72, .58), "flrtb")
    else:
        d.box("metal", dw - .16, dw - .13, .85, 1.32, .03, .06, (.75, .72, .58), "flrtb")
    d.rect("shopglass", .09, dw - .09, .24, d_head - .09, 0)
    d.rect("shopglass", 0, dw, d_head, head, 0)


def _cornice_trim(f, width, v, style):
    """Architectural cornice or eaves brackets along the top of the wall."""
    if style.cornice == "dentil":
        col = style.trim if style.wall not in ("stone", "ashlar") else STONE_LIGHT
        f.box("plain", -.03, width + .03, v - .12, v, 0, .08, col, "flrtb")
        f.box("plain", -.05, width + .05, v, v + .11, 0, .20, col, "flrtb")
        step = .34
        for u in np.arange(.12, width - .10, step):
            f.box("plain", u, u + .10, v - .09, v, .08, .15, col, "flrb")
    elif style.cornice == "brackets":
        f.box("plain", -.02, width + .02, v - .04, v + .06, 0, .24, style.trim, "fb")
        step = .68
        for u in np.arange(.25, width - .15, step):
            f.box("plain", u - .04, u + .04, v - .20, v - .04, 0, .22, style.trim, "flrb")
    elif style.cornice == "balustrade":
        col = STONE_LIGHT
        f.box("plain", -.06, width + .06, v - .06, v + .14, 0, .24, col, "flrtb")
        f.box("plain", -.04, width + .04, v + .72, v + .84, -.16, .12, col, "flrtb")
        # Corner/bay stone dies and classical balusters between them.
        bays = max(2, style.bays or round(width / 2.2))
        for i in range(bays + 1):
            u = width * i / bays
            f.box("plain", max(0, u - .16), min(width, u + .16), v + .14, v + .72, -.12, .08, col, "flr")
        step = .28
        for u in np.arange(.28, width - .24, step):
            if any(abs(u - width * i / bays) < .20 for i in range(bays + 1)):
                continue
            f.box("plain", u - .045, u + .045, v + .14, v + .72, -.06, .04, (.76, .66, .56), "flr")


def _awning(f, u0, u1, v, cfg):
    """Traditional canvas shop awning or sloping clay-tile pentice canopy."""
    kind = cfg.get("kind", "canvas")
    reach = cfg.get("reach", .95 if kind == "canvas" else .58)
    drop = cfg.get("drop", .46 if kind == "canvas" else .42)
    col = cfg.get("colour", (.22, .03, .05))
    mat = "tiles" if kind == "pentice" else "paint"
    if kind == "canvas" and cfg.get("stripe"):
        stripe = cfg["stripe"]
        n = max(4, round((u1 - u0) / .38))
        for i in range(n):
            a, b = u0 + (u1 - u0) * i / n, u0 + (u1 - u0) * (i + 1) / n
            c = col if i % 2 == 0 else stripe
            f.quad(mat, [(a, v - drop, reach), (b, v - drop, reach), (b, v, .05), (a, v, .05)], c)
            f.rect(mat, a, b, v - drop - .16, v - drop, reach, c)
    else:
        f.quad(mat, [(u0, v - drop, reach), (u1, v - drop, reach), (u1, v, .05), (u0, v, .05)], col)
        if kind == "canvas":
            f.rect(mat, u0, u1, v - drop - .16, v - drop, reach, col)
            # Triangular canvas side skirts.
            f.quad(mat, [(u0, v - drop, reach), (u0, v, .05), (u0, v - drop, .05), (u0, v - drop, .05)], col)
            f.quad(mat, [(u1, v - drop, .05), (u1, v, .05), (u1, v - drop, reach), (u1, v - drop, reach)], col)
            # Underside of awning.
            f.quad(mat, [(u0, v, .05), (u1, v, .05), (u1, v - drop, reach), (u0, v - drop, reach)], tuple(c * .7 for c in col))
    if kind == "pentice":
        f.box("lead", u0, u1, v - .02, v + .06, 0, .08, (.3, .31, .32), "ft")


def _draw_hanging_quad(f, u_face, face_sign, entry, cw, cv, max_w, max_h, colour):
    """Draw a sign-atlas quad on one face (+u or -u) of a projecting hanging sign, un-mirrored from outside."""
    length = min(max_w, max_h * entry["aspect"])
    tall = length / entry["aspect"]
    s0, t0, s1, t1 = entry["uv"]
    half_w, half_h = length / 2, tall / 2
    if face_sign > 0:
        pts = [(u_face, cv - half_h, cw + half_w), (u_face, cv - half_h, cw - half_w),
               (u_face, cv + half_h, cw - half_w), (u_face, cv + half_h, cw + half_w)]
    else:
        pts = [(u_face, cv - half_h, cw - half_w), (u_face, cv - half_h, cw + half_w),
               (u_face, cv + half_h, cw + half_w), (u_face, cv + half_h, cw - half_w)]
    f.quad("sign", pts, colour, [(s0, t0), (s1, t0), (s1, t1), (s0, t1)])


def _hanging_face_poly(f, mat, u_face, face_sign, pts_wv, colour):
    """Draw a flat (w, v) polygon facing +u (face_sign > 0) or -u (face_sign < 0) on a hanging sign."""
    if face_sign > 0:
        # Local x runs towards -w so (x, y) is right-handed with +u normal.
        c = np.asarray([(-w, v) for w, v in pts_wv], float)
    else:
        c = np.asarray([(w, v) for w, v in pts_wv], float)
    if Polygon(c).exterior.is_ccw is False:
        c = c[::-1]
        pts_wv = pts_wv[::-1]
    t = earcut.triangulate_float64(c, np.array([len(c)], "u4")).reshape(-1, 3)
    a, b, d = c[t[:, 0]], c[t[:, 1]], c[t[:, 2]]
    back = (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0]) < 0
    t[back] = t[back][:, [0, 2, 1]]
    pts3 = np.array([f.at(u_face, v, w) for w, v in pts_wv], float)
    n = f.u * (1.0 if face_sign > 0 else -1.0)
    f.batch.add(mat, pts3, np.repeat(n[None], len(pts3), 0), c, t, colour)


def _hanging_royal_arms(f, u_face, face_sign, cw, cv, w, h):
    """Heraldic royal coat of arms on a pub hanging sign: crossed sceptres, blue garter, quartered shield and crown."""
    r = min(w * 0.34, h * 0.25)
    # Crossed gold sceptres behind the garter.
    for sgn in (-1, 1):
        dx, dy = sgn * r * 0.92, r * 1.18
        nx, ny = -dy / np.hypot(dx, dy) * 0.012, dx / np.hypot(dx, dy) * 0.012
        pts = [(cw - dx - nx, cv - dy - ny), (cw - dx + nx, cv - dy + ny),
               (cw + dx + nx, cv + dy + ny), (cw + dx - nx, cv + dy - ny)]
        _hanging_face_poly(f, "paint", u_face, face_sign, pts, GOLD)
    # Light-blue oval garter ring with pale inner rim.
    u_g = u_face + face_sign * 0.002
    ang = np.linspace(0, 2 * np.pi, 17)[:-1]
    _hanging_face_poly(f, "paint", u_g, face_sign, [(cw + r * 0.95 * np.cos(t), cv + r * 1.12 * np.sin(t)) for t in ang], (.10, .38, .66))
    _hanging_face_poly(f, "paint", u_g + face_sign * 0.001, face_sign, [(cw + r * 0.68 * np.cos(t), cv + r * 0.82 * np.sin(t)) for t in ang], GOLD)
    # Quartered blue/red shield inside the garter.
    u_s = u_face + face_sign * 0.004
    sw, sh = r * 0.56, r * 0.66
    for (a, b, c, d, col) in (
        (cw - sw, cw, cv, cv + sh, (.08, .22, .56)),
        (cw, cw + sw, cv, cv + sh, (.62, .10, .09)),
        (cw - sw, cw, cv - sh, cv, (.62, .10, .09)),
        (cw, cw + sw, cv - sh, cv, (.08, .22, .56)),
    ):
        _hanging_face_poly(f, "paint", u_s, face_sign, [(a, c), (b, c), (b, d), (a, d)], col)
    # Gold heraldic charges (fleurs-de-lis and lions) + crown on top via sign atlas.
    u_c = u_face + face_sign * 0.006
    _draw_hanging_quad(f, u_c, face_sign, sign_atlas.get_icon("garter_charges"), cw, cv, sw * 1.85, sh * 1.85, GOLD)
    _draw_hanging_quad(f, u_c, face_sign, sign_atlas.get_icon("crown"), cw, cv + r * 1.18, r * 0.90, r * 0.68, GOLD)


def _hanging_sign(f, u, v, cfg, fallback_sign=None):
    """Projecting hanging sign on a wrought-iron bracket, with lettering and optional trade/heraldic emblem."""
    w, h = cfg.get("size", (.68, .72))
    shape = cfg.get("shape", "rect")
    reach = w + .32
    col = cfg.get("colour", (.04, .05, .07))
    trim = cfg.get("trim", GOLD)
    text_col = cfg.get("text_colour", trim)
    w0, w1 = .24, .24 + w
    cw = (w0 + w1) / 2
    v0, v1 = v - h / 2, v + h / 2

    # Wrought-iron bracket: wall plate, horizontal arm, diagonal stay and hanging rings.
    arm_v = v1 + (.14 if shape == "inn" else .09)
    f.box("metal", u - .022, u + .022, v - .12, arm_v + .06, 0, .035, BLACK, "flr")
    f.box("metal", u - .018, u + .018, arm_v, arm_v + .04, 0, reach, BLACK, "flrtb")
    # Diagonal iron brace from wall up to the outer arm.
    for side in (-1, 1):
        u_s = u + side * .014
        pts = [(u_s, v + h * .10, .03), (u_s, v + h * .14, .03), (u_s, arm_v, .38), (u_s, arm_v - .04, .38)]
        f.quad("metal", pts if side > 0 else pts[::-1], BLACK)
    if cfg.get("scroll") or shape == "inn":
        f.box("metal", u - .014, u + .014, arm_v + .04, arm_v + .24, .18, .22, BLACK, "flr")
        f.box("metal", u - .014, u + .014, arm_v + .04, arm_v + .18, w1 - .14, w1 - .10, BLACK, "flr")
        f.box("metal", u - .014, u + .014, arm_v + .16, arm_v + .20, .18, w1 - .10, BLACK, "flrtb")
    for rw in (w0 + w * .22, w1 - w * .22):
        f.box("metal", u - .012, u + .012, v1, arm_v, rw - .014, rw + .014, BLACK, "flr")

    half_t = .022
    if shape == "round":
        rad = min(w, h) / 2
        ang = np.linspace(0, 2 * np.pi, 17)[:-1]
        ring = [(cw + rad * np.cos(t), v + rad * np.sin(t)) for t in ang]
        rim_r = rad + .026
        rim = [(cw + rim_r * np.cos(t), v + rim_r * np.sin(t)) for t in ang]
        for p, q in zip(rim, rim[1:] + rim[:1]):
            f.quad("metal", [(u - half_t, p[1], p[0]), (u + half_t, p[1], p[0]),
                             (u + half_t, q[1], q[0]), (u - half_t, q[1], q[0])], BLACK)
        for face_sign in (-1, 1):
            uf = u + face_sign * half_t
            _hanging_face_poly(f, "metal", uf, face_sign, rim, BLACK)
            _hanging_face_poly(f, "paint", uf + face_sign * .002, face_sign, ring, col)
    elif shape == "shaped":
        # Rectangular board crowned by a smooth arched crest (e.g. Robert Carder Shoes).
        arch_r = w * 0.34
        arc = [(cw + arch_r * np.cos(t), v1 - .02 + arch_r * 0.65 * np.sin(t)) for t in np.linspace(0, np.pi, 9)]
        outline = [(w0, v0), (w1, v0), (w1, v1 - .02), *arc, (w0, v1 - .02)]
        f.box("paint", u - half_t, u + half_t, v0, v1 - .02, w0, w1, BLACK, "ftb")
        for face_sign in (-1, 1):
            uf = u + face_sign * (half_t + .001)
            _hanging_face_poly(f, "paint", uf, face_sign, outline, col)
    else:
        # Rectangular board with crisp moulded frame.
        if shape == "inn":
            # Ornate black wrought-iron outer frame around the painted inn board.
            pad = .045
            f.box("metal", u - .026, u + .026, v0 - pad, v0, w0 - pad, w1 + pad, BLACK, "flrtb")
            f.box("metal", u - .026, u + .026, v1, v1 + .11, w0 - pad, w1 + pad, BLACK, "flrtb")
            f.box("metal", u - .026, u + .026, v0, v1, w0 - pad, w0, BLACK, "flr")
            f.box("metal", u - .026, u + .026, v0, v1, w1, w1 + pad, BLACK, "flr")
            # Small heraldic crown silhouette atop the inn sign frame.
            for face_sign in (-1, 1):
                _draw_hanging_quad(f, u + face_sign * .028, face_sign, sign_atlas.get_icon("crown"), cw, v1 + .19, .24, .16, BLACK)
        f.box("paint", u - half_t, u + half_t, v0, v1, w0, w1, col, "flrtb")
        # Crisp thin painted border frame around the face (never a solid filled inner block).
        bdr = .024
        for face_sign in (-1, 1):
            uf = u + face_sign * (half_t + .002)
            for a, b, c, d in ((w0 + .03, w1 - .03, v0 + .03, v0 + .03 + bdr),
                               (w0 + .03, w1 - .03, v1 - .03 - bdr, v1 - .03),
                               (w0 + .03, w0 + .03 + bdr, v0 + .03, v1 - .03),
                               (w1 - .03 - bdr, w1 - .03, v0 + .03, v1 - .03)):
                _hanging_face_poly(f, "paint", uf, face_sign, [(a, c), (b, c), (b, d), (a, d)], BLACK if shape == "inn" else trim)

    # Resolve lettering entry (explicit hanging text or fallback to building's fascia name).
    text_entry = None
    if cfg.get("text"):
        text_entry = sign_atlas.get_text(cfg["text"], cfg.get("font", 1))
    elif fallback_sign is not None:
        text_entry = fallback_sign
    icon_name = cfg.get("icon")
    icon_entry = sign_atlas.get_icon(icon_name) if (icon_name and icon_name != "royal_arms") else None

    for face_sign in (-1, 1):
        uf = u + face_sign * (half_t + .005)
        if icon_name == "royal_arms":
            _hanging_royal_arms(f, uf, face_sign, cw, v + h * .10, w, h)
            if text_entry:
                _draw_hanging_quad(f, uf + face_sign * .002, face_sign, text_entry, cw, v0 + h * .15, w * .82, h * .20, text_col)
        elif icon_entry and text_entry:
            _draw_hanging_quad(f, uf, face_sign, icon_entry, cw, v + h * .18, w * .52, h * .38, text_col)
            _draw_hanging_quad(f, uf, face_sign, text_entry, cw, v - h * .22, w * .80, h * .30, text_col)
        elif icon_entry:
            _draw_hanging_quad(f, uf, face_sign, icon_entry, cw, v, w * .68, h * .68, text_col)
        elif text_entry:
            scale = cfg.get("text_scale", 1.0)
            max_w = w * (.74 if shape == "round" else .80) * scale
            max_h = h * (.46 if shape == "round" else .54) * scale
            _draw_hanging_quad(f, uf, face_sign, text_entry, cw, v, min(max_w, w * .86), min(max_h, h * .76), text_col)

    # Optional lower hanging sub-plaque (e.g. black-and-gold "HOTEL" beneath the Kings Arms sign).
    if cfg.get("sub_text"):
        sh = .20
        sv1 = v0 - .10
        sv0 = sv1 - sh
        f.box("metal", u - .022, u + .022, sv0, sv1, w0 + .02, w1 - .02, BLACK, "flrtb")
        for rw in (w0 + w * .22, w1 - w * .22):
            f.box("metal", u - .010, u + .010, sv1, v0 - .04, rw - .010, rw + .010, BLACK, "flr")
        sub_entry = sign_atlas.get_text(cfg["sub_text"], cfg.get("sub_font", 1))
        for face_sign in (-1, 1):
            _draw_hanging_quad(f, u + face_sign * .025, face_sign, sub_entry, cw, (sv0 + sv1) / 2, w * .82, sh * .72, cfg.get("sub_colour", GOLD))


def _projecting_clock(f, u, v, cfg):
    """Double-faced black-and-gold projecting bracket clock (e.g. Whitley's Jewellers)."""
    s = cfg.get("size", .82)
    proj = cfg.get("proj", .22)
    w0, w1 = proj, proj + s
    cw = (w0 + w1) * .5
    v0, v1 = v - s * .5, v + s * .5
    half_t = .11
    # Bracket scroll support underneath and top pitched cap.
    f.box("metal", u - .04, u + .04, v0 - .28, v0, 0, w1 - .08, BLACK, "flrb")
    f.box("metal", u - half_t, u + half_t, v0, v1, w0, w1, BLACK, "flrtb")
    f.box("metal", u - half_t - .03, u + half_t + .03, v1, v1 + .08, w0 - .03, w1 + .03, BLACK, "flrtb")
    f.box("metal", u - half_t + .02, u + half_t - .02, v1 + .08, v1 + .18, w0 + .08, w1 - .08, BLACK, "flrt")
    # Circular white clock faces with black rim and hands on both +u and -u sides.
    r_out = s * .42
    r_in = s * .36
    ang = np.linspace(0, 2 * np.pi, 17)[:-1]
    rim = [(cw + r_out * np.cos(t), v + r_out * np.sin(t)) for t in ang]
    dial = [(cw + r_in * np.cos(t), v + r_in * np.sin(t)) for t in ang]
    for face_sign in (-1, 1):
        uf = u + face_sign * (half_t + .003)
        _hanging_face_poly(f, "paint", uf, face_sign, rim, GOLD)
        _hanging_face_poly(f, "paint", uf + face_sign * .002, face_sign, dial, WHITE)
        # Hour and minute hands (approx 10:10).
        for ang_h, ln, hw in ((np.radians(145), r_in * .62, .016), (np.radians(32), r_in * .82, .012)):
            dx, dy = np.cos(ang_h) * ln, np.sin(ang_h) * ln
            nx, ny = -np.sin(ang_h) * hw, np.cos(ang_h) * hw
            pts = [(cw - nx, v - ny), (cw + dx - nx * .6, v + dy - ny * .6),
                   (cw + dx + nx * .6, v + dy + ny * .6), (cw + nx, v + ny)]
            _hanging_face_poly(f, "paint", uf + face_sign * .005, face_sign, pts, BLACK)


def _diaper_bricks(f, width, v0, v1, openings):
    """Flemish-bond blue-grey vitrified headers overlaid via the sign atlas in tiled wall strips."""
    diaper = sign_atlas.get_diaper()
    s0, t0, s1, t1 = diaper["uv"]
    tile = diaper["tile"]
    # Subtle slate-blue-grey close in luminance to warm red brick so the wall reads as a dense weave, not black dots.
    col = (.105, .115, .145)
    # Keep rubbed-brick window arches and keystones clean red brick.
    expanded = [(h[0] - .05, h[1] + .05, h[2] - .04, h[3] + .24) for h in openings]
    grid_u = [k * tile for k in range(1, int(width // tile) + 1) if 0 < k * tile < width]
    grid_v = [k * tile for k in range(int(np.floor(v0 / tile)) + 1, int(np.floor(v1 / tile)) + 1) if v0 < k * tile < v1]
    us = sorted({0.0, width, *grid_u, *(float(np.clip(x, 0.0, width)) for h in expanded for x in h[:2])})
    vs = sorted({v0, v1, *grid_v, *(float(np.clip(y, v0, v1)) for h in expanded for y in h[2:4])})
    for a, b in zip(us[:-1], us[1:]):
        if b - a < 1e-3:
            continue
        iu = int(np.floor(((a + b) / 2) / tile))
        u_base = iu * tile
        su0 = s0 + (s1 - s0) * ((a - u_base) / tile)
        su1 = s0 + (s1 - s0) * ((b - u_base) / tile)
        start, cell_v = None, None
        for c, d in zip(vs[:-1], vs[1:]):
            if d - c < 1e-3:
                continue
            mu, mv = (a + b) / 2, (c + d) / 2
            iv = int(np.floor(mv / tile))
            open_ = any(h[0] < mu < h[1] and h[2] < mv < h[3] for h in expanded)
            if (open_ or (cell_v is not None and iv != cell_v)) and start is not None:
                v_base = cell_v * tile
                tv0 = t0 + (t1 - t0) * ((start - v_base) / tile)
                tv1 = t0 + (t1 - t0) * ((c - v_base) / tile)
                f.rect("sign", a, b, start, c, .002, col, [(su0, tv0), (su1, tv0), (su1, tv1), (su0, tv1)])
                start, cell_v = None, None
            if not open_ and start is None:
                start, cell_v = c, iv
        if start is not None:
            v_base = cell_v * tile
            tv0 = t0 + (t1 - t0) * ((start - v_base) / tile)
            tv1 = t0 + (t1 - t0) * ((v1 - v_base) / tile)
            f.rect("sign", a, b, start, v1, .002, col, [(su0, tv0), (su1, tv0), (su1, tv1), (su0, tv1)])


def _diaper_polygon(f, outline, cw_rect=None):
    """Overlay tiled Flemish-bond headers onto a triangular pediment polygon, excluding any arched centre window."""
    diaper = sign_atlas.get_diaper()
    s0, t0, s1, t1 = diaper["uv"]
    tile = diaper["tile"]
    col = (.105, .115, .145)
    shape = Polygon(outline)
    if cw_rect:
        cu0, cu1, _, cv1 = cw_rect
        r = (cu1 - cu0) / 2 + .26
        cx, sp = (cu0 + cu1) / 2, cv1 - (cu1 - cu0) / 2
        arch_cut = Polygon([(cx + r * np.cos(t), sp + r * np.sin(t)) for t in np.linspace(0, np.pi, 15)] + [(cx - r, sp - 1.0), (cx + r, sp - 1.0)])
        shape = shape.difference(arch_cut)
    if shape.is_empty:
        return
    minx, miny, maxx, maxy = shape.bounds
    for iu in range(int(np.floor(minx / tile)), int(np.floor(maxx / tile)) + 1):
        for iv in range(int(np.floor(miny / tile)), int(np.floor(maxy / tile)) + 1):
            u_base, v_base = iu * tile, iv * tile
            piece = shape.intersection(shapely_box(u_base, v_base, u_base + tile, v_base + tile))
            for g in (getattr(piece, "geoms", [piece]) if not piece.is_empty else ()):
                if g.geom_type != "Polygon" or g.area < 1e-3:
                    continue
                pts = list(g.exterior.coords)[:-1]
                if Polygon(pts).exterior.is_ccw is False:
                    pts = pts[::-1]
                c = np.asarray(pts, float)
                t = earcut.triangulate_float64(c, np.array([len(c)], "u4")).reshape(-1, 3)
                a, b, d = c[t[:, 0]], c[t[:, 1]], c[t[:, 2]]
                back = (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0]) < 0
                t[back] = t[back][:, [0, 2, 1]]
                p = f.at(c[:, 0], c[:, 1], .002)
                uv = np.column_stack([s0 + (s1 - s0) * ((c[:, 0] - u_base) / tile), t0 + (t1 - t0) * ((c[:, 1] - v_base) / tile)])
                f.batch.add("sign", p, np.repeat(f.w[None], len(p), 0), uv, t, col)


def _quoins(f, width, v0, v1, kind):
    """Alternating long-and-short rusticated corner quoins."""
    mat, col = ("brick_red", (1.08, .72, .56)) if kind == "brick" else ("plain", STONE_LIGHT)
    step, row = .34, 0
    v = v0
    while v < v1 - .1:
        top = min(v + step - .02, v1)
        qlen = .42 if row % 2 == 0 else .26
        f.box(mat, 0, qlen, v, top, 0, .032, col, "frtb")
        f.box(mat, width - qlen, width, v, top, 0, .032, col, "fltb")
        v += step
        row += 1


def _wall_panels(f, holes, v0, v1, style):
    """Moulded brick ovals, blind arches or vertical pilasters between first-floor openings."""
    lvl = sorted([h for h in holes if v0 - .1 <= h[2] <= v1], key=lambda h: h[0])
    if not lvl:
        return
    gaps = [(lvl[i][1], lvl[i + 1][0]) for i in range(len(lvl) - 1)]
    if style.panels == "oval":
        for a, b in gaps:
            if b - a < .55:
                continue
            cx, cy = (a + b) / 2, (lvl[0][2] + lvl[0][3]) / 2
            rx, ry = min(.22, (b - a) * .28), .34
            pts = [(cx + rx * np.cos(t), cy + ry * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 13)[:-1]]
            f.polygon("brick_red", pts, .03, (1.02, .68, .52))
            pts_in = [(cx + rx * .62 * np.cos(t), cy + ry * .62 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 13)[:-1]]
            f.polygon("stone", pts_in, .035, (.76, .71, .60))
    elif style.panels == "arches":
        for a, b in gaps + [(0.15, lvl[0][0]), (lvl[-1][1], lvl[-1][1] + .8)]:
            if b - a < .55:
                continue
            cx, pw = (a + b) / 2, min(.36, (b - a) * .42)
            f.box("plain", cx - pw / 2, cx + pw / 2, v0 + .12, v1 - .18, 0, .022, (.72, .66, .52), "flrt")
            f.box("brick_red", cx - pw / 2 - .06, cx - pw / 2, v0 + .12, v1 - .12, 0, .04, (1.02, .68, .52), "flr")
            f.box("brick_red", cx + pw / 2, cx + pw / 2 + .06, v0 + .12, v1 - .12, 0, .04, (1.02, .68, .52), "flr")
    elif style.panels == "pilasters":
        mat = "ashlar" if style.wall == "ashlar" else "plain"
        col = style.tint if mat == "ashlar" else (STONE_LIGHT if (style.wall == "stone" or style.cornice == "balustrade") else style.trim)
        for a, b in gaps:
            cx = (a + b) / 2
            f.box(mat, cx - .14, cx + .14, v0, v1, 0, .06, col, "flr")


def _porch_and_balcony(f, cx, w, height, trim):
    """Classical Tuscan columned entrance porch with dark entablature and wrought-iron balcony."""
    proj = .72
    half = max(w * .78, 1.15)
    # Recessed panelled entrance door inside the porch.
    f.box("plain", cx - .55, cx + .55, 0, 2.35, -.18, -.10, WHITE, "f")
    f.box("plain", cx - .45, cx + .45, .15, 1.05, -.10, -.07, (.78, .77, .73), "flrtb")
    f.box("plain", cx - .45, cx + .45, 1.20, 2.15, -.10, -.07, (.78, .77, .73), "flrtb")
    # Pair of Tuscan columns + back pilasters standing on black plinths.
    col_h = height - .36
    for sx in (-1, 1):
        u = cx + sx * (half - .22)
        for z in (.08, proj - .14):
            f.box("paint", u - .17, u + .17, 0, .30, z - .17, z + .17, BLACK, "flrt")
            f.box("plain", u - .13, u + .13, .30, col_h, z - .13, z + .13, CREAM, "flr")
            f.box("plain", u - .17, u + .17, col_h, col_h + .12, z - .17, z + .17, CREAM, "flrtb")
    # Dark entablature canopy over the porch.
    f.box("paint", cx - half - .08, cx + half + .08, col_h + .12, height, 0, proj + .08, BLACK, "flrtb")
    # Wrought-iron balcony railing atop the entablature.
    rail_v = height + .92
    f.box("metal", cx - half, cx + half, rail_v - .03, rail_v + .02, proj, proj + .04, BLACK, "flrtb")
    for sx in (-1, 1):
        u = cx + sx * half
        f.box("metal", u - .02, u + .02, rail_v - .03, rail_v + .02, 0, proj + .04, BLACK, "flrtb")
    for u in np.linspace(cx - half, cx + half, 11):
        f.box("metal", u - .012, u + .012, height, rail_v, proj, proj + .025, BLACK, "f")


def _royal_crest(f, cx, cy, span):
    """Heraldic royal coat-of-arms relief in a triangular pediment tympanum."""
    r = min(.46, span * .055)
    # Winged floral/mantling support behind the garter shield.
    f.polygon("paint", [(cx - r * 2.8, cy - r * .25), (cx + r * 2.8, cy - r * .25), (cx + r * 1.6, cy + r * .55), (cx - r * 1.6, cy + r * .55)], .045, (.82, .70, .30))
    # Outer white-and-blue garter ring + quartered red/blue shield.
    ring = [(cx + r * np.cos(t), cy + r * 1.05 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 13)[:-1]]
    f.polygon("paint", ring, .06, (.10, .24, .56))
    in_r = r * .72
    f.rect("paint", cx - in_r, cx, cy, cy + in_r, .07, (.10, .28, .62))
    f.rect("paint", cx, cx + in_r, cy, cy + in_r, .07, (.68, .12, .10))
    f.rect("paint", cx - in_r, cx, cy - in_r, cy, .07, (.68, .12, .10))
    f.rect("paint", cx, cx + in_r, cy - in_r, cy, .07, (.10, .28, .62))
    # Gold crown on top.
    f.box("paint", cx - r * .45, cx + r * .45, cy + r * .95, cy + r * 1.38, .04, .08, GOLD, "flrt")


def _coach_arch(f, arch_rect, cfg, wall_mat, wall_tint, rng):
    """Coach archway: square or round-headed with brick arch ring, painted piers, gates & lantern."""
    u0, u1, _, h = arch_rect
    w, cx = u1 - u0, (u0 + u1) / 2
    round_arch = cfg.get("round", False)
    piers = cfg.get("piers")
    deep = 6.0
    # Coachway passage interior.
    for side, u in ((1, u0), (-1, u1)):
        f.shifted(u, 0, 0).turned(side).rect("render", *((0, deep) if side > 0 else (-deep, 0)), 0, h, 0, (.76, .74, .68))
    f.quad("wood", [(u0, h, -deep), (u1, h, -deep), (u1, h, 0), (u0, h, 0)], (.14, .11, .09))
    f.rect("inside", u0, u1, 0, h, -deep, (.04, .04, .04))
    if cfg.get("gates"):
        f.box("wood", u0 + .08, u1 - .08, 0, h * .72, -2.4, -2.32, (.06, .055, .05), "f")
    if piers:
        pw = cfg.get("pier_w", .48)
        sp_h = h - (w * .24 if round_arch else 0)
        for a, b in ((u0 - pw, u0), (u1, u1 + pw)):
            f.box("plain", a, b, 0, .26, -.02, .05, BLACK, "flr")
            f.box("plain", a, b, .26, sp_h, -.02, .045, piers, "flrt")
            f.box("plain", a - .03, b + .03, sp_h, sp_h + .09, -.02, .07, BLACK, "flrtb")
    if round_arch:
        # Segmental brick arch spandrels & brick voussoir ring.
        rise = min(.68, w * .24)
        spring = h - rise
        segs = 10
        xs = np.linspace(u0, u1, segs + 1)
        # Parabolic/elliptical segmental arch from (u0, spring) to (u1, spring) peaking at h.
        pts = [(x, spring + rise * np.sqrt(max(0.0, 1 - ((x - cx) / (w / 2)) ** 2))) for x in xs]
        f.polygon(wall_mat, [(u0, spring), *pts, (u1, spring), (u1, h), (u0, h)], .002, wall_tint)
        for p, q in zip(pts[:-1], pts[1:]):
            f.quad("brick_red", [(p[0], p[1], .012), (q[0], q[1], .012), (q[0], q[1] + .28, .012), (p[0], p[1] + .28, .012)], (1.10, .70, .52))
            f.quad("render", [(p[0], p[1], -1.6), (p[0], p[1], 0), (q[0], q[1], 0), (q[0], q[1], -1.6)], (.78, .76, .70))
        if cfg.get("crest"):
            f.box("plain", cx - .11, cx + .11, h - .02, h + .28, .01, .06, (.18, .22, .26), "flrtb")
            f.box("plain", cx - .07, cx + .07, h + .04, h + .22, .055, .07, GOLD, "f")
    if cfg.get("lantern"):
        lu, lv = u1 + .18, h - .15
        f.box("metal", lu - .03, lu + .03, lv + .25, lv + .30, 0, .42, BLACK, "flrtb")
        f.box("metal", lu - .16, lu + .16, lv + .18, lv + .28, .22, .52, BLACK, "flrtb")
        f.box("lantern", lu - .12, lu + .12, lv - .18, lv + .18, .26, .48, (1.0, .88, .60), "flr")
        f.box("metal", lu - .11, lu + .11, lv - .24, lv - .18, .27, .47, BLACK, "flrb")


def _ground_bank(f, width, height, bays, cfg, sign, rng, style=None):
    """Classical stone-pilastered bank ground floor with black granite plinth & right entrance."""
    use_ashlar = style is not None and style.wall == "ashlar"
    stone_mat = "ashlar" if use_ashlar else "plain"
    stone_col = style.tint if use_ashlar else STONE_LIGHT
    col = STONE_LIGHT
    plinth = .78
    f.box("paint", 0, width, 0, plinth, -.02, .08, BLACK, "flrt")
    # Entablature frieze with engraved lettering.
    frieze_v0, frieze_v1 = height - .56, height
    f.box("plain", -.04, width + .04, frieze_v0 - .10, frieze_v0, 0, .10, col, "flrtb")
    f.box(stone_mat, -.02, width + .02, frieze_v0, frieze_v1, 0, .06, stone_col, "fb")
    f.box("plain", -.08, width + .08, frieze_v1, frieze_v1 + .16, 0, .20, col, "flrtb")
    if sign:
        _draw_sign_quad(f, sign, width / 2, (frieze_v0 + frieze_v1) / 2, .068, width - .6, .36, (.04, .035, .03))
    # Stone pilasters dividing bays; rightmost bay is the panelled bank entrance.
    n = max(3, bays)
    bay_w = width / n
    room(f, .15, width - .15, 0, frieze_v0 - .10, -.12, rng, "bank")
    for i in range(n + 1):
        u = i * bay_w
        a, b = max(0, u - .20), min(width, u + .20)
        f.box(stone_mat, a, b, plinth, frieze_v0 - .10, -.04, .09, stone_col, "flr")
        f.box("plain", a - .03, b + .03, plinth, plinth + .16, -.04, .12, col, "flrt")
        f.box("plain", a - .03, b + .03, frieze_v0 - .26, frieze_v0 - .10, -.04, .12, col, "flrb")
    for i in range(n):
        a, b = i * bay_w + .20, (i + 1) * bay_w - .20
        if i == n - 1:
            # Right-hand doorway with stone entablature & transom window.
            f.box("paint", a, b, 0, plinth, -.06, .09, (.14, .11, .09), "")
            f.box("plain", a - .06, b + .06, 2.35, 2.75, -.02, .11, col, "flrtb")
            f.rect("shopglass", a, b, 2.75, frieze_v0 - .12, -.06)
            f.box("paint", a, b, 2.75, frieze_v0 - .12, -.05, .01, (.10, .08, .07), "")
            f.rect("shopglass", a + .06, b - .06, .15, 2.30, -.18)
            if sign and "parts" in sign and "number" in sign["parts"]:
                _draw_sign_quad(f, sign["parts"]["number"], (a + b) / 2, 2.55, .118, .4, .18, (.12, .11, .09))
        else:
            # Tall bronze/dark-wood bank window.
            f.box("plain", a - .04, b + .04, plinth, plinth + .10, -.08, .08, col, "ft")
            f.rect("shopglass", a, b, plinth + .10, frieze_v0 - .12, -.08)
            f.box("paint", a, b, frieze_v0 - .70, frieze_v0 - .62, -.08, -.01, (.12, .09, .07), "ftb")
            f.box("paint", a, a + .06, plinth + .10, frieze_v0 - .12, -.08, -.01, (.12, .09, .07), "flr")
            f.box("paint", b - .06, b, plinth + .10, frieze_v0 - .12, -.08, -.01, (.12, .09, .07), "flr")


def roof(f, width, eaves, ridge, deep, style, rng, left=True, right=True, overhang=.26):
    """A pitched roof with its ridge along the street; deep is the distance back to the ridge."""
    slope = np.hypot(deep, ridge - eaves)
    k = (ridge - eaves) / deep
    low = eaves - overhang * k
    tone = rng.uniform(.82, 1.08)
    tint = (tone, tone * rng.uniform(.93, 1.0), tone * rng.uniform(.88, 1.0))
    length = slope + np.hypot(overhang, overhang * k)
    f.quad(style.roof, [(0, low, overhang), (width, low, overhang), (width, ridge, -deep), (0, ridge, -deep)], tint, [(0, 0), (width, 0), (width, length), (0, length)])
    f.quad(style.roof, [(width, eaves, -2 * deep), (0, eaves, -2 * deep), (0, ridge, -deep), (width, ridge, -deep)], tint, [(0, 0), (width, 0), (width, slope), (0, slope)])
    f.box("clay" if style.roof == "tiles" else "lead", 0, width, ridge - .04, ridge + .085, -deep - .09, -deep + .09, tint, "flrtb")
    for side, on in ((-1, left), (1, right)):
        if not on:
            continue
        g = f.shifted(width if side > 0 else 0, 0, 0).turned(side)
        pts = [(0, eaves), (2 * deep, eaves), (deep, ridge)] if side > 0 else [(0, eaves), (-deep, ridge), (-2 * deep, eaves)]
        g.polygon(style.wall, pts, .002, style.tint)
    if overhang > .02:
        f.quad("plain", [(0, low - .02, overhang), (0, eaves - .02, 0), (width, eaves - .02, 0), (width, low - .02, overhang)], (.75, .74, .70))
        f.box("plain", 0, width, low - .11, low + .01, overhang - .03, overhang, style.trim, "fb")
        f.box("metal", 0, width, low - .06, low + .01, overhang, overhang + .095, BLACK, "flrtb")


def chimney(f, u, ridge, deep, rng, wall):
    """Brick chimney stack with corbelled oversailing cap and tapered hexagonal terracotta pots."""
    w, d, h = rng.uniform(.95, 1.55), .58, rng.uniform(1.3, 1.95)
    f.box(wall, u - w / 2, u + w / 2, ridge - .9, ridge + h, -deep - d / 2, -deep + d / 2, (.86, .80, .76), "flrt")
    # Corbelled brick necking and oversailing top courses.
    f.box(wall, u - w / 2 - .06, u + w / 2 + .06, ridge + h - .24, ridge + h - .12, -deep - d / 2 - .06, -deep + d / 2 + .06, (.80, .74, .70), "flrtb")
    f.box(wall, u - w / 2 - .10, u + w / 2 + .10, ridge + h - .12, ridge + h, -deep - d / 2 - .10, -deep + d / 2 + .10, (.78, .72, .68), "flrtb")
    back = f.shifted(0, 0, -deep - d / 2)
    back.quad(wall, [(u + w / 2, ridge - .9, 0), (u - w / 2, ridge - .9, 0), (u - w / 2, ridge + h, 0), (u + w / 2, ridge + h, 0)], (.86, .80, .76))
    n = max(2, int(w / .34))
    for i in range(n):
        c = u - w / 2 + w * (i + .5) / n
        r0, r1, ph = .105, .078, rng.uniform(.42, .56)
        ang = np.linspace(0, 2 * np.pi, 7)
        for t0, t1 in zip(ang[:-1], ang[1:]):
            f.quad("clay", [
                (c + r0 * np.cos(t1), ridge + h, -deep + r0 * np.sin(t1)),
                (c + r0 * np.cos(t0), ridge + h, -deep + r0 * np.sin(t0)),
                (c + r1 * np.cos(t0), ridge + h + ph, -deep + r1 * np.sin(t0)),
                (c + r1 * np.cos(t1), ridge + h + ph, -deep + r1 * np.sin(t1)),
            ], (1.02, .78, .66))
        f.box("clay", c - r1 - .015, c + r1 + .015, ridge + h + ph - .05, ridge + h + ph + .02, -deep - r1 - .015, -deep + r1 + .015, (1.05, .80, .68), "flrt")


def dormer(f, u, eaves, ridge, deep, style, rng):
    k = (ridge - eaves) / deep
    if k < .45:
        # On a shallow roof it would have to run back beyond the ridge to meet the tiles.
        return
    w, h = 1.25, 1.15
    back = -.55
    base = eaves + .55 * k + .05
    g = f.shifted(u - w / 2, base, back)
    g.wall("plain", 0, w, 0, h, [(.14, w - .14, .1, h - .1)], 0, style.trim)
    window(g, .14, w - .14, .1, h - .1, "casement", style.trim, rng)
    reach = h / k
    for a, sign in ((0, -1), (w, 1)):
        pts = [(a, 0, 0), (a, h, 0), (a, h, -reach)]
        g.quad(style.roof, (pts if sign < 0 else pts[::-1]) + [(pts if sign < 0 else pts[::-1])[-1]], (.9, .85, .8))
    top = h + w * .42
    for a, m, sign in ((-.12, w / 2, 1), (w + .12, w / 2, -1)):
        q = [(a, h - .06, .14), (m, top, .14), (m, top, -top / k), (a, h - .06, -reach)]
        g.quad(style.roof, q if sign < 0 else q[::-1], (.95, .9, .86))
    g.polygon(style.roof, [(0, h), (w, h), (w / 2, top - .05)], 0, (.95, .9, .86))


def timbering(f, width, v0, v1, holes, rng):
    dark = (.045, .035, .03)
    for v in (v0, v1 - .15):
        f.box("wood", 0, width, v, v + .15, 0, .026, dark, "ftb")
    n = max(3, round(width / .85))
    for i in range(n + 1):
        u = min(max(width * i / n, .08), width - .08)
        if not any(h[0] - .1 < u < h[1] + .1 and h[2] < v1 and h[3] > v0 for h in holes):
            f.box("wood", u - .055, u + .055, v0 + .15, v1 - .15, 0, .022, dark, "flr")
    for h in holes:
        if v0 < h[2] < v1:
            for u in (h[0] - .07, h[1] + .07):
                f.box("wood", u - .07, u + .07, v0 + .18, v1 - .18, 0, .032, dark, "flr")


def _pediment_block(f, u0, u1, eaves, rise, style, open_bed=False, crest=False, cw_rect=None):
    """Low or classical triangular pediment with raking cornice and optional heraldic crest."""
    span = u1 - u0
    mc = (u0 + u1) / 2
    if cw_rect and cw_rect[3] > eaves + .02:
        cu0, cu1, _, cv1 = cw_rect
        r = (cu1 - cu0) / 2
        cx, sp = (cu0 + cu1) / 2, cv1 - r
        arc = [(cx + r * np.cos(t), sp + r * np.sin(t)) for t in np.linspace(np.pi, 0, 11) if sp + r * np.sin(t) > eaves + .01]
        outline = [(u0, eaves), (cu0, eaves), *arc, (cu1, eaves), (u1, eaves), (mc, eaves + rise)]
    else:
        outline = [(u0, eaves), (u1, eaves), (mc, eaves + rise)]
    f.polygon(style.wall, outline, 0.0, style.tint)
    if style.diaper:
        _diaper_polygon(f, outline, cw_rect=cw_rect)
    # Raking cornice mouldings along both slopes.
    col = style.trim if style.wall == "stone" else (.55, .42, .35)
    for p, q in (((u0 - .08, eaves), (mc, eaves + rise + .04)), ((mc, eaves + rise + .04), (u1 + .08, eaves))):
        f.quad("plain", [(p[0], p[1], .16), (q[0], q[1], .16), (q[0], q[1], -.20), (p[0], p[1], -.20)][::-1], col)
        f.quad("plain", [(p[0], p[1] - .14, .16), (q[0], q[1] - .14, .16), (q[0], q[1], .16), (p[0], p[1], .16)], col)
    # Horizontal bed cornice (split around central arch window if open_bed).
    if open_bed:
        gap = min(span * .18, 1.05)
        f.box("plain", u0 - .05, mc - gap, eaves - .10, eaves + .04, 0, .14, col, "flrtb")
        f.box("plain", mc + gap, u1 + .05, eaves - .10, eaves + .04, 0, .14, col, "flrtb")
    else:
        f.box("plain", u0 - .05, u1 + .05, eaves - .10, eaves + .04, 0, .14, col, "flrtb")
    if crest:
        _royal_crest(f, mc, eaves + rise * .62, span)


def front(batch, a, b, ground, eaves, ridge, deep, style, sign, seed, ends=(True, True), foot=0.0):
    """
    One building's street front, from ground corner a to b (anticlockwise round the building), with its roof. On a slope the
    pavement falls away below the floor by up to `foot` metres.
    """
    if style.window not in VALID_WINDOWS:
        raise ValueError(f"Unknown window style: {style.window}")
    if style.lintel not in VALID_LINTELS:
        raise ValueError(f"Unknown lintel style: {style.lintel}")
    if style.top not in VALID_TOPS:
        raise ValueError(f"Unknown roof top style: {style.top}")
    if style.cornice not in VALID_CORNICES:
        raise ValueError(f"Unknown cornice style: {style.cornice}")
    if style.panels not in VALID_PANELS:
        raise ValueError(f"Unknown panel style: {style.panels}")

    rng = random.Random(seed)
    a, b = np.array(a, float), np.array(b, float)
    width = float(np.linalg.norm(b - a))
    f = Frame(batch, a, b - a, ground)
    has_full_shop = style.shop is not None and style.shop_span is None
    has_part_shop = style.shop is not None and style.shop_span is not None
    is_bank = style.ground_piers is not None and style.ground_piers.get("kind") == "bank"
    # Heal low LIDAR eaves dropouts (e.g. awnings or setback roofs) so shopfronts and upper windows keep real scale.
    if has_full_shop or has_part_shop or is_bank:
        if style.floors == 0:
            eaves = max(eaves, 3.85)
        else:
            needed = 3.25 + style.floors * 2.45
            if eaves < needed and ridge > eaves + 1.5:
                eaves = min(ridge - 1.1, max(eaves, 3.25 + style.floors * 2.55))
            eaves = max(eaves, 5.45 if ridge >= 6.2 else 3.85)
        ridge = max(ridge, eaves + .45)
    shop_height = min(3.45, max(2.95, eaves - (.45 if style.floors == 0 else 2.2))) if (has_full_shop or has_part_shop or is_bank) else 0
    first = shop_height + .16 if (has_full_shop or is_bank) else (shop_height + .16 if has_part_shop else 0)
    bays = style.bays or max(1, round(width / 2.35))
    storeys = style.floors if (has_full_shop or has_part_shop or is_bank) else (style.floors + 1)
    if (has_full_shop or has_part_shop or is_bank) and storeys > 0 and (eaves - first) / storeys < 1.85:
        storeys = max(0, int((eaves - first) / 1.85))
    storey = (eaves - first) / max(storeys, 1) if storeys > 0 else 0

    # Flank and back walls, seen where the neighbours are lower or missing.
    f.shifted(0, 0, 0).turned(-1).rect(style.wall, -2 * deep, 0, -foot, eaves, 0, style.tint)
    f.shifted(width, 0, 0).turned(1).rect(style.wall, 0, 2 * deep, -foot, eaves, 0, style.tint)
    if foot:
        shopped = has_full_shop and "paint" in style.shop
        f.box("paint" if shopped else style.wall, 0, width, -foot, .02, -.3, .13 if shopped else .03, style.shop.get("stall_colour", style.shop["paint"]) if shopped else style.tint, "flrt")
    f.quad(style.wall, [(width, -foot, -2 * deep), (0, -foot, -2 * deep), (0, eaves, -2 * deep), (width, eaves, -2 * deep)], style.tint)

    # Regular upper (and ground, if non-shop) window openings.
    holes = []
    if has_part_shop:
        # Ground-floor masonry windows outside shop_span.
        s0, s1 = style.shop_span[0] * width, style.shop_span[1] * width
        gw, gh = min(style.size[0], width / bays - .45), min(style.size[1] * 1.25, shop_height - .65)
        for i in range(bays):
            c = width * (i + .5) / bays
            if s0 - .25 < c < s1 + .25:
                continue
            holes.append((c - gw / 2, c + gw / 2, .62, .62 + gh))
    for level in range(storeys):
        shrink = 1 - .10 * level
        is_ground = (not has_full_shop and not has_part_shop and not is_bank and level == 0)
        w = min(style.size[0], width / bays - .45)
        h = min(style.size[1] * (1.22 if is_ground else shrink), storey - (.55 if is_ground else .68))
        if h < .45 or w < .38:
            continue
        for i in range(bays):
            c = width * (i + .5) / bays
            v = (.62 if is_ground else first + level * storey + (storey - h) * .52)
            holes.append((c - w / 2, c + w / 2, v, v + h))

    # Optional grand feature centre window (e.g. Kings Arms tall round-headed staircase window).
    cw_rect = None
    if style.centre_window:
        cw = style.centre_window
        cx = width * cw.get("pos", .5)
        cww = cw.get("width", 1.35)
        cv0 = first + .05
        cv1 = eaves + cw.get("extend", .40)
        cw_rect = (cx - cww / 2, cx + cww / 2, cv0, cv1)
        holes = [h for h in holes if h[1] < cw_rect[0] - .15 or h[0] > cw_rect[1] + .15 or h[3] < cv0 - .1]
        if cw.get("porch"):
            holes = [h for h in holes if h[1] < cx - cww * .85 or h[0] > cx + cww * .85 or h[2] > first]

    # Optional coach arch.
    arch, arch_cfg = None, {}
    if style.arch is not None:
        arch_cfg = style.arch if isinstance(style.arch, dict) else {"pos": style.arch}
        c = width * arch_cfg.get("pos", .5)
        aw = min(arch_cfg.get("width", 3.1), width - .75)
        ah = arch_cfg.get("height", 3.25)
        arch = (max(.35, c - aw / 2), min(width - .35, c + aw / 2), 0, ah)
        holes = [h for h in holes if h[1] < arch[0] - .1 or h[0] > arch[1] + .1 or h[2] > arch[3] + .2]

    # Partial-width shopfront opening in the ground wall.
    part_shop_hole = None
    if has_part_shop:
        s0, s1 = style.shop_span[0] * width, style.shop_span[1] * width
        part_shop_hole = (s0, s1, 0, shop_height)

    top = eaves + (.78 if style.top == "parapet" else 0)
    start = shop_height if (has_full_shop or is_bank) else 0
    ped_hole = None
    if style.top == "parapet" and style.pediment:
        pu0, pu1 = style.pediment.get("u0", 0.0) * width, style.pediment.get("u1", 1.0) * width
        ped_hole = (pu0, pu1, eaves, top + .01)
    openings = holes + ([arch] if arch else []) + ([cw_rect] if cw_rect else []) + ([part_shop_hole] if part_shop_hole else []) + ([ped_hole] if ped_hole else [])
    f.wall(style.wall, 0, width, start, top, openings, 0, style.tint)

    # Optional contrasting wall band (e.g. Robert Dyas white painted lower 1st floor over brick).
    if style.band:
        bv0, bv1 = style.band["v0"], style.band["v1"]
        f.wall(style.band["wall"], 0, width, bv0, bv1, openings, .012, style.band["tint"])

    # Optional clay tile-hanging on upper floor(s).
    if style.tile_hung and storeys > 0:
        n_th = storeys if style.tile_hung is True else min(storeys, int(style.tile_hung))
        th_v0 = first + (storeys - n_th) * storey
        f.wall("tiles", 0, width, th_v0, top, openings, .035, (.92, .72, .60))
        f.quad("tiles", [(0, th_v0 - .14, .09), (width, th_v0 - .14, .09), (width, th_v0 + .02, .035), (0, th_v0 + .02, .035)], (.86, .68, .56))

    if style.diaper:
        _diaper_bricks(f, width, start, top, openings)
    if style.quoins:
        _quoins(f, width, start, eaves, style.quoins if isinstance(style.quoins, str) else "stone")

    for h in holes:
        window(f, *h, style.window, style.trim, rng, style.roof)
        surround(f, h[0], h[1], h[2], h[3], style)

    if cw_rect:
        _arched_window(f, *cw_rect, style.trim, rng, double_door=bool(style.centre_window.get("balcony")))
        if style.centre_window.get("porch"):
            _porch_and_balcony(f, (cw_rect[0] + cw_rect[1]) / 2, cw_rect[1] - cw_rect[0], first, style.trim)

    if style.panels and storeys > 0:
        _wall_panels(f, holes, first, first + storey, style)

    if style.timber:
        for level in range(storeys):
            timbering(f, width, first + level * storey, first + (level + 1) * storey, holes, rng)

    if arch:
        _coach_arch(f, arch, arch_cfg, style.wall, style.tint, rng)

    if style.string:
        s_mat = style.wall if (style.wall.startswith("brick") and (style.diaper or style.panels in ("oval", "arches"))) else "plain"
        s_col = style.tint if s_mat != "plain" else tuple(c * .92 for c in style.trim)
        for level in range(1, storeys):
            sv = first + level * storey
            f.box(s_mat, 0, width, sv - .07, sv + .07, 0, .07, s_col, "ftb")
        if has_part_shop or (not has_full_shop and not is_bank and storeys > 1):
            f.box(s_mat, 0, width, 3.45, 3.59, 0, .07, s_col, "ftb")
        # Dark brick plinth on ground-floor brick facades.
        if not has_full_shop and not is_bank and not arch:
            pl_u1 = style.shop_span[0] * width if has_part_shop else width
            f.box("paint", 0, pl_u1, 0, .38, 0, .025, BLACK, "ft")

    if is_bank:
        _ground_bank(f, width, shop_height, bays, style.ground_piers, sign, rng, style)
    elif has_full_shop:
        shopfront(f, .06, width - .06, shop_height, style.shop, rng, sign)
        f.box(style.wall, 0, .06, 0, shop_height, -.3, 0, style.tint, "fr")
        f.box(style.wall, width - .06, width, 0, shop_height, -.3, 0, style.tint, "fl")
    elif has_part_shop:
        s0, s1 = style.shop_span[0] * width, style.shop_span[1] * width
        shopfront(f, s0, s1, shop_height, style.shop, rng, None if style.lettering else sign)

    if style.awning:
        au0 = style.awning.get("u0", 0.0) * width + .06
        au1 = style.awning.get("u1", 1.0) * width - .06
        default_v = (shop_height + .08 if style.awning.get("kind") == "pentice" else shop_height - .54) if shop_height else 2.85
        av = style.awning.get("v", default_v)
        _awning(f, au0, au1, av, style.awning)

    if style.hanging_sign:
        hs = style.hanging_sign
        hu = hs.get("pos", .12) * width
        hv = hs.get("v", (shop_height + .55) if shop_height else 4.1)
        _hanging_sign(f, hu, hv, hs, fallback_sign=sign)

    if style.clock:
        ck = style.clock
        cu = ck.get("pos", .52) * width
        cv = ck.get("v", eaves + .32)
        _projecting_clock(f, cu, cv, ck)

    # Top of facade: parapet, pediment, gables, Dutch gables or eaves.
    if style.top == "parapet":
        if style.cornice != "none":
            _cornice_trim(f, width, eaves, style)
        elif not style.pediment:
            c_col = (.62, .45, .36) if style.diaper else style.trim
            f.box("plain", -.02, width + .02, eaves, eaves + .12, 0, .14, c_col, "flrtb")
        if style.pediment:
            p = style.pediment
            pu0, pu1 = p.get("u0", 0.0) * width, p.get("u1", 1.0) * width
            c_col = (.62, .45, .36) if style.diaper else style.trim
            if pu0 > .1:
                f.box("plain", -.02, pu0, eaves, eaves + .12, 0, .14, c_col, "flrtb")
                f.box("plain", 0, pu0, top, top + .09, -.26, .06, (.62, .59, .52), "flrtb")
            if pu1 < width - .1:
                f.box("plain", pu1, width + .02, eaves, eaves + .12, 0, .14, c_col, "flrtb")
                f.box("plain", pu1, width, top, top + .09, -.26, .06, (.62, .59, .52), "flrtb")
            _pediment_block(f, pu0, pu1, eaves, p.get("rise", (pu1 - pu0) * .18), style, open_bed=p.get("open_bed", False), crest=p.get("crest", False), cw_rect=cw_rect)
        elif style.cornice != "balustrade":
            f.box("plain", 0, width, top, top + .09, -.26, .06, (.62, .59, .52), "flrtb")
        f.quad(style.wall, [(width, eaves - .3, -.24), (0, eaves - .3, -.24), (0, top, -.24), (width, top, -.24)], style.tint)
        inner = f.shifted(0, 0, -.24)
        roof(inner, width, eaves, max(ridge, eaves + .6), max(deep - .24, 1.5), style, rng, *ends, overhang=0)
    elif style.top in ("gable", "dutch", "pediment"):
        n, span = style.gables, width / style.gables
        rise = span * (.54 if style.top == "gable" else (.48 if style.top == "dutch" else .18))
        for i in range(n):
            u = i * span
            if style.top == "dutch":
                outline = [(u, eaves), (u + span, eaves), (u + span, eaves + rise * .28), (u + span * .92, eaves + rise * .36),
                           (u + span * .82, eaves + rise * .52), (u + span * .78, eaves + rise * .74), (u + span * .72, eaves + rise * .76),
                           (u + span * .5, eaves + rise * 1.15), (u + span * .28, eaves + rise * .76), (u + span * .22, eaves + rise * .74),
                           (u + span * .18, eaves + rise * .52), (u + span * .08, eaves + rise * .36), (u, eaves + rise * .28)]
            else:
                outline = [(u, eaves), (u + span, eaves), (u + span / 2, eaves + rise)]
            f.polygon(style.wall, outline, .0, style.tint)
            for p, q in zip(outline[1:], outline[2:] + outline[:1]):
                if q[1] == p[1] == eaves:
                    continue
                cap_mat = "plain" if style.top != "gable" else "wood"
                cap_col = (.64, .58, .48) if style.top != "gable" else style.trim
                f.quad(cap_mat, [(p[0], p[1], .11), (q[0], q[1], .11), (q[0], q[1], -.24), (p[0], p[1], -.24)][::-1], cap_col)
                if style.top != "dutch":
                    f.quad("plain", [(p[0], p[1] - .18, .11), (p[0], p[1], .11), (q[0], q[1], .11), (q[0], q[1] - .18, .11)][::1 if p[0] < q[0] else -1][::-1], style.trim)
            if style.top == "dutch":
                # Pedimented tympanum diamond motif & brick horizontal cornice band.
                mc = u + span / 2
                f.box("plain", u + span * .22, u + span * .78, eaves + rise * .70, eaves + rise * .78, 0, .08, (.68, .46, .34), "flrtb")
                dc, dr = eaves + rise * .92, min(.26, rise * .12)
                f.polygon("brick_red", [(mc, dc - dr), (mc + dr * .75, dc), (mc, dc + dr), (mc - dr * .75, dc)], .025, (1.08, .70, .54))
            if (style.timber or style.gable_timber) and style.top == "gable":
                t_col = style.trim if style.gable_timber else (.045, .035, .03)
                peak_v0 = eaves + rise * .42 if style.gable_timber else eaves
                if style.gable_timber:
                    f.polygon("stone", [(u + span * .20, peak_v0), (u + span * .80, peak_v0), (u + span / 2, eaves + rise - .08)], .01, (.76, .74, .68))
                    f.box("plain", u + span * .18, u + span * .82, peak_v0 - .06, peak_v0 + .06, 0, .05, t_col, "ftb")
                for t in np.linspace(.22, .78, 5):
                    top_t = eaves + rise * (1 - abs(2 * t - 1)) - .10
                    if top_t > peak_v0 + .1:
                        f.box("wood" if not style.gable_timber else "plain", u + span * t - .055, u + span * t + .055, peak_v0, top_t, 0, .04, t_col, "flr")
            if style.top in ("gable", "dutch") and rise > 1.35:
                c = u + span / 2
                if style.gable_window == "wide":
                    sw, sh = min(span * .32, 1.05), min(.82, rise * .32)
                    g = f.shifted(c - sw, eaves + .06, .04)
                    window(g, 0, 2 * sw, 0, sh, "casement", style.trim, rng)
                else:
                    s = min(.52, span * .15)
                    g = f.shifted(c - s, eaves + .22, .05)
                    window(g, 0, 2 * s, 0, min(.95, rise * .42), style.window if style.window not in ("bow", "oriel") else "casement", style.trim, rng)
            apex, low, back = eaves + rise * (1 if style.top != "dutch" else .88), eaves, -max(2 * deep, 5)
            tint = (.95, .9, .86)
            m = u + span / 2
            f.quad(style.roof, [(u, low, back), (u, low, -.02), (m, apex, -.02), (m, apex, back)], tint)
            f.quad(style.roof, [(u + span, low, -.02), (u + span, low, back), (m, apex, back), (m, apex, -.02)], tint)
    else:
        if style.cornice != "none":
            _cornice_trim(f, width, eaves, style)
        roof(f, width, eaves, ridge, deep, style, rng, *ends)
        for i in range(style.dormers):
            dormer(f, width * (i + .5) / style.dormers, eaves, ridge, deep, style, rng)

    # Rainwater downpipe and lead hopper(s) at party walls.
    if style.hopper or style.top == "eaves" or rng.random() < 0.45:
        pipe_u = .11 if (style.hopper or rng.random() < .5) else width - .11
        details.party_drainpipe(f, pipe_u, shop_height + .08 if shop_height else .0, eaves - .08, hopper=style.hopper)
        if style.hopper and width > 6.5:
            details.party_drainpipe(f, width - .11, shop_height + .08 if shop_height else .0, eaves - .08, hopper=True)

    # Subtle street wear and life: burglar alarm boxes, wall lanterns, commercial TO LET boards and roof details.
    if width >= 3.2 and eaves > 4.2 and not is_bank:
        if rng.random() < 0.55:
            au = .32 if rng.random() < .5 else width - .32
            av = (shop_height + .52) if shop_height else min(eaves - .55, 3.85)
            if not any(h[0] - .22 < au < h[1] + .22 and h[2] - .22 < av < h[3] + .22 for h in openings):
                details.burglar_alarm(f, au, av, rng)
        if (has_full_shop or has_part_shop) and rng.random() < 0.28 and not style.awning:
            lu = .24 if rng.random() < .5 else width - .24
            details.wall_light(f, lu, max(2.25, shop_height - .85), style="lantern")
        if (not style.clock and not style.lettering and not style.hanging_sign
                and width >= 4.8 and storeys >= 1 and rng.random() < 0.07):
            bu = width * rng.choice((0.20, 0.80))
            bv = first + min(1.5, storey * 0.55)
            if not any(h[0] - .42 < bu < h[1] + .42 and h[2] - .32 < bv < h[3] + .32 for h in openings):
                details.estate_agent_board(f, bu, bv, rng, kind="wall")

    # Flush Velux rooflight & roof soil vent on selected eaves roofs without dormers.
    if style.top == "eaves" and style.dormers == 0 and ridge - eaves > 1.7 and deep > 2.2 and width > 4.2:
        out_dir = f.w[:2]
        along_dir = f.u[:2]
        if rng.random() < 0.20:
            ep = a + along_dir * (width * rng.uniform(0.32, 0.68))
            details.velux_rooflight(batch, ep, along_dir, out_dir, ground + eaves, ridge - eaves, deep, rng)
        if rng.random() < 0.24:
            vp = a + along_dir * (width * rng.uniform(0.18, 0.82)) - out_dir * (deep * 0.65)
            details.roof_vent(batch, vp, ground + eaves + (ridge - eaves) * 0.65, rng)

    for i in range(style.chimneys):
        cu = (.85 if i == 0 else width - .85)
        chimney(f, cu, max(ridge, eaves + .6), deep, rng, style.wall if style.wall.startswith("brick") else "brick_old")
        if i == 0 and rng.random() < 0.30:
            pos_xy = f.at(cu, 0.0, -deep)[:2]
            details.tv_aerial(batch, pos_xy, f.u[:2], ground + max(ridge, eaves + .6) + 1.4, rng)

    # Wall lettering (single centred band or split gilt lettering flanking a centre window).
    if style.lettering and sign:
        cfg = style.lettering if isinstance(style.lettering, dict) else {"text": style.lettering}
        col = cfg.get("colour", GOLD)
        v_pos = cfg.get("v")
        if v_pos is None:
            v_pos = first + storey * max(1, storeys - 1) - .02
        target_h = cfg.get("height", .48)
        if cfg.get("split") and "parts" in sign:
            cx = width * cfg.get("pos", .5)
            gap = cfg.get("gap", .95)
            span_l = min(cx - gap - .2, cfg.get("side_w", 3.6))
            span_r = min(width - (cx + gap) - .2, cfg.get("side_w", 3.6))
            _draw_sign_quad(f, sign["parts"]["left"], cx - gap - span_l / 2, v_pos, .065, span_l, target_h, col)
            _draw_sign_quad(f, sign["parts"]["right"], cx + gap + span_r / 2, v_pos, .065, span_r, target_h, col)
        else:
            slot = cfg.get("part")
            entry = sign["parts"][slot] if (slot and "parts" in sign and slot in sign["parts"]) else sign
            _draw_sign_quad(f, entry, width / 2, v_pos, .065, width * .72, target_h, col)
