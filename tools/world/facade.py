"""Street fronts: walls with real window openings, shopfronts with rooms behind the glass, and roofs."""
import random
from dataclasses import dataclass, field

import numpy as np

from kit import Frame

WHITE, CREAM, BLACK = (.86, .85, .81), (.80, .74, .60), (.018, .018, .02)


@dataclass
class Style:
    wall: str = "brick_old"
    tint: tuple = (1, 1, 1)
    floors: int = 1                 # Storeys above the ground floor.
    bays: int = 0                   # Windows across; 0 picks from the width.
    window: str = "sash"            # sash, casement, leaded or bow
    size: tuple = (1.0, 1.55)
    trim: tuple = WHITE
    lintel: str = "arch"            # arch, keystone, stone or none
    top: str = "eaves"              # eaves, parapet, gable, dutch or pediment
    gables: int = 1
    roof: str = "tiles"
    dormers: int = 0
    string: bool = False            # Projecting course between storeys.
    timber: bool = False
    shop: dict | None = field(default_factory=dict)
    arch: float | None = None       # Position across the front, 0 to 1, of a coach arch.
    lettering: str | None = None
    chimneys: int = 1


def window(f, u0, u1, v0, v1, kind, trim, rng):
    """Joinery and glass inside an opening, set back from the wall face."""
    depth, w, h = .11, u1 - u0, v1 - v0
    f.box("plain", u0, u1, v0, v1, -depth, 0, tuple(c * .8 for c in trim), "")
    for side, u in ((1, u0), (-1, u1)):
        g = f.shifted(u, 0, 0).turned(side)
        g.rect("plain", *((0, depth) if side > 0 else (-depth, 0)), v0, v1, 0, tuple(c * .92 for c in trim))
    f.quad("plain", [(u0, v1, -depth), (u0, v1, 0), (u1, v1, 0), (u1, v1, -depth)][::-1], trim)
    f.box("plain", u0 - .06, u1 + .06, v0 - .07, v0, -depth, .055, trim, "flrtb")
    frame, bar = .055, .020
    back, room = -depth, rng.random()
    f.rect("glass", u0, u1, v0, v1, back - .012, (rng.uniform(.9, 1.1),) * 3, [(0, 0), (1, 0), (1, 1), (0, 1)], room)
    for a, b, c, d in ((u0, u0 + frame, v0, v1), (u1 - frame, u1, v0, v1), (u0, u1, v0, v0 + frame * 1.3), (u0, u1, v1 - frame, v1)):
        f.box("plain", a, b, c, d, back, back + .045, trim, "flrtb")
    if kind == "sash":
        mid = v0 + h * .5
        f.box("plain", u0 + frame, u1 - frame, mid - .025, mid + .025, back, back + .055, trim, "ftb")
        across, up = (3 if w > .95 else 2), (2 if h > 1.2 else 1)
        rows = [v0 + (mid - v0) * i / up for i in range(1, up)] + [mid + (v1 - mid) * i / up for i in range(1, up)]
    elif kind == "leaded":
        across, up = max(3, round(w / .26)), max(3, round(h / .30))
        rows, bar = [v0 + h * i / up for i in range(1, up)], .016
    else:
        across, up = max(2, round(w / .5)), 3
        rows = [v0 + h * i / up for i in range(1, up)]
    for i in range(1, across):
        u = u0 + w * i / across
        wide = .03 if kind == "casement" else bar / 2
        f.box("plain", u - wide, u + wide, v0 + frame, v1 - frame, back, back + .026, trim, "flr")
    for v in rows:
        f.box("plain", u0 + frame, u1 - frame, v - bar / 2, v + bar / 2, back, back + .024, trim, "ftb")


def surround(f, u0, u1, v1, style):
    if style.lintel in ("arch", "keystone"):
        f.quad(style.wall, [(u0 - .02, v1, .004), (u1 + .02, v1, .004), (u1 + .13, v1 + .24, .004), (u0 - .13, v1 + .24, .004)], (1.12, .74, .58),
               [(0, u0), (0, u1), (.24, u1 + .1), (.24, u0 - .1)])
    if style.lintel == "keystone":
        c = (u0 + u1) / 2
        f.box("plain", c - .08, c + .08, v1 - .01, v1 + .29, 0, .05, style.trim, "flrtb")
    if style.lintel == "stone":
        f.box("plain", u0 - .1, u1 + .1, v1, v1 + .18, 0, .03, (.62, .57, .47), "flrtb")


def goods(rng):
    """A muted packaging colour, mostly near-neutral with the odd bright one."""
    base = rng.choice(((.62, .58, .50), (.30, .22, .15), (.10, .11, .13), (.45, .43, .40), (.20, .26, .20), (.35, .07, .05), (.05, .10, .22), (.52, .40, .14)))
    k = rng.uniform(.5, 1.05)
    return tuple(c * k for c in base)


def room(f, u0, u1, v0, v1, back, rng, tone):
    """A lit shop interior."""
    deep = back - rng.uniform(2.6, 3.8)
    f.rect("inside", u0, u1, v0, v1, deep, tone)
    f.quad("inside", [(u0, v0, back), (u1, v0, back), (u1, v0, deep), (u0, v0, deep)], (.30, .24, .19))
    f.quad("inside", [(u0, v1, deep), (u1, v1, deep), (u1, v1, back), (u0, v1, back)], (.75, .74, .72))
    f.quad("inside", [(u0, v0, back), (u0, v0, deep), (u0, v1, deep), (u0, v1, back)], tone)
    f.quad("inside", [(u1, v0, deep), (u1, v0, back), (u1, v1, back), (u1, v1, deep)], tone)
    for i in range(max(1, int((u1 - u0) / 1.4))):
        u = u0 + .7 + 1.4 * i
        f.quad("lamp", [(u - .28, v1 - .02, deep + 1.5), (u + .28, v1 - .02, deep + 1.5), (u + .28, v1 - .02, deep + 1.9), (u - .28, v1 - .02, deep + 1.9)], (1, .93, .80))
    # Shelves, displays and things on them.
    for shelf in np.arange(v0 + .5, v1 - .5, .48):
        f.box("inside", u0 + .15, u1 - .15, shelf, shelf + .03, deep, deep + .3, (.42, .36, .30), "ftb")
        u = u0 + .2
        while u < u1 - .35:
            w, h = rng.uniform(.08, .32), rng.uniform(.10, .36)
            if rng.random() < .8:
                f.box("inside", u, u + w, shelf + .03, shelf + .03 + h, deep + .02, deep + .24, goods(rng), "flrt")
            u += w + rng.uniform(.01, .12)
    for _ in range(int((u1 - u0) * .45)):
        u, w, h, d = rng.uniform(u0 + .1, u1 - .7), rng.uniform(.3, .7), rng.uniform(.35, 1.0), back - rng.uniform(.25, 1.2)
        f.box("inside", u, u + w, v0, v0 + h, d - .4, d, tuple(c * rng.uniform(.35, .9) for c in (.42, .33, .24)), "flrt")
        f.box("inside", u + .05, u + w * .7, v0 + h, v0 + h + rng.uniform(.1, .4), d - .3, d - .08, goods(rng), "flrt")


def shopfront(f, u0, u1, height, shop, rng, sign):
    """Timber or metal shopfront: pilasters, fascia, stallriser, glazing and a recessed door."""
    paint, w = shop["paint"], u1 - u0
    sill, fascia, thick = shop.get("sill", .45), .52, .10
    head = height - fascia - .10
    for a, b in ((u0, u0 + .20), (u1 - .20, u1)):
        f.box("paint", a, b, 0, head + .05, -.02, thick, paint, "flr")
        f.box("paint", a - .02, b + .02, 0, .22, -.02, thick + .03, paint, "flrt")
        f.box("paint", a - .015, b + .015, head - .08, height, -.02, thick + .05, paint, "flrtb")
    f.box("paint", u0 + .20, u1 - .20, head, height - .02, -.05, thick, shop["fascia"], "fb")
    f.box("paint", u0 - .03, u1 + .03, height - .02, height + .09, -.02, thick + .16, paint, "flrtb")
    f.quad("lead", [(u0, height + .09, thick + .16), (u1, height + .09, thick + .16), (u1, height + .14, 0), (u0, height + .14, 0)])
    if sign:
        length = min(w - .7, (fascia - .20) * sign["aspect"])
        tall, c = length / sign["aspect"], (u0 + u1) / 2
        m = head + (fascia - .02) / 2
        s0, t0, s1, t1 = sign["uv"]
        f.quad("sign", [(c - length / 2, m - tall / 2, thick + .006), (c + length / 2, m - tall / 2, thick + .006), (c + length / 2, m + tall / 2, thick + .006), (c - length / 2, m + tall / 2, thick + .006)],
               shop["text"], [(s0, t0), (s1, t0), (s1, t1), (s0, t1)])
    # Openings: windows either side of a door set back in a small lobby.
    door = 1.0
    at = u0 + .2 + (w - .4 - door) * shop.get("door", rng.choice((.0, .5, 1.0)))
    lobby = .55
    glass_w = -.04
    room(f, u0 + .05, u1 - .05, .0, head, glass_w - .02, rng, tuple(np.array(shop.get("room", (.50, .46, .40))) * rng.uniform(.6, 1)))
    for a, b in ((u0 + .2, at), (at + door, u1 - .2)):
        if b - a < .25:
            continue
        f.box("paint", a, b, 0, sill, glass_w - .06, glass_w + .06, paint, "ft")
        f.box("paint", a, b, sill, sill + .06, glass_w - .06, thick - .01, paint, "ftb")
        f.rect("shopglass", a, b, sill + .06, head, glass_w)
        n = max(1, round((b - a) / shop.get("pane", 1.5)))
        for i in range(n + 1):
            u = a + (b - a) * i / n
            f.box("paint", max(a, u - .025), min(b, u + .025), sill + .06, head, glass_w - .03, glass_w + .04, paint, "flr")
        if shop.get("transom", True):
            f.box("paint", a, b, head - .52, head - .475, glass_w - .03, glass_w + .035, paint, "ftb")
    for side, u in ((1, at), (-1, at + door)):
        g = f.shifted(u, 0, glass_w).turned(side)
        g.rect("shopglass", *((0, lobby) if side > 0 else (-lobby, 0)), .1, head, .0)
    d = f.shifted(at, 0, glass_w - lobby)
    for a, b, c, e in ((0, .1, 0, 2.15), (door - .1, door, 0, 2.15), (.1, door - .1, 0, .25), (.1, door - .1, 2.05, 2.15), (.1, door - .1, .98, 1.06)):
        d.box("paint", a, b, c, e, -.02, .025, paint, "flrtb")
    d.rect("shopglass", .1, door - .1, .25, 2.05, 0)
    d.rect("shopglass", 0, door, 2.15, head, 0)
    d.box("metal", door - .17, door - .14, .85, 1.35, .03, .06, (.7, .7, .68), "flrtb")


def roof(f, width, eaves, ridge, deep, style, rng, left=True, right=True, overhang=.28):
    """A pitched roof with its ridge along the street; deep is the distance back to the ridge."""
    slope = np.hypot(deep, ridge - eaves)
    k = (ridge - eaves) / deep
    low = eaves - overhang * k
    bump = lambda: rng.uniform(.82, 1.08)
    tone = bump()
    tint = (tone, tone * rng.uniform(.93, 1.0), tone * rng.uniform(.88, 1.0))
    for a in range(1):
        length = slope + np.hypot(overhang, overhang * k)
        f.quad(style.roof, [(0, low, overhang), (width, low, overhang), (width, ridge, -deep), (0, ridge, -deep)], tint, [(0, 0), (width, 0), (width, length), (0, length)])
        f.quad(style.roof, [(width, eaves, -2 * deep), (0, eaves, -2 * deep), (0, ridge, -deep), (width, ridge, -deep)], tint, [(0, 0), (width, 0), (width, slope), (0, slope)])
    f.box("clay" if style.roof == "tiles" else "lead", 0, width, ridge - .04, ridge + .09, -deep - .10, -deep + .10, tint, "flrtb")
    for side, on in ((-1, left), (1, right)):
        if not on:
            continue
        g = f.shifted(width if side > 0 else 0, 0, 0).turned(side)
        # In the turned frame u runs back from (or towards) the street.
        pts = [(0, eaves), (2 * deep, eaves), (deep, ridge)] if side > 0 else [(0, eaves), (-deep, ridge), (-2 * deep, eaves)]
        g.polygon(style.wall, pts, .002, style.tint)
    f.quad("plain", [(0, low - .02, overhang), (0, eaves - .02, 0), (width, eaves - .02, 0), (width, low - .02, overhang)], (.75, .74, .70))
    f.box("plain", 0, width, low - .14, low + .01, overhang - .03, overhang, style.trim, "fb")
    f.box("metal", 0, width, low - .07, low + .015, overhang, overhang + .11, BLACK, "flrtb")


def chimney(f, u, ridge, deep, rng, wall):
    w, d, h = rng.uniform(.9, 1.5), .55, rng.uniform(1.1, 1.7)
    f.box(wall, u - w / 2, u + w / 2, ridge - 1.0, ridge + h, -deep - d / 2, -deep + d / 2, (.85, .80, .78), "flrt")
    f.box(wall, u - w / 2 - .05, u + w / 2 + .05, ridge + h - .22, ridge + h - .06, -deep - d / 2 - .05, -deep + d / 2 + .05, (.8, .74, .7), "flrtb")
    back = f.shifted(0, 0, -deep - d / 2)
    back.quad(wall, [(u + w / 2, ridge - 1, 0), (u - w / 2, ridge - 1, 0), (u - w / 2, ridge + h, 0), (u + w / 2, ridge + h, 0)], (.85, .8, .78))
    n = max(2, int(w / .36))
    for i in range(n):
        c, r = u - w / 2 + w * (i + .5) / n, .10
        ring = [(c + r * np.cos(t), -deep + r * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 9)]
        for (a, b), (e, g) in zip(ring[:-1], ring[1:]):
            f.quad("clay", [(e, ridge + h, g), (a, ridge + h, b), (a, ridge + h + .36, b), (e, ridge + h + .36, g)], (1, .8, .7))


def dormer(f, u, eaves, ridge, deep, style, rng):
    k = (ridge - eaves) / deep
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


def front(batch, a, b, ground, eaves, ridge, deep, style, sign, seed, ends=(True, True)):
    """One building's street front, from ground corner a to b (anticlockwise round the building), with its roof."""
    rng = random.Random(seed)
    a, b = np.array(a, float), np.array(b, float)
    width = float(np.linalg.norm(b - a))
    f = Frame(batch, a, b - a, ground)
    shop_height = min(3.35, eaves - 2.3) if style.shop is not None else 0
    first = shop_height + .16 if style.shop is not None else 0
    bays = style.bays or max(1, round(width / 2.35))
    storeys = style.floors + (1 if style.shop is None else 0)
    storey = (eaves - first) / max(storeys, 1)
    # Flank and back walls, seen where the neighbours are lower or missing.
    f.shifted(0, 0, 0).turned(-1).rect(style.wall, -2 * deep, 0, 0, eaves, 0, style.tint)
    f.shifted(width, 0, 0).turned(1).rect(style.wall, 0, 2 * deep, 0, eaves, 0, style.tint)
    f.quad(style.wall, [(width, 0, -2 * deep), (0, 0, -2 * deep), (0, eaves, -2 * deep), (width, eaves, -2 * deep)], style.tint)
    holes = []
    for level in range(storeys):
        shrink = 1 - .10 * level
        w, h = min(style.size[0], width / bays - .45), min(style.size[1] * shrink, storey - .75)
        if h < .5 or w < .4:
            continue
        for i in range(bays):
            c = width * (i + .5) / bays
            v = first + level * storey + (storey - h) * .52
            holes.append((c - w / 2, c + w / 2, v, v + h))
    arch = None
    if style.arch is not None:
        c = width * style.arch
        arch = (c - 1.6, c + 1.6, 0, 3.3)
        holes = [h for h in holes if h[1] < arch[0] - .1 or h[0] > arch[1] + .1 or h[2] > arch[3] + .2]
    top = eaves
    if style.top == "parapet":
        top = eaves + .75
    start = shop_height if style.shop is not None else 0
    openings = holes + ([arch] if arch else [])
    f.wall(style.wall, 0, width, start, top, openings, 0, style.tint)
    for h in holes:
        window(f, *h, style.window, style.trim, rng)
        surround(f, h[0], h[1], h[3], style)
    if style.timber:
        for level in range(storeys):
            timbering(f, width, first + level * storey, first + (level + 1) * storey, holes, rng)
    if arch:
        for side, u in ((1, arch[0]), (-1, arch[1])):
            f.shifted(u, 0, 0).turned(side).rect("render", *((0, 6) if side > 0 else (-6, 0)), 0, arch[3], 0, (.8, .78, .72))
        f.quad("wood", [(arch[0], arch[3], -6), (arch[1], arch[3], -6), (arch[1], arch[3], 0), (arch[0], arch[3], 0)], (.1, .08, .07))
        f.rect("inside", arch[0], arch[1], 0, arch[3], -6, (.02, .02, .02))
    if style.string:
        for level in range(1, storeys):
            f.box("plain", 0, width, first + level * storey - .06, first + level * storey + .07, 0, .05, tuple(c * .9 for c in style.trim), "ftb")
    if style.shop is not None:
        shopfront(f, .06, width - .06, shop_height, style.shop, rng, sign)
        f.box(style.wall, 0, .06, 0, shop_height, -.3, 0, style.tint, "fr"), f.box(style.wall, width - .06, width, 0, shop_height, -.3, 0, style.tint, "fl")
    if style.top == "parapet":
        f.box("plain", -.02, width + .02, eaves + .02, eaves + .14, 0, .16, style.trim, "flrtb")
        f.box("plain", 0, width, top, top + .09, -.28, .06, (.6, .57, .5), "flrtb")
        f.quad(style.wall, [(width, eaves - .3, -.24), (0, eaves - .3, -.24), (0, top, -.24), (width, top, -.24)], style.tint)
        inner = f.shifted(0, 0, -.24)
        roof(inner, width, eaves, max(ridge, eaves + .6), max(deep - .24, 1.5), style, rng, *ends, overhang=0)
    elif style.top in ("gable", "dutch", "pediment"):
        n, span = style.gables, width / style.gables
        rise = (span * .52 if style.top != "pediment" else span * .17)
        for i in range(n):
            u = i * span
            if style.top == "dutch":
                outline = [(u, eaves), (u + span, eaves), (u + span, eaves + rise * .3), (u + span * .93, eaves + rise * .38), (u + span * .83, eaves + rise * .52), (u + span * .78, eaves + rise * .72),
                           (u + span * .74, eaves + rise * .74), (u + span * .5, eaves + rise * 1.12), (u + span * .26, eaves + rise * .74), (u + span * .22, eaves + rise * .72), (u + span * .17, eaves + rise * .52), (u + span * .07, eaves + rise * .38), (u, eaves + rise * .3)]
            else:
                outline = [(u, eaves), (u + span, eaves), (u + span / 2, eaves + rise)]
            f.polygon(style.wall, outline, .0, style.tint)
            for p, q in zip(outline[1:], outline[2:] + outline[:1]):
                if q[1] == p[1] == eaves:
                    continue
                f.quad("plain" if style.top != "gable" else "wood", [(p[0], p[1], .10), (q[0], q[1], .10), (q[0], q[1], -.25), (p[0], p[1], -.25)][::-1], (.6, .56, .48) if style.top != "gable" else style.trim)
                if style.top != "dutch":
                    f.quad("plain", [(p[0], p[1] - .2, .10), (p[0], p[1], .10), (q[0], q[1], .10), (q[0], q[1] - .2, .10)][::1 if p[0] < q[0] else -1][::-1], style.trim)
            if style.timber and style.top == "gable":
                for t in np.linspace(.15, .85, 6):
                    f.box("wood", u + span * t - .06, u + span * t + .06, eaves, eaves + rise * (1 - abs(2 * t - 1)) - .12, 0, .03, (.045, .035, .03), "flr")
            if style.top in ("gable", "dutch") and rise > 1.5:
                c, s = u + span / 2, .42
                g = f.shifted(c - s, eaves + .25, .06)
                window(g, 0, 2 * s, 0, min(1.0, rise * .45), style.window, style.trim, rng)
            apex, low, back = eaves + rise * (1 if style.top != "dutch" else .9), eaves, -max(2 * deep, 5)
            tint = (.95, .9, .86)
            m = u + span / 2
            f.quad(style.roof, [(u, low, back), (u, low, -.02), (m, apex, -.02), (m, apex, back)], tint)
            f.quad(style.roof, [(u + span, low, -.02), (u + span, low, back), (m, apex, back), (m, apex, -.02)], tint)
    else:
        roof(f, width, eaves, ridge, deep, style, rng, *ends)
        for i in range(style.dormers):
            dormer(f, width * (i + .5) / style.dormers, eaves, ridge, deep, style, rng)
        pipe = rng.choice((.12, width - .12))
        f.box("metal", pipe - .035, pipe + .035, shop_height + .1, eaves - .15, .02, .09, BLACK, "flr")
    for i in range(style.chimneys):
        chimney(f, (.7 if i == 0 else width - .7), max(ridge, eaves + .6), deep, rng, style.wall if style.wall.startswith("brick") else "brick_old")
    if style.lettering and sign:
        length = min(width * .6, sign["aspect"] * .55)
        c, m, tall = width / 2, first + storey * (storeys - 1) - .02, length / sign["aspect"]
        s0, t0, s1, t1 = sign["uv"]
        f.quad("sign", [(c - length / 2, m - tall / 2, .06), (c + length / 2, m - tall / 2, .06), (c + length / 2, m + tall / 2, .06), (c - length / 2, m + tall / 2, .06)], (.75, .55, .18), [(s0, t0), (s1, t0), (s1, t1), (s0, t1)])
