"""Trade-specific shop interiors seen through street glazing."""
import numpy as np


def _shell(f, u0, u1, v0, v1, back, deep, wall_tone, floor_tone, ceil_tone=(.78, .77, .74)):
    """Room shell: back wall, side walls, floor and ceiling, facing inwards toward the street."""
    f.rect("inside", u0, u1, v0, v1, deep, wall_tone)
    f.quad("inside", [(u0, v0, back), (u1, v0, back), (u1, v0, deep), (u0, v0, deep)], floor_tone)
    f.quad("inside", [(u0, v1, deep), (u1, v1, deep), (u1, v1, back), (u0, v1, back)], ceil_tone)
    f.quad("inside", [(u0, v0, back), (u0, v0, deep), (u0, v1, deep), (u0, v1, back)], tuple(c * .9 for c in wall_tone))
    f.quad("inside", [(u1, v0, deep), (u1, v0, back), (u1, v1, back), (u1, v1, deep)], tuple(c * .9 for c in wall_tone))


def _lights(f, u0, u1, v1, back, deep, warmth=(1.0, .93, .78), pendant=False):
    """Ceiling luminaires or hanging pendant lights."""
    span = u1 - u0
    n = max(1, int(span / 1.9))
    for i in range(n):
        u = u0 + span * (i + .5) / n
        z = back - min(1.1, (back - deep) * .42)
        if pendant:
            drop = .48
            f.box("metal", u - .012, u + .012, v1 - drop, v1, z - .012, z + .012, (.06, .06, .06), "flr")
            f.box("lamp", u - .11, u + .11, v1 - drop - .16, v1 - drop, z - .11, z + .11, warmth, "flrb")
        else:
            f.quad("lamp", [(u - .24, v1 - .02, z - .18), (u + .24, v1 - .02, z - .18), (u + .24, v1 - .02, z + .18), (u - .24, v1 - .02, z + .18)], warmth)


def _estate_agent(f, u0, u1, v0, v1, back, deep, rng):
    """Bright office with illuminated suspended property-card grids behind the glazing."""
    _shell(f, u0, u1, v0, v1, back, deep, (.76, .75, .72), (.34, .32, .30), (.86, .86, .84))
    _lights(f, u0, u1, v1, back, deep, (1.0, .97, .92))
    # Suspended cable racks of illuminated white property particulars right behind the glass.
    z = back - .22
    cols = max(2, int((u1 - u0) / .72))
    step = (u1 - u0 - .3) / cols
    for c in range(cols):
        cu = u0 + .15 + (c + .5) * step
        cw = min(.26, step * .38)
        f.box("metal", cu - cw - .01, cu - cw, v0 + .55, v1 - .25, z - .01, z + .01, (.4, .4, .42), "f")
        f.box("metal", cu + cw, cu + cw + .01, v0 + .55, v1 - .25, z - .01, z + .01, (.4, .4, .42), "f")
        for r in range(3):
            cv = v0 + .72 + r * .44
            if cv + .32 > v1 - .3:
                continue
            f.rect("lamp", cu - cw, cu + cw, cv, cv + .30, z + .01, (.17, .175, .18))
            # Coloured house-photo thumbnail at top and text lines below on each card.
            photo = rng.choice(((.06, .12, .07), (.16, .10, .07), (.07, .10, .18), (.20, .16, .10)))
            f.rect("inside", cu - cw + .025, cu + cw - .025, cv + .11, cv + .275, z + .014, photo)
            f.rect("inside", cu - cw + .035, cu + cw - .035, cv + .04, cv + .08, z + .014, (.22, .22, .22))
    # Office desks deeper inside.
    if u1 - u0 > 2.2:
        f.box("inside", u0 + .6, u1 - .6, v0, v0 + .74, deep + .6, deep + 1.2, (.68, .64, .58), "ft")
        for u in np.linspace(u0 + 1.1, u1 - 1.1, max(1, int((u1 - u0) / 2.2))):
            f.box("inside", u - .22, u + .22, v0 + .82, v0 + 1.12, deep + .85, deep + .89, (.08, .09, .10), "f")


def _clothes(f, u0, u1, v0, v1, back, deep, rng):
    """Boutique or charity clothes shop: window plinths with mannequins and hanging garment rails."""
    wall = rng.choice(((.72, .70, .66), (.64, .62, .58), (.76, .73, .68)))
    _shell(f, u0, u1, v0, v1, back, deep, wall, (.38, .31, .24), (.82, .81, .78))
    _lights(f, u0, u1, v1, back, deep, (1.0, .94, .82))
    # Window display riser with mannequin silhouettes.
    z = back - .48
    f.box("inside", u0 + .15, u1 - .15, v0, v0 + .42, z - .32, back - .08, (.68, .66, .62), "ft")
    n = max(1, int((u1 - u0) / 1.5))
    garments = ((.07, .08, .12), (.32, .08, .09), (.58, .54, .46), (.14, .22, .18), (.22, .18, .16), (.12, .16, .28))
    for i in range(n):
        cu = u0 + (u1 - u0) * (i + .5) / n
        col = rng.choice(garments)
        # Stand, torso/dress and head.
        f.box("metal", cu - .02, cu + .02, v0 + .42, v0 + 1.05, z - .02, z + .02, (.25, .25, .25), "f")
        f.box("inside", cu - .18, cu + .18, v0 + .95, v0 + 1.62, z - .10, z + .10, col, "flrt")
        f.box("inside", cu - .13, cu + .13, v0 + .58, v0 + .95, z - .09, z + .09, tuple(c * .85 for c in col), "flr")
        f.box("inside", cu - .075, cu + .075, v0 + 1.66, v0 + 1.84, z - .075, z + .075, (.76, .73, .69), "flrt")
    # Back wall hanging clothes rails.
    rail_z = deep + .35
    f.box("metal", u0 + .2, u1 - .2, v0 + 1.58, v0 + 1.62, rail_z - .02, rail_z + .02, (.35, .35, .36), "f")
    u = u0 + .28
    while u < u1 - .35:
        gw = rng.uniform(.14, .26)
        gh = rng.uniform(.72, 1.05)
        f.box("inside", u, u + gw, v0 + 1.56 - gh, v0 + 1.56, rail_z - .14, rail_z + .14, rng.choice(garments), "flr")
        u += gw + rng.uniform(.04, .12)


def _cafe_restaurant(f, u0, u1, v0, v1, back, deep, rng, bakery=False):
    """Cafe, bakery, pub or restaurant: warm pendant lamps, timber tables, menu board and counter."""
    wall = rng.choice(((.56, .48, .38), (.68, .62, .52), (.42, .38, .33), (.52, .30, .24)))
    _shell(f, u0, u1, v0, v1, back, deep, wall, (.26, .20, .15), (.66, .62, .56))
    _lights(f, u0, u1, v1, back, deep, (1.0, .86, .62), pendant=True)
    # Dark chalkboard menu on back wall.
    if u1 - u0 > 1.8:
        mw = min(2.4, (u1 - u0) * .55)
        mc = (u0 + u1) / 2
        f.box("inside", mc - mw / 2, mc + mw / 2, v0 + 1.45, min(v1 - .25, v0 + 2.35), deep, deep + .04, (.06, .065, .07), "f")
    # Service counter deeper in.
    counter_col = (.32, .22, .14) if not bakery else (.62, .58, .52)
    f.box("inside", u0 + .25, u1 - .25, v0, v0 + .95, deep + .55, deep + 1.15, counter_col, "ft")
    if bakery:
        # Illuminated pastry/bread display cabinet near the front window.
        z = back - .55
        f.box("inside", u0 + .25, u1 - .25, v0, v0 + .82, z - .45, z + .15, (.44, .34, .24), "ft")
        for u in np.linspace(u0 + .55, u1 - .55, max(2, int((u1 - u0) / .85))):
            f.box("inside", u - .18, u + .18, v0 + .82, v0 + .96, z - .32, z + .02, (.62, .42, .20), "ft")
    else:
        # Window-side cafe tables and chairs.
        n = max(1, int((u1 - u0) / 1.55))
        for i in range(n):
            cu = u0 + (u1 - u0) * (i + .5) / n
            z = back - .68
            f.box("inside", cu - .34, cu + .34, v0 + .72, v0 + .76, z - .30, z + .30, (.34, .24, .16), "ft")
            f.box("metal", cu - .04, cu + .04, v0, v0 + .72, z - .04, z + .04, (.10, .10, .11), "f")
            for side in (-1, 1):
                f.box("inside", cu + side * .38 - .14, cu + side * .38 + .14, v0 + .42, v0 + .86, z - .12, z + .12, (.22, .16, .12), "flr")


def _optician(f, u0, u1, v0, v1, back, deep, rng):
    """Bright white clinical showroom with backlit vertical eyewear display bays."""
    _shell(f, u0, u1, v0, v1, back, deep, (.84, .85, .84), (.54, .52, .48), (.90, .90, .89))
    _lights(f, u0, u1, v1, back, deep, (1.0, .98, .95))
    # Vertical illuminated display columns with slim horizontal frame shelves.
    n = max(2, int((u1 - u0) / 1.05))
    for i in range(n):
        cu = u0 + (u1 - u0) * (i + .5) / n
        z = deep + .22
        f.rect("lamp", cu - .28, cu + .28, v0 + .65, min(v1 - .3, v0 + 2.15), z, (.17, .18, .19))
        for row in np.arange(v0 + .82, min(v1 - .35, v0 + 2.05), .24):
            f.box("inside", cu - .26, cu + .26, row, row + .025, z, z + .06, (.14, .14, .16), "f")
    # Consultation table near centre.
    if u1 - u0 > 2.2:
        mc = (u0 + u1) / 2
        f.box("inside", mc - .55, mc + .55, v0 + .72, v0 + .76, back - 1.35, back - .85, (.76, .74, .70), "ft")
        f.box("metal", mc - .04, mc + .04, v0, v0 + .72, back - 1.12, back - 1.08, (.35, .35, .36), "f")


def _bank(f, u0, u1, v0, v1, back, deep, rng):
    """Dignified banking hall: pale plastered walls, dark timber counter and suspended poster."""
    _shell(f, u0, u1, v0, v1, back, deep, (.74, .72, .67), (.36, .35, .34), (.84, .83, .80))
    _lights(f, u0, u1, v1, back, deep, (1.0, .96, .88))
    f.box("inside", u0 + .2, u1 - .2, v0, v0 + 1.05, deep + .6, deep + 1.15, (.22, .16, .12), "ft")
    # One neat poster panel inside the window.
    mc = (u0 + u1) / 2
    f.box("inside", mc - .38, mc + .38, v0 + .85, min(v1 - .4, v0 + 1.95), back - .36, back - .32, (.78, .78, .76), "f")
    f.rect("inside", mc - .32, mc + .32, v0 + 1.35, min(v1 - .45, v0 + 1.88), back - .315, rng.choice(((.08, .22, .14), (.16, .08, .22), (.08, .16, .30))))


def _books(f, u0, u1, v0, v1, back, deep, rng):
    """Bookshop, stationery or gift shop: tall bookcases with varied spine bands and display table."""
    _shell(f, u0, u1, v0, v1, back, deep, (.62, .56, .48), (.30, .24, .18), (.76, .74, .70))
    _lights(f, u0, u1, v1, back, deep, (1.0, .92, .76))
    wood = (.24, .17, .12)
    # Tall wall bookcases with continuous colourful spine strips (far fewer tris than single boxes).
    bays = max(2, int((u1 - u0) / 1.1))
    bw = (u1 - u0 - .2) / bays
    spine_cols = ((.36, .12, .10), (.12, .20, .32), (.56, .48, .32), (.16, .26, .16), (.42, .36, .30), (.24, .18, .26), (.66, .62, .54))
    for i in range(bays + 1):
        u = u0 + .1 + i * bw
        f.box("inside", u - .025, u + .025, v0, min(v1 - .15, v0 + 2.3), deep, deep + .32, wood, "f")
    for shelf in np.arange(v0 + .35, min(v1 - .35, v0 + 2.15), .36):
        f.box("inside", u0 + .1, u1 - .1, shelf, shelf + .025, deep, deep + .32, wood, "ft")
        for i in range(bays):
            b0 = u0 + .14 + i * bw
            mid = b0 + bw * rng.uniform(.35, .65)
            f.box("inside", b0, mid - .02, shelf + .025, shelf + .26, deep + .04, deep + .26, rng.choice(spine_cols), "f")
            f.box("inside", mid, b0 + bw - .08, shelf + .025, shelf + .24, deep + .04, deep + .25, rng.choice(spine_cols), "f")
    # Low central book display table behind the glazing.
    if u1 - u0 > 2.0:
        z = back - .65
        f.box("inside", u0 + .45, u1 - .45, v0, v0 + .72, z - .38, z + .25, wood, "ft")
        for u in np.linspace(u0 + .75, u1 - .75, max(2, int((u1 - u0) / 1.0))):
            f.box("inside", u - .16, u + .16, v0 + .72, v0 + .92, z - .24, z + .10, rng.choice(spine_cols), "ft")


def _pharmacy_beauty(f, u0, u1, v0, v1, back, deep, rng, salon=False):
    """Chemist, pharmacy or beauty/hair salon."""
    wall = (.82, .84, .82) if not salon else (.78, .74, .70)
    _shell(f, u0, u1, v0, v1, back, deep, wall, (.58, .58, .56), (.88, .88, .86))
    _lights(f, u0, u1, v1, back, deep, (1.0, .97, .92))
    if salon:
        # Mirror stations along back wall and chairs.
        n = max(1, int((u1 - u0) / 1.4))
        for i in range(n):
            cu = u0 + (u1 - u0) * (i + .5) / n
            f.box("inside", cu - .36, cu + .36, v0 + .85, min(v1 - .3, v0 + 2.0), deep, deep + .05, (.56, .60, .64), "f")
            f.box("inside", cu - .22, cu + .22, v0 + .45, v0 + .95, back - 1.15, back - .75, (.14, .13, .14), "flrt")
    else:
        # Clean illuminated gondola rows + realistic framed promotional window posters.
        for shelf in np.arange(v0 + .45, min(v1 - .45, v0 + 2.05), .42):
            f.box("inside", u0 + .2, u1 - .2, shelf, shelf + .03, deep, deep + .32, (.78, .78, .76), "f")
            f.box("inside", u0 + .25, u1 - .25, shelf + .03, shelf + .26, deep + .04, deep + .26, rng.choice(((.66, .68, .70), (.60, .66, .62), (.66, .60, .64))), "f")
        n = max(1, int((u1 - u0) / 2.6))
        for i in range(n):
            cu = u0 + (u1 - u0) * (i + .5) / n
            f.rect("inside", cu - .34, cu + .34, v0 + .72, min(v1 - .32, v0 + 1.82), back - .25, (.72, .72, .70))
            accent = rng.choice(((.03, .08, .20), (.16, .03, .08), (.02, .12, .06)))
            f.rect("inside", cu - .30, cu + .30, v0 + 1.44, min(v1 - .38, v0 + 1.76), back - .245, accent)
            f.rect("inside", cu - .26, cu + .26, v0 + .86, v0 + 1.34, back - .245, (.52, .50, .48))


def _jewelry(f, u0, u1, v0, v1, back, deep, rng):
    """Dark velvet display vitrine with spotlighted plinths."""
    _shell(f, u0, u1, v0, v1, back, deep, (.14, .13, .16), (.16, .15, .16), (.48, .46, .44))
    _lights(f, u0, u1, v1, back, deep, (1.0, .95, .86))
    z = back - .42
    # Velvet-draped window bed and dark backdrop panel.
    f.box("inside", u0 + .1, u1 - .1, v0, v0 + .92, z - .32, back - .06, (.10, .10, .14), "ft")
    f.rect("inside", u0 + .15, u1 - .15, v0 + .92, min(v1 - .3, v0 + 1.85), z - .34, (.18, .17, .22))
    n = max(2, int((u1 - u0) / .85))
    for i in range(n):
        cu = u0 + (u1 - u0) * (i + .5) / n
        h = rng.uniform(.14, .28)
        f.box("inside", cu - .10, cu + .10, v0 + .92, v0 + .92 + h, z - .10, z + .10, (.78, .75, .70), "ft")


def _bookmaker(f, u0, u1, v0, v1, back, deep, rng):
    """Dark betting shop with promotional window posters and back wall screens."""
    _shell(f, u0, u1, v0, v1, back, deep, (.18, .20, .26), (.20, .20, .22), (.64, .64, .66))
    _lights(f, u0, u1, v1, back, deep, (.95, .97, 1.0))
    n = max(1, int((u1 - u0) / 1.5))
    for i in range(n):
        cu = u0 + (u1 - u0) * (i + .5) / n
        f.rect("inside", cu - .38, cu + .38, v0 + .68, min(v1 - .32, v0 + 1.82), back - .18, (.68, .68, .66))
        accent = rng.choice(((.02, .06, .20), (.18, .03, .02), (.02, .11, .05)))
        f.rect("inside", cu - .33, cu + .33, v0 + 1.38, min(v1 - .38, v0 + 1.76), back - .175, accent)
        f.rect("inside", cu - .28, cu + .28, v0 + .82, v0 + 1.28, back - .175, (.18, .20, .26))
        f.rect("lamp", cu - .32, cu + .32, v0 + 1.35, min(v1 - .3, v0 + 1.85), deep + .06, (.18, .22, .26))


def _fresh_food(f, u0, u1, v0, v1, back, deep, rng, kind):
    """Butcher, greengrocer or florist."""
    _shell(f, u0, u1, v0, v1, back, deep, (.80, .80, .78), (.42, .40, .38), (.84, .84, .82))
    _lights(f, u0, u1, v1, back, deep, (1.0, .95, .86))
    z = back - .55
    if kind == "butcher":
        f.box("inside", u0 + .15, u1 - .15, v0, v0 + .88, z - .45, z + .15, (.78, .76, .74), "ft")
        for u in np.linspace(u0 + .45, u1 - .45, max(2, int((u1 - u0) / .85))):
            f.box("inside", u - .18, u + .18, v0 + .88, v0 + .96, z - .32, z + .05, (.52, .16, .14), "ft")
    else:
        palette = ((.22, .42, .14), (.62, .22, .14), (.68, .54, .14), (.54, .16, .34), (.46, .28, .54)) if kind == "florist" else ((.20, .38, .12), (.64, .32, .08), (.58, .14, .12), (.66, .56, .14))
        f.box("inside", u0 + .15, u1 - .15, v0, v0 + .72, z - .45, z + .18, (.34, .25, .16), "ft")
        n = max(2, int((u1 - u0) / .75))
        for i in range(n):
            cu = u0 + (u1 - u0) * (i + .5) / n
            f.box("inside", cu - .22, cu + .22, v0 + .72, v0 + .98, z - .32, z + .08, rng.choice(palette), "ft")


def _gallery_curtain(f, u0, u1, v0, v1, back, deep, rng, drapes=False):
    """Art gallery, interior design or curtain shop."""
    _shell(f, u0, u1, v0, v1, back, deep, (.78, .76, .72), (.36, .30, .24), (.84, .84, .82))
    _lights(f, u0, u1, v1, back, deep, (1.0, .94, .82))
    n = max(2, int((u1 - u0) / 1.4))
    for i in range(n):
        cu = u0 + (u1 - u0) * (i + .5) / n
        if drapes:
            col = rng.choice(((.56, .52, .46), (.26, .34, .32), (.46, .24, .24), (.32, .36, .46)))
            f.box("inside", cu - .28, cu + .28, v0 + .25, min(v1 - .2, v0 + 2.25), back - .55, back - .42, col, "flr")
        else:
            f.box("inside", cu - .36, cu + .36, v0 + 1.0, min(v1 - .3, v0 + 1.85), deep, deep + .04, (.18, .14, .10), "f")
            f.rect("inside", cu - .30, cu + .30, v0 + 1.06, min(v1 - .36, v0 + 1.79), deep + .045, rng.choice(((.32, .42, .48), (.54, .46, .30), (.36, .44, .28), (.56, .34, .26))))


def _vacant(f, u0, u1, v0, v1, back, deep, rng):
    """Empty unit with bare floor and pale walls."""
    _shell(f, u0, u1, v0, v1, back, deep, (.68, .67, .64), (.38, .37, .35), (.74, .74, .72))


def _general_retail(f, u0, u1, v0, v1, back, deep, rng):
    """A general shop: bays of shelving with gaps between them, islands on the floor, and goods, plinths and posters in the window."""
    wall = rng.choice(((.66, .63, .58), (.72, .70, .65), (.60, .58, .54)))
    _shell(f, u0, u1, v0, v1, back, deep, wall, (.32, .27, .22), (.78, .77, .74))
    _lights(f, u0, u1, v1, back, deep, (1.0, .93, .80))
    goods = ((.56, .50, .40), (.34, .12, .09), (.10, .19, .28), (.44, .36, .18), (.14, .24, .16), (.62, .60, .56), (.30, .20, .28), (.09, .09, .10))
    span = u1 - u0
    bays = max(1, round(span / 2.1))
    for i in range(bays):
        a, b = u0 + span * i / bays + .12, u0 + span * (i + 1) / bays - .12
        kind = rng.random()
        if kind < .62:
            f.box("inside", a, b, v0, v0 + 2.05, deep, deep + .08, (.30, .24, .18), "f")
            for shelf in (.45, .92, 1.39):
                f.box("inside", a, b, v0 + shelf, v0 + shelf + .03, deep + .08, deep + .36, (.42, .35, .27), "ft")
                u = a + .04
                while u < b - .2:
                    wide = min(rng.uniform(.18, .55), b - .04 - u)
                    f.rect("inside", u, u + wide, v0 + shelf + .03, v0 + shelf + rng.uniform(.18, .38), deep + .30, rng.choice(goods))
                    u += wide + rng.choice((.02, .02, .16))
        elif kind < .82:
            # A picture, or a doorway to the back of the shop.
            tall = rng.choice((.75, 2.0))
            foot = v0 + (1.0 if tall < 1 else 0)
            f.box("inside", (a + b) / 2 - .45, (a + b) / 2 + .45, foot, foot + tall, deep, deep + .04, (.10, .08, .07) if tall > 1 else rng.choice(goods), "f")
        if span > 5 and rng.random() < .55:
            # An island halfway back breaks up the view across a long shop.
            c, z = (a + b) / 2, back - rng.uniform(1.25, 1.7)
            tall = rng.uniform(.85, 1.45)
            f.box("inside", c - .5, c + .5, v0, v0 + tall, z - .3, z + .2, (.38, .31, .24), "flrt")
            for v in np.arange(v0 + .12, v0 + tall - .3, .40):
                f.rect("inside", c - .44, c + .44, v, v + .30, z + .21, rng.choice(goods))
        # The window: something different in each pane.
        c, z, show = (a + b) / 2 + rng.uniform(-.2, .2), back - .42, rng.random()
        if show < .55:
            tall = rng.uniform(.45, .85)
            f.box("inside", c - .42, c + .42, v0, v0 + tall, z - .25, z + .2, (.62, .59, .53), "flrt")
            for k in range(rng.randint(2, 3)):
                at, wide, high = c - .28 + .28 * k, rng.uniform(.08, .13), rng.uniform(.14, .42)
                f.box("inside", at - wide, at + wide, v0 + tall, v0 + tall + high, z - .1, z + .1, rng.choice(goods), "flrt")
        elif show < .80:
            f.rect("inside", c - .36, c + .36, v0 + .85, v0 + 1.85, back - .10, (.70, .69, .66))
            f.rect("inside", c - .32, c + .32, v0 + 1.2, v0 + 1.81, back - .095, rng.choice(goods))
            f.rect("inside", c - .24, c + .24, v0 + .97, v0 + 1.07, back - .095, (.12, .12, .13))


def room(f, u0, u1, v0, v1, back, rng, trade="", tone=(.50, .46, .40)):
    """A convincing lit shop interior chosen by OSM trade tag."""
    deep = back - rng.uniform(2.6, 3.6)
    if trade in ("estate_agent", "financial_advisor", "lawyer", "coworking"):
        _estate_agent(f, u0, u1, v0, v1, back, deep, rng)
    elif trade in ("clothes", "charity"):
        _clothes(f, u0, u1, v0, v1, back, deep, rng)
    elif trade in ("cafe", "restaurant", "pub", "fast_food"):
        _cafe_restaurant(f, u0, u1, v0, v1, back, deep, rng, bakery=False)
    elif trade == "bakery":
        _cafe_restaurant(f, u0, u1, v0, v1, back, deep, rng, bakery=True)
    elif trade == "optician":
        _optician(f, u0, u1, v0, v1, back, deep, rng)
    elif trade == "bank":
        _bank(f, u0, u1, v0, v1, back, deep, rng)
    elif trade in ("books", "stationery", "gift", "games", "post_office"):
        _books(f, u0, u1, v0, v1, back, deep, rng)
    elif trade in ("pharmacy", "chemist"):
        _pharmacy_beauty(f, u0, u1, v0, v1, back, deep, rng, salon=False)
    elif trade in ("beauty", "hairdresser"):
        _pharmacy_beauty(f, u0, u1, v0, v1, back, deep, rng, salon=True)
    elif trade == "jewelry":
        _jewelry(f, u0, u1, v0, v1, back, deep, rng)
    elif trade == "bookmaker":
        _bookmaker(f, u0, u1, v0, v1, back, deep, rng)
    elif trade in ("butcher", "greengrocer", "florist"):
        _fresh_food(f, u0, u1, v0, v1, back, deep, rng, trade)
    elif trade in ("curtain", "interior_decoration"):
        _gallery_curtain(f, u0, u1, v0, v1, back, deep, rng, drapes=True)
    elif trade in ("art", "artwork", "gallery", "museum"):
        _gallery_curtain(f, u0, u1, v0, v1, back, deep, rng, drapes=False)
    elif trade == "vacant":
        _vacant(f, u0, u1, v0, v1, back, deep, rng)
    else:
        _general_retail(f, u0, u1, v0, v1, back, deep, rng)
