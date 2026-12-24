"""How each building on the route looks. Known ones are set from photos by OpenStreetMap id; the rest get plausible Godalming fronts."""
import random

from facade import BLACK, CREAM, WHITE, Style

NAVY, GREEN, WINE, SAGE, GREY = (.02, .035, .09), (.015, .06, .04), (.14, .012, .02), (.28, .34, .27), (.11, .12, .13)
SHOP_PAINTS = [(BLACK, BLACK, WHITE), (NAVY, NAVY, WHITE), (GREEN, GREEN, (.85, .72, .42)), (WHITE, WHITE, BLACK), (CREAM, CREAM, (.10, .05, .03)), (WINE, WINE, CREAM),
               (GREY, GREY, WHITE), (SAGE, SAGE, WHITE), (WHITE, NAVY, WHITE), (WHITE, GREEN, WHITE), (BLACK, GREY, WHITE), ((.03, .12, .16), (.03, .12, .16), WHITE)]
BRANDS = {  # paint, fascia, text
    "Boots": (WHITE, (.01, .03, .20), WHITE), "WHSmith": (GREY, (.005, .06, .28), WHITE), "Costa": (BLACK, (.17, .008, .03), WHITE), "Waterstones": (BLACK, BLACK, WHITE),
    "Oxfam": (GREEN, (.02, .22, .08), WHITE), "British Heart Foundation": (WHITE, (.45, .01, .02), WHITE), "Superdrug": (GREY, (.45, .02, .16), WHITE), "NatWest": (GREY, (.10, .015, .16), WHITE),
    "Lloyds Bank": (BLACK, (.01, .06, .035), WHITE), "Robert Dyas": (WHITE, (.01, .09, .05), WHITE), "Specsavers": (WHITE, (.01, .13, .05), WHITE), "Vision Express": (WHITE, (.02, .04, .22), WHITE),
    "Caffè Nero": (BLACK, (.01, .012, .03), WHITE), "PizzaExpress": (BLACK, BLACK, WHITE), "The Works": (GREY, (.02, .11, .30), WHITE), "Card Factory": (WHITE, (.02, .05, .30), WHITE),
    "Betfred": (GREY, (.02, .04, .25), WHITE), "Coral": (GREY, (.01, .10, .28), WHITE), "GAIL's": (WHITE, (.30, .015, .015), WHITE), "Fat Face": (GREY, GREY, WHITE), "Timpson": (GREY, (.30, .01, .01), WHITE),
    "Barnardo's": (WHITE, (.10, .28, .02), WHITE), "Cancer Research UK": (WHITE, (.02, .03, .20), WHITE), "Godalming Post Office": (GREY, (.42, .01, .01), WHITE), "Hamptons International": (GREY, GREY, WHITE),
}
OLD, DARK, RED = (1, 1, 1), (.95, .9, .88), (1.05, .95, .9)

KNOWN = {
    403694936: dict(wall="brick_dark", floors=2, bays=3, lintel="keystone", size=(1.05, 1.7), top="parapet", shop=None, string=True, chimneys=1),
    403735918: dict(wall="brick_old", floors=1, bays=3, window="leaded", size=(1.9, 1.35), lintel="none", dormers=3, string=True),
    403735919: dict(wall="brick_old", floors=1, bays=2, window="leaded", size=(1.9, 1.35), lintel="none", dormers=2, string=True),
    403735923: dict(wall="brick_old", floors=1, bays=2, window="leaded", size=(2.2, 1.3), lintel="none", top="dutch", gables=2, string=True),
    403735969: dict(wall="brick_red", floors=1, bays=3, lintel="arch", roof="slate", chimneys=2),
    403735968: dict(wall="brick_red", floors=1, bays=3, lintel="arch", roof="slate", chimneys=2),
    403735970: dict(wall="brick_red", floors=1, bays=2, lintel="arch", roof="slate"),
    598645780: dict(wall="stone", floors=1, bays=2, window="casement", size=(1.3, 1.0), lintel="none", timber=False, roof="tiles", tint=(1.1, .95, .75)),
    403694864: dict(wall="brick_old", floors=1, bays=4, lintel="keystone", shop=None),
    402531507: dict(wall="brick_red", floors=2, bays=4, lintel="keystone", roof="slate"),
    295058588: dict(wall="render", tint=(.93, .90, .82), floors=2, bays=4, timber=True, window="leaded", lintel="none", top="gable", gables=2, size=(1.5, 1.2)),
    403735956: dict(wall="render", tint=(.95, .94, .90), floors=1, bays=4, lintel="none", timber=True, window="casement", size=(1.4, 1.1), top="gable", gables=3),
}


def paints(name, rng):
    for brand, (paint, fascia, text) in BRANDS.items():
        if name.startswith(brand):
            return dict(paint=paint, fascia=fascia, text=text)
    paint, fascia, text = rng.choice(SHOP_PAINTS)
    return dict(paint=paint, fascia=fascia, text=text)


def choose(front):
    """A Style for one street front."""
    tags, rng = front["tags"], random.Random(front["id"])
    eaves, width = front["eaves"], front["width"]
    name = tags.get("name", "")
    trades = any(k in tags for k in ("shop", "amenity", "office", "disused:shop")) or "High Street" in tags.get("addr:street", "") or rng.random() < .6
    s = Style(wall=rng.choices(("brick_old", "brick_red", "brick_dark", "render"), (.36, .24, .16, .24))[0])
    s.floors = max(1, round((eaves - 3.4) / 2.75))
    if s.wall == "render":
        s.tint = rng.choice([(.95, .94, .90), (.93, .88, .76), (.90, .86, .80), (.84, .86, .84), (.94, .85, .74)])
        s.lintel = "none"
        s.timber = rng.random() < .16
        s.window = "casement" if s.timber else "sash"
    else:
        k = rng.uniform(.88, 1.1)
        s.tint = (k, k * rng.uniform(.93, 1.02), k * rng.uniform(.88, 1.02))
        s.lintel = rng.choices(("arch", "keystone", "stone"), (.6, .25, .15))[0]
    s.roof = rng.choices(("tiles", "slate"), (.7, .3))[0]
    s.string = rng.random() < .35
    s.top = "parapet" if front["ridge"] - eaves < 1.4 else ("gable" if s.timber and rng.random() < .6 else "eaves")
    s.gables = max(1, round(width / 5.5))
    s.dormers = round(width / 4.5) if s.top == "eaves" and front["ridge"] - eaves > 3.0 and rng.random() < .55 else 0
    s.chimneys = rng.choice((0, 1, 1, 2)) if width > 5 else rng.choice((0, 1))
    s.size = (rng.uniform(.92, 1.15), rng.uniform(1.4, 1.75))
    s.shop = dict(paints(name, rng), sill=rng.choice((.35, .5, .65)), pane=rng.choice((1.1, 1.5, 2.0)), transom=rng.random() < .6) if trades else None
    for key, value in KNOWN.get(front["id"], {}).items():
        setattr(s, key, value)
    if s.top in ("gable", "dutch"):
        s.dormers = 0
    if s.top != "eaves" and s.dormers:
        raise ValueError("dormers need an eaves roof")
    return s
