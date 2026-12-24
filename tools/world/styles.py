"""How each building on the route looks. Known ones are set from photos by OpenStreetMap id; the rest get plausible Godalming fronts."""
import random

from facade import BLACK, CREAM, GOLD, WHITE, Style

# Colours are linear RGB (three.js multiplies textures/materials linearly).
NAVY, GREEN, WINE, SAGE, GREY = (.012, .022, .07), (.008, .038, .022), (.14, .010, .016), (.22, .28, .21), (.08, .085, .09)
ROYAL_BLUE, RACING_GREEN, CHARCOAL = (.008, .038, .24), (.006, .036, .016), (.028, .030, .034)
DARK_TEXT, DEEP_RED = (.012, .014, .018), (.28, .008, .012)
SLATE_BLUE, PLUM, OCHRE = (.035, .065, .11), (.12, .022, .048), (.36, .22, .06)
SHOP_PAINTS = [
    (BLACK, BLACK, WHITE),
    (NAVY, NAVY, WHITE),
    (RACING_GREEN, RACING_GREEN, (.85, .72, .42)),
    (WHITE, WHITE, DARK_TEXT),
    (CREAM, CREAM, (.04, .02, .015)),
    (WINE, WINE, CREAM),
    (GREY, GREY, WHITE),
    (SAGE, SAGE, WHITE),
    (WHITE, NAVY, WHITE),
    (WHITE, RACING_GREEN, WHITE),
    (CHARCOAL, CREAM, DARK_TEXT),
    (SLATE_BLUE, SLATE_BLUE, CREAM),
    (PLUM, PLUM, CREAM),
    ((.02, .08, .12), (.02, .08, .12), WHITE),
]
BRANDS = {  # paint, fascia, text
    "Boots": (CHARCOAL, WHITE, (.008, .022, .14)), "WHSmith": (WHITE, (.005, .04, .22), WHITE), "Costa": (BLACK, (.16, .006, .02), WHITE), "Waterstones": (BLACK, BLACK, WHITE),
    "Oxfam": (WHITE, (.82, .82, .78), (.008, .14, .035)), "British Heart Foundation": (DEEP_RED, DEEP_RED, WHITE), "Superdrug": (WHITE, (.68, .68, .70), (.30, .01, .10)),
    "NatWest": (BLACK, (.08, .012, .12), WHITE), "Lloyds Bank": (BLACK, RACING_GREEN, WHITE), "Robert Dyas": (RACING_GREEN, RACING_GREEN, (.88, .36, .05)),
    "Specsavers": (WHITE, (.008, .10, .035), WHITE), "Vision Express": (WHITE, (.012, .03, .18), WHITE), "Caffè Nero": (BLACK, (.01, .012, .03), WHITE),
    "PizzaExpress": (BLACK, BLACK, WHITE), "The Works": (GREY, (.012, .08, .24), WHITE), "Card Factory": (WHITE, (.012, .035, .24), WHITE),
    "Betfred": (GREY, (.012, .03, .20), WHITE), "Coral": (ROYAL_BLUE, ROYAL_BLUE, WHITE), "GAIL's": (WHITE, (.26, .012, .012), WHITE), "Fat Face": (CHARCOAL, CHARCOAL, WHITE),
    "Timpson": (RACING_GREEN, CREAM, DARK_TEXT), "Barnardo's": (WHITE, (.06, .20, .015), WHITE), "Cancer Research UK": (ROYAL_BLUE, ROYAL_BLUE, WHITE),
    "Godalming Post Office": (GREY, (.34, .008, .008), WHITE), "Hamptons International": (GREY, GREY, WHITE), "Boots Opticians": (WHITE, WHITE, (.008, .028, .16)),
    "Mann Countrywide": (WHITE, (.012, .028, .15), WHITE), "Masella Coupe": (WHITE, BLACK, WHITE), "Chandlers": (CREAM, CREAM, (.02, .04, .08)),
    "Seymours Estate Agents": (WHITE, NAVY, WHITE), "Esquires": (CHARCOAL, CHARCOAL, CREAM),
}

KINGS_BRICK = dict(wall="brick_red", tint=(.90, .68, .58), diaper=True, floors=2, window="sash", lintel="keystone", top="parapet", string=True, sign_edge=9)
ARTISAN_1663 = dict(wall="brick_old", tint=(1.04, .82, .70), floors=2, bays=2, window="leaded", size=(1.95, 1.30), lintel="none",
                    top="parapet", roof="tiles", string=True, cornice="dentil", panels="oval", hopper=True, chimneys=1)

# Buildings matched to reference photos, keyed by OpenStreetMap id.
KNOWN = {
    # --- Bridge Road / Bridge Street landmarks ---
    373757622: dict(wall="brick_old", tint=(.94, .84, .78), floors=2, window="casement", size=(1.50, 1.30), lintel="stone",
                    top="parapet", roof="slate", string=True, shop=None, sign_edge=14, chimneys=0),
    403703559: dict(wall="brick_red", tint=(.96, .80, .70), floors=1, window="sash", size=(1.02, 1.45), lintel="arch",
                    top="eaves", roof="tiles", sign_edge=1, chimneys=1),
    403703556: dict(wall="stone", tint=(.96, .88, .72), floors=2, window="sash", size=(1.02, 1.44), lintel="arch",
                    top="eaves", roof="slate", quoins="brick", shop=None, chimneys=1),
    403701191: dict(wall="brick_red", tint=(.98, .76, .66), floors=3, bays=4, window="sash", size=(.98, 1.38), lintel="stone",
                    top="eaves", roof="tiles", quoins="stone", sign_edge=5, chimneys=0,
                    shop=dict(paint=CREAM, fascia=CREAM, text=(.06, .20, .015), sill=.44, pane=1.5, arched=True, door=.5)),
    1017162071: dict(wall="brick_red", tint=(.98, .76, .66), floors=3, bays=4, window="sash", size=(.98, 1.38), lintel="stone",
                     top="eaves", roof="tiles", quoins="stone", sign_edge=3, chimneys=0,
                     shop=dict(paint=CREAM, fascia=CREAM, text=(.06, .20, .015), sill=.44, pane=1.5, arched=True, door=.5)),
    403701190: dict(wall="brick_red", tint=(.96, .78, .68), floors=2, bays=4, window="sash", size=(1.00, 1.42), lintel="stone",
                    top="eaves", roof="tiles", quoins="stone", chimneys=1,
                    shop=dict(paint=CREAM, fascia=CREAM, text=DARK_TEXT, sill=.44, pane=1.5, arched=True, door=.5)),
    403701187: dict(wall="brick_red", tint=(.96, .74, .64), floors=2, bays=3, window="sash", size=(1.00, 1.44), lintel="arch",
                    top="parapet", cornice="dentil", roof="tiles", sign_edge=5, chimneys=2,
                    shop=dict(paint=CREAM, stall_colour=CREAM, fascia=BLACK, text=GOLD, sill=.58, pane=1.2, door=.5, trade="pub")),
    403701178: dict(wall="render", tint=(.96, .95, .93), floors=1, bays=2, window="casement", size=(1.40, 1.30), lintel="none",
                    top="eaves", roof="tiles", sign_edge=9, chimneys=1,
                    shop=dict(paint=BLACK, fascia=BLACK, text=WHITE, sill=.44, pane=1.5, door=.5, trade="cafe")),
    403735986: dict(wall="brick_red", tint=(.96, .78, .68), floors=2, bays=2, window="bow", size=(1.55, 1.42), lintel="arch",
                    top="gable", gables=1, roof="tiles", chimneys=1,
                    arch=dict(pos=.12, width=1.8, height=3.0, round=False), shop_span=(.28, .99),
                    shop=dict(paint=BLACK, fascia=ROYAL_BLUE, text=WHITE, sill=.42, pane=1.5, door=.5)),
    403701170: dict(wall="brick_red", tint=(.96, .78, .68), floors=2, bays=2, window="bow", size=(1.55, 1.42), lintel="arch",
                    top="gable", gables=1, roof="tiles", chimneys=1,
                    shop=dict(paint=CHARCOAL, fascia=(.34, .008, .008), text=WHITE, sill=.44, pane=1.6, door=.75)),
    403701176: dict(wall="brick_red", tint=(.96, .78, .68), floors=1, bays=3, window="sash", size=(.96, 1.40), lintel="arch",
                    top="eaves", roof="tiles", dormers=1, chimneys=1,
                    shop=dict(paint=WHITE, fascia=CREAM, text=SLATE_BLUE, sill=.44, pane=1.2, arched=True, splayed=True, double=True, door=.5)),
    998130458: dict(wall="brick_red", tint=(.96, .78, .68), floors=2, bays=2, window="sash", size=(.98, 1.42), lintel="arch",
                    top="eaves", roof="tiles", chimneys=1,
                    shop=dict(paint=RACING_GREEN, fascia=RACING_GREEN, text=CREAM, sill=.44, pane=1.3, door=.5, trade="greengrocer"),
                    awning=dict(kind="canvas", colour=RACING_GREEN, reach=.85)),
    403703565: dict(wall="render", tint=(.96, .95, .92), floors=2, bays=2, window="sash", size=(.98, 1.40), lintel="none",
                    top="gable", gables=1, roof="tiles", chimneys=0,
                    shop=dict(paint=CHARCOAL, fascia=CHARCOAL, text=WHITE, sill=.44, pane=1.3, door=.5, trade="clothes")),
    403703564: dict(wall="brick_old", tint=(.94, .80, .72), floors=2, bays=2, window="sash", size=(.98, 1.40), lintel="arch",
                    top="gable", gables=1, roof="tiles", chimneys=1,
                    shop=dict(paint=RACING_GREEN, fascia=CREAM, text=RACING_GREEN, sill=.44, pane=1.3, door=.5, trade="florist")),
    403703563: dict(wall="brick_red", tint=(.95, .78, .68), floors=2, bays=2, window="sash", size=(.98, 1.42), lintel="arch",
                    top="gable", gables=1, roof="tiles", chimneys=1,
                    shop=dict(paint=CHARCOAL, fascia=WHITE, text=DARK_TEXT, sill=.44, pane=1.3, door=.5, trade="gallery")),
    403703566: dict(wall="brick_red", tint=(.94, .76, .66), floors=1, bays=2, window="sash", size=(1.00, 1.44), lintel="arch",
                    top="gable", gables=1, roof="tiles", chimneys=1,
                    shop=dict(paint=BLACK, fascia=BLACK, text=WHITE, sill=.44, pane=1.4, door=.22, trade="art")),
    403703567: dict(wall="brick_red", tint=(1.04, .74, .58), floors=1, bays=3, window="bow", size=(1.45, 1.58), lintel="stone",
                    top="eaves", cornice="dentil", roof="slate", dormers=1, string=True, shop=None, chimneys=1),
    403701168: dict(wall="brick_red", tint=(.96, .78, .68), floors=2, bays=5, window="sash", size=(1.02, 1.46), lintel="arch",
                    top="eaves", cornice="dentil", roof="tiles", sign_edge=1, chimneys=1,
                    shop=dict(paint=WHITE, fascia=(.012, .08, .24), text=WHITE, sill=.38, pane=1.8, double=True, door=.5, trade="books")),
    1037396159: dict(wall="brick_red", tint=(.96, .78, .68), floors=2, bays=5, window="sash", size=(1.02, 1.46), lintel="arch",
                     top="eaves", cornice="dentil", roof="tiles", sign_edge=2, chimneys=1,
                     shop=dict(paint=WHITE, fascia=(.012, .08, .24), text=WHITE, sill=.38, pane=1.8, double=True, door=.5, trade="books")),

    # --- Group 1: Kings Arms and eastern High Street (s = 215-345 m) ---
    403735987: dict(wall="brick_red", tint=(.94, .82, .76), floors=2, bays=3, window="sash", size=(1.05, 1.48), lintel="stone", top="eaves", roof="tiles",
                    shop=dict(paint=ROYAL_BLUE, fascia=ROYAL_BLUE, text=WHITE, sill=.48, pane=2.0, arched=True, door=.5, transom=False),
                    hanging_sign=dict(pos=.06, v=3.7, size=(.48, .56), colour=ROYAL_BLUE, trim=WHITE, text="CORAL", font=2), chimneys=1),
    403694936: dict(**KINGS_BRICK, bays=4, size=(1.05, 1.52), shop=None, chimneys=1),
    403703568: dict(wall="render", tint=(.96, .95, .93), floors=1, bays=2, window="sash", size=(.98, 1.32), lintel="none",
                    top="eaves", roof="tiles", chimneys=1,
                    shop=dict(paint=BLACK, fascia=(.72, .74, .76), text=DARK_TEXT, sill=.48, pane=1.5, door=.18, trade="beauty")),
    403703569: dict(wall="render", tint=(.95, .94, .90), floors=1, bays=2, window="leaded", size=(1.85, 1.25), lintel="none", timber=True,
                    top="gable", gables=2, roof="tiles", chimneys=1,
                    shop=dict(paint=CHARCOAL, stall_colour=(.34, .14, .10), fascia=(.14, .018, .045), text=WHITE, sill=.62, pane=.90, door=.5)),
    403703576: dict(wall="brick_red", tint=(.98, .76, .66), floors=1, bays=2, window="sash", size=(.96, 1.42), lintel="arch", top="eaves", cornice="dentil", roof="tiles",
                    shop=dict(paint=(.22, .24, .26), fascia=(.22, .24, .26), text=WHITE, sill=.46, pane=1.3, splayed=True, door=.5), chimneys=0),
    403703575: dict(wall="brick_old", tint=(.96, .86, .80), floors=1, bays=2, window="sash", size=(.96, 1.44), lintel="arch", top="eaves", roof="tiles", cornice="dentil", hopper=True,
                    shop=dict(paint=WHITE, fascia=(.82, .82, .78), text=(.008, .14, .035), sill=.46, pane=1.4, door=.5),
                    hanging_sign=dict(pos=.42, v=5.4, size=(.44, .54), colour=WHITE, trim=(.01, .16, .04), text="Oxfam", font=2), chimneys=0),
    403703574: dict(wall="render", tint=(.93, .91, .84), floors=1, bays=2, window="casement", size=(1.55, 1.15), lintel="none", top="parapet", roof="tiles",
                    shop=dict(paint=(.03, .08, .09), fascia=(.04, .11, .12), text=WHITE, sill=.42, pane=1.8, door=.75), chimneys=0),
    403703573: dict(wall="brick_red", tint=(.94, .82, .76), floors=2, bays=2, window="sash", size=(1.05, 1.50), lintel="arch", top="parapet", roof="tiles", chimneys=1,
                    shop=dict(paint=RACING_GREEN, fascia=CREAM, text=RACING_GREEN, sill=.48, pane=1.5, door=.2),
                    hanging_sign=dict(pos=.35, v=4.7, size=(.50, .75), colour=(.16, .11, .07), trim=GOLD, text="Samaritans", font=1)),
    598645780: dict(wall="render", tint=(.95, .95, .92), floors=1, bays=1, window="leaded", size=(1.75, 1.22), lintel="none", top="gable", gables=1, roof="tiles", chimneys=0,
                    shop=dict(paint=CREAM, fascia=CREAM, text=(.02, .04, .08), sill=.44, pane=1.1, door=.5, transom=True)),
    598649097: dict(wall="render", tint=(.95, .95, .92), floors=1, bays=2, window="sash", size=(1.05, 1.45), lintel="none", top="eaves", roof="tiles", chimneys=1,
                    shop=dict(paint=BLACK, fascia=WHITE, text=DARK_TEXT, sill=.42, pane=1.3, splayed=True, door=.18)),
    381832528: dict(wall="brick_red", tint=(1.00, .86, .78), floors=1, bays=4, window="casement", size=(1.5, 1.25), lintel="none", top="parapet", roof="tiles", sign_edge=15, chimneys=0),
    381832530: dict(wall="brick_red", tint=(.92, .78, .72), floors=1, bays=5, window="casement", size=(1.5, 1.18), lintel="none", top="parapet", roof="slate", chimneys=0,
                    shop=dict(paint=CHARCOAL, fascia=(.76, .74, .70), text=DARK_TEXT, sill=.35, pane=2.0, double=True, door=.5, transom=False)),
    403735985: dict(wall="render", tint=(.95, .95, .92), floors=1, bays=2, window="sash", size=(1.15, 1.38), lintel="none", top="eaves", roof="tiles", chimneys=0,
                    shop=dict(paint=WHITE, stall_colour=ROYAL_BLUE, fascia=WHITE, text=ROYAL_BLUE, sill=.48, pane=1.8, double=True, door=.5)),
    403701172: dict(wall="render", tint=(.96, .95, .92), floors=1, bays=2, window="sash", size=(.92, 1.35), lintel="none", top="eaves", roof="tiles", chimneys=1,
                    shop=dict(paint=WHITE, fascia=BLACK, text=WHITE, sill=.44, pane=1.2, splayed=True, door=.18),
                    hanging_sign=dict(pos=.62, v=4.4, size=(.55, .55), colour=CHARCOAL, trim=WHITE, text="M", font=5, text_scale=1.35)),
    403735976: dict(wall="brick_red", tint=(.95, .78, .70), floors=1, bays=2, window="sash", size=(.92, 1.52), lintel="arch", top="dutch", gables=1, quoins="brick", roof="tiles", chimneys=1,
                    shop=dict(paint=CHARCOAL, fascia=CHARCOAL, text=CREAM, sill=.48, pane=1.4, door=.18)),
    403735977: dict(wall="brick_red", tint=(.94, .82, .76), floors=1, bays=5, window="casement", size=(1.10, 1.55), trim=RACING_GREEN, lintel="shaped",
                    top="gable", gables=3, gable_timber=True, gable_window="wide", roof="tiles", chimneys=0,
                    band=dict(wall="render", tint=(.95, .94, .90), v0=3.45, v1=5.45),
                    shop=dict(paint=WHITE, fascia=RACING_GREEN, text=(.88, .36, .05), sill=.40, pane=1.8, double=True, door=.48),
                    hanging_sign=dict(pos=.34, v=5.6, size=(.75, .62), colour=RACING_GREEN, trim=(.88, .36, .05), text="Robert\nDyas", font=1, scroll=True)),
    403735978: dict(wall="brick_old", tint=(.95, .84, .78), floors=1, bays=2, window="sash", size=(1.05, 1.50), lintel="arch", top="eaves", roof="slate", cornice="dentil", chimneys=1,
                    shop=dict(paint=ROYAL_BLUE, fascia=ROYAL_BLUE, text=WHITE, sill=.46, pane=1.8, door=.36)),
    403735979: dict(wall="brick_dark", tint=(.96, .86, .82), floors=1, bays=3, window="sash", size=(.96, 1.48), lintel="arch", top="eaves", roof="slate", cornice="brackets", chimneys=1,
                    shop=dict(paint=CHARCOAL, fascia=CHARCOAL, text=CREAM, sill=.48, pane=1.3, door=.82),
                    hanging_sign=dict(pos=.18, v=4.5, size=(.48, .58), colour=CHARCOAL, trim=CREAM, text="BURNS &\nWEBBER", icon="house", font=5)),
    403735975: dict(wall="brick_dark", tint=(.96, .86, .82), floors=1, bays=1, window="sash", size=(.95, 1.48), lintel="arch", top="eaves", roof="slate", cornice="brackets", chimneys=1,
                    shop=dict(paint=WHITE, fascia=WHITE, text=SLATE_BLUE, sill=.46, pane=.75, door=.2)),
    403735974: dict(wall="brick_dark", tint=(.96, .86, .82), floors=1, bays=1, window="sash", size=(.95, 1.48), lintel="arch", top="eaves", roof="slate", cornice="brackets", chimneys=1,
                    shop=dict(paint=BLACK, fascia=BLACK, text=GOLD, sill=.48, pane=.75, door=.85),
                    hanging_sign=dict(pos=.78, v=4.7, size=(.44, .56), colour=(.16, .11, .07), trim=GOLD, text="Mefone", font=4)),
    403735973: dict(wall="brick_dark", tint=(.96, .86, .82), floors=1, bays=2, window="sash", size=(1.02, 1.52), lintel="arch", top="eaves", roof="slate", cornice="brackets", chimneys=1,
                    shop=dict(paint=WHITE, fascia=(.008, .028, .16), text=WHITE, sill=.36, pane=1.6, door=.5),
                    hanging_sign=dict(pos=.08, v=4.4, size=(.52, .52), colour=(.008, .028, .16), trim=WHITE, text="OPTICIANS", icon="spectacles", font=4)),
    403735972: dict(wall="brick_dark", tint=(.96, .86, .82), floors=1, bays=3, window="sash", size=(1.02, 1.50), lintel="arch", top="eaves", roof="slate", cornice="brackets",
                    arch=dict(pos=.10, width=2.1, height=3.2, round=True), shop_span=(.22, .99), chimneys=1,
                    shop=dict(paint=WHITE, fascia=(.012, .03, .18), text=WHITE, sill=.42, pane=1.6, door=.5, trade="optician"),
                    hanging_sign=dict(pos=.90, v=4.3, size=(.48, .54), colour=(.012, .03, .18), trim=WHITE, text="Vision\nExpress", icon="spectacles", font=3)),
    403735971: dict(wall="brick_red", tint=(.95, .84, .80), floors=1, bays=2, window="sash", size=(.95, 1.48), lintel="arch", top="eaves", roof="slate", chimneys=1,
                    shop=dict(paint=RACING_GREEN, fascia=RACING_GREEN, text=CREAM, sill=.52, pane=1.3, door=.2),
                    awning=dict(kind="canvas", colour=RACING_GREEN, reach=1.05)),
    403735970: dict(wall="brick_red", tint=(.95, .84, .80), floors=1, bays=2, window="sash", size=(1.00, 1.50), lintel="arch", top="eaves", roof="slate", chimneys=1,
                    shop=dict(paint=WHITE, fascia=(.012, .028, .15), text=WHITE, sill=.42, pane=1.6, door=.85),
                    hanging_sign=dict(pos=.76, v=4.3, size=(.48, .58), colour=(.012, .028, .15), trim=WHITE, text="MANN", font=4)),
    403735969: dict(wall="brick_red", tint=(.95, .84, .80), floors=1, bays=2, window="sash", size=(1.02, 1.50), lintel="arch", top="eaves", roof="slate", chimneys=2,
                    shop=dict(paint=DEEP_RED, fascia=DEEP_RED, text=WHITE, sill=.44, pane=1.4, door=.5)),
    403735968: dict(wall="brick_red", tint=(.95, .84, .80), floors=1, bays=3, window="sash", size=(1.02, 1.50), lintel="arch", top="eaves", roof="slate", chimneys=2,
                    shop=dict(paint=RACING_GREEN, fascia=RACING_GREEN, text=GOLD, sill=.48, pane=1.2, door=.5),
                    hanging_sign=dict(pos=.16, v=4.3, size=(.44, .58), colour=RACING_GREEN, trim=GOLD, text="KENDREWS", font=1)),
    403735967: dict(wall="brick_red", tint=(.95, .82, .76), floors=2, bays=2, window="sash", size=(1.02, 1.50), lintel="arch", top="eaves", roof="slate", cornice="dentil", chimneys=1,
                    shop=dict(paint=NAVY, fascia=CREAM, text=NAVY, sill=.46, pane=1.5, door=.82),
                    hanging_sign=dict(pos=.16, v=4.4, size=(.48, .58), colour=NAVY, trim=CREAM, text="WPR", icon="house", font=5)),

    # --- Group 2: Mid High Street (s = 345-455 m) ---
    381832532: dict(wall="brick_red", tint=(.96, .84, .78), floors=2, bays=2, window="sash", size=(1.05, 1.55), lintel="arch", top="parapet", string=True, roof="slate", chimneys=1),
    1016231487: dict(wall="render", tint=(.96, .95, .93), floors=1, bays=2, window="sash", size=(1.02, 1.52), lintel="none", top="eaves", roof="slate", dormers=2, chimneys=1,
                     shop=dict(paint=RACING_GREEN, fascia=RACING_GREEN, text=GOLD, sill=.52, pane=1.4, door=.5),
                     awning=dict(kind="canvas", colour=RACING_GREEN, reach=.85)),
    403694910: dict(wall="brick_red", tint=(.96, .80, .72), floors=2, bays=3, window="sash", size=(1.15, 1.38), lintel="arch", top="parapet",
                    string=True, quoins="brick", roof="tiles", chimneys=1,
                    shop=dict(paint=BLACK, fascia=BLACK, text=WHITE, sill=.46, pane=1.8, door=.5),
                    hanging_sign=dict(pos=.08, v=4.3, size=(.48, .52), colour=BLACK, trim=WHITE, text="W", font=5, text_scale=1.35)),
    403735917: dict(wall="brick_old", tint=(.96, .82, .72), floors=0, bays=2, window="sash", size=(1.15, 1.30), lintel="arch", top="parapet", roof="tiles", chimneys=0,
                    shop=dict(paint=CHARCOAL, fascia=CHARCOAL, text=WHITE, sill=.40, pane=1.35, door=.82)),
    403735918: dict(**ARTISAN_1663,
                    shop=dict(paint=BLACK, fascia=(.16, .006, .02), text=WHITE, sill=.48, pane=1.4, door=.35),
                    awning=dict(kind="canvas", colour=(.20, .010, .025), reach=1.05)),
    403735919: dict(**ARTISAN_1663,
                    shop=dict(paint=WHITE, fascia=(.42, .48, .42), text=DARK_TEXT, sill=.46, pane=1.1, door=.5)),
    403735920: dict(**ARTISAN_1663,
                    shop=dict(paint=RACING_GREEN, fascia=CREAM, text=RACING_GREEN, sill=.48, pane=1.2, door=.5)),
    403735923: dict(wall="brick_old", tint=(1.02, .84, .74), floors=1, bays=2, window="leaded", size=(2.2, 1.3), lintel="none", top="dutch", gables=2, string=True, sign_edge=8),
    403735922: dict(wall="brick_red", tint=(.98, .82, .74), floors=2, bays=2, window="sash", size=(1.05, 1.55), lintel="arch", top="eaves", cornice="dentil", roof="tiles", chimneys=1),
    403735949: dict(wall="ashlar", tint=(1.00, .97, .91), floors=1, bays=4, window="sash2", size=(1.08, 1.85), lintel="cornice",
                    top="parapet", cornice="balustrade", panels="pilasters", roof="slate", shop=None, chimneys=0,
                    ground_piers=dict(kind="bank"),
                    hanging_sign=dict(pos=.04, v=5.2, size=(.64, .78), colour=(.008, .075, .04), trim=GOLD, text="LLOYDS\nBANK", icon="shield", font=5, scroll=True)),
    403735952: dict(wall="brick_red", tint=(.95, .80, .72), floors=2, bays=2, window="sash", size=(1.02, 1.48), lintel="arch",
                    top="parapet", string=True, roof="tiles", chimneys=1,
                    shop=dict(paint=CHARCOAL, fascia=NAVY, text=WHITE, sill=.44, pane=1.6, door=.2)),
    403735947: dict(wall="render", tint=(.97, .97, .95), floors=1, bays=3, window="sash", size=(.98, 1.46), trim=BLACK, lintel="none",
                    top="parapet", roof="tiles", chimneys=0, clock=dict(pos=.62, v=5.95, size=.86, proj=.28),
                    shop=dict(paint=BLACK, stall_colour=BLACK, fascia=BLACK, text=WHITE, sill=.48, pane=.85, door=.55, trade="jewelry")),
    403735943: dict(wall="render", tint=(.95, .94, .91), floors=1, bays=2, window="oriel", size=(1.90, 1.35), trim=CHARCOAL, lintel="none", timber=True,
                    top="eaves", roof="tiles", chimneys=1,
                    shop=dict(paint=CHARCOAL, fascia=CHARCOAL, text=(.02, .52, .16), sill=.42, pane=1.8, door=.5, trade="optician"),
                    hanging_sign=dict(pos=.16, v=4.15, size=(.64, .44), colour=(.008, .22, .06), trim=WHITE, text="Specsavers", font=2)),
    403735942: dict(wall="brick_old", tint=(.96, .80, .72), floors=2, bays=4, window="sash", size=(1.10, 1.60), lintel="arch",
                    top="eaves", cornice="dentil", roof="tiles", chimneys=1,
                    lettering=dict(part="wall", v=6.78, height=.34, colour=(.62, .56, .48)),
                    awning=dict(kind="pentice", colour=(.72, .36, .26), reach=.65, drop=.46),
                    shop=dict(paint=WHITE, fascia=BLACK, text=WHITE, sill=.38, pane=2.0, double=True, door=.46, transom=False)),
    403735941: dict(wall="render", tint=(.94, .92, .85), floors=1, bays=2, window="casement", size=(1.12, 1.32), lintel="none", top="eaves", roof="tiles", chimneys=1,
                    shop=dict(paint=CHARCOAL, fascia=CHARCOAL, text=WHITE, sill=.42, pane=1.6, door=.22)),
    403735940: dict(wall="render", tint=(.96, .95, .93), floors=1, bays=1, window="casement", size=(1.15, 1.25), lintel="none", top="gable", gables=1, roof="tiles", chimneys=0,
                    shop=dict(paint=(.10, .07, .05), fascia=(.10, .07, .05), text=CREAM, sill=.48, pane=1.3, door=.5)),
    403735939: dict(wall="brick_old", tint=(.96, .82, .74), floors=2, bays=1, window="sash", size=(1.02, 1.48), lintel="arch", top="parapet", roof="tiles", chimneys=0,
                    shop=dict(paint=WHITE, fascia=WHITE, text=RACING_GREEN, sill=.46, pane=1.4, splayed=True, door=.82),
                    hanging_sign=dict(pos=.78, v=4.1, size=(.56, .46), colour=RACING_GREEN, trim=WHITE, text="iSpy", icon="spectacles", font=2)),
    403735938: dict(wall="brick_old", tint=(.95, .82, .74), floors=1, bays=5, window="sash", size=(1.04, 1.65), lintel="arch", top="parapet", roof="slate", chimneys=0,
                    shop=dict(paint=CHARCOAL, fascia=CHARCOAL, text=WHITE, sill=.44, pane=1.5, splayed=True, double=True, door=.5, transom=True),
                    hanging_sign=dict(pos=.86, v=4.6, size=(.68, .72), colour=CHARCOAL, trim=WHITE, text="M&Co.", font=6)),
    403694911: dict(wall="brick_old", tint=(.98, .82, .74), floors=2, bays=4, window="sash", size=(1.02, 1.52), lintel="arch", top="eaves", cornice="dentil", roof="slate", chimneys=1,
                    shop=dict(paint=CHARCOAL, fascia=CHARCOAL, text=WHITE, sill=.36, pane=2.0, double=True, door=.5, transom=False)),
    1016231486: dict(wall="brick_old", tint=(.98, .82, .74), floors=2, bays=2, window="sash", size=(1.02, 1.52), lintel="arch", top="eaves", cornice="dentil", roof="slate", chimneys=0,
                     shop=dict(paint=WHITE, fascia=WHITE, text=RACING_GREEN, sill=.44, pane=1.5, door=.5)),
    1016231485: dict(wall="wood", tint=(.08, .085, .08), floors=2, bays=1, window="casement", size=(1.15, 1.50), trim=CHARCOAL, lintel="none",
                     top="eaves", roof="slate", chimneys=1,
                     shop=dict(paint=DEEP_RED, fascia=DEEP_RED, text=WHITE, sill=.48, pane=1.1, door=.5),
                     hanging_sign=dict(pos=.22, v=4.2, size=(.44, .48), colour=DEEP_RED, trim=GOLD, text="Timpson", icon="key", font=1)),

    # --- Group 3: Western High Street (s = 455-560 m) ---
    403694894: dict(wall="render", tint=(.95, .95, .92), floors=1, bays=3, window="casement", size=(2.15, 1.45), lintel="none",
                    top="eaves", cornice="dentil", roof="tiles", dormers=3, sign_edge=4, chimneys=0,
                    shop=dict(paint=CHARCOAL, fascia=WHITE, text=(.008, .022, .14), sill=.36, pane=2.4, double=True, door=.5, transom=False)),
    403735925: dict(wall="render", tint=(.94, .90, .74), floors=1, bays=2, window="sash", size=(.92, 1.42), lintel="none", top="eaves", cornice="dentil", roof="tiles", chimneys=0,
                    shop=dict(paint=WHITE, fascia=(.82, .82, .78), text=(.012, .035, .24), sill=.44, pane=1.6, door=.78)),
    403694898: dict(wall="render", tint=(.96, .96, .94), floors=1, bays=2, window="sash", size=(1.02, 1.48), lintel="none", top="eaves", cornice="dentil", roof="tiles", chimneys=0,
                    shop=dict(paint=CHARCOAL, fascia=WHITE, text=(.015, .04, .18), sill=.44, pane=1.8, door=.22)),
    403382401: dict(wall="brick_red", tint=(.96, .78, .68), floors=2, bays=3, window="sash", size=(1.02, 1.50), lintel="arch", top="parapet", roof="tiles", chimneys=1,
                    shop=dict(paint=GREY, fascia=(.012, .03, .20), text=WHITE, sill=.40, pane=1.8, double=True, door=.5)),
    403382403: dict(wall="brick_red", tint=(.96, .80, .70), floors=2, bays=3, window="sash", size=(1.02, 1.48), lintel="arch", top="eaves", cornice="dentil", roof="tiles", chimneys=1,
                    shop=dict(paint=NAVY, fascia=NAVY, text=WHITE, sill=.46, pane=1.5, door=.5, trade="lawyer")),
    403382399: dict(wall="render", tint=(.95, .93, .87), floors=1, bays=3, window="sash", size=(1.02, 1.42), lintel="none", top="eaves", roof="tiles", chimneys=1,
                    shop=dict(paint=WHITE, fascia=(.26, .012, .012), text=WHITE, sill=.44, pane=1.6, double=True, door=.5, trade="bakery")),
    403382397: dict(wall="brick_red", tint=(.96, .78, .68), floors=2, bays=3, window="sash", size=(1.04, 1.52), lintel="arch", top="parapet", roof="tiles", chimneys=1,
                    shop=dict(paint=CHARCOAL, fascia=WHITE, text=DARK_TEXT, sill=.44, pane=1.6, door=.5)),
    403382395: dict(wall="brick_red", tint=(.96, .78, .68), floors=2, bays=3, window="sash", size=(1.02, 1.48), lintel="arch", top="parapet", roof="tiles", chimneys=1,
                    shop=dict(paint=CHARCOAL, fascia=CHARCOAL, text=CREAM, sill=.44, pane=1.5, door=.5, trade="cafe")),
    403735937: dict(wall="render", tint=(.95, .94, .90), floors=1, bays=2, window="leaded", size=(1.85, 1.25), lintel="none", timber=True,
                    top="gable", gables=2, roof="tiles", chimneys=1,
                    shop=dict(paint=(.10, .065, .04), stall_colour=(.54, .46, .34), fascia=(.10, .065, .04), text=WHITE, sill=.74, pane=.95, door=.82),
                    hanging_sign=dict(pos=.86, v=4.1, size=(.52, .52), shape="round", colour=BLACK, trim=WHITE, text="NatWest", font=4)),
    403735935: dict(wall="brick_red", tint=(.96, .80, .70), floors=1, bays=2, window="sash2", size=(1.04, 1.52), lintel="none",
                    top="eaves", roof="slate", dormers=2, sign_edge=10, chimneys=1,
                    shop=dict(paint=CREAM, fascia=WHITE, text=(.35, .10, .04), sill=.40, pane=1.6, double=True, door=.5)),
    403735934: dict(wall="brick_old", tint=(.98, .82, .72), floors=1, bays=3, window="sash", size=(1.02, 1.48), lintel="arch",
                    top="parapet", roof="tiles", chimneys=1,
                    shop=dict(paint=RACING_GREEN, fascia=CREAM, text=RACING_GREEN, sill=.46, pane=1.5, double=True, door=.5),
                    hanging_sign=dict(pos=.18, v=4.4, size=(.50, .60), colour=RACING_GREEN, trim=CREAM, text="Gascoigne\nPees", icon="house", font=5)),

    # --- Existing western landmarks already matched ---
    403694864: dict(wall="brick_old", tint=(.96, .84, .76), floors=1, bays=4, window="sash", lintel="keystone", top="eaves", roof="tiles", chimneys=1,
                    shop=dict(paint=ROYAL_BLUE, fascia=ROYAL_BLUE, text=WHITE, sill=.42, pane=1.4, door=.5, trade="museum")),
    403694867: dict(wall="render", tint=(.95, .94, .90), floors=1, bays=2, window="sash", size=(.98, 1.38), lintel="none", top="eaves", roof="tiles", sign_edge=10, chimneys=1,
                    shop=dict(paint=CHARCOAL, fascia=CHARCOAL, text=CREAM, sill=.44, pane=1.4, door=.5, trade="cafe")),
    1017148512: dict(wall="render", tint=(.95, .94, .90), floors=1, bays=2, window="sash", size=(.98, 1.38), lintel="none", top="eaves", roof="tiles", sign_edge=1, chimneys=1,
                     shop=dict(paint=CHARCOAL, fascia=CHARCOAL, text=CREAM, sill=.44, pane=1.4, door=.5, trade="cafe")),
    402531506: dict(wall="brick_red", tint=(.96, .80, .70), floors=2, bays=3, window="sash", size=(1.02, 1.48), lintel="stone", top="eaves", cornice="dentil", roof="tiles", chimneys=1,
                    shop=dict(paint=BLACK, fascia=(.01, .012, .03), text=WHITE, sill=.46, pane=1.5, door=.5, trade="cafe"),
                    awning=dict(kind="canvas", colour=(.01, .012, .03), reach=.82)),
    402531507: dict(wall="brick_red", tint=(.95, .78, .70), floors=2, bays=4, lintel="keystone", top="parapet", roof="slate", chimneys=1),
    295058588: dict(wall="brick_red", tint=(.96, .76, .66), floors=2, bays=4, window="sash", size=(1.02, 1.56), lintel="arch", top="eaves", cornice="dentil", roof="tiles", chimneys=1,
                    shop=dict(paint=(.06, .035, .025), fascia=(.06, .035, .025), text=WHITE, sill=.44, pane=.85, door=.18, trade="estate_agent"),
                    hanging_sign=dict(pos=.10, v=5.2, size=(.58, .48), colour=WHITE, trim=NAVY, text="HAMPTONS", font=5)),
    403382392: dict(wall="render", tint=(.95, .94, .89), floors=2, window="leaded", size=(1.40, 1.15), lintel="none", timber=True,
                    top="eaves", roof="tiles", chimneys=1,
                    shop=dict(paint=CHARCOAL, fascia=CHARCOAL, text=CREAM, sill=.44, pane=1.2, door=.5)),
    403735956: dict(wall="render", tint=(.95, .95, .92), floors=1, bays=3, window="sash", size=(1.05, 1.44), lintel="none",
                    top="eaves", roof="tiles", chimneys=1,
                    arch=dict(pos=.85, width=2.8, height=3.05, round=False), shop_span=(.01, .73),
                    shop=dict(paint=CREAM, fascia=WINE, text=WHITE, sill=.46, pane=1.2, door=.5, trade="cafe")),
    405536087: dict(wall="brick_old", tint=(.98, .82, .72), floors=2, window="sash", lintel="arch", top="eaves", roof="tiles", sign_edge=4, chimneys=1),
    403382412: dict(wall="brick_red", tint=(1.00, .78, .66), floors=2, bays=5, window="sash", size=(1.00, 1.38), lintel="arch", top="eaves", cornice="dentil", roof="tiles", chimneys=2,
                    shop=dict(paint=WINE, fascia=WHITE, text=NAVY, sill=.44, pane=1.5, double=True, door=.5, trade="estate_agent")),
    403382380: dict(wall="brick_red", tint=(.96, .80, .70), floors=2, window="sash", lintel="keystone", top="parapet", roof="slate", sign_edge=10, chimneys=1),
}

# Per-edge overrides for multi-edge buildings where distinct wings sit on separate OSM edges.
KNOWN_EDGES = {
    # Kings Arms (403694936): west coach arch (edge 6), left 4 bays (edge 8), main 5-bay pediment + east bays (edge 9).
    (403694936, 6): dict(**KINGS_BRICK, bays=1, size=(1.15, 1.55), shop=None, chimneys=0,
                         arch=dict(pos=.5, width=2.85, height=3.35, round=True, piers=CREAM, pier_w=.52, crest=True, gates=True, lantern=True)),
    (403694936, 8): dict(**KINGS_BRICK, bays=4, size=(1.05, 1.55), shop=None, chimneys=1, hopper=True,
                         hanging_sign=dict(pos=.84, v=4.25, size=(.72, .96), shape="inn", colour=(.42, .28, .10), trim=GOLD,
                                           text="KINGS ARMS\n& ROYAL HOTEL", text_colour=CREAM, font=1, icon="royal_arms", sub_text="HOTEL", scroll=True)),
    (403694936, 9): dict(**KINGS_BRICK, bays=7, size=(1.02, 1.48), chimneys=1, hopper=True,
                         pediment=dict(u0=0.0, u1=5 / 7, rise=1.65, open_bed=True, crest=True),
                         centre_window=dict(pos=2.5 / 7, width=1.42, extend=.46, porch=True, balcony=True),
                         lettering=dict(split=True, pos=2.5 / 7, gap=.92, side_w=3.4, v=6.62, height=.44, colour=GOLD),
                         shop_span=(3.15 / 7, .99),
                         shop=dict(paint=RACING_GREEN, fascia=WHITE, text=RACING_GREEN, sill=.45, pane=1.45, door=.82, trade="estate_agent")),
    # 48-56 The Jack Phillips (381832528): main recessed folding-door terrace (edge 15) + Fitness First wing (edge 13).
    (381832528, 15): dict(wall="brick_red", tint=(1.00, .86, .78), floors=1, bays=4, window="casement", size=(1.55, 1.25), lintel="none", top="parapet", roof="tiles", sign_edge=15, chimneys=0,
                          shop=dict(paint=WHITE, fascia=CREAM, text=(.06, .04, .02), folding=True, trade="pub")),
    (381832528, 13): dict(wall="brick_red", tint=(1.00, .86, .78), floors=1, bays=1, window="casement", size=(1.3, 1.2), lintel="none", top="parapet", roof="tiles", sign_edge=15, chimneys=0,
                          shop=dict(paint=CHARCOAL, fascia=ROYAL_BLUE, text=WHITE, sill=.35, pane=1.5, door=.5)),
    # 381832532 (west of Great George St): corner yellow/green (edge 2), blue shop (edge 1), arched Venetian window (edge 0), Robert Carder Shoes (edge 18).
    (381832532, 2): dict(wall="brick_red", tint=(.96, .84, .78), floors=2, bays=1, window="sash", size=(1.05, 1.50), lintel="arch", top="parapet", string=True, roof="slate", chimneys=0,
                         shop=dict(paint=(.01, .10, .03), fascia=(.72, .62, .04), text=(.01, .08, .02), sill=.44, pane=1.4, door=.5)),
    (381832532, 1): dict(wall="brick_red", tint=(.96, .84, .78), floors=2, bays=2, window="sash", size=(1.05, 1.50), lintel="arch", top="parapet", string=True, roof="slate", chimneys=0,
                         shop=dict(paint=ROYAL_BLUE, fascia=ROYAL_BLUE, text=WHITE, sill=.44, pane=1.6, door=.5)),
    (381832532, 0): dict(wall="brick_red", tint=(.96, .84, .78), floors=2, bays=1, window="arched", size=(1.85, 1.95), lintel="none", top="parapet", quoins="brick", string=True, roof="slate", chimneys=0,
                         shop=dict(paint=WHITE, fascia=WHITE, text=DARK_TEXT, sill=.46, pane=1.4, door=.2)),
    (381832532, 18): dict(wall="brick_red", tint=(.96, .84, .78), floors=2, bays=3, window="sash", size=(1.08, 1.60), lintel="arch", top="parapet", quoins="brick", string=True, roof="slate", chimneys=1,
                          shop=dict(paint=WHITE, fascia=WHITE, text=(.02, .05, .20), sill=.44, pane=1.8, door=.45, trade="clothes"),
                          awning=dict(kind="canvas", colour=CREAM, reach=1.05),
                          hanging_sign=dict(pos=.56, v=5.0, size=(.54, .66), shape="shaped", colour=CREAM, trim=DARK_TEXT, text="Robert\nCarder", icon="shoe", font=5, scroll=True)),
    # WHSmith (403735923): east 1663 two-Dutch-gable arcade (edge 10) vs west 3-storey red-brick WHSmith fascia (edge 8).
    (403735923, 10): dict(wall="brick_old", tint=(1.04, .82, .70), floors=1, bays=2, window="leaded", size=(2.25, 1.32), lintel="none",
                          top="dutch", gables=2, string=True, cornice="dentil", panels="arches", hopper=True, roof="tiles", sign_edge=8, chimneys=1,
                          shop=dict(paint=BLACK, inner_paint=WHITE, fascia=BLACK, text=WHITE, arcade=True, posts=2)),
    (403735923, 8): dict(wall="brick_red", tint=(.98, .82, .74), floors=2, bays=4, window="sash", size=(1.05, 1.50), lintel="arch",
                         top="parapet", roof="tiles", hopper=True, sign_edge=8, chimneys=1,
                         shop=dict(paint=WHITE, fascia=(.005, .04, .22), text=WHITE, sill=.42, pane=1.8, double=True, door=.5)),
    # East corner of Moss Lane (403735922): Clarke Gammon Wellers (edge 1) + Solaris (edge 2).
    (403735922, 1): dict(wall="brick_red", tint=(.98, .82, .74), floors=2, bays=2, window="sash", size=(1.05, 1.55), lintel="arch", top="eaves", cornice="dentil", roof="tiles", chimneys=1,
                         shop=dict(paint=(.12, .07, .04), fascia=CREAM, text=(.06, .04, .02), sill=.44, pane=1.5, door=.8, trade="estate_agent"),
                         hanging_sign=dict(pos=.42, v=4.8, size=(.48, .58), colour=CREAM, trim=(.12, .07, .04), text="CLARKE\nGAMMON", icon="house", font=5)),
    (403735922, 2): dict(wall="brick_red", tint=(.98, .82, .74), floors=2, bays=1, window="sash", size=(1.05, 1.55), lintel="arch", top="eaves", cornice="dentil", roof="tiles", chimneys=0,
                         shop=dict(paint=ROYAL_BLUE, fascia=WHITE, text=ROYAL_BLUE, sill=.44, pane=1.5, door=.5, trade="beauty")),
    # The Sun (403701187): 3-storey warm red brick over cream ground floor on main Bridge St (edge 5) & Wharf St (edge 7).
    (403701187, 5): dict(wall="brick_red", tint=(.96, .74, .64), floors=2, bays=4, window="sash", size=(1.02, 1.46), lintel="arch",
                         top="parapet", cornice="dentil", roof="tiles", sign_edge=5, chimneys=2,
                         lettering=dict(v=5.45, height=.42, colour=GOLD),
                         shop=dict(paint=CREAM, stall_colour=CREAM, fascia=BLACK, text=GOLD, sill=.58, pane=1.2, door=.5, trade="pub"),
                         hanging_sign=dict(pos=.14, v=4.25, size=(.66, .82), shape="inn", colour=NAVY, trim=GOLD, text="THE SUN", icon="shield", font=1, scroll=True)),
    (403701187, 7): dict(wall="brick_red", tint=(.96, .74, .64), floors=2, bays=3, window="sash", size=(1.02, 1.46), lintel="arch",
                         top="parapet", cornice="dentil", roof="tiles", sign_edge=5, chimneys=0,
                         shop=dict(paint=CREAM, stall_colour=CREAM, fascia=BLACK, text=GOLD, sill=.58, pane=1.2, door=.5, trade="pub")),
    # 403701178 (Well & Good): edge 9 (6.3m) 2 bays, edge 10 (3.7m) 1 bay.
    (403701178, 10): dict(wall="render", tint=(.96, .95, .93), floors=1, bays=1, window="casement", size=(1.35, 1.30), lintel="none",
                          top="eaves", roof="tiles", sign_edge=9, chimneys=0,
                          shop=dict(paint=BLACK, fascia=BLACK, text=WHITE, sill=.44, pane=1.4, door=.5, trade="cafe")),
    # 403735935: single hanging sign on main edge 10.
    (403735935, 10): dict(wall="brick_red", tint=(.96, .82, .74), floors=1, bays=2, window="sash2", size=(1.04, 1.52), lintel="none",
                          top="eaves", roof="slate", dormers=2, sign_edge=10, chimneys=1,
                          shop=dict(paint=CREAM, fascia=WHITE, text=(.35, .10, .04), sill=.40, pane=1.6, double=True, door=.5),
                          hanging_sign=dict(pos=.78, v=3.7, size=(.58, .66), colour=WHITE, trim=(.35, .10, .04), text="CAFE", icon="cup", font=1)),
    # Boots (403694894): red-brick corner annex on Moss Lane (edge 6) + main white roughcast facade (edge 4).
    (403694894, 6): dict(wall="brick_red", tint=(.95, .82, .76), floors=1, bays=1, window="casement", size=(.95, 1.15), lintel="none", top="eaves", roof="tiles", sign_edge=4, shop=None, chimneys=0),
}

# Godalming vernacular archetypes for unmatched fronts: (name, weight, wall).
ARCHETYPES = (
    ("surrey_red", .24, "brick_red"),
    ("old_brick", .20, "brick_old"),
    ("tile_hung", .16, "brick_old"),
    ("bargate_stone", .13, "stone"),
    ("render_georgian", .14, "render"),
    ("half_timber", .06, "render"),
    ("victorian_dark", .07, "brick_dark"),
)

# Soft Surrey colourwash tints for rendered fronts.
RENDER_TINTS = [
    (.96, .95, .91),  # chalk white
    (.95, .92, .82),  # warm cream
    (.93, .86, .68),  # Surrey ochre
    (.88, .88, .83),  # pale putty
    (.84, .88, .82),  # soft sage
    (.93, .83, .76),  # muted rose wash
]

# Trade-to-icon mapping for occasional hanging signs on unmatched shops.
TRADE_ICONS = {
    "cafe": "cup", "bakery": "cup", "restaurant": "cup", "pub": "shield",
    "estate_agent": "house", "lawyer": "shield", "financial_advisor": "shield",
    "books": "book", "stationery": "book", "optician": "spectacles",
    "hairdresser": "scissors", "beauty": "scissors", "locksmith": "key",
}

# Tracks previous building on each side of the street so neighbours don't look alike.
_PREV_BY_SIDE: dict = {}


def paints(name, rng, avoid_paint=None):
    for brand, (paint, fascia, text) in BRANDS.items():
        if name.startswith(brand):
            return dict(paint=paint, fascia=fascia, text=text)
    choices = [p for p in SHOP_PAINTS if p[0] != avoid_paint] or SHOP_PAINTS
    paint, fascia, text = rng.choice(choices)
    return dict(paint=paint, fascia=fascia, text=text)


def _trade(tags):
    for key in ("shop", "amenity", "office", "tourism", "disused:shop"):
        if key in tags:
            return tags[key]
    return ""


def _pick_archetype(rng, avoid_arch, avoid_wall):
    pool = [(a, w, wall) for a, w, wall in ARCHETYPES if a != avoid_arch and wall != avoid_wall]
    if not pool:
        pool = [(a, w, wall) for a, w, wall in ARCHETYPES if a != avoid_arch] or list(ARCHETYPES)
    names, weights, _ = zip(*pool)
    return rng.choices(names, weights)[0]


def choose(front):
    """A Style for one street front."""
    tags, rng = front["tags"], random.Random(front["id"])
    eaves, ridge, width = front["eaves"], front["ridge"], front["width"]
    name = tags.get("name", "")
    trade = _trade(tags)
    side = front.get("side")
    prev = _PREV_BY_SIDE.get(side)
    same_building = prev is not None and prev["id"] == front["id"]
    avoid_arch = None if same_building else (prev["arch"] if prev else None)
    avoid_wall = None if same_building else (prev["wall"] if prev else None)
    avoid_paint = None if same_building else (prev["paint"] if prev else None)
    avoid_top = None if same_building else (prev["top"] if prev else None)

    trades = bool(trade) or "High Street" in tags.get("addr:street", "") or "Bridge Street" in tags.get("addr:street", "") or rng.random() < .68
    arch = prev["arch"] if same_building else _pick_archetype(rng, avoid_arch, avoid_wall)
    s = Style()
    s.floors = max(1, min(3, round((eaves - 3.3) / 2.65)))
    s.roof = "tiles" if rng.random() < .78 else "slate"

    if arch == "surrey_red":
        # Local soft red and orange Surrey brick.
        s.wall = "brick_red"
        s.tint = rng.choice([(1.02, .80, .68), (.98, .78, .66), (1.04, .84, .72), (.94, .76, .66)])
        s.lintel = rng.choices(("arch", "keystone", "stone"), (.55, .30, .15))[0]
        s.window = rng.choices(("sash", "sash2"), (.75, .25))[0]
        s.cornice = rng.choices(("none", "dentil", "brackets"), (.45, .40, .15))[0]
        s.string = rng.random() < .40
        s.hopper = rng.random() < .35
    elif arch == "old_brick":
        # Weathered handmade warm old brick, often with dentil cornice or Dutch gable.
        s.wall = "brick_old"
        s.tint = rng.choice([(1.04, .84, .72), (.98, .82, .72), (.94, .84, .76), (1.00, .86, .74)])
        s.lintel = rng.choices(("arch", "keystone", "stone"), (.65, .20, .15))[0]
        s.window = rng.choices(("sash", "casement", "bow"), (.70, .20, .10))[0]
        s.cornice = rng.choices(("dentil", "none", "brackets"), (.45, .40, .15))[0]
        s.string = rng.random() < .45
        s.roof = "tiles"
    elif arch == "tile_hung":
        # Classic Godalming clay tile-hanging over brick ground/lower floor.
        s.wall = rng.choice(("brick_old", "brick_red"))
        s.tint = (.98, .82, .72)
        s.tile_hung = 1 if s.floors >= 2 and rng.random() < .5 else True
        s.lintel = "none"
        s.window = rng.choices(("casement", "sash", "leaded"), (.50, .35, .15))[0]
        s.roof = "tiles"
        s.hopper = rng.random() < .40
    elif arch == "bargate_stone":
        # Local honey-gold Bargate stone with red-brick quoins and brick window arches.
        s.wall = "stone"
        s.tint = rng.choice([(1.02, .92, .76), (.96, .88, .74), (1.06, .94, .80)])
        s.quoins = "brick"
        s.lintel = "arch"
        s.window = rng.choices(("sash", "casement"), (.65, .35))[0]
        s.roof = "tiles"
        s.string = rng.random() < .35
        s.cornice = rng.choices(("none", "dentil"), (.65, .35))[0]
    elif arch == "render_georgian":
        # Colourwashed Georgian render with sashes, occasional bow/oriel and dentil eaves.
        s.wall = "render"
        s.tint = rng.choice(RENDER_TINTS)
        s.lintel = "none"
        s.window = rng.choices(("sash", "sash2", "bow", "casement"), (.55, .20, .12, .13))[0]
        s.cornice = rng.choices(("dentil", "brackets", "none"), (.40, .25, .35))[0]
        s.roof = "tiles" if rng.random() < .72 else "slate"
    elif arch == "half_timber":
        # Timber-framed Surrey vernacular with pitched gables and leaded casements.
        s.wall = "render"
        s.tint = rng.choice([(.95, .94, .88), (.94, .91, .82)])
        s.timber = True
        s.lintel = "none"
        s.window = rng.choice(("leaded", "casement"))
        s.roof = "tiles"
    else:  # victorian_dark
        s.wall = "brick_dark"
        s.tint = rng.choice([(.98, .88, .82), (.94, .84, .78)])
        s.lintel = rng.choice(("stone", "keystone", "arch"))
        s.window = "sash"
        s.cornice = rng.choice(("brackets", "dentil"))
        s.string = rng.random() < .5
        s.roof = "slate"

    # Choose roofline top, varying away from immediate neighbour when practical.
    if arch == "half_timber":
        s.top = "gable"
    elif ridge - eaves < 1.3:
        s.top = "parapet"
    else:
        candidates = ["eaves", "parapet"]
        if arch in ("surrey_red", "old_brick") and width < 8.5 and rng.random() < .18:
            candidates.append("dutch")
        elif arch in ("render_georgian", "tile_hung") and width < 9.5 and rng.random() < .25:
            candidates.append("gable")
        varied = [t for t in candidates if t != avoid_top] or candidates
        s.top = rng.choice(varied)

    s.gables = max(1, round(width / 5.2))
    s.dormers = min(3, max(1, round(width / 4.2))) if s.top == "eaves" and ridge - eaves > 2.8 and rng.random() < .52 else 0
    s.chimneys = rng.choice((1, 1, 2)) if width > 6.0 else rng.choice((0, 1, 1))
    s.size = (rng.uniform(.92, 1.18), rng.uniform(1.36, 1.68))
    if s.window in ("leaded", "bow"):
        s.size = (rng.uniform(1.45, 1.90), rng.uniform(1.20, 1.38))

    # Varied shopfronts with occasional awnings and trade hanging signs.
    shop_cols = paints(name, rng, avoid_paint=avoid_paint)
    base_shop = dict(
        shop_cols,
        sill=rng.choice((.38, .44, .50, .58)),
        pane=rng.choice((1.15, 1.45, 1.80, 2.10)),
        transom=rng.random() < .65,
        splayed=width > 5.0 and rng.random() < .25,
        double=width > 6.5 and rng.random() < .40,
        door=rng.choice((.18, .50, .82)),
        trade=trade,
    )
    s.shop = base_shop if trades else None
    if s.shop and width > 4.2:
        if trade in ("cafe", "bakery", "restaurant", "florist", "greengrocer", "butcher") and rng.random() < .55:
            awn_col = rng.choice((RACING_GREEN, WINE, NAVY, CHARCOAL, (.42, .12, .08)))
            stripe = CREAM if rng.random() < .35 else None
            s.awning = dict(kind="canvas", colour=awn_col, stripe=stripe, reach=rng.uniform(.85, 1.05))
        elif not same_building and rng.random() < .18:
            icon = TRADE_ICONS.get(trade)
            if icon or name:
                s.hanging_sign = dict(
                    pos=rng.choice((.14, .84)),
                    v=min(eaves - .6, 4.25),
                    size=(.48, .54),
                    colour=shop_cols["fascia"],
                    trim=shop_cols["text"],
                    icon=icon,
                    scroll=rng.random() < .4,
                )

    # Apply photo-matched overrides.
    spec = KNOWN_EDGES.get((front["id"], front.get("edge")), KNOWN.get(front["id"], {}))
    if spec:
        s.awning = None
        s.hanging_sign = None
        s.tile_hung = False
        s.quoins = False
        s.timber = False
    for key, value in spec.items():
        if key == "shop" and isinstance(value, dict):
            merged = dict(base_shop)
            merged.update(value)
            s.shop = merged
        else:
            setattr(s, key, value)
    if s.top in ("gable", "dutch", "parapet", "pediment") and "dormers" not in spec:
        s.dormers = 0
    if s.top != "eaves" and s.dormers:
        raise ValueError("dormers need an eaves roof")

    if side is not None:
        _PREV_BY_SIDE[side] = dict(
            id=front["id"],
            arch=arch,
            wall=s.wall,
            paint=s.shop["paint"] if s.shop else None,
            top=s.top,
        )
    return s
