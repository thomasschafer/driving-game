"""How each building on the route looks. Known ones are set from photos by OpenStreetMap id; the rest get plausible Godalming fronts."""
import random

from facade import BLACK, CREAM, GOLD, WHITE, Style

# Colours are linear RGB (three.js multiplies textures/materials linearly).
NAVY, GREEN, WINE, SAGE, GREY = (.012, .022, .07), (.008, .038, .022), (.14, .010, .016), (.22, .28, .21), (.08, .085, .09)
ROYAL_BLUE, RACING_GREEN, CHARCOAL = (.008, .038, .24), (.006, .036, .016), (.028, .030, .034)
DARK_TEXT, DEEP_RED = (.012, .014, .018), (.28, .008, .012)
SHOP_PAINTS = [(BLACK, BLACK, WHITE), (NAVY, NAVY, WHITE), (GREEN, GREEN, (.85, .72, .42)), (WHITE, WHITE, DARK_TEXT), (CREAM, CREAM, (.04, .02, .015)), (WINE, WINE, CREAM),
               (GREY, GREY, WHITE), (SAGE, SAGE, WHITE), (WHITE, NAVY, WHITE), (WHITE, GREEN, WHITE), (BLACK, GREY, WHITE), ((.02, .08, .12), (.02, .08, .12), WHITE)]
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
}

KINGS_BRICK = dict(wall="brick_red", tint=(.90, .68, .58), diaper=True, floors=2, window="sash", lintel="keystone", top="parapet", string=True, sign_edge=9)
ARTISAN_1663 = dict(wall="brick_old", tint=(1.04, .82, .70), floors=2, bays=2, window="leaded", size=(1.95, 1.30), lintel="none",
                    top="parapet", roof="tiles", string=True, cornice="dentil", panels="oval", hopper=True, chimneys=1)

# Buildings matched to reference photos, keyed by OpenStreetMap id.
KNOWN = {
    # --- Group 1: Kings Arms and eastern High Street (s = 215-345 m) ---
    403735987: dict(wall="brick_red", tint=(.94, .82, .76), floors=2, bays=3, window="sash", size=(1.05, 1.48), lintel="stone", top="eaves", roof="tiles",
                    shop=dict(paint=ROYAL_BLUE, fascia=ROYAL_BLUE, text=WHITE, sill=.48, pane=2.0, arched=True, door=.5, transom=False),
                    hanging_sign=dict(pos=.06, v=3.7, size=(.48, .56), colour=ROYAL_BLUE, trim=WHITE, text="CORAL", font=2), chimneys=1),
    403694936: dict(**KINGS_BRICK, bays=4, size=(1.05, 1.52), shop=None, chimneys=1),
    403703569: dict(wall="render", tint=(.95, .94, .90), floors=1, bays=2, window="leaded", size=(1.85, 1.25), lintel="none", timber=True,
                    top="gable", gables=2, roof="tiles", chimneys=1,
                    shop=dict(paint=CHARCOAL, stall_colour=(.34, .14, .10), fascia=(.14, .018, .045), text=WHITE, sill=.62, pane=.90, door=.5)),
    403703576: dict(wall="brick_old", tint=(.96, .86, .80), floors=1, bays=2, window="sash", size=(.92, 1.42), lintel="arch", top="eaves", roof="tiles",
                    shop=dict(paint=WHITE, fascia=WHITE, text=DARK_TEXT, sill=.46, pane=1.3, door=.85), chimneys=0),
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
    381832528: dict(wall="brick_red", tint=(1.00, .86, .78), floors=1, bays=4, window="casement", size=(1.5, 1.25), lintel="none", top="parapet", roof="tiles", chimneys=0),
    381832530: dict(wall="brick_red", tint=(.92, .78, .72), floors=1, bays=5, window="casement", size=(1.5, 1.18), lintel="none", top="parapet", roof="slate", chimneys=0,
                    shop=dict(paint=CHARCOAL, fascia=(.76, .74, .70), text=DARK_TEXT, sill=.35, pane=2.0, double=True, door=.5, transom=False)),
    403735985: dict(wall="render", tint=(.95, .95, .92), floors=1, bays=2, window="sash", size=(1.15, 1.38), lintel="none", top="eaves", roof="tiles", chimneys=0,
                    shop=dict(paint=WHITE, stall_colour=ROYAL_BLUE, fascia=WHITE, text=ROYAL_BLUE, sill=.48, pane=1.8, double=True, door=.5)),
    403701172: dict(wall="render", tint=(.96, .95, .92), floors=1, bays=2, window="sash", size=(.92, 1.35), lintel="none", top="eaves", roof="tiles", chimneys=1,
                    shop=dict(paint=WHITE, fascia=BLACK, text=WHITE, sill=.44, pane=1.2, splayed=True, door=.18),
                    hanging_sign=dict(pos=.62, v=4.4, size=(.55, .55), colour=CHARCOAL, trim=WHITE, text="M", font=5, text_scale=1.35)),
    403735976: dict(wall="brick_red", tint=(.96, .82, .76), floors=1, bays=2, window="sash", size=(.88, 1.50), lintel="arch", top="dutch", gables=1, roof="tiles", chimneys=0,
                    shop=dict(paint=CHARCOAL, fascia=CHARCOAL, text=CREAM, sill=.48, pane=1.4, door=.18)),
    403735977: dict(wall="brick_red", tint=(.94, .82, .76), floors=1, bays=5, window="casement", size=(1.10, 1.55), trim=RACING_GREEN, lintel="shaped",
                    top="gable", gables=3, gable_timber=True, gable_window="wide", roof="tiles", chimneys=0,
                    band=dict(wall="render", tint=(.95, .94, .90), v0=3.45, v1=5.45),
                    shop=dict(paint=WHITE, fascia=RACING_GREEN, text=(.88, .36, .05), sill=.40, pane=1.8, double=True, door=.48),
                    hanging_sign=dict(pos=.34, v=5.6, size=(.75, .62), colour=RACING_GREEN, trim=(.88, .36, .05), text="Robert\nDyas", font=1, scroll=True)),
    403735978: dict(wall="brick_old", tint=(.95, .84, .78), floors=1, bays=2, window="sash", size=(1.05, 1.50), lintel="arch", top="eaves", roof="slate", cornice="dentil", chimneys=1,
                    shop=dict(paint=ROYAL_BLUE, fascia=ROYAL_BLUE, text=WHITE, sill=.46, pane=1.8, door=.36)),
    403735975: dict(wall="brick_dark", tint=(.96, .86, .82), floors=1, bays=2, window="sash", size=(.95, 1.48), lintel="arch", top="eaves", roof="slate", cornice="brackets", chimneys=1,
                    shop=dict(paint=WHITE, fascia=WHITE, text=DARK_TEXT, sill=.46, pane=1.1, door=.2)),
    403735974: dict(wall="brick_dark", tint=(.96, .86, .82), floors=1, bays=2, window="sash", size=(.95, 1.48), lintel="arch", top="eaves", roof="slate", cornice="brackets", chimneys=1,
                    shop=dict(paint=BLACK, fascia=BLACK, text=CREAM, sill=.48, pane=1.1, door=.85),
                    hanging_sign=dict(pos=.78, v=4.7, size=(.44, .56), colour=(.16, .11, .07), trim=GOLD, text="Mefone", font=4)),
    403735973: dict(wall="brick_dark", tint=(.96, .86, .82), floors=1, bays=2, window="sash", size=(1.02, 1.52), lintel="arch", top="eaves", roof="slate", cornice="brackets", chimneys=1,
                    shop=dict(paint=WHITE, fascia=WHITE, text=(.008, .028, .16), sill=.36, pane=1.6, door=.5),
                    hanging_sign=dict(pos=.08, v=4.4, size=(.52, .52), colour=WHITE, trim=(.01, .04, .22), text="OPTICIANS", icon="spectacles", font=4)),
    403735972: dict(wall="brick_dark", tint=(.96, .86, .82), floors=1, bays=3, window="sash", size=(1.02, 1.50), lintel="arch", top="eaves", roof="slate", cornice="brackets",
                    arch=dict(pos=.10, width=2.1, height=3.2, round=True), shop_span=(.22, .99), chimneys=1),
    403735971: dict(wall="brick_red", tint=(.95, .84, .80), floors=1, bays=2, window="sash", size=(.95, 1.48), lintel="arch", top="eaves", roof="slate", chimneys=1,
                    shop=dict(paint=RACING_GREEN, fascia=RACING_GREEN, text=CREAM, sill=.52, pane=1.3, door=.2),
                    awning=dict(kind="canvas", colour=RACING_GREEN, reach=1.05)),
    403735970: dict(wall="brick_red", tint=(.95, .84, .80), floors=1, bays=2, window="sash", size=(1.00, 1.50), lintel="arch", top="eaves", roof="slate", chimneys=1,
                    shop=dict(paint=WHITE, fascia=(.012, .028, .15), text=WHITE, sill=.42, pane=1.6, door=.85),
                    hanging_sign=dict(pos=.76, v=4.3, size=(.48, .58), colour=(.012, .028, .15), trim=WHITE, text="MANN", font=4)),
    403735969: dict(wall="brick_red", tint=(.95, .84, .80), floors=1, bays=3, window="sash", size=(1.02, 1.50), lintel="arch", top="eaves", roof="slate", chimneys=2,
                    shop=dict(paint=DEEP_RED, fascia=DEEP_RED, text=WHITE, sill=.44, pane=1.6, door=.5)),
    403735968: dict(wall="brick_red", tint=(.95, .84, .80), floors=1, bays=3, window="sash", size=(1.02, 1.50), lintel="arch", top="eaves", roof="slate", chimneys=2),

    # --- Group 2: Mid High Street (s = 345-455 m) ---
    381832532: dict(wall="brick_red", tint=(.96, .84, .78), floors=2, bays=2, window="sash", size=(1.05, 1.55), lintel="arch", top="parapet", string=True, roof="slate", chimneys=1),
    1016231487: dict(wall="render", tint=(.96, .95, .93), floors=1, bays=2, window="sash", size=(1.02, 1.52), lintel="none", top="eaves", roof="slate", dormers=2, chimneys=1,
                     shop=dict(paint=RACING_GREEN, fascia=RACING_GREEN, text=GOLD, sill=.52, pane=1.4, door=.5),
                     awning=dict(kind="canvas", colour=RACING_GREEN, reach=.85)),
    403694910: dict(wall="brick_red", tint=(.96, .80, .72), floors=2, bays=4, window="sash", size=(1.05, 1.50), lintel="arch", top="parapet",
                    tile_hung=1, quoins="brick", roof="tiles", chimneys=1,
                    shop=dict(paint=BLACK, fascia=BLACK, text=WHITE, sill=.46, pane=1.8, door=.5),
                    hanging_sign=dict(pos=.08, v=4.1, size=(.52, .56), colour=BLACK, trim=WHITE, text="Waterstones", icon="book", font=5)),
    403735917: dict(wall="brick_old", tint=(.96, .84, .76), floors=1, bays=1, window="sash", size=(1.45, 1.15), lintel="arch", top="parapet", roof="tiles", chimneys=0,
                    shop=dict(paint=CHARCOAL, fascia=WHITE, text=DARK_TEXT, sill=.46, pane=1.6, door=.18)),
    403735918: dict(**ARTISAN_1663,
                    shop=dict(paint=BLACK, fascia=(.16, .006, .02), text=WHITE, sill=.48, pane=1.4, door=.35),
                    awning=dict(kind="canvas", colour=(.20, .010, .025), reach=1.05)),
    403735919: dict(**ARTISAN_1663,
                    shop=dict(paint=WHITE, fascia=(.42, .48, .42), text=DARK_TEXT, sill=.46, pane=1.1, door=.5)),
    403735923: dict(wall="brick_old", tint=(1.02, .84, .74), floors=1, bays=2, window="leaded", size=(2.2, 1.3), lintel="none", top="dutch", gables=2, string=True),
    403735922: dict(wall="brick_red", tint=(.98, .82, .74), floors=2, bays=2, window="sash", size=(1.05, 1.55), lintel="arch", top="eaves", cornice="dentil", roof="tiles", chimneys=1),
    403735949: dict(wall="render", tint=(.80, .75, .64), floors=1, bays=4, window="sash2", size=(1.08, 1.85), lintel="cornice",
                    top="parapet", cornice="balustrade", panels="pilasters", roof="slate", shop=None, chimneys=0,
                    ground_piers=dict(kind="bank"),
                    hanging_sign=dict(pos=.04, v=5.2, size=(.64, .78), colour=(.008, .075, .04), trim=GOLD, text="LLOYDS\nBANK", icon="shield", font=5, scroll=True)),
    403735943: dict(wall="render", tint=(.92, .90, .86), floors=1, bays=2, window="oriel", size=(1.95, 1.35), trim=CHARCOAL, lintel="none", top="eaves", roof="tiles", chimneys=1,
                    shop=dict(paint=WHITE, fascia=(.008, .10, .035), text=WHITE, sill=.42, pane=1.8, door=.5)),
    403735942: dict(wall="brick_old", tint=(.96, .80, .72), floors=2, bays=4, window="sash", size=(1.10, 1.60), lintel="arch",
                    top="eaves", cornice="dentil", roof="tiles", chimneys=1,
                    lettering=dict(part="wall", v=6.78, height=.34, colour=(.62, .56, .48)),
                    awning=dict(kind="pentice", colour=(.72, .36, .26), reach=.65, drop=.46),
                    shop=dict(paint=WHITE, fascia=BLACK, text=WHITE, sill=.38, pane=2.0, double=True, door=.46, transom=False)),
    403735940: dict(wall="render", tint=(.96, .95, .93), floors=1, bays=1, window="casement", size=(1.15, 1.25), lintel="none", top="gable", gables=1, roof="tiles", chimneys=0,
                    shop=dict(paint=(.10, .07, .05), fascia=(.10, .07, .05), text=CREAM, sill=.48, pane=1.3, door=.5)),
    403735939: dict(wall="brick_old", tint=(.96, .82, .74), floors=2, bays=1, window="sash", size=(1.02, 1.48), lintel="arch", top="parapet", roof="tiles", chimneys=0,
                    shop=dict(paint=WHITE, fascia=WHITE, text=RACING_GREEN, sill=.46, pane=1.4, door=.18),
                    hanging_sign=dict(pos=.22, v=4.1, size=(.56, .46), colour=RACING_GREEN, trim=WHITE, text="iSpy", icon="spectacles", font=2)),
    403735938: dict(wall="brick_old", tint=(.95, .82, .74), floors=1, bays=5, window="sash", size=(1.04, 1.65), lintel="arch", top="parapet", roof="slate", chimneys=0,
                    shop=dict(paint=CHARCOAL, fascia=CHARCOAL, text=WHITE, sill=.44, pane=1.5, splayed=True, double=True, door=.5, transom=True),
                    hanging_sign=dict(pos=.86, v=4.6, size=(.68, .72), colour=CHARCOAL, trim=WHITE, text="M&Co.", font=6)),
    403694911: dict(wall="brick_old", tint=(.98, .82, .74), floors=2, bays=3, window="sash", size=(1.05, 1.52), lintel="arch", top="eaves", cornice="dentil", roof="slate", chimneys=1,
                    shop=dict(paint=WHITE, fascia=(.68, .68, .70), text=(.30, .01, .10), sill=.36, pane=2.0, double=True, door=.5, transom=False)),
    1016231486: dict(wall="brick_old", tint=(.98, .82, .74), floors=2, bays=1, window="sash", size=(1.05, 1.52), lintel="arch", top="eaves", cornice="dentil", roof="slate", chimneys=0,
                     shop=dict(paint=WHITE, fascia=RACING_GREEN, text=CREAM, sill=.44, pane=1.5, door=.5)),
    1016231485: dict(wall="wood", tint=(.08, .085, .08), floors=2, bays=1, window="casement", size=(1.15, 1.50), trim=CHARCOAL, lintel="none",
                     top="eaves", roof="slate", chimneys=1,
                     shop=dict(paint=RACING_GREEN, fascia=CREAM, text=DARK_TEXT, sill=.48, pane=1.1, door=.5)),

    # --- Group 3: Western High Street (s = 455-560 m) ---
    403694894: dict(wall="render", tint=(.95, .95, .92), floors=1, bays=3, window="casement", size=(2.15, 1.45), lintel="none",
                    top="eaves", cornice="dentil", roof="tiles", dormers=3, chimneys=0,
                    shop=dict(paint=CHARCOAL, fascia=WHITE, text=(.008, .022, .14), sill=.36, pane=2.4, double=True, door=.5, transom=False)),
    403735925: dict(wall="render", tint=(.94, .90, .74), floors=1, bays=2, window="sash", size=(.92, 1.42), lintel="none", top="eaves", roof="tiles", chimneys=0,
                    shop=dict(paint=WHITE, fascia=(.82, .82, .78), text=(.012, .035, .24), sill=.44, pane=1.6, door=.78)),
    403694898: dict(wall="render", tint=(.96, .96, .94), floors=1, bays=2, window="sash", size=(1.02, 1.48), lintel="none", top="eaves", roof="tiles", chimneys=0,
                    shop=dict(paint=WHITE, fascia=WHITE, text=(.015, .04, .18), sill=.44, pane=1.8, door=.22)),
    403735937: dict(wall="render", tint=(.95, .94, .90), floors=1, bays=2, window="leaded", size=(1.85, 1.25), lintel="none", timber=True,
                    top="gable", gables=2, roof="tiles", chimneys=1,
                    shop=dict(paint=(.06, .045, .035), stall_colour=(.46, .42, .32), fascia=(.06, .045, .035), text=WHITE, sill=.74, pane=.95, door=.82),
                    hanging_sign=dict(pos=.86, v=4.1, size=(.52, .52), shape="round", colour=BLACK, trim=WHITE, text="NatWest", font=4)),
    403735935: dict(wall="brick_red", tint=(.96, .82, .74), floors=1, bays=2, window="sash2", size=(1.04, 1.52), lintel="none",
                    top="eaves", roof="slate", dormers=2, chimneys=1,
                    shop=dict(paint=CREAM, fascia=WHITE, text=(.35, .10, .04), sill=.40, pane=1.6, double=True, door=.5),
                    hanging_sign=dict(pos=.78, v=3.7, size=(.58, .66), colour=WHITE, trim=(.35, .10, .04), text="CAFE", icon="cup", font=1)),

    # --- Existing western landmarks already matched ---
    403694864: dict(wall="brick_old", floors=1, bays=4, lintel="keystone", shop=None),
    402531507: dict(wall="brick_red", floors=2, bays=4, lintel="keystone", roof="slate"),
    295058588: dict(wall="render", tint=(.93, .90, .82), floors=2, bays=4, timber=True, window="leaded", lintel="none", top="gable", gables=2, size=(1.5, 1.2)),
    403735956: dict(wall="render", tint=(.95, .94, .90), floors=1, bays=4, lintel="none", timber=True, window="casement", size=(1.4, 1.1), top="gable", gables=3),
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
    (381832528, 15): dict(wall="brick_red", tint=(1.00, .86, .78), floors=1, bays=4, window="casement", size=(1.55, 1.25), lintel="none", top="parapet", roof="tiles", chimneys=0,
                          shop=dict(paint=WHITE, fascia=CREAM, text=(.06, .04, .02), folding=True, trade="pub")),
    (381832528, 13): dict(wall="brick_red", tint=(1.00, .86, .78), floors=1, bays=1, window="casement", size=(1.3, 1.2), lintel="none", top="parapet", roof="tiles", chimneys=0,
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
                          top="dutch", gables=2, string=True, cornice="dentil", panels="arches", hopper=True, roof="tiles", chimneys=1,
                          shop=dict(paint=BLACK, inner_paint=WHITE, fascia=BLACK, text=WHITE, arcade=True, posts=2)),
    (403735923, 8): dict(wall="brick_red", tint=(.98, .82, .74), floors=2, bays=4, window="sash", size=(1.05, 1.50), lintel="arch",
                         top="parapet", roof="tiles", hopper=True, chimneys=1,
                         shop=dict(paint=WHITE, fascia=(.005, .04, .22), text=WHITE, sill=.42, pane=1.8, double=True, door=.5)),
    # East corner of Moss Lane (403735922): Clarke Gammon Wellers (edge 1) + Solaris (edge 2).
    (403735922, 1): dict(wall="brick_red", tint=(.98, .82, .74), floors=2, bays=2, window="sash", size=(1.05, 1.55), lintel="arch", top="eaves", cornice="dentil", roof="tiles", chimneys=1,
                         shop=dict(paint=(.12, .07, .04), fascia=CREAM, text=(.06, .04, .02), sill=.44, pane=1.5, door=.8, trade="estate_agent"),
                         hanging_sign=dict(pos=.42, v=4.8, size=(.48, .58), colour=CREAM, trim=(.12, .07, .04), text="CLARKE\nGAMMON", icon="house", font=5)),
    (403735922, 2): dict(wall="brick_red", tint=(.98, .82, .74), floors=2, bays=1, window="sash", size=(1.05, 1.55), lintel="arch", top="eaves", cornice="dentil", roof="tiles", chimneys=0,
                         shop=dict(paint=ROYAL_BLUE, fascia=WHITE, text=ROYAL_BLUE, sill=.44, pane=1.5, door=.5, trade="beauty")),
    # Boots (403694894): red-brick corner annex on Moss Lane (edge 6) + main white roughcast facade (edge 4).
    (403694894, 6): dict(wall="brick_red", tint=(.95, .82, .76), floors=1, bays=1, window="casement", size=(.95, 1.15), lintel="none", top="eaves", roof="tiles", shop=None, chimneys=0),
}


def paints(name, rng):
    for brand, (paint, fascia, text) in BRANDS.items():
        if name.startswith(brand):
            return dict(paint=paint, fascia=fascia, text=text)
    paint, fascia, text = rng.choice(SHOP_PAINTS)
    return dict(paint=paint, fascia=fascia, text=text)


def _trade(tags):
    for key in ("shop", "amenity", "office", "tourism", "disused:shop"):
        if key in tags:
            return tags[key]
    return ""


def choose(front):
    """A Style for one street front."""
    tags, rng = front["tags"], random.Random(front["id"])
    eaves, width = front["eaves"], front["width"]
    name = tags.get("name", "")
    trade = _trade(tags)
    trades = bool(trade) or "High Street" in tags.get("addr:street", "") or rng.random() < .6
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
    base_shop = dict(paints(name, rng), sill=rng.choice((.38, .48, .58)), pane=rng.choice((1.1, 1.5, 2.0)), transom=rng.random() < .6, trade=trade)
    s.shop = base_shop if trades else None
    spec = KNOWN_EDGES.get((front["id"], front.get("edge")), KNOWN.get(front["id"], {}))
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
    return s
