"""Road signs, name plates, bus stops, post boxes, cabinets, telegraph poles and the level crossing."""
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from furniture import spin
from ground import ISLAND, KERB, polylines
from kit import Frame, flat_polygon, polygons
from parking import BAYS, outline
from plants import shrub, tuft
from roads import Wear, along, left, level_crossings, nearest_street, signal_crossings, stops, unit
from sprites import CUTOUT, GLYPHS, corners
from streets import RANK, frame_at, seeded

GREY, STEEL, POST_RED, WHITE, DARK = (.36, .37, .38), (.20, .215, .22), (.42, .012, .014), (.72, .72, .69), (.02, .021, .023)
ROUND, TRIANGLE = ("30", "keep left", "no waiting"), ("roundabout", "level crossing")


def face(batch, origin, towards, z):
    """Axes for something flat that's looked at from `towards`: u runs to the viewer's right."""
    return Frame(batch, origin, (-towards[1], towards[0]), z)


def board(batch, sprite, at, towards, z, wide, out=.0, back=True):
    """A flat sign with its middle above `at` and its lower edge at height z, with a grey back."""
    tall, f = wide / CUTOUT[sprite][4], face(batch, at, towards, z)
    f.quad("cutout", [(-wide / 2, 0, out), (wide / 2, 0, out), (wide / 2, tall, out), (-wide / 2, tall, out)], uv=corners(CUTOUT, sprite), extra=0.0)
    if not back:
        return tall
    r = face(batch, at, -np.asarray(towards), z)
    if sprite in ROUND:
        shape = [(np.cos(a) * wide * .49, tall / 2 + np.sin(a) * tall * .49) for a in np.linspace(0, 2 * np.pi, 17)[:-1]]
    elif sprite in TRIANGLE:
        shape = [(-wide * .46, tall * .05), (wide * .46, tall * .05), (0, tall * .95)]
    elif sprite == "give way":
        shape = [(0, tall * .05), (wide * .46, tall * .95), (-wide * .46, tall * .95)]
    else:
        shape = [(-wide / 2, 0), (wide / 2, 0), (wide / 2, tall), (-wide / 2, tall)]
    r.polygon("metal", shape, -out + .006, GREY)
    return tall


def pole(batch, at, z, tall, r=.038, tint=GREY):
    spin(batch, "metal", at, z - .05, [(r, 0), (r, tall), (r * .7, tall + .02), (0, tall + .02)], tint, 7)


class Street:
    """Finds room on the pavements and remembers what's been put there."""

    def __init__(self, batch, layout, height, kerb, taken, cars):
        self.batch, self.layout, self.height, self.kerb = batch, layout, height, kerb
        taken_up = unary_union([layout.lanes.buffer(.3), *(Polygon(outline(car, .25)) for car in cars)])
        self.free = layout.walk.difference(layout.solid.buffer(.3)).difference(taken_up)
        # Beside a road without pavements, signs stand on the verge.
        verge = layout.lanes.buffer(1.5).difference(layout.walk.buffer(1)).difference(unary_union([layout.solid.buffer(.3), layout.decks, layout.water.buffer(1)]))
        self.verge = verge.difference(taken_up).difference(unary_union([d[0] for d in layout.drives]))
        shapely.prepare(self.verge)
        shapely.prepare(self.free)
        self.posts = [tuple(p) for p in taken]

    def ground(self, at):
        lift = self.kerb if self.layout.walk.distance(Point(at)) < .05 else 0
        return float(self.height(at)[0]) + lift

    def clear(self, at, radius):
        return (self.free.contains(Point(at)) or self.verge.contains(Point(at))) and all(np.hypot(at[0] - x, at[1] - y) > radius + r + .35 for x, y, r in self.posts) and all(np.hypot(*(at - r[0])) > r[3] + .5 for r in self.layout.ramps)

    def beside(self, p, n, radius=.06, far=7.5, inset=0.0):
        """The first free spot outwards from the road at p, `inset` past the kerb."""
        for out in np.arange(1.5, far, .12):
            at = np.asarray(p) + np.asarray(n) * out
            if self.layout.lanes.distance(Point(at)) > .42 + inset and self.clear(at, radius):
                return at
        return None

    def back(self, p, n, radius=.3):
        """A spot against the back of the pavement."""
        found = None
        for out in np.arange(1.5, 9, .12):
            at = np.asarray(p) + np.asarray(n) * out
            if self.clear(at, radius) and self.layout.lanes.distance(Point(at)) < 2.2:
                found = at
        return found

    def take(self, at, radius):
        self.posts.append((round(float(at[0]), 2), round(float(at[1]), 2), radius))


def sign_post(street, at, towards, signs, low=2.1):
    """Signs one above another on a grey post, the first at the top."""
    z = street.ground(at)
    total = sum(w / CUTOUT[s][4] + .04 for s, w in signs)
    pole(street.batch, at, z, low + total)
    v = low + total
    for sprite, wide in signs:
        v -= wide / CUTOUT[sprite][4] + .04
        board(street.batch, sprite, at + np.asarray(towards) * .05, towards, z + v, wide)
    street.take(at, .06)


def spelt(name):
    return name.upper().replace("SAINT ", "ST ").replace("NOS. 2-6 (EVENS ONLY)", "").strip()


def name_plate(street, name, at, towards):
    """A street name on two short legs, one letter at a time from the alphabet in the atlas."""
    z, side, words = street.ground(at), left(towards), spelt(name)
    tall, face_ = .185, face(street.batch, at, towards, z)
    advance = [GLYPHS[c][1] * tall for c in words]
    text = sum(advance)
    # Long names are set closer together.
    squeeze = min(1, 1.5 / text)
    half = text * squeeze / 2 + .05
    for k in (-1, 1):
        foot = at + side * k * half * .7
        f, r = face(street.batch, foot, towards, z), face(street.batch, foot, -towards, z)
        f.box("metal", -.03, .03, -.05, .60, -.03, .0, DARK, "flrt"), r.rect("metal", -.03, .03, -.05, .60, .03, DARK)
    face_.box("metal", -half - .015, half + .015, .345, .575, -.004, .010, DARK, "flrtb")
    face(street.batch, at, -towards, z).rect("metal", -half - .015, half + .015, .345, .575, .004, GREY)
    face_.quad("cutout", [(-half, .36, .012), (half, .36, .012), (half, .56, .012), (-half, .56, .012)], uv=corners(CUTOUT, "glyph blank"), extra=0.0)
    u = -text * squeeze / 2
    for letter, wide in zip(words, advance):
        wide *= squeeze
        if letter != " ":
            face_.quad("cutout", [(u, .368, .015), (u + wide, .368, .015), (u + wide, .368 + tall, .015), (u, .368 + tall, .015)], uv=corners(CUTOUT, GLYPHS[letter][0]), extra=0.0)
        u += wide
    street.take(at, .5)


def junction_signs(street, gives):
    done = set()
    for g in gives:
        if not g.painted or not street.batch.near(g.node, 20):
            continue
        side = left(-g.out)
        if RANK[g.major["tags"]["highway"]] >= 4 or g.roundabout:
            for k in ((1, -1) if g.roundabout and g.one_way else (1,)):
                at = street.beside(g.at + g.out * .9 + side * k * g.width / 4, side * k)
                if at is not None:
                    sign_post(street, at, g.out, [("give way", .75)])
        name = g.road["tags"].get("name")
        if name and (name, tuple(np.round(g.node))) not in done and not g.roundabout:
            done.add((name, tuple(np.round(g.node))))
            for reach in (4.5, 6, 3, 8):
                p, d = along(g.arm, min(g.arm.length, g.arm.project(Point(g.at)) + reach))
                spots = [(at, k) for k in (1, -1) if (at := street.back(p, left(d) * k, .5)) is not None]
                if spots:
                    at, k = spots[0]
                    # Turned a little from square, so that it reads from the main road.
                    name_plate(street, name, at, unit(-d - left(d) * k * .9))
                    break


def bus_stops(street, world):
    for point in world["points"]:
        tags, at = point["tags"], np.array(point["p"])
        if tags.get("highway") != "bus_stop" or not street.batch.near(at, 12) or street.layout.everything.distance(Point(at)) > 12:
            continue
        line = nearest_street(street.layout, Point(at)).line
        s = line.project(Point(at))
        p, d = along(line, s, 2)
        n = left(d) * (1 if left(d) @ (at - p) > 0 else -1)
        for shift in (0, 2, -2, 4, -4, 6):
            p, d = along(line, s + shift, 2)
            stand = street.beside(p, n)
            if stand is not None:
                break
        else:
            print("no room for the bus stop", tags.get("name"))
            continue
        # Buses come from the right of somebody facing the road.
        coming = -d if left(d) @ n > 0 else d
        z = street.ground(stand)
        pole(street.batch, stand, z, 2.95, .035, STEEL)
        flag = stand + n * .24
        board(street.batch, "bus stop", flag, coming, z + 2.35, .42, .012), board(street.batch, "bus stop", flag, -coming, z + 2.35, .42, .012, False)
        board(street.batch, "timetable", stand, coming, z + 1.15, .26, .045)
        street.take(stand, .06)
        if tags.get("shelter") == "yes":
            for shift in (3.2, 4.6, -3.2, 6):
                q = along(line, s + shift, 2)[0]
                back = street.back(q, n, .5)
                if back is not None and not street.layout.solid.buffer(.2).intersects(LineString([back - d * 1.7, back + d * 1.7])) and abs((back - q) @ n) > 3.4:
                    shelter(street, back - n * .15, -n)
                    break


def shelter(street, at, towards):
    """A glazed bus shelter with its back to the property line."""
    f = face(street.batch, at, towards, street.ground(at))
    for u in (-1.6, 0, 1.6):
        f.box("metal", u - .03, u + .03, 0, 2.35, -.03, .03, DARK, "flr"), f.turned(1).shifted(u=.03, w=u).rect("metal", -.03, .03, 0, 2.35, .03, DARK)
    for u in (-1.6, 1.6):
        f.box("metal", u - .03, u + .03, 0, 2.35, 1.10, 1.16, DARK, "flr")
        for sign in (1, -1):
            side = f.shifted(u=u).turned(sign)
            side.rect("shopglass", min(0, -sign * 1.1), max(0, -sign * 1.1), .25, 2.1, .01)
    f.rect("shopglass", -1.57, 1.57, .25, 2.1, 0)
    f.box("metal", -1.75, 1.75, 2.35, 2.45, -.12, 1.35, DARK, "flrtb")
    f.box("metal", -1.2, 1.2, .52, .56, .10, .38, STEEL, "ftb")
    f.shifted(u=1.18, w=.02).quad("cutout", [(-.2, 1.0, 0), (.12, 1.0, 0), (.12, 1.48, 0), (-.2, 1.48, 0)], uv=corners(CUTOUT, "timetable"), extra=0.0)
    street.take(at + left(towards) * 1.6, .1), street.take(at - left(towards) * 1.6, .1)


def post_boxes(street, world):
    for point in world["points"]:
        tags, at = point["tags"], np.array(point["p"])
        if not street.batch.near(at) or street.layout.everything.distance(Point(at)) > 22 or not (tags.get("amenity") == "post_box" or tags.get("booth") == "K6"):
            continue
        spot = next((q for r in np.arange(0, 5, .4) for a in np.arange(0, 6.28, .5) if street.clear(q := at + [np.cos(a) * r, np.sin(a) * r], .3)), None)
        if spot is None:
            print("no room for", tags.get("ref") or tags.get("booth"))
            continue
        z = street.ground(spot)
        line = nearest_street(street.layout, Point(spot)).line
        towards = unit(np.array(line.interpolate(line.project(Point(spot))).coords[0]) - spot)
        if tags.get("booth"):
            kiosk(street, spot, z, towards)
        elif tags.get("post_box:type") == "wall":
            pole(street.batch, spot, z, 1.0, .05, DARK)
            face(street.batch, spot, towards, z).box("paint", -.16, .16, .85, 1.45, -.14, .14, POST_RED), face(street.batch, spot, -towards, z).rect("paint", -.16, .16, .85, 1.45, .14, POST_RED)
            face(street.batch, spot, towards, z).rect("plain", -.10, .10, 1.30, 1.335, .145, (.005, .005, .005))
        else:
            spin(street.batch, "paint", spot, z, [(.24, 0), (.24, .14), (.225, .16)], DARK, 18)
            spin(street.batch, "paint", spot, z, [(.225, .16), (.225, 1.32), (.255, 1.36), (.255, 1.42), (.22, 1.50), (.12, 1.56), (0, 1.58)], POST_RED, 18)
            f = face(street.batch, spot, towards, z)
            f.rect("plain", -.12, .12, 1.18, 1.215, .232, (.004, .004, .004)), f.quad("cutout", [(-.07, .92, .232), (.07, .92, .232), (.07, 1.10, .232), (-.07, 1.10, .232)], uv=corners(CUTOUT, "timetable"), extra=0.0)
            f.box("paint", -.15, .15, 1.215, 1.245, .20, .26, POST_RED, "ftlrb")
        street.take(spot, .3)


def kiosk(street, at, z, towards):
    """A red K6 telephone box."""
    for way in (towards, -towards, left(towards), -left(towards)):
        f = face(street.batch, at, way, z)
        f.box("paint", -.45, .45, 0, .28, .38, .45, POST_RED, "ft"), f.box("paint", -.45, -.34, .28, 2.05, .38, .45, POST_RED, "fr"), f.box("paint", .34, .45, .28, 2.05, .38, .45, POST_RED, "fl")
        f.rect("glass", -.34, .34, .28, 2.0, .40, (1, 1, 1), extra=.31)
        for v in np.linspace(.28, 2.0, 9)[1:-1]:
            f.rect("paint", -.34, .34, v - .012, v + .012, .415, POST_RED)
        for u in (-.22, .22):
            f.rect("paint", u - .012, u + .012, .28, 2.0, .415, POST_RED)
        f.box("paint", -.45, .45, 2.0, 2.28, .38, .46, POST_RED, "ftb"), f.rect("plain", -.30, .30, 2.08, 2.20, .465, (.62, .60, .52))
        f.quad("paint", [(-.46, 2.28, .46), (.46, 2.28, .46), (.18, 2.46, .18), (-.18, 2.46, .18)], POST_RED)


def cabinets(street):
    """Green telephone and broadband cabinets against the back of the pavement."""
    for road in street.layout.streets:
        places = road.rng("cabinets")
        s = places.uniform(40, 90)
        while s < road.line.length - 10:
            p, d = along(road.line, s)
            rng = road.rng("cabinet", round(s, 1))
            s += places.uniform(95, 170)
            if not street.batch.near(p) or street.layout.town.distance(Point(p)) < 12:
                continue
            n = left(d) * rng.choice((1, -1))
            at = street.back(p, n, .4)
            if at is None:
                continue
            wide, tall, deep = rng.choice(((.75, 1.25, .36), (1.2, 1.55, .42), (.6, .95, .32)))
            green = (.035, .062, .042)
            f = face(street.batch, at - n * .05, -n, street.ground(at))
            f.box("paint", -wide / 2, wide / 2, 0, tall, -deep / 2, deep / 2, green, "lrt"), f.box("concrete", -wide / 2 - .05, wide / 2 + .05, -.1, .05, -deep / 2, deep / 2 + .05, (.7, .68, .64), "flrt")
            f.rect("paint", -wide / 2, wide / 2, .05, tall, deep / 2, green), f.rect("plain", -.004, .004, .1, tall - .05, deep / 2 + .003, (.01, .015, .01))
            f.quad("cutout", [(-wide * .38, tall * .70, deep / 2 + .005), (-wide * .08, tall * .70, deep / 2 + .005), (-wide * .08, tall * .9, deep / 2 + .005), (-wide * .38, tall * .9, deep / 2 + .005)], uv=corners(CUTOUT, "louvres"), extra=0.0)
            street.take(at, .45)


# Where the poles are known to stand on one side: (metres along the drive of that name, from and to, side).
POLED = {"nightingale": ((72, 455, 1), (540, 780, -1)), "farncombe": ((128, 400, -1), (440, 820, 1))}


def telegraph(street, world):
    """Wooden poles along the older streets and the lanes, with a wire to the next one and more fanning out to the houses."""
    homes = [(Polygon(b["poly"]), b["eaves"]) for b in world["buildings"]]
    homes = [h for h in homes if h[0].area > 35]
    tree = shapely.STRtree([h[0] for h in homes])
    layout = street.layout
    for name, stretches in POLED.items():
        for start, end, side in stretches:
            poles(street, layout.lines[name], start, end, side, homes, tree, ("poles", name, start))
    for road in layout.streets:
        if road.rank == 3 and road.line.length > 90 and road.rng("poled").random() < .55 and layout.driven.buffer(2).intersection(road.line).length < 30 and layout.town.distance(road.line) > 40:
            poles(street, road.line, 14, road.line.length - 8, road.rng("poled").choice((1, -1, -1)), homes, tree, ("poles", road.id))


def poles(street, line, start, end, side, homes, tree, seed):
    previous, s, places = None, start, seeded(*seed)
    while s < end:
        here, step = s, places.uniform(34, 42)
        s += step
        if not street.batch.near(line.interpolate(here).coords[0], 50):
            continue
        at = None
        for shift in (0, 3, -3, 6, -6, 9):
            p, d = along(line, here + shift)
            at = street.back(p, left(d) * side, .16)
            if at is None:
                at = street.beside(p, left(d) * side, .16, 6, .25) if street.layout.walk.distance(Point(p)) > 6 else None
            if at is not None:
                break
        if at is None:
            previous = None
            continue
        rng = seeded(*seed, round(here, 1))
        z, tall = street.ground(at), rng.uniform(7.6, 8.6)
        top = np.array([*at, z + tall])
        spin(street.batch, "wood", at, z - .1, [(.135, 0), (.12, 2.5), (.095, tall), (0, tall + .03)], (.135, .10, .075), 8)
        f = Frame(street.batch, at, d, z)
        f.box("metal", -.09, .09, 1.9, 2.1, .11, .125, (.55, .5, .1), "f"), f.box("metal", -.3, .3, tall - .35, tall - .29, .09, .14, GREY, "ftblr")
        for v in np.arange(2.6, tall - .6, .4):
            u = .1 if int(v * 10) % 8 else -.1
            f.box("metal", u - .10, u + .10, v, v + .022, -.02, .02, GREY, "ftb")
        street.take(at, .15)
        if previous is not None:
            wire(street.batch, previous, top + [0, 0, -.32], .7)
        previous = top + [0, 0, -.32]
        count = 0
        for i in sorted(tree.query(Point(at).buffer(24), predicate="intersects"), key=lambda i: homes[i][0].distance(Point(at))):
            near = shapely.ops.nearest_points(homes[i][0], Point(at))[0]
            over = LineString([at, near])
            if count < 5 and over.length > 4 and all(j == i or not homes[j][0].intersects(over) for j in tree.query(over)):
                wire(street.batch, np.array([near.x, near.y, max(homes[i][1] - .25, z + 3.2)]), previous, .012 * over.length)
                count += 1


def wire(batch, a, b, sag, r=.011):
    """A hanging wire, thin enough to be drawn as two crossed ribbons."""
    count = max(3, int(np.linalg.norm(b - a) / 7))
    t = np.linspace(0, 1, count + 1)[:, None]
    p = a + (b - a) * t - np.array([0, 0, 1]) * (4 * sag * t * (1 - t))
    d = unit(np.array([b[0] - a[0], b[1] - a[1]]))
    for offset in (np.array([0, 0, r]), np.array([-d[1] * r, d[0] * r, 0])):
        position = np.concatenate([p - offset, p + offset])
        i = np.arange(count)
        quads = np.concatenate([np.column_stack([i, i + 1, i + count + 2]), np.column_stack([i, i + count + 2, i + count + 1])])
        # Seen from both sides.
        batch.add("metal", position, np.tile([0, 0, 1.], (len(position), 1)), np.zeros((len(position), 2)), np.concatenate([quads, quads[:, [0, 2, 1]]]), (.02, .02, .022))


def islands(street, gives):
    """Planting and chevrons on roundabouts, and lit bollards at the tips of the islands that divide the traffic."""
    batch, lanes = street.batch, street.layout.lanes
    rounds = [Polygon(r) for g in polygons(lanes) for r in g.interiors if 4 < Polygon(r).area < ISLAND]
    entries = [g for g in gives if g.roundabout]
    centres = [r for r in rounds if sum(r.distance(Point(g.at)) < 9 for g in entries) >= 3 and r.length ** 2 / r.area < 16]
    for ring in centres:
        c = np.array(ring.centroid.coords[0])
        rng = seeded("island", *np.round(c).tolist())
        for g in entries:
            if ring.distance(Point(g.at)) < 9:
                ahead = unit(c - g.at)
                edge = c - ahead * (np.sqrt(ring.area / np.pi) - 1.3)
                z = float(street.height(edge)[0]) + .08
                for k in (-.55, .55):
                    pole(batch, edge + left(ahead) * k, z, .95)
                board(batch, "chevrons", edge - ahead * .06, -ahead, z + .38, 1.5)
        reach = np.sqrt(ring.area / np.pi) - 2.6
        for k in range(int(reach * 7)):
            a, r = k * 2.4, reach * np.sqrt((k + .5) / (reach * 7))
            at = c + [np.cos(a) * r, np.sin(a) * r]
            sprite = ("shrub", "blue", "pink", "white", "hedge", "red")[k % 6]
            shrub(batch, sprite, at, float(street.height(at)[0]), rng.uniform(.7, 1.3), rng.uniform(.45, .95), rng)
    for island in rounds:
        near = min(centres, key=lambda r: r.distance(island), default=None)
        if near is None or island in centres or near.distance(island) > 14:
            continue
        c = np.array(near.centroid.coords[0])
        core = island.buffer(-.7)
        core = island.buffer(-.4) if core.is_empty else core
        if core.is_empty:
            continue
        ring = np.array(max(polygons(core), key=lambda g: g.area).exterior.coords)
        tip = ring[np.argmax(np.hypot(*(ring - c).T))]
        z = float(street.height(tip)[0]) + .06
        out = unit(tip - c)
        f = face(batch, tip, out, z)
        for way in (out, -out):
            f = face(batch, tip, way, z)
            f.box("plain", -.16, .16, 0, .95, 0, .10, (.78, .77, .70), "flrt"), f.box("plain", -.17, .17, 0, .30, 0, .11, (.75, .52, .03), "flrt")
            f.quad("cutout", [(-.14, .58, .105), (.14, .58, .105), (.14, .86, .105), (-.14, .86, .105)], uv=corners(CUTOUT, "keep left"), extra=0.0)
        street.take(tip, .16)


def light_head(batch, at, z, towards, go=True):
    """Three lights in a black case on a white-edged board."""
    f = face(batch, at, towards, z)
    f.box("plain", -.23, .23, 0, 1.06, .05, .08, (.66, .66, .64), "flrtb"), f.box("plain", -.19, .19, .04, 1.02, .08, .20, (.010, .010, .011), "flrtb")
    face(batch, at, -np.asarray(towards), z).rect("plain", -.23, .23, 0, 1.06, -.05, (.012, .012, .013))
    lit = "green" if go else "red"
    for name, v, dark, bright in (("red", .85, (.10, .008, .008), (.55, .02, .01)), ("amber", .53, (.12, .05, .006), None), ("green", .21, (.006, .07, .045), (.01, .42, .24))):
        circle = [(np.cos(a) * .10, v + np.sin(a) * .10) for a in np.linspace(0, 2 * np.pi, 13)[:-1]]
        f.polygon("lamp" if name == lit else "paint", circle, .204, bright if name == lit else dark)
        f.box("plain", -.12, .12, v + .10, v + .115, .20, .33, (.010, .010, .011), "ftlrb")


def traffic_lights(street, world):
    """Lights on both sides of the road at every stop line, and push buttons at the crossings."""
    layout = street.layout
    for wait in stops(world, layout):
        middle = np.array(wait.line.interpolate(.5, normalized=True).coords[0])
        for side in (1, -1):
            at = street.beside(middle + wait.forward * .9, left(wait.forward) * side, .1, 11)
            if at is not None:
                z = street.ground(at)
                pole(street.batch, at, z, 3.35, .057, DARK), light_head(street.batch, at, z + 2.25, -wait.forward)
                street.take(at, .08)
    for at, d, chord in signal_crossings(world, layout):
        for end, side in ((chord.coords[0], -1), (chord.coords[-1], 1)):
            spot = street.beside(np.array(end) + d * 1.4 - left(d) * side * 1.5, left(d) * side, .1)
            if spot is not None:
                z = street.ground(spot)
                pole(street.batch, spot, z, 1.35, .05, DARK)
                f = face(street.batch, spot, left(d) * side, z)
                f.box("plain", -.09, .09, .95, 1.27, .03, .13, (.58, .42, .03)), f.rect("plain", -.06, .06, 1.10, 1.22, .134, (.01, .01, .01)), f.rect("paint", -.025, .025, 1.0, 1.05, .134, (.5, .5, .5))
                street.take(spot, .08)


def warnings(street, lines):
    """Signs ahead of the roundabouts and the railway, speed limits, and the way to the station."""
    for name, s, sign, signs in (("wey", 268, 1, [("roundabout", .75)]), ("wey", 244, 1, [("to guildford", 1.5)]), ("wey", 118, -1, [("roundabout", .75)]), ("wey", 142, -1, [("to town", 1.5)]),
                                 ("wey", 430, -1, [("roundabout", .75)]), ("wey", 84, 1, [("30", .5)]), ("wey", 398, 1, [("30", .45)]), ("nightingale", 822, 1, [("roundabout", .75)]), ("nightingale", 800, -1, [("30", .45)]),
                                 ("link", 236, 1, [("roundabout", .75)]), ("link", 180, 1, [("to a3100", 1.5)]), ("flambard", 160, 1, [("30", .45)]), ("flambard", 600, -1, [("30", .45)]), ("flambard", 130, -1, [("to milford", 1.5)]),
                                 ("farncombe", 790, 1, [("level crossing", .75)]), ("farncombe", 905, -1, [("level crossing", .75)]), ("farncombe", 730, 1, [("to station", 1.1)]), ("wey", 186, 1, [("fire station", .7)]), ("wey", 214, -1, [("fire station", .7)])):
        if not street.batch.near(lines[name].interpolate(s).coords[0], 14):
            continue
        for shift in (0, 4, -4, 8, -8, 12):
            p, d = along(lines[name], s + shift * sign, 2)
            at = street.beside(p, left(d * sign), .1)
            if at is not None:
                sign_post(street, at, -d * sign, signs, 2.1 if signs[0][1] < 1 else 1.7)
                break
        else:
            print("no room for", signs)


def parking_plates(street, town):
    for start, end, side in BAYS:
        for s in (start + 8, end - 8):
            p, d, n = frame_at(town, s)
            at = street.beside(p, n * side) if street.batch.near(p) else None
            if at is not None:
                sign_post(street, at, -n * side, [("parking", .30)], 2.0)


def level_crossing(street):
    """Lifting barriers, flashing lights and stop lines where the railway crosses the road."""
    batch, layout = street.batch, street.layout
    points = level_crossings(layout)
    if not points:
        return
    wear = Wear(batch, street.height)
    for rail in layout.rails:
        # Rubber panels between and beside the rails.
        deck = rail.intersection(unary_union([layout.lanes, layout.walk]))
        for path in getattr(deck, "geoms", [deck]):
            if path.geom_type == "LineString" and any(path.distance(p) < 1 for p in points):
                count = max(1, round(path.length / 1.8))
                for i in range(count):
                    q, e = along(path, path.length * (i + .5) / count)
                    for off, wide in ((0, 1.42), (1.12, .62), (-1.12, .62)):
                        wear.lay("patch dark", q + left(e) * off, e, path.length / count, wide, 1.0, lift=.010, up=lambda p: np.where(shapely.distance(layout.lanes, shapely.points(p)) < .05, 0, street.kerb))
    ends = []
    for road in layout.streets:
        mine = [p for p in points if road.line.distance(p) < .5]
        if mine:
            where = sorted(road.line.project(p) for p in mine)
            ends += [(road.line, where[0] - 5.2, 1), (road.line, where[-1] + 5.2, -1)]
    for line, s, sign in ends:
        p, d = along(line, s, 2)
        d = d * sign
        paint = lambda shape, tint=(.60, .60, .57): flat_polygon(batch, "marking", shape.intersection(layout.lanes), lambda q: street.height(q) + .006, tint)
        near = p - d * 1.6
        paint(LineString([near, near + left(d) * 3.4]).buffer(.15, cap_style="flat"))
        for k in (-.12, .12):
            run = [along(line, s - sign * a, 2)[0] + left(d) * k for a in (1.5, 8, 15, 22)]
            paint(LineString(run).buffer(.05, cap_style="flat"))
        for side in (1, -1):
            at = street.beside(p, left(d) * side, .3)
            if at is None:
                at = p + left(d) * side * 4.2
            z = street.ground(at)
            f = face(batch, at, -d, z)
            # The light unit: two red lamps over an amber one on a black board with a red and white edge.
            pole(batch, at, z, 2.5, .06)
            f.box("plain", -.50, .50, 1.72, 2.42, .06, .10, (.55, .02, .02), "flrtb"), f.rect("plain", -.45, .45, 1.77, 2.37, .105, (.62, .62, .60)), f.rect("plain", -.40, .40, 1.82, 2.32, .108, (.008, .008, .009))
            for u, v, tint in ((-.20, 2.13, (.16, .006, .006)), (.20, 2.13, (.16, .006, .006)), (0, 1.94, (.20, .09, .005))):
                f.polygon("paint", [(u + np.cos(a) * .095, v + np.sin(a) * .095) for a in np.linspace(0, 2 * np.pi, 13)[:-1]], .114, tint)
            face(batch, at, d, z).rect("metal", -.5, .5, 1.72, 2.42, -.05, GREY)
            board(batch, "another train", at - d * .06, -d, z + 1.28, .62)
            street.take(at, .2)
            # The barrier stands open, almost upright, beside its machine.
            foot = at + left(d) * side * .15 + d * 1.0
            g = face(batch, foot, -d, z)
            g.box("paint", -.24, .24, 0, 1.12, -.3, .3, (.55, .55, .53)), face(batch, foot, d, z).rect("paint", -.24, .24, 0, 1.12, .3, (.55, .55, .53))
            lean = .10 * side
            for k in range(10):
                v0, v1 = .95 + k * .52, .95 + (k + 1) * .52
                tint = (.50, .015, .018) if k % 2 == 0 else (.72, .72, .70)
                for w, flipd in ((.05, False), (-.05, True)):
                    quad = [(-.06 + lean * v0, v0, w), (.06 + lean * v0, v0, w), (.06 + lean * v1, v1, w), (-.06 + lean * v1, v1, w)]
                    g.quad("paint", quad[::-1] if flipd else quad, tint)
                for u, turn in ((-.06, True), (.06, False)):
                    quad = [(u + lean * v0, v0, .05), (u + lean * v0, v0, -.05), (u + lean * v1, v1, -.05), (u + lean * v1, v1, .05)]
                    g.quad("paint", quad[::-1] if turn else quad, tint)
            street.take(foot, .3)


def station(street, world, lines):
    """The name board by the entrance to the station."""
    b = next((b for b in world["buildings"] if b["tags"].get("name") == "Farncombe railway station"), None)
    if b is None:
        return
    line = lines["farncombe"]
    p, d = along(line, line.length - 6, 2)
    if not street.batch.near(p, 25):
        return
    towards_station = unit(np.array(Polygon(b["poly"]).centroid.coords[0]) - p)
    at = next((q for out in np.arange(4, 20, .5) for side in (0, 2, -2, 4, -4, 6, -6) if street.clear(q := p + towards_station * out + left(towards_station) * side, 1.0)), None)
    if at is None:
        print("no room for the station sign")
        return
    z = street.ground(at)
    for k in (-.8, .8):
        pole(street.batch, at + left(d) * k, z, 2.9, .05, STEEL)
    board(street.batch, "station", at - d * .06, -d, z + 2.05, 2.2)
    street.take(at + left(d) * .8, .06), street.take(at - left(d) * .8, .06)


def track(batch, layout, height):
    """Rails, conductor rails and sleepers."""
    street_ = unary_union([layout.lanes, layout.walk])
    shapely.prepare(street_)
    for rail in layout.rails:
        stops = np.linspace(0, rail.length, int(rail.length / 4) + 2)
        spots = [along(rail, s) for s in stops]
        for (p, d), (q, e) in zip(spots[:-1], spots[1:]):
            if not batch.near(p):
                continue
            crossing = street_.distance(Point((p + q) / 2)) < 1.4 and layout.decks.distance(Point((p + q) / 2)) > 1
            shine = (.16, .15, .14) if crossing else (.42, .38, .34)
            zp, zq = (float((height if crossing else height.low)([a])[0]) + (.014 if crossing else .20) for a in (p, q))
            for off, wide, tint in ((.7525, .036, shine), (-.7525, .036, shine), *(() if crossing else ((1.18, .045, (.30, .20, .14)),))):
                a, b = p + left(d) * off, q + left(e) * off
                for k in ((1, -1) if not crossing else ()):
                    x, y = a + left(d) * k * wide, b + left(e) * k * wide
                    n = np.array([*(left(d) * k), 0])
                    quad = np.array([[*x, zp - .15], [*y, zq - .15], [*y, zq], [*x, zp]])
                    batch.add("metal", quad, [n] * 4, np.zeros((4, 2)), [[0, 2, 1], [0, 3, 2]] if k > 0 else [[0, 1, 2], [0, 2, 3]], (.10, .055, .035))
                quad = np.array([[*(a - left(d) * wide), zp], [*(b - left(e) * wide), zq], [*(b + left(e) * wide), zq], [*(a + left(d) * wide), zp]])
                batch.add("metal", quad, [[0, 0, 1]] * 4, np.zeros((4, 2)), [[0, 1, 2], [0, 2, 3]], tint)
        for s in np.arange(.3, rail.length, .74):
            p, d = along(rail, s)
            if batch.near(p, 0) and (street_.distance(Point(p)) > 1.3 or layout.decks.distance(Point(p)) < 1):
                f = Frame(batch, p - left(d) * 1.25, left(d), float(height.low([p])[0]) + .05)
                f.box("plain", 0, 2.5, -.02, .06, -.12, .12, (.30, .28, .25), "ft")


def railway_fence(batch, layout, height):
    """Steel palings along both sides of the railway, wherever nothing else keeps people off it. Returns the lines they stand on."""
    if layout.ballast.is_empty:
        return []
    line = layout.ballast.buffer(2.6).boundary.difference(unary_union([layout.lanes.buffer(3.0), layout.walk.buffer(.6), layout.solid.buffer(.6), layout.decks.buffer(1), layout.water, layout.region.boundary.buffer(.5)]))
    lines = []
    for path in polylines(shapely.line_merge(line)):
        if path.length < 3:
            continue
        path = path.simplify(.1)
        lines.append(path)
        pts = np.array([path.interpolate(s).coords[0] for s in np.linspace(0, path.length, max(2, round(path.length / 2.75) + 1))])
        z = height(pts)
        for p, q, a, b in zip(pts[:-1], pts[1:], z[:-1], z[1:]):
            if not batch.near(p):
                continue
            wide = float(np.linalg.norm(q - p))
            for x, y, lo, hi in ((p, q, a, b), (q, p, b, a)):
                f = Frame(batch, x, y - x, lo)
                f.u = np.array([*(y - x), hi - lo]) / wide
                for v in (.45, 1.45):
                    f.rect("metal", 0, wide, v, v + .06, .012, STEEL)
                if x is p:
                    f.rect("metal", -.05, .05, -.2, 1.85, .02, STEEL)
                    for u in np.arange(.17, wide, .17):
                        f.rect("metal", u - .034, u + .034, .06, 1.8, .025, STEEL)
    return lines


def erect(batch, world, layout, height, gives, taken, cars):
    """Put up everything. Returns new collision circles as (x, y, radius)."""
    street = Street(batch, layout, height, KERB, taken, cars)
    level_crossing(street), traffic_lights(street, world)
    bus_stops(street, world), post_boxes(street, world), warnings(street, layout.lines)
    junction_signs(street, gives), islands(street, gives), station(street, world, layout.lines)
    parking_plates(street, layout.town), telegraph(street, world), cabinets(street)
    track(batch, layout, height)
    return street.posts[len(taken):]
