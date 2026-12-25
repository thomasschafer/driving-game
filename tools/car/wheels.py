"""Wheels for the parked cars, at a tyre radius of 1, facing +y with the hub at the origin."""
import numpy as np

import parts as P
from surface import Surface, polygon_sdf, smax, smin

HALF = .325  # Half the tyre's width


def tyre(rim, segments=36):
    w = HALF
    side = [(rim, w - .07), (rim + .03, w - .02), (rim + .10, w), (.90, w - .012), (.965, w - .05), (.995, w - .11)]
    grooves = [(.997, .10), (.975, .095), (.975, .065), (1.0, .06), (1.0, 0)]
    half = side + grooves
    return P.lathe((half + [(r, -y) for r, y in reversed(half[:-1])])[::-1], segments, 40)


def barrel(rim):
    """The rim's bright lip, its inside, and what's behind the spokes."""
    w = HALF
    return {
        "lip": P.lathe([(rim + .035, w - .06), (rim + .03, w - .022), (rim + .005, w - .012), (rim - .020, w - .020), (rim - .03, w - .06), (rim - .045, w - .20)], 36, 40),
        "well": P.lathe([(rim - .045, w - .20), (rim - .05, -.10), (.0001, -.10)], 28),
        "disc": P.lathe([(.44, -.01), (.44, .03), (.22, .03), (.20, .08), (.0001, .08)], 24),
    }


def face(outline, dish, thick, rim, cell=.022, rounding=.022):
    """
    A cast wheel face: a plate that follows `dish` (radius -> depth of its outer surface) wherever `outline`, a signed distance
    over points in the wheel's plane, is negative.
    """
    lift = 1.0  # Surface snaps vertices near y = 0 on to that plane.

    def f(x, y, z):
        r = np.hypot(x, z)
        flat = outline(np.stack([np.ravel(np.broadcast_to(x, r.shape)), np.ravel(np.broadcast_to(z, r.shape))], 1)).reshape(r.shape)
        top = y - lift - dish(r)
        return smax(smax(top, flat, rounding), np.maximum(-top - thick, r - rim), .004)

    s = Surface(f, (-rim - .03, lift - .16, -rim - .03), (rim + .03, lift + HALF + .05, rim + .03), cell, "x")
    v, n, t = s.parts()["x"]
    return v - [0, lift, 0], n, t


def turned(q, count, offset=0.0):
    """Folds points round the hub on to one spoke, which points along +x."""
    r, a = np.hypot(q[:, 0], q[:, 1]), np.arctan2(q[:, 1], q[:, 0]) - offset
    step = 2 * np.pi / count
    a = (a + step / 2) % step - step / 2
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


def spokes(count, half, hub, rim, offset=0.0, web=.06):
    """`half` lists (radius, half-width) along a spoke."""
    outline = [(x, w) for x, w in half] + [(x, -w) for x, w in reversed(half)]

    def f(q):
        r = np.hypot(q[:, 0], q[:, 1])
        d = polygon_sdf(turned(q, count, offset), outline)
        return smin(smin(d, r - hub, web), rim - .045 - r, web)
    return f


def dome(points):
    x, y = np.array(points).T
    from scipy.interpolate import PchipInterpolator
    g = PchipInterpolator(x, y)
    return lambda r: g(np.clip(r, x[0], x[-1]))


def cap(depth, r=.095):
    return P.lathe([(r, depth - .03), (r * .97, depth + .012), (r * .75, depth + .022), (.0001, depth + .025)], 16)


def nuts(count, r, depth, size=.022):
    out = []
    for i in range(count):
        a = 2 * np.pi * (i + .5) / count
        out.append(P.moved(P.lathe([(size, -.03), (size * .9, .012), (.0001, .014)], 6), np.array([[1, 0, 0, r * np.cos(a)], [0, 1, 0, depth], [0, 0, 1, r * np.sin(a)], [0, 0, 0, 1]], float)))
    return out


def assemble(rim, plate, metal, lip=None, extras=()):
    b = barrel(rim)
    return [("tyre", tyre(rim)), (lip or metal, b["lip"]), ("under", b["well"]), ("disc", b["disc"]), (metal, plate), *extras]


def five():
    """Five broad spokes, as on most mid-range cars."""
    rim, dish = .70, dome([(0, .17), (.12, .175), (.35, .235), (.62, .285), (.70, .295)])
    outline = spokes(5, [(.05, .105), (.30, .080), (.50, .088), (.74, .125)], .17, rim)
    slot = lambda q: polygon_sdf(turned(q, 5), [(.30, .012), (.60, .032), (.60, -.032), (.30, -.012)])
    plate = face(lambda q: smax(outline(q), -slot(q), .02), dish, .085, rim)
    return assemble(rim, plate, "alloy", extras=[("lamp_black", cap(.175)), *[("disc", n) for n in nuts(5, .125, .175, .014)]])


def ten():
    """Five pairs of slim spokes."""
    rim, dish = .72, dome([(0, .19), (.14, .195), (.40, .25), (.64, .292), (.72, .30)])
    one = spokes(5, [(.05, .040), (.40, .031), (.76, .036)], .15, rim, .20)
    other = spokes(5, [(.05, .040), (.40, .031), (.76, .036)], .15, rim, -.20)
    plate = face(lambda q: smin(one(q), other(q), .03), dish, .07, rim, .020, .016)
    return assemble(rim, plate, "alloy", extras=[("lamp_black", cap(.195, .085))])


def blades():
    """Dark five-spoke wheel with machined-looking wedge spokes, for the smarter SUVs."""
    rim, dish = .73, dome([(0, .20), (.15, .205), (.40, .245), (.64, .29), (.73, .30)])
    outline = spokes(5, [(.05, .06), (.30, .055), (.55, .10), (.77, .19)], .15, rim)
    hole = lambda q: polygon_sdf(turned(q, 5), [(.46, .0), (.66, .085), (.66, -.085)])
    plate = face(lambda q: smax(outline(q), -hole(q), .02), dish, .08, rim, .021, .012)
    fan = face(spokes(5, [(.05, .02), (.45, .022), (.78, .03)], .10, rim, np.pi / 5), lambda r: dish(r) - .035, .06, rim, .024, .012)
    return assemble(rim, plate, "alloy", "dark_alloy", [("dark_alloy", fan), ("lamp_black", cap(.205, .085))])


def steel():
    """A steel wheel behind a silver plastic trim."""
    rim, dish = .665, dome([(0, .225), (.10, .225), (.22, .255), (.45, .285), (.60, .285), (.665, .265)])
    hole = lambda q: polygon_sdf(turned(q, 8), [(.34, .032), (.53, .088), (.55, .0), (.53, -.088), (.34, -.032)], .02)
    ring = lambda q: np.abs(np.hypot(q[:, 0], q[:, 1]) - .215) - .006
    plate = face(lambda q: -smin(hole(q), ring(q) + .02, .001), dish, .05, rim - .004, .021, .016)
    return assemble(rim, plate, "wheel_trim", "trim", [("wheel_trim", cap(.215, .10))])


def van():
    """A bare painted steel wheel with round holes and a plastic hub cap."""
    rim, dish = .66, dome([(0, .13), (.20, .13), (.28, .165), (.40, .165), (.50, .10), (.60, .12), (.66, .16)])
    hole = lambda q: np.hypot(turned(q, 10)[:, 0] - .455, turned(q, 10)[:, 1] * .8) - .048
    plate = face(lambda q: -hole(q), dish, .05, rim, .022, .012)
    return assemble(rim, plate, "satin", "satin", [("worn", P.lathe([(.23, .12), (.225, .19), (.16, .225), (.0001, .235)], 18)), *[("disc", n) for n in nuts(5, .30, .165, .03)]])


def bus():
    """A 17.5-inch commercial steel bus wheel with eight cooling holes, heavy nut ring and deep centre hub."""
    rim, dish = .63, dome([(0, .09), (.20, .09), (.28, .12), (.42, .125), (.51, .065), (.58, .10), (.63, .165)])
    hole = lambda q: np.hypot(turned(q, 8)[:, 0] - .445, turned(q, 8)[:, 1] * .85) - .052
    plate = face(lambda q: -hole(q), dish, .055, rim, .022, .012)
    hub = P.lathe([(.225, .09), (.220, .195), (.185, .235), (.125, .248), (.0001, .250)], 20)
    return assemble(rim, plate, "wheel_trim", "wheel_trim", [("satin", hub), *[("disc", n) for n in nuts(8, .295, .135, .026)]])


WHEELS = {"five": five, "ten": ten, "blades": blades, "steel": steel, "van": van, "bus": bus}


def distant(radius):
    """A wheel in a few triangles."""
    return [("tyre", P.lathe([(.68, HALF - .02), (.96, HALF - .02), (1.0, HALF - .10), (1.0, -HALF)][::-1], 12)), ("wheel_trim", P.lathe([(.68, HALF - .02), (.45, HALF - .06), (.0001, HALF - .08)], 10))]
