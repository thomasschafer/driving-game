"""Volvo EX90 (2026 model year) body, in metres: x forward from mid-wheelbase, y left, z up from the ground."""
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline

from surface import Surface, polygon_sdf, polyline_sdf, smax, smin

AXLE = 2.985 / 2
WHEEL_Z = 0.382
ARCH = 0.437


def curve(points, smooth=False):
    x, y = np.array(sorted(points)).T
    f = (CubicSpline if smooth else PchipInterpolator)(x, y)
    lo, hi = x[0], x[-1]
    return lambda q: f(np.clip(q, lo, hi))


# Half-width along the car, and how it changes with height below the windows.
plan = curve([(-2.7, .925), (-2.3, .955), (-1.5, .976), (-.6, .966), (.4, .964), (1.45, .978), (1.9, .965), (2.45, .915)])
flank = curve([(.15, -.075), (.24, -.045), (.32, -.028), (.40, -.036), (.50, -.038), (.62, -.014), (.74, -.002), (.86, .004),
               (.98, .000), (1.08, -.012), (1.16, -.032), (1.23, -.062), (1.32, -.115), (1.45, -.21)])
bonnet = curve([(-3, 1.318), (-2, 1.305), (-1, 1.275), (0, 1.25), (.9, 1.232), (1.2, 1.208), (1.5, 1.170), (1.8, 1.118), (2.05, 1.058), (2.25, .985), (2.36, .915), (2.5, .80)])
nose = curve([(.15, 2.26), (.21, 2.33), (.30, 2.378), (.42, 2.392), (.55, 2.392), (.70, 2.383), (.86, 2.364), (.98, 2.33), (1.15, 2.2)])
nose_plan = curve([(0, 0), (.3, .016), (.5, .05), (.7, .118), (.82, .19), (.92, .29), (1.0, .42)])
tail = curve([(.15, -2.36), (.22, -2.46), (.30, -2.565), (.42, -2.632), (.52, -2.628), (.60, -2.606), (.70, -2.584), (.78, -2.570), (.93, -2.556),
              (.985, -2.560), (1.02, -2.576), (1.10, -2.583), (1.20, -2.580), (1.232, -2.566), (1.29, -2.560), (1.33, -2.53), (1.40, -2.48)])
tail_plan = curve([(0, 0), (.4, .018), (.6, .045), (.75, .085), (.86, .15), (.93, .235), (1.0, .37)])
# Cabin.
roof = curve([(-2.6, 1.612), (-2.3, 1.650), (-1.9, 1.688), (-1.4, 1.718), (-.8, 1.734), (-.3, 1.733), (.1, 1.708), (.4, 1.655), (.7, 1.56)])
cabin_side = curve([(1.0, .895), (1.15, .882), (1.25, .858), (1.4, .806), (1.55, .744), (1.66, .692), (1.75, .635)])
cabin_plan = curve([(-2.6, -.075), (-2.2, -.052), (-1.6, -.022), (-1.0, -.004), (-.3, 0), (.4, -.008), (.9, -.03), (1.3, -.06)])
screen = curve([(1.0, 1.36), (1.13, 1.165), (1.3, .905), (1.45, .665), (1.58, .43), (1.68, .215), (1.76, .02)])
back_glass = curve([(1.1, -2.60), (1.26, -2.535), (1.34, -2.49), (1.45, -2.422), (1.56, -2.348), (1.65, -2.285), (1.76, -2.20)])


def wheel_distance(x, z):
    return np.minimum(np.hypot(x - AXLE, z - WHEEL_Z), np.hypot(x + AXLE, z - WHEEL_Z))


def lower_body(x, y, z):
    a = np.abs(y)
    lip = .016 * np.exp(-(((wheel_distance(x, z) - ARCH) / .055) ** 2)) * (z > .1)
    side = a - (plan(x) + flank(z) + lip)
    top = z - (bonnet(x) - .10 * a ** 2 + .035 * np.exp(-(((a - .70) / .16) ** 2)) * np.clip((x - .6) / .6, 0, 1))
    front = x - (nose(z) - nose_plan(a))
    # The lower bumper is cut away towards its corners.
    rear = (tail(z) + tail_plan(a) + .55 * np.clip((.42 - z) / .23, 0, 1) * np.clip((a - .50) / .45, 0, 1) ** 1.5) - x
    f = smax(side, top, .075)
    f = smax(f, front, .045)
    f = smax(f, rear, .04)
    return smax(f, .19 - z, .03)


def cabin(x, y, z):
    a = np.abs(y)
    side = (a - (cabin_side(z) + cabin_plan(x))) * .93
    top = z - (roof(x) - .075 * (a / .62) ** 2.4 * .62)
    front = (x - (screen(z) - .20 * (a / .75) ** 2.2)) * .56
    rear = ((back_glass(z) + .115 * (a / .75) ** 2.4) - x) * .84
    f = smax(side, top, .05)
    f = smax(f, front, .035)
    f = smax(f, rear, .03)
    under = roof(x) - .075 * (a / .62) ** 2.4 * .62 - .042
    spoiler = smax(smax(z - under - .042, under - z, .012), smax(-2.455 + .10 * (a / .62) ** 2.5 - x, smax(x + 1.9, a - (cabin_side(1.655) + cabin_plan(x) + .004), .02), .02), .014)
    return smin(f, spoiler, .01)


def body(x, y, z):
    f = smin(lower_body(x, y, z), smax(cabin(x, y, z), 1.05 - z, .02), .035)
    a = np.abs(y)
    arch = smax(wheel_distance(x, z) - ARCH, .52 - a, .03)
    return smax(f, -arch, .009)


# Detail outlines. Side: (x, z). Rear and front: (|y|, z). Top: (x, |y|).
def side(field, y_min=.4):
    return lambda p: np.maximum(field(p[:, [0, 2]]), y_min - p[:, 1])


def rear(field, x_max=-2.05):
    return lambda p: np.maximum(field(p[:, [1, 2]]), p[:, 0] - x_max)


def front(field, x_min=1.75):
    return lambda p: np.maximum(field(p[:, [1, 2]]), x_min - p[:, 0])


def above(field, z_min=1.0):
    return lambda p: np.maximum(field(p[:, [0, 1]]), z_min - p[:, 2])


def poly(points, r=0.0):
    return lambda q: polygon_sdf(q, points, r)


def line(points, w):
    return lambda q: polyline_sdf(q, points, w)


def mirrored(points):
    """An outline that crosses the centre line, given its y >= 0 half from bottom to top."""
    return [(-y, z) for y, z in reversed(points)] + list(points)


def both(points):
    """The same for a (x, y) outline seen from above, given its y >= 0 half."""
    return list(points) + [(x, -y) for x, y in reversed(points) if y > 0]


WINDOWS = [(1.02, 1.205), (.90, 1.285), (.62, 1.445), (.36, 1.555), (.10, 1.628), (-.20, 1.660), (-.7, 1.664), (-1.2, 1.648),
           (-1.65, 1.612), (-1.90, 1.572), (-2.01, 1.50), (-2.15, 1.340), (-2.135, 1.285), (-2.04, 1.262), (-1.2, 1.226), (0, 1.204)]
FRONT_GLASS = [(.70, 1.226), (.70, 1.365), (.60, 1.425), (.35, 1.532), (.10, 1.603), (-.015, 1.622), (-.075, 1.226)]
REAR_GLASS = [(-.155, 1.228), (-.115, 1.634), (-.7, 1.640), (-1.005, 1.630), (-1.10, 1.248)]
QUARTER_GLASS = [(-1.165, 1.250), (-1.075, 1.627), (-1.64, 1.590), (-1.88, 1.549), (-1.98, 1.480), (-2.110, 1.340), (-2.10, 1.303), (-2.02, 1.284)]
FRONT_DOOR = [(1.06, 1.26), (.985, 1.0), (.965, .62), (.90, .42), (.83, .335), (-.12, .335), (-.135, 1.26)]
REAR_DOOR = [(-.12, 1.26), (-.12, .335), (-.93, .335), (-.945, .50), (-1.02, .70), (-1.15, .85), (-1.20, 1.0), (-1.155, 1.26)]
TAILGATE = mirrored([(.70, .735), (.765, .775), (.80, .95), (.80, 1.262), (.80, 1.36), (.70, 1.60), (.63, 1.70), (.0, 1.72)])
REAR_WINDOW = mirrored([(.73, 1.345), (.775, 1.372), (.742, 1.45), (.672, 1.605), (.645, 1.628), (.0, 1.640)])
REAR_CLEAR = mirrored([(.55, 1.375), (.60, 1.40), (.575, 1.52), (.54, 1.565), (.50, 1.580), (.0, 1.588)])
TAIL_LAMP = [(.775, 1.285), (1.05, 1.285), (1.05, .945), (.60, .928), (.50, .985), (.785, 1.008), (.79, 1.225)]
TAIL_GLOW = [(.80, 1.262), (.895, 1.258), (.918, 1.225), (.912, 1.0), (.885, .966), (.80, .958), (.585, .950)]
TAIL_GLOW_LOW = [(.76, .985), (.60, .972)]
PLATE_RECESS = mirrored([(.665, .452), (.525, .668), (.0, .668)])
BONNET = [(1.27, 0), (1.27, .30), (1.16, .62), (1.02, .875), (1.3, .880), (1.7, .842), (2.02, .775), (2.17, .62), (2.262, .40), (2.30, .20), (2.305, 0)]
WINDSCREEN = [(1.20, 0), (1.17, .35), (1.03, .69), (.90, .80), (.60, .728), (.31, .668), (.32, .4), (.355, 0)]
GLASS_ROOF = [(.345, 0), (.31, .4), (.275, .640), (-.4, .628), (-1.2, .610), (-1.72, .585), (-1.76, .4), (-1.77, 0)]
HEADLAMP = [(.955, 1.035), (.895, 1.028), (.845, .925), (.60, .872), (.575, .845), (.62, .808), (.86, .792), (1.05, .785), (1.05, 1.035)]
HEAD_GLOW = [(.63, .846), (.845, .872), (.905, .985)]
HEAD_GLOW_LOW = [(.66, .823), (.93, .828)]
RUNNING_LIGHT = [(.905, .52), (.955, .525), (.965, .73), (.93, .745), (.90, .72)]
GRILLE = mirrored([(.60, .225), (.745, .245), (.735, .285), (.585, .485), (.535, .515), (.0, .515)])
PAINT = ("paint",)


def stripes(q, axis, pitch, width):
    """Bars repeating along one axis, as a signed distance."""
    return np.abs((q[:, axis] / pitch + .5) % 1 - .5) * pitch - width / 2


def build(cell):
    s = Surface(body, (-2.72, 0.0, .15), (2.5, 1.06, 1.8), cell, "paint")
    lamps = lambda q: np.minimum(polygon_sdf(q, [(.48, .92), (1.1, .92), (1.1, 1.60), (.65, 1.60)]), polygon_sdf(q, [(.55, .50), (1.1, .50), (1.1, 1.06), (.55, 1.06)]))
    s.refine(lambda p: np.maximum(lamps(p[:, [1, 2]]), 2.0 - np.abs(p[:, 0])), min(cell, .0065))
    # Wheel wells and underside.
    s.paint(lambda p: np.maximum(wheel_distance(p[:, 0], p[:, 2]) - ARCH - .004, p[:, 1] - (plan(p[:, 0]) + flank(p[:, 2]) - .004)), "trim")
    s.paint(lambda p: p[:, 2] - .232, "trim", 0, PAINT)
    # Sills: gloss black with a bright strip above.
    s.paint(side(poly([(1.12, .15), (1.12, .318), (-1.12, .318), (-1.12, .15)])), "gloss", .004, PAINT)
    s.paint(side(poly([(1.1, .318), (1.1, .336), (-1.1, .336), (-1.1, .318)])), "chrome", 0, PAINT)
    # Side glazing.
    s.paint(side(poly(WINDOWS, .02)), "gloss", .004, PAINT)
    for glass in (FRONT_GLASS, REAR_GLASS, QUARTER_GLASS):
        s.paint(side(poly(glass, .015)), "glass" if glass is FRONT_GLASS else "glass_dark", .007, ("gloss",))
    # Windscreen and glass roof.
    s.paint(above(poly(both(WINDSCREEN), .02)), "gloss", .003, PAINT)
    inner = [(1.135, 0), (1.105, .35), (.985, .665), (.88, .725), (.60, .668), (.355, .60), (.365, .4), (.395, 0)]
    s.paint(above(poly(both(inner), .02)), "glass", .003, ("gloss",))
    s.paint(above(poly(both(GLASS_ROOF), .02), 1.5), "gloss", .003, PAINT)
    # Back of the car, from the top down.
    s.paint(rear(poly(REAR_WINDOW, .02)), "gloss", .003, PAINT)
    s.paint(rear(poly(REAR_CLEAR, .03)), "glass_dark", .003, ("gloss",))
    pillar = poly([(.735, 1.385), (.768, 1.385), (.694, 1.575), (.664, 1.575)])
    s.paint(rear(lambda q: np.maximum(pillar(q), stripes(q, 1, .0225, .0125))), "tail_glow", .005, ("gloss",))
    s.paint(rear(poly(mirrored([(.80, 1.236), (.80, 1.286), (.0, 1.290)]))), "gloss", .012, PAINT)
    s.paint(rear(poly(TAIL_LAMP, .012), -2.12), "lamp_dark", .004, PAINT)
    s.paint(rear(line(TAIL_GLOW, .024), -2.12), "tail_glow", .009, ("lamp_dark",))
    s.paint(rear(line(TAIL_GLOW_LOW, .009), -2.12), "tail_glow", .009, ("lamp_dark",))
    s.paint(rear(poly(PLATE_RECESS, .012)), "gloss", .016, PAINT)
    s.paint(rear(poly([(.625, .638), (.955, .655), (.955, .678), (.60, .672)], .006)), "reflector", .003, PAINT)
    s.paint(rear(lambda q: q[:, 1] - .43, -1.99), "gloss", .004, ("paint", "trim"))
    s.paint(rear(lambda q: np.abs(q[:, 1] - .441 - .012 * (q[:, 0] / .9) ** 4) - .009, -2.0), "chrome", -.004, ("paint", "gloss"))
    # Front of the car.
    s.paint(front(poly(HEADLAMP, .012), 2.0), "lamp_dark", .004, PAINT)
    s.paint(front(lambda q: np.maximum(line(HEAD_GLOW, .026)(q), -stripes(q, 0, .062, .006)), 2.02), "head_glow", .010, ("lamp_dark",))
    s.paint(front(line(HEAD_GLOW_LOW, .012), 2.02), "head_glow", .010, ("lamp_dark",))
    s.paint(front(poly(RUNNING_LIGHT, .012), 2.1), "lamp_dark", .008, PAINT)
    s.paint(front(lambda q: np.maximum(polygon_sdf(q, RUNNING_LIGHT, .012) + .014, stripes(q, 1, .026, .019)), 2.02), "head_glow", .012, ("lamp_dark",))
    s.paint(front(poly(GRILLE, .015)), "gloss", .022, ("paint", "trim"))
    s.paint(front(lambda q: np.maximum(polygon_sdf(q, GRILLE, .015) + .03, np.maximum(stripes(q, 1, .046, .030), q[:, 1] - .43))), "trim", .05, ("gloss",))
    s.paint(front(lambda q: q[:, 1] - .235, 1.99), "gloss", .004, ("paint", "trim"))
    s.paint(front(lambda q: np.abs(q[:, 1] - .243 - .13 * np.clip((q[:, 0] - .72) / .28, 0, 1)) - .009, 1.98), "chrome", -.004, ("paint", "gloss"))
    # Shut lines, last so that they stop at glass and lamps.
    for door in (FRONT_DOOR, REAR_DOOR):
        s.groove(side(poly(door, .02)), .0042, "gap", .014, PAINT)
    s.groove(rear(poly(TAILGATE, .03)), .0045, "gap", .014, PAINT)
    s.groove(above(poly(both(BONNET)), .80), .0045, "gap", .014, PAINT)
    s.groove(side(poly([(-1.42, .915), (-1.42, 1.065), (-1.60, 1.065), (-1.60, .915)], .03)), .003, "gap", .006, PAINT)
    return s
