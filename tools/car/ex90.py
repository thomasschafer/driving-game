"""Volvo EX90 (2026 model year) body, in metres: x forward from mid-wheelbase, y left, z up from the ground."""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from surface import Surface, polygon_sdf, polyline_sdf, smax, smin

AXLE = 2.985 / 2
WHEEL_Z = 0.382
ARCH = 0.452


def curve(points, smooth=False):
    x, y = np.array(sorted(points)).T
    f = (CubicSpline if smooth else PchipInterpolator)(x, y)
    lo, hi = x[0], x[-1]
    return lambda q: f(np.clip(q, lo, hi))


def eased(points, reach):
    """
    A curve whose bending changes gradually over about `reach` metres. Where the bending jumps, reflections kink, which gives
    away a big glossy panel at once.
    """
    f = curve(points)
    x = np.arange(min(p[0] for p in points) - 4 * reach, max(p[0] for p in points) + 4 * reach, reach / 5)
    # Carry the ends on in a straight line, so that easing doesn't flatten them.
    lo, hi = points[0][0] if points[0][0] < points[-1][0] else points[-1][0], max(points[0][0], points[-1][0])
    e = reach / 10
    y = f(x) + np.minimum(x - lo, 0) * (f(lo + e) - f(lo)) / e + np.maximum(x - hi, 0) * (f(hi) - f(hi - e)) / e
    g = CubicSpline(x, gaussian_filter1d(y, 5, mode="nearest"))
    return lambda q: g(np.clip(q, lo, hi))


# Heights and widths are measured from photos with photos.py. First, half-width along the car and how it changes with height.
plan = eased([(-2.7, .80), (-2.45, .845), (-2.2, .888), (-1.95, .930), (-1.7, .960), (-1.4, .974), (-.6, .970), (.4, .966), (1.45, .974), (1.8, .955), (2.1, .915), (2.45, .85)], 0.07)
flank = eased([(.15, -.10), (.24, -.062), (.32, -.042), (.41, -.028), (.50, -.014), (.60, -.006), (.72, -.002), (.82, 0), (.91, -.012),
               (1.0, -.032), (1.10, -.066), (1.17, -.098), (1.215, -.127), (1.26, -.168), (1.32, -.225), (1.45, -.33)], 0.012)
# The scooped lower doors: hollow above the crease at 0.6 m, which catches the light.
scoop = eased([(.38, 0), (.50, -.004), (.575, .002), (.605, .000), (.640, -.009), (.70, -.021), (.78, -.015), (.88, -.004), (.95, 0)], 0.01)
bonnet = eased([(-3, 1.30), (.2, 1.29), (.7, 1.255), (.95, 1.212), (1.2, 1.176), (1.5, 1.130), (1.8, 1.068), (2.05, 1.002), (2.2, .955), (2.31, .905), (2.40, .82), (2.5, .70)], 0.03)
nose = eased([(.15, 2.20), (.24, 2.29), (.32, 2.365), (.40, 2.398), (.52, 2.398), (.64, 2.388), (.70, 2.372), (.80, 2.350), (.88, 2.330), (.96, 2.27), (1.1, 2.1)], 0.012)
nose_plan = eased([(0, 0), (.3, .015), (.43, .042), (.5, .066), (.6, .132), (.7, .222), (.8, .312), (.88, .378), (.93, .435), (.98, .54), (1.02, .70)], 0.012)
# From the bottom: the underside sweeping up, a black blade with a groove above it, a lip, the bumper, and the tailgate with its raised panel.
tail = eased([(.15, -2.30), (.24, -2.40), (.30, -2.47), (.345, -2.535), (.380, -2.585), (.400, -2.599), (.452, -2.613), (.464, -2.606), (.474, -2.606), (.488, -2.621), (.510, -2.625), (.528, -2.617),
              (.56, -2.606), (.69, -2.582), (.745, -2.572), (.810, -2.574), (.835, -2.570), (.858, -2.550), (.92, -2.540), (.957, -2.540), (.980, -2.557), (1.005, -2.5645), (1.05, -2.567), (1.09, -2.566), (1.122, -2.561),
              (1.142, -2.552), (1.156, -2.544), (1.20, -2.538), (1.225, -2.532), (1.25, -2.520), (1.32, -2.48)], .006)
# The same behind the tail lamps, without the tailgate's steps.
corner = eased([(.15, -2.36), (.24, -2.45), (.32, -2.505), (.38, -2.585), (.42, -2.605), (.52, -2.617), (.56, -2.606), (.69, -2.582), (.80, -2.565), (.90, -2.557), (1.05, -2.553), (1.20, -2.538), (1.225, -2.532), (1.25, -2.520), (1.32, -2.48)], .02)
tail_plan = eased([(0, 0), (.3, .012), (.45, .033), (.6, .087), (.7, .140), (.8, .194), (.88, .246), (.93, .315), (.98, .46), (1.02, .62)], 0.012)
# Cabin.
roof = eased([(-2.6, 1.585), (-2.44, 1.618), (-2.18, 1.664), (-1.85, 1.704), (-1.45, 1.727), (-.85, 1.737), (-.3, 1.728), (.1, 1.698), (.35, 1.655), (.7, 1.56)], 0.08)
cabin_side = eased([(1.0, .895), (1.15, .872), (1.25, .845), (1.42, .788), (1.54, .740), (1.62, .702), (1.69, .655), (1.76, .59)], 0.02)
cabin_plan = eased([(-2.6, -.155), (-2.3, -.118), (-2.0, -.080), (-1.6, -.038), (-1.2, -.012), (-.7, 0), (-.2, 0), (.3, -.012), (.8, -.045), (1.2, -.09)], 0.07)
screen = curve([(1.0, 1.34), (1.12, 1.175), (1.19, 1.075), (1.35, .860), (1.45, .715), (1.54, .575), (1.62, .425), (1.69, .24), (1.75, .0)])
back_glass = eased([(1.1, -2.62), (1.257, -2.530), (1.34, -2.480), (1.45, -2.408), (1.56, -2.328), (1.63, -2.272), (1.74, -2.18)], 0.02)


def blend(a, b, t):
    """From a to b as t goes from 0 to 1, easing in and out."""
    t = np.clip(t, 0, 1)
    return a + (b - a) * t * t * (3 - 2 * t)


def wheel_distance(x, z):
    return np.minimum(np.hypot(x - AXLE, z - WHEEL_Z), np.hypot(x + AXLE, z - WHEEL_Z))


def lower_body(x, y, z):
    a = np.abs(y)
    lip = .010 * np.exp(-(((wheel_distance(x, z) - ARCH) / .05) ** 2)) * (z > .1)
    doors = np.clip((1.02 - np.abs(x + .02)) / .28, 0, 1)
    side = a - (plan(x) + flank(z) + lip + scoop(z) * doors * doors * (3 - 2 * doors))
    top = z - (bonnet(x) - .085 * a ** 2 + .028 * np.exp(-(((a - .70) / .15) ** 2)) * np.clip((x - .7) / .6, 0, 1))
    front = x - (nose(z) - nose_plan(a))
    # Behind the tail lamps the corner is one clean sweep up to the pillar, without the tailgate's steps and ledges.
    lamp = blend(corner(z) + tail_plan(a), back_glass(np.maximum(z, 1.25)) + .10 * (a / .70) ** 2.4, (z - .93) / .30)
    rear = blend(tail(z) + tail_plan(a), lamp, (a - .660) / .045) - x
    f = smax(side, top, .055)
    f = smax(f, front, .04)
    f = smax(f, rear, .03)
    # The underside, and the rear bumper's cut-away corners.
    f = smax(f, .262 - z, .025)
    return smax(f, np.where(x < -1.9, (.366 + .75 * (a - .74) - z) * .8, -1), .012)


def cabin(x, y, z):
    a = np.abs(y)
    side = (a - (cabin_side(z) + cabin_plan(x))) * .92
    crown = roof(x) - .048 * (a / .62) ** 2.6
    front = (x - (screen(z) - .20 * (a / .75) ** 2.2)) * .62
    # The window's slope carries on down to a ledge above the tailgate, but not above the tail lamps.
    rear = ((back_glass(blend(z, np.maximum(z, 1.25), (a - .640) / .05)) + .10 * (a / .70) ** 2.4) - x) * .84
    # The roof itself dips away under the spoiler, because a blend of two surfaces in the same place bulges.
    dip = .03 * np.clip((-2.20 - x) / .12, 0, 1) ** 2 * np.clip((.56 - a) / .08, 0, 1)
    f = smax(side, z - crown + dip, .045)
    f = smax(f, front, .03)
    f = smax(f, rear, .02)
    under = crown - .055
    # The spoiler sinks into the roof towards its front, so that no edge shows where they join.
    t = np.clip((x + 2.22) / .27, 0, 1)
    spoiler = smax(smax(z - crown + .02 * t * t * (3 - 2 * t), under - z, .014), smax(-2.40 + .07 * (a / .60) ** 2.5 - x, smax(x + 1.95, a - (cabin_side(1.64) + cabin_plan(x) + .002), .02), .018), .014)
    return smin(f, spoiler, .008)


def body(x, y, z):
    f = smin(lower_body(x, y, z), smax(cabin(x, y, z), 1.08 - z, .02), .028)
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


def soften(points, times=3):
    """Round a line's corners by cutting them, keeping its ends."""
    p = np.array(points, float)
    for _ in range(times):
        q, r = p[:-1] * .75 + p[1:] * .25, p[:-1] * .25 + p[1:] * .75
        p = np.concatenate([p[:1], np.stack([q, r], 1).reshape(-1, 2)[1:-1], p[-1:]])
    return p


def curved(points, reach=.07):
    """A closed outline with its corners turned into smooth bends that start up to `reach` from each corner."""
    p, out = np.array(points, float), []
    for before, at, after in zip(np.roll(p, 1, 0), p, np.roll(p, -1, 0)):
        a, b = before - at, after - at
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        s, e = at + a / la * min(reach, la * .45), at + b / lb * min(reach, lb * .45)
        out += [tuple((1 - t) ** 2 * s + 2 * t * (1 - t) * at + t * t * e) for t in np.linspace(0, 1, 6)]
    return out


def mirrored(points):
    """An outline that crosses the centre line, given its y >= 0 half from bottom to top."""
    return [(-y, z) for y, z in reversed(points) if y > 0] + list(points)


def both(points):
    """The same for a (x, y) outline seen from above, given its y >= 0 half."""
    return list(points) + [(x, -y) for x, y in reversed(points) if y > 0]


WINDOWS = [(.78, 1.178), (.66, 1.292), (.44, 1.418), (.20, 1.518), (-.06, 1.604), (-.28, 1.640), (-.60, 1.655), (-1.0, 1.657), (-1.35, 1.646),
           (-1.65, 1.622), (-1.84, 1.590), (-1.92, 1.545), (-2.055, 1.385), (-2.045, 1.345), (-1.95, 1.322), (-1.63, 1.298), (-1.25, 1.262), (-.30, 1.226)]
FRONT_GLASS = [(.545, 1.212), (.55, 1.335), (.44, 1.392), (.20, 1.492), (-.06, 1.578), (-.22, 1.608), (-.395, 1.620), (-.185, 1.240)]
REAR_GLASS = [(-.375, 1.252), (-.565, 1.628), (-1.0, 1.630), (-1.205, 1.626), (-1.165, 1.280)]
QUARTER_GLASS = [(-1.305, 1.292), (-1.300, 1.620), (-1.64, 1.594), (-1.82, 1.564), (-1.892, 1.530), (-2.012, 1.385), (-2.005, 1.366), (-1.94, 1.348), (-1.63, 1.322)]
FRONT_DOOR = [(.70, 1.30), (.755, 1.16), (.855, 1.06), (.900, .88), (.900, .62), (.885, .40), (-.215, .40), (-.212, .90), (-.290, 1.16), (-.40, 1.40)]
REAR_DOOR = [(-.385, 1.40), (-.275, 1.16), (-.197, .90), (-.200, .40), (-1.02, .40), (-1.045, .56), (-1.10, .70), (-1.20, .80), (-1.315, .865), (-1.325, .98), (-1.375, 1.18), (-1.38, 1.40)]
REAR_BUMPER = [(-3, .935), (-2.36, .906), (-1.93, .855), (-1.70, .795), (-1.70, -.3), (-3, -.3)]
TAILGATE = mirrored([(.578, .744), (.634, .80), (.634, 1.00), (.634, 1.20), (.600, 1.30), (.52, 1.60), (.48, 1.72), (.0, 1.74)])
REAR_WINDOW = mirrored([(.617, 1.240), (.573, 1.459), (.545, 1.546), (.505, 1.566), (.0, 1.573)])
# The clear part rises over the wiper motor in the middle.
REAR_CLEAR = mirrored([(.0, 1.306), (.100, 1.304), (.150, 1.288), (.185, 1.270), (.215, 1.265), (.430, 1.264), (.476, 1.274), (.491, 1.290), (.494, 1.334), (.478, 1.430), (.462, 1.458), (.430, 1.470), (.0, 1.478)])
SPOILER_FIN = mirrored([(.6015, 1.467), (.566, 1.640), (.0, 1.69)])
PILLAR_LAMP = [(.617, 1.239), (.657, 1.239), (.600, 1.465), (.571, 1.465)]
STRIP = mirrored([(.640, 1.147), (.640, 1.181), (.0, 1.196), ])
TAIL_LAMP = [(1.05, 1.180), (.634, 1.180), (.634, 1.146), (.672, 1.142), (.688, 1.122), (.696, .994), (.682, .979), (.410, .961), (.460, .910), (1.05, .908)]
PLATE_RECESS = mirrored([(.553, .528), (.428, .698), (.0, .700)])
REFLECTOR_RED = [(.782, .6575), (.512, .6765), (.494, .6930), (.782, .6645)]
REFLECTOR = [(.802, .652), (.505, .673), (.480, .698), (.800, .668)]
WINDSCREEN = [(1.115, 0), (1.09, .30), (.985, .56), (.885, .715), (.80, .775), (.56, .705), (.335, .640), (.350, .4), (.375, 0)]
WINDSCREEN_CLEAR = [(1.045, 0), (1.02, .30), (.925, .54), (.835, .665), (.77, .705), (.55, .648), (.375, .590), (.385, .4), (.41, 0)]
GLASS_ROOF = [(.365, 0), (.34, .4), (.315, .590), (-.4, .600), (-1.2, .585), (-1.72, .560), (-1.77, .4), (-1.78, 0)]
HEADLAMP = [(.503, .889), (.576, .828), (.765, .828), (.790, .806), (.83, .803), (1.15, .826), (1.15, 1.02), (.905, 1.0), (.80, .963), (.772, .932)]
HEAD_GLOW = [(.555, .864), (.765, .872)]
RUNNING_LIGHT = [(.828, .567), (.888, .552), (.873, .757), (.816, .736)]
GRILLE = mirrored([(.640, .372), (.665, .385), (.605, .46), (.525, .540), (.445, .600), (.0, .616)])
bonnet_edge = curve([(.6, 1.080), (.80, 1.072), (1.29, 1.050), (1.70, 1.004), (1.78, .992), (2.03, .930), (2.22, .898), (2.33, .903), (2.5, .905)])
cowl = curve([(0, 1.15), (.30, 1.125), (.56, 1.02), (.74, .91), (.86, .80), (1.0, .78)])
PAINT = ("paint",)


def skirt_top(p):
    """Height of the top of the dark skirt round the back, which drops towards the corners and along the sides."""
    behind = blend(.487, .531, (.88 - p[:, 1]) / .30)
    beside = .455 + .03 * np.clip((-1.9 - p[:, 0]) / .3, 0, 1)
    return blend(beside, behind, (-2.0 - p[:, 0]) / .30)


def stripes(q, axis, pitch, width):
    """Bars repeating along one axis, as a signed distance."""
    return np.abs((q[:, axis] / pitch + .5) % 1 - .5) * pitch - width / 2


def bonnet_field(p):
    return np.maximum(bonnet_edge(p[:, 0]) - p[:, 2], cowl(np.abs(p[:, 1])) - p[:, 0])


def headlamp(field):
    """Front outlines that carry on round the corner to the lamp's slanted rear edge."""
    return lambda p: np.maximum(field(p[:, [1, 2]]), (1.784 + (1.0 - p[:, 2]) * .915 - p[:, 0]) * .74)


def glaze(s):
    """Windows, with their black borders."""
    s.paint(side(poly(curved(WINDOWS))), "gloss", .004, PAINT)
    for glass in (FRONT_GLASS, REAR_GLASS, QUARTER_GLASS):
        s.paint(side(poly(curved(glass, .05))), "glass" if glass is FRONT_GLASS else "glass_dark", .007, ("gloss",))
    # Windscreen and glass roof.
    s.paint(above(poly(both(WINDSCREEN), .02)), "gloss", .003, PAINT)
    s.paint(above(poly(both(WINDSCREEN_CLEAR), .02)), "glass", .003, ("gloss",))
    s.paint(above(poly(both(GLASS_ROOF), .02), 1.5), "gloss", 0, PAINT)
    s.paint(rear(poly(REAR_WINDOW, .015)), "gloss", .003, PAINT)
    s.paint(rear(poly(curved(REAR_CLEAR, .03))), "glass_dark", .003, ("gloss",))


LAMPS = (rear(poly(TAIL_LAMP, .006), -2.31), rear(poly(PILLAR_LAMP)), headlamp(poly(HEADLAMP, .008)), front(poly(RUNNING_LIGHT, .012), 1.98))


def lenses(s, depth=.0025):
    """Clear covers over the lamps, flush with the body around them."""
    chosen = np.any([s.select(f) for f in LAMPS], 0) & np.isin(s.label.astype(str), ["lamp_dark", "head_glow"])
    used, t = np.unique(s.t[chosen], return_inverse=True)
    n = s.normals(s.v[used])
    return s.v[used] - n * depth, n, t.reshape(-1, 3)


def lining(cell=.035):
    """The inside of the shell above the floor, with holes for the windows. Coarser than the outside, as it's only seen through tinted glass."""
    s = Surface(body, (-2.72, 0.0, .15), (2.5, 1.06, 1.8), cell, "paint")
    glaze(s)
    middle = s.v[s.t].mean(1)
    chosen = ~np.isin(s.label.astype(str), ["glass", "glass_dark"]) & (middle[:, 2] > .55) & (middle[:, 0] < 1.25) & (wheel_distance(middle[:, 0], middle[:, 2]) > ARCH + .06)
    used, t = np.unique(s.t[chosen], return_inverse=True)
    n = s.normals(s.v[used])
    v, t = s.v[used] - n * .035, t.reshape(-1, 3)
    # The spoiler is too thin to have an inside.
    t = t[(body(*v.T)[t] < -.02).all(1) & (body(*v[t].mean(1).T) < -.02)]
    return v, -n, t[:, [0, 2, 1]]


def shadow_caster(cell=.035):
    """A coarse stand-in for the body that sits just inside it, so that it can cast the car's shadow without shading its panels."""
    s = Surface(body, (-2.72, 0.0, .15), (2.5, 1.06, 1.8), cell, "paint")
    glaze(s)
    # Sun comes into the cabin through the windscreen and the back window. The side glass is dark enough to cast a shadow of its own.
    x = s.v[s.t].mean(1)[:, 0]
    window = np.isin(s.label.astype(str), ["glass", "glass_dark"]) & ((x > .56) | (x < -2.12))
    used, t = np.unique(s.t[~window], return_inverse=True)
    v = s.v[used] - s.normals(s.v[used]) * .02
    return v, np.tile([0., 0, 1], (len(v), 1)), t.reshape(-1, 3)


def build(cell, fine=.006, flap=False):
    s = Surface(body, (-2.72, 0.0, .15), (2.5, 1.06, 1.8), cell, "paint", .005)
    fine = min(cell, fine)
    s.refine(lambda p: np.maximum(polygon_sdf(p[:, [1, 2]], [(.44, .86), (1.1, .86), (1.1, 1.24), (.68, 1.24), (.68, 1.55), (.6, 1.55), (.66, 1.24), (.68, 1.0), (.44, 1.0)]), p[:, 0] + 2.0), fine, sealed=True)
    # The arches and the underside are too dark for it to matter.
    s.refine_bends(.07 if fine < .01 else .16, .004, lambda p: (p[:, 2] > .50) & (wheel_distance(p[:, 0], p[:, 2]) > ARCH + .02))
    # Steps and edges across the tailgate, and where the spoiler meets the glass.
    s.refine(lambda p: np.maximum(np.minimum(np.abs(p[:, 2] - 1.155) - .025, np.abs(p[:, 2] - .855) - .03), np.maximum(p[:, 0] + 2.4, p[:, 1] - .72)), fine, sealed=True)
    s.refine(lambda p: np.maximum(np.minimum(np.abs(p[:, 2] - 1.130) - .034, np.abs(p[:, 2] - .972) - .030), np.maximum(p[:, 0] + 2.4, p[:, 1] - .72)), fine * .65, sealed=True)
    s.refine(lambda p: np.maximum(np.maximum(1.52 - p[:, 2], p[:, 0] + 2.12), -(roof(p[:, 0]) - .066 - .048 * (p[:, 1] / .62) ** 2.6 - p[:, 2]) - .012), fine, sealed=True)
    s.refine(lambda p: np.maximum(np.abs(p[:, 2] - .465) - .085, p[:, 0] + 1.80), fine, sealed=True)
    edge = poly(curved(WINDOWS))
    s.refine(side(lambda q: np.abs(edge(q)) - .012), fine * 1.6, sealed=True)
    s.refine(lambda p: np.maximum(polygon_sdf(p[:, [1, 2]], [(.5, .52), (1.1, .52), (1.1, 1.04), (.5, 1.04)]), 1.7 - p[:, 0]), fine, sealed=True)
    # Wheel wells and underside.
    s.paint(lambda p: np.maximum(wheel_distance(p[:, 0], p[:, 2]) - ARCH - .004, p[:, 1] - (plan(p[:, 0]) + flank(p[:, 2]) - .004)), "trim")
    s.paint(lambda p: p[:, 2] - .285, "trim", 0, PAINT)
    # Sills, and the dark skirt that carries on round the back.
    s.paint(side(poly([(1.12, .10), (1.12, .412), (-1.12, .418), (-1.12, .10)])), "gloss", .005, PAINT)
    s.paint(lambda p: np.maximum(p[:, 2] - skirt_top(p), p[:, 0] + 1.80), "gloss", .004, ("paint", "trim"))
    s.paint(lambda p: np.maximum(p[:, 2] - .398 + .02 * np.clip((p[:, 1] - .5) / .3, 0, 1), p[:, 0] + 1.80), "satin", .012, ("gloss", "trim"))
    # The bright strip along the top of the skirt and the sills.
    s.paint(lambda p: np.maximum(np.maximum(p[:, 2] - skirt_top(p), skirt_top(p) - p[:, 2] - blend(.009, .024, (p[:, 1] - .46) / .16)), p[:, 0] + 1.80), "chrome", -.001, ("gloss",))
    s.paint(side(poly([(1.12, .401), (1.12, .412), (-1.12, .418), (-1.12, .407)])), "chrome", -.001, ("gloss",))
    glaze(s)
    # Back of the car, from the top down.
    s.paint(rear(poly([(-.24, 1.538), (.24, 1.538), (.24, 1.549), (-.24, 1.549)])), "brake_glow", .003, ("gloss",))
    # The spoiler is black underneath, and so are the fins that join it to the pillars.
    s.paint(lambda p: np.maximum(rear(poly(SPOILER_FIN))(p), p[:, 2] - (roof(p[:, 0]) - .048 * (np.abs(p[:, 1]) / .62) ** 2.6 - .044)), "gloss", .003, PAINT)
    s.paint(rear(poly(PILLAR_LAMP)), "lamp_dark", .012, ("paint", "gloss"))
    s.paint(rear(poly(STRIP)), "gloss", .012, PAINT)
    s.paint(rear(poly(TAIL_LAMP, .006), -2.31), "lamp_dark", .026, PAINT)
    s.paint(rear(poly(PLATE_RECESS, .012)), "gloss", .018, PAINT)
    s.paint(rear(poly(REFLECTOR, .006)), "gloss", .004, PAINT)
    s.paint(rear(poly(REFLECTOR_RED)), "reflector", .006, ("gloss",))
    # Parking sensors.
    s.groove(lambda p: np.maximum(np.hypot(p[:, 0] + 2.02, p[:, 2] - .610) - .0115, .7 - p[:, 1]), .0022, "gap", .003, PAINT)
    # Front of the car.
    s.paint(headlamp(poly(HEADLAMP, .008)), "lamp_dark", .020, PAINT)
    s.paint(headlamp(lambda q: np.maximum(line(HEAD_GLOW, .022)(q), -stripes(q, 0, .045, .005))), "head_glow", .010, ("lamp_dark",))
    s.paint(headlamp(lambda q: np.maximum(polygon_sdf(q, [(.790, .838), (.862, .838), (.902, .965), (.838, .955)]), .0045 - np.abs((q[:, 1] / .027 + .5) % 1 - .5) * .027)), "head_glow", .010, ("lamp_dark",))
    s.paint(front(poly(RUNNING_LIGHT, .012), 1.98), "lamp_dark", .020, PAINT)
    s.paint(front(lambda q: np.maximum(polygon_sdf(q, RUNNING_LIGHT, .012) + .014, stripes(q, 1, .026, .019)), 1.98), "head_glow", .012, ("lamp_dark",))
    s.paint(front(poly(GRILLE, .012)), "gloss", .022, ("paint", "trim"))
    s.paint(front(lambda q: np.maximum(polygon_sdf(q, GRILLE, .012) + .025, np.maximum(stripes(q, 1, .042, .028), q[:, 1] - .52))), "trim", .05, ("gloss",))
    s.paint(front(lambda q: q[:, 1] - .366, 1.98), "satin", .004, ("paint", "trim"))
    s.paint(front(lambda q: np.abs(q[:, 1] - .360) - .007, 1.98), "chrome", -.003, ("paint", "satin"))
    # Shut lines, last so that they stop at glass and lamps.
    for door in (FRONT_DOOR, REAR_DOOR):
        s.groove(side(poly(door, .012)), .0042, "gap", .014, PAINT)
    s.groove(lambda p: polygon_sdf(p[:, [0, 2]], REAR_BUMPER), .0032, "gap", .008, PAINT, lambda p: np.maximum(.72 - p[:, 1], p[:, 0] + 1.6))
    s.groove(rear(poly(TAILGATE, .045)), .0062, "gap", .014, ("paint", "lamp_dark"), lambda p: p[:, 0] + 2.11)
    s.groove(bonnet_field, .0045, "gap", .014, PAINT)
    s.groove(above(poly(both(GLASS_ROOF), .02), 1.5), .004, "gap", .006, ("paint", "gloss"))
    # Door handles, standing just proud of the doors, and the charging flap on the left.
    for x in (-1.195, -.065):
        handle = side(poly([(x - .108, 1.052), (x + .108, 1.052), (x + .108, 1.092), (x - .108, 1.092)], .012))
        s.refine(lambda p: handle(p) - .01, .008, sealed=True)
        s.groove(handle, .0052, "gap", .012, PAINT)
        s.paint(lambda p: handle(p) + .0026, "paint", -.0032, PAINT)
    if flap:
        s.groove(side(poly([(-1.52, .985), (-1.52, 1.125), (-1.80, 1.125), (-1.80, .985)], .03)), .003, "gap", .006, PAINT)
    return s
