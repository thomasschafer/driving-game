"""
How much of the sky and street each point of the car can see past the rest of it, how much dust the wheels throw there, and where
the car mirrors itself.
"""
import numpy as np
from embreex import rtcore_scene
from embreex.mesh_construction import TriangleMesh
from scipy.spatial import cKDTree

import parts as P
from ex90 import AXLE, WHEEL_Z

RAYS = 100
# The share of light that gets in through each kind of glass. Whatever isn't listed is solid.
THROUGH = {"glass": .75, "glass_dark": .30, "lens": 1.}
# How far apart to take samples, in metres, and how much a change of one in a normal counts as.
SPACING, TURN = .007, .02
# The road that the car itself keeps dark, in metres from the middle.
SHADED_ROAD = (2.25, .80)

# Where the player's camera is, in metres back and up from the car, and how many degrees it swings round to one side: when it's
# more or less behind, and in corners.
CHASE = (8.6, 2.95)
BEHIND, SWUNG = np.linspace(-14, 14, 12), np.linspace(16, 44, 12)


def scene(triangles):
    s = rtcore_scene.EmbreeScene()
    TriangleMesh(s, triangles.astype("f4"))
    return s


def around(n, count):
    """`count` directions about each normal, thinning out towards the horizon as the light that they stand for counts for less."""
    k = np.arange(count) + .5
    r, a = np.sqrt(k / count), np.pi * (1 + 5 ** .5) * k
    local = np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(1 - k / count)], 1)
    helper = np.where(np.abs(n[:, :1]) > .9, [[0., 1., 0.]], [[1., 0., 0.]])
    t = np.cross(helper, n)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    b = np.cross(n, t)
    return local[None, :, :1] * t[:, None] + local[None, :, 1:2] * b[:, None] + local[None, :, 2:] * n[:, None]


def spread(v, n, measure):
    """Whatever `measure` finds at points and normals a little way apart, blended between them."""
    where = np.concatenate([v, n * TURN], 1)
    _, first = np.unique(np.round(where / SPACING).astype("i4"), axis=0, return_index=True)
    found = measure(v[first], n[first])
    gap, near = cKDTree(where[first]).query(where, min(6, len(first)), workers=-1)
    gap, near = gap.reshape(len(v), -1), near.reshape(len(v), -1)
    weight = np.exp(-(gap / SPACING) ** 2) + 1e-9
    return (found[near] * weight).sum(1) / weight.sum(1)


def sampled(v, n, solid, panes, lift=.0025):
    out = np.zeros(len(v))
    for start in range(0, len(v), 20000):
        p, m = v[start:start + 20000], n[start:start + 20000]
        d = around(m, RAYS).reshape(-1, 3).astype("f4")
        o = np.repeat(p + m * lift, RAYS, 0).astype("f4")
        light = (solid.run(o, d, query="OCCLUDED") < 0).astype(float)
        for pane, share in panes:
            clear = np.nonzero(light)[0]
            hit = pane.run(o[clear], d[clear], query="OCCLUDED") >= 0
            light[clear[hit]] *= share
        out[start:start + 20000] = light.reshape(-1, RAYS).mean(1)
    return out


def mirrored(v, n, solid, bearings, lift=.004):
    """
    The share of `bearings` from which the chase camera sees the car reflected in itself here, and not its surroundings. The
    camera swings towards whichever side of the car the point is on.
    """
    hits = np.zeros(len(v))
    side = np.where(v[:, 1] < 0, -1., 1.)
    for a in np.radians(bearings):
        eye = np.stack([np.full(len(v), -CHASE[0] * np.cos(a)), CHASE[0] * np.sin(a) * side, np.full(len(v), CHASE[1])], 1)
        d = v - eye
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        facing = (d * n).sum(1)
        ray = d - 2 * facing[:, None] * n
        hits += (solid.run((v + n * lift).astype("f4"), ray.astype("f4"), query="OCCLUDED") >= 0) & (facing < 0)
    return hits / len(bearings)


def dust(v):
    """Road film, from 0 to 1: along the sills, thickest behind each wheel, and thinly over the back, where the air swirls."""
    x, _, z = v.T
    low = np.clip((.70 - z) / .50, 0, 1) ** 1.6
    behind = np.zeros(len(v))
    for axle in (AXLE, -AXLE):
        back = axle - .42 - x
        behind = np.maximum(behind, np.clip(back / .06 + 1, 0, 1) * np.exp(-np.maximum(back, 0) / .38) * np.clip((.98 - z) / .60, 0, 1) ** 1.3)
    tail = np.clip((-2.30 - x) / .20, 0, 1) * np.clip((1.30 - z) / 1.1, 0, 1) * .55
    return np.clip(np.maximum(.55 * low + .8 * behind, tail), 0, 1)


def add(groups, track):
    """
    Append four numbers from 0 to 1 to every part of the body, the wheels and what's behind them: visible light, dust, and how
    much the car mirrors itself for a camera behind it and for one that has swung round to that side.
    """
    body, wheel = groups["body"], groups["wheel"]
    flat = lambda part: part[0][part[2]]
    road = np.array([[-SHADED_ROAD[0], -SHADED_ROAD[1], 0], [SHADED_ROAD[0], -SHADED_ROAD[1], 0], [SHADED_ROAD[0], SHADED_ROAD[1], 0], [-SHADED_ROAD[0], SHADED_ROAD[1], 0]])[[[0, 1, 2], [0, 2, 3]]]
    turning = [wheel[k] for k in ("tyre", "rim_black", "blade")]
    places = [P.frame((s, 0, 0), (0, s, 0), (x, s * track / 2, WHEEL_Z)) for s in (1, -1) for x in (AXLE, -AXLE)]
    opaque = [*(flat(p) for k, p in body.items() if k not in THROUGH), *(flat(P.moved(p, m)) for m in places for p in turning)]
    whole = scene(np.concatenate([road, *opaque]))
    shell = scene(np.concatenate([*opaque, *(flat(body[k]) for k in THROUGH if k in body and k != "lens")]))
    panes = [(scene(flat(body[k])), share) for k, share in THROUGH.items() if k in body and share < 1]
    alone = scene(np.concatenate([flat(p) for k, p in wheel.items()]))
    out = {}
    for name, group in groups.items():
        out[name] = {}
        for label, (v, n, t) in group.items():
            if name == "shadow":
                out[name][label] = (v, n, t, None)
                continue
            own = np.zeros((len(v), 2))
            if name == "body":
                light = spread(v, n, lambda p, m: sampled(p, m, whole, panes))
                own = np.stack([spread(v, n, lambda p, m, b=b: mirrored(p, m, shell, b)) for b in (BEHIND, SWUNG)], 1)
            elif name == "hub":
                light = spread(v + [AXLE, track / 2, WHEEL_Z], n, lambda p, m: sampled(p, m, whole, panes))
            else:
                light = spread(v, n, lambda p, m: sampled(p, m, alone, []))
            out[name][label] = (v, n, t, np.column_stack([light, dust(v) if name == "body" else np.zeros(len(v)), own]))
    return out
