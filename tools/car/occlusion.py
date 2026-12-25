"""How much of the sky and street each point of the car can see past the rest of it, and how much dust the wheels throw there."""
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


def visible(v, n, solid, panes):
    """The share of the light reaching each point that isn't blocked, from samples a little way apart."""
    where = np.concatenate([v, n * TURN], 1)
    _, first = np.unique(np.round(where / SPACING).astype("i4"), axis=0, return_index=True)
    light = sampled(v[first], n[first], solid, panes)
    gap, near = cKDTree(where[first]).query(where, min(6, len(first)), workers=-1)
    gap, near = gap.reshape(len(v), -1), near.reshape(len(v), -1)
    weight = np.exp(-(gap / SPACING) ** 2) + 1e-9
    return (light[near] * weight).sum(1) / weight.sum(1)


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
    """Append (visible light, dust, 0, 1) to every part of the body, the wheels and what's behind them."""
    body, wheel = groups["body"], groups["wheel"]
    flat = lambda part: part[0][part[2]]
    road = np.array([[-SHADED_ROAD[0], -SHADED_ROAD[1], 0], [SHADED_ROAD[0], -SHADED_ROAD[1], 0], [SHADED_ROAD[0], SHADED_ROAD[1], 0], [-SHADED_ROAD[0], SHADED_ROAD[1], 0]])[[[0, 1, 2], [0, 2, 3]]]
    turning = [wheel[k] for k in ("tyre", "rim_black", "blade")]
    places = [P.frame((s, 0, 0), (0, s, 0), (x, s * track / 2, WHEEL_Z)) for s in (1, -1) for x in (AXLE, -AXLE)]
    whole = scene(np.concatenate([road, *(flat(p) for k, p in body.items() if k not in THROUGH), *(flat(P.moved(p, m)) for m in places for p in turning)]))
    panes = [(scene(flat(body[k])), share) for k, share in THROUGH.items() if k in body and share < 1]
    alone = scene(np.concatenate([flat(p) for k, p in wheel.items()]))
    out = {}
    for name, group in groups.items():
        out[name] = {}
        for label, (v, n, t) in group.items():
            if name == "shadow":
                out[name][label] = (v, n, t, None)
                continue
            if name == "body":
                light = visible(v, n, whole, panes)
            elif name == "hub":
                light = visible(v + [AXLE, track / 2, WHEEL_Z], n, whole, panes)
            else:
                light = visible(v, n, alone, [])
            out[name][label] = (v, n, t, np.column_stack([light, dust(v) if name == "body" else np.zeros(len(v)), np.zeros(len(v)), np.ones(len(v))]))
    return out
