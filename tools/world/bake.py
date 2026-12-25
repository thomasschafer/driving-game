"""Bounce light, traced offline: the sky and sunlight reaching every vertex after bouncing round the street.

Direct sun is left out, because the game casts that live with shadows. The result is irradiance, stored per vertex as
sqrt(E / BAKE_SCALE) so that 8 bits are enough.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

ASSETS = Path(__file__).resolve().parents[2] / "public" / "assets"
BAKE_SCALE = 5.0
SUN_BEARING, SUN_BOOST = np.radians(142), 1.45   # As in src/render/sky.ts.
BOUNCES = 2
WEATHER_HEIGHT = 12.0
ALBEDO = {"brick_old": (.30, .17, .12), "brick_red": (.36, .17, .11), "brick_dark": (.20, .11, .09), "stone": (.33, .27, .19), "render": (.72, .71, .69), "tiles": (.24, .11, .07),
          "slate": (.12, .13, .14), "setts": (.10, .095, .09), "pavers": (.17, .10, .08), "paving": (.36, .33, .29), "asphalt": (.10, .10, .10), "asphalt_old": (.12, .12, .12),
          "grass": (.09, .13, .04), "ashlar": (.52, .47, .38), "concrete": (.40, .39, .36), "clay": (.30, .13, .08), "lead": (.2, .21, .22), "glass": (.03, .03, .03), "under": (.1, .1, .1), "around": (.10, .12, .07), "field": (.07, .11, .04), "water": (.03, .04, .035), "hedge": (.05, .085, .025)}
CLEAR = {"cutout", "decal", "shopglass", "sign", "lamp", "marking", "lantern"}


def subdivide(part, size, limit=6):
    """Split long triangles so that light can vary across big walls and floors; size(centres) is the longest edge allowed."""
    keys = [k for k in part if k != "index"]
    for _ in range(limit):
        t = part["index"]
        p = part["position"][t]
        longest = np.linalg.norm(p - np.roll(p, -1, 1), axis=2).max(1)
        big = longest > size(p.mean(1))
        if not big.any():
            break
        tri = t[big]
        edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
        key, inverse = np.unique(np.sort(edges, 1), axis=0, return_inverse=True)
        a, b, c = (inverse.ravel() + len(part["position"])).reshape(3, -1)
        for k in keys:
            part[k] = np.concatenate([part[k], part[k][key].mean(1)])
        q, r, s = tri.T
        part["index"] = np.concatenate([t[~big], *(np.stack(k, 1) for k in ((q, a, c), (a, r, b), (c, b, s), (a, b, c)))])
    part["normal"] /= np.maximum(np.linalg.norm(part["normal"], axis=1, keepdims=True), 1e-9)
    return part


class Sky:
    def __init__(self):
        meta = json.loads((ASSETS / "sky.json").read_text())
        image = np.asarray(Image.open(ASSETS / "sky.webp").convert("RGB").resize((256, 64), Image.BOX)) / 255.0
        self.map, self.offset = image ** meta["gamma"] * meta["scale"], meta["sunU"] - SUN_BEARING / (2 * np.pi)
        flat = np.cos(meta["sunElevation"])
        self.sun = np.array([np.sin(SUN_BEARING) * flat, np.cos(SUN_BEARING) * flat, np.sin(meta["sunElevation"])])
        self.power = np.array(meta["sunIrradiance"]) * SUN_BOOST

    def __call__(self, d):
        u = (np.arctan2(d[:, 0], d[:, 1]) / (2 * np.pi) + self.offset) % 1
        v = np.arccos(np.clip(d[:, 2], -1, 1)) / (np.pi / 2)
        light = self.map[np.minimum((v * 64).astype(int), 63), np.minimum((u * 256).astype(int), 255)]
        # Below the horizon there's only distant ground.
        return np.where(d[:, 2:3] < 0, light * .15, light)


def cosine(n, rng, strata=None, rays=1):
    a, b = rng.random(len(n)), rng.random(len(n))
    if strata is not None:
        side = int(np.sqrt(rays))
        a, b = (strata % side + a) / side, (strata // side + b) / (rays / side)
    r, phi = np.sqrt(a), 2 * np.pi * b
    helper = np.where(np.abs(n[:, :1]) > .9, [[0., 1., 0.]], [[1., 0., 0.]])
    t = np.cross(helper, n)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    s = np.cross(n, t)
    return (r * np.cos(phi))[:, None] * t + (r * np.sin(phi))[:, None] * s + np.sqrt(np.maximum(1 - a, 0))[:, None] * n


class Scene:
    """Everything that light meets, with what each triangle reflects."""

    def __init__(self, triangles, albedo):
        from embreex import rtcore_scene
        from embreex.mesh_construction import TriangleMesh
        self.traced = rtcore_scene.EmbreeScene()
        self.mesh = TriangleMesh(self.traced, triangles.astype("f4"))
        normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        self.normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        self.albedo, self.sky = albedo, Sky()


def trace(state, points, normals, rays, seed):
    """The light that falls on each point, and the share of its rays that hit the back of something."""
    scene, sky, rng = state.traced, state.sky, np.random.default_rng(seed)
    n = len(points)
    who = np.repeat(np.arange(n), rays)
    origin, facing = points[who], normals[who]
    through, light = np.ones((len(who), 3)), np.zeros((len(who), 3))
    alive = np.arange(len(who))
    strata = np.tile(np.arange(rays), n)
    buried = np.zeros(n)
    for bounce in range(BOUNCES + 1):
        d = cosine(facing, rng, strata if bounce == 0 else None, rays)
        hit = scene.run(origin.astype("f4"), d.astype("f4"), output=1)
        prim, far = hit["primID"], hit["tfar"]
        miss = prim < 0
        light[alive[miss]] += through[miss] * sky(d[miss])
        if bounce == BOUNCES or miss.all():
            break
        on = ~miss
        g = state.normal[prim[on]]
        if bounce == 0:
            behind = (g * d[on]).sum(1) > 0
            np.add.at(buried, who[np.nonzero(on)[0][behind]], 1 / rays)
        g = np.where((g * d[on]).sum(1, keepdims=True) > 0, -g, g)
        p = origin[on] + d[on] * far[on, None] + g * .004
        through, alive = through[on] * state.albedo[prim[on]], alive[on]
        cos = g @ sky.sun
        lit = np.nonzero(cos > 0)[0]
        if len(lit):
            blocked = scene.run(p[lit].astype("f4"), np.repeat(sky.sun[None], len(lit), 0).astype("f4"), query="OCCLUDED")
            clear = lit[blocked < 0]
            light[alive[clear]] += through[clear] * sky.power / np.pi * cos[clear, None]
        origin, facing = p, g
    return np.column_stack([np.pi * light.reshape(n, rays, 3).mean(1), buried])


def calmed(light, where, grain, reach=1.1, others=12):
    """
    Take the grain out of the traced light, which shows as blotches on big pale walls, by averaging each sample with those beside
    it that face the same way. Neighbours that differ by a lot are left out, so that contact shadows stay sharp. `grain` is how much
    they differ by chance, as a ratio.
    """
    gap, near = cKDTree(where).query(where, others, distance_upper_bound=reach * 2.2)
    near = np.where(np.isfinite(gap), near, np.arange(len(where))[:, None])
    tone = np.log(light @ [.2126, .7152, .0722] + .02)
    weight = np.exp(-np.minimum(gap, 99) ** 2 / (2 * reach ** 2)) * np.exp(-(tone[near] - tone[:, None]) ** 2 / (2 * grain ** 2))
    weight[:, 0] = 1
    return np.einsum("ij,ijk->ik", weight, light[near]) / weight.sum(1, keepdims=True)


def bake(parts, around, height, rays, seed=0):
    """
    Adds a `light` array (n, 4) to every part: baked light, then height above the ground as a share of WEATHER_HEIGHT, for
    weathering. `around` holds what else casts shade and reflects light, but isn't lit itself.
    """
    solids = [(k, p) for k, p in [*parts.items(), *around] if k not in CLEAR]
    triangles = np.concatenate([p["position"][p["index"]] for _, p in solids])
    albedo = np.concatenate([np.clip((p["colour"][p["index"]][:, 0, :3] if k not in ("glass",) else 1) * np.array(ALBEDO.get(k, (1, 1, 1))) * (.8 if k not in ALBEDO else 1), 0, .85)
                             * np.ones((len(p["index"]), 1)) for k, p in solids])
    scene = Scene(triangles, albedo)
    points, normals, spans, base = [], [], {}, 0
    for k, p in parts.items():
        flat = np.linalg.norm(p["normal"], axis=1) < .5
        p["normal"][flat] = (0, 0, 1)
    for k, p in parts.items():
        # Sample just inside each vertex's triangles, so that corners don't read as black.
        centre, count = np.zeros_like(p["position"]), np.zeros(len(p["position"]))
        middle = p["position"][p["index"]].mean(1)
        for c in range(3):
            np.add.at(centre, p["index"][:, c], middle)
            np.add.at(count, p["index"][:, c], 1)
        inward = centre / np.maximum(count, 1)[:, None] - p["position"]
        reach = np.linalg.norm(inward, axis=1, keepdims=True)
        at = p["position"] + inward * np.minimum(.35, .18 / np.maximum(reach, 1e-6)) + p["normal"] * .012
        key = np.column_stack([np.round(at / .12), np.round(p["normal"] * 3)]).astype("i4")
        _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
        points.append(at[first]), normals.append(p["normal"][first].astype("f8"))
        spans[k] = (base, inverse.ravel())
        base += len(first)
    points, normals = np.concatenate(points), np.concatenate(normals)
    light = np.concatenate([trace(scene, points[i:i + 2500], normals[i:i + 2500], rays, seed + i) for i in range(0, len(points), 2500)])
    # Samples that mostly see the backs of surfaces start inside something solid, so borrow from the nearest good neighbour.
    bad, light = light[:, 3] > .2, light[:, :3]
    where = np.column_stack([points, normals * 3])
    light[bad] = light[~bad][cKDTree(where[~bad]).query(where[bad])[1]]
    light = calmed(light, where, .28 * np.sqrt(144 / rays) ** .55)
    for k, (start, inverse) in spans.items():
        e = light[start + inverse]
        parts[k]["light"] = np.column_stack([np.sqrt(np.clip(e / BAKE_SCALE, 0, 1)), np.clip((parts[k]["position"][:, 2] - height(parts[k]["position"][:, :2])) / WEATHER_HEIGHT, 0, 1)]).astype("f4")
    return len(points)


# The share of the sky's light that one tree's crown keeps out, and the least that ever gets through a wood.
CROWN, LEAST = .34, .30


def shade(parts, crowns):
    """Dim the light under trees, which are too fine to trace. `crowns` holds each tree's (x, y, foot, height, width)."""
    if not crowns:
        return
    trees = np.array(crowns, float)
    tree = cKDTree(trees[:, :2])
    widest = trees[:, 4].max() * .62
    for part in parts.values():
        p = part["position"]
        through = np.ones(len(p))
        # A cell at a time, as few trees reach any one of them.
        cell = np.floor(p[:, :2] / 8).astype(int)
        order = np.lexsort(cell.T)
        for some in np.split(order, np.flatnonzero(np.diff(cell[order], axis=0).any(1)) + 1):
            near = tree.query_ball_point((cell[some[0]] + .5) * 8, widest + 5.7)
            if not near:
                continue
            t = trees[near]
            gap = np.linalg.norm(p[some, None, :2] - t[None, :, :2], axis=2) / (t[:, 4] / 2)
            below = np.clip((t[:, 2] + t[:, 3] - p[some, 2, None]) / (t[:, 3] * .6), 0, 1)
            through[some] = np.prod(1 - CROWN * below * np.clip(1.25 - gap, 0, 1) ** .5, axis=1)
        part["light"][:, :3] *= np.sqrt(np.maximum(through, LEAST))[:, None].astype("f4")
