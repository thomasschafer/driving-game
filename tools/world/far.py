"""
far.glb: what's seen beyond the detailed tiles. Coarse ground, coloured by what covers it, and buildings as plain blocks with
roofs, in the average colours of their detailed versions. Land outside the survey carries on to the horizon, made up.
"""
import subprocess

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import Polygon

import college
import glb
from bake import BAKE_SCALE, WEATHER_HEIGHT
from ground import TILE
from kit import Batch

STEPS = 12                    # Squares of ground along each side of a tile.
SUNK = .35                    # Below the detailed ground, so that it never shows through at the seam.
OPEN, UPRIGHT = 1.35, .85     # Baked light on what faces the sky, and on walls.
GRASS, WOOD, CROP, ROAD, WATER = (.075, .115, .035), (.030, .050, .016), (.150, .145, .060), (.105, .105, .105), (.03, .04, .035)
BRICK, TILES = (.30, .16, .11), (.21, .10, .065)
BEYOND = 5200.0


def cover(layout, points):
    """The colour of the ground at each point, seen from far away."""
    at = shapely.points(points)
    out = np.tile(np.array(GRASS), (len(points), 1))
    drift = np.sin(points[:, 0] * .021 + 2) * np.sin(points[:, 1] * .017) * .22 + 1
    out *= drift[:, None]
    for shape, colour in ((layout.crops, CROP), (layout.woods, WOOD), (layout.trade, ROAD), (layout.water, WATER)):
        shapely.prepare(shape)
        out[shapely.intersects(shape, at)] = colour
    # Roads are narrower than the squares, so they only tint them.
    gap = shapely.STRtree([s.line for s in layout.streets]).query_nearest(at, all_matches=False, return_distance=True, max_distance=9)
    out[gap[0][0]] = out[gap[0][0]] * .55 + np.array(ROAD) * .45
    return out


def sheet(points, z, colours, rows, cols, seam):
    """A grid of ground, with a skirt hanging from its edges."""
    i = np.arange(rows * cols).reshape(rows, cols)
    a, b, c, d = (v.ravel() for v in (i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]))
    index = [np.column_stack([a, b, c]), np.column_stack([a, c, d])]
    gy, gx = np.gradient(z.reshape(rows, cols), np.linalg.norm(points[cols] - points[0]), np.linalg.norm(points[1] - points[0]))
    normal = np.column_stack([-gx.ravel(), -gy.ravel(), np.ones(rows * cols)])
    position, base = [np.column_stack([points, z])], rows * cols
    rim = np.concatenate([i[0], i[1:, -1], i[-1, -2::-1], i[-2:0:-1, 0]])
    if seam:
        position.append(np.column_stack([points[rim], z[rim] - seam]))
        k = np.arange(len(rim))
        n = np.roll(k, -1)
        index += [np.column_stack([rim[k], base + k, base + n]), np.column_stack([rim[k], base + n, rim[n]])]
        colours, normal = np.concatenate([colours, colours[rim]]), np.concatenate([normal, normal[rim]])
    return dict(position=np.concatenate(position), normal=normal / np.linalg.norm(normal, axis=1, keepdims=True), colour=colours, index=np.concatenate(index))


def block(batch, home, ground, looks):
    """A building as walls and a simple roof."""
    poly = Polygon(home["poly"])
    if not poly.is_valid or poly.area < 30:
        return
    wall, roof = looks.get(str(home["id"]), (BRICK, TILES))
    eaves, ridge = max(home["eaves"], ground + 2.4), max(home["ridge"], ground + 2.8)
    box = poly.minimum_rotated_rectangle
    plain = poly.area / max(box.area, 1) > .72
    shape = shapely.orient_polygons(box if plain else poly.simplify(1.6), exterior_cw=False)
    c = shapely.get_coordinates(shape.exterior)[:-1]
    if len(c) < 3:
        return
    axis = np.array([np.cos(home["ridge_angle"]), np.sin(home["ridge_angle"])])
    if plain:
        # The ridge runs along whichever side of the box is nearer to the way that the survey says.
        sides = c[1] - c[0], c[2] - c[1]
        if abs(sides[1] @ axis) / np.linalg.norm(sides[1]) > abs(sides[0] @ axis) / np.linalg.norm(sides[0]):
            c = np.roll(c, -1, 0)
        (a, b, d, e) = c
        r0, r1 = (e + a) / 2, (b + d) / 2
        for p, q, end, start in ((a, b, r1, r0), (d, e, r0, r1)):
            face(batch, [[*p, eaves], [*q, eaves], [*end, ridge], [*start, ridge]], roof)
        for p, q, top in ((b, d, r1), (e, a, r0)):
            face(batch, [[*p, eaves], [*q, eaves], [*top, ridge]], wall)
    else:
        middle = np.array(shape.representative_point().coords[0])
        for p, q in zip(c, np.roll(c, -1, 0)):
            if (q[0] - p[0]) * (middle[1] - p[1]) - (q[1] - p[1]) * (middle[0] - p[0]) > 0:
                face(batch, [[*p, eaves], [*q, eaves], [*middle, (eaves + ridge) / 2]], roof)
    for p, q in zip(c, np.roll(c, -1, 0)):
        face(batch, [[*p, ground - 1], [*q, ground - 1], [*q, eaves], [*p, eaves]], wall)
    college.far_outline(batch, home, ground, looks)


def face(batch, corners, colour):
    v = np.array(corners, float)
    n = np.cross(v[1] - v[0], v[-1] - v[0])
    n /= max(np.linalg.norm(n), 1e-9)
    batch.add("solid", v, [n] * len(v), np.zeros((len(v), 2)), [[0, 1, 2], [0, 2, 3]] if len(v) == 4 else [[0, 1, 2]], colour, .8)


def lit(part, ground):
    """Light as the bake would find it in the open, in the same form."""
    up = np.clip(part["normal"][:, 2], 0, 1)[:, None]
    light = (UPRIGHT + (OPEN - UPRIGHT) * up) * np.array([.92, 1.0, 1.12])
    above = np.clip((part["position"][:, 2] - ground) / WEATHER_HEIGHT, 0, 1)
    colour = np.full((len(up), 4), .9, "f4")
    colour[:, :3] = part["colour"][:, :3]
    return part | dict(uv=np.zeros((len(up), 2), "f4"), colour=colour, light=np.column_stack([np.sqrt(light / BAKE_SCALE), above]).astype("f4"))


def stitched(parts):
    base, out = 0, {k: [] for k in ("position", "normal", "uv", "colour", "light", "index")}
    for part in parts:
        for k in out:
            out[k].append(part[k] + (base if k == "index" else 0))
        base += len(part["position"])
    return {k: np.concatenate(v) for k, v in out.items()}


def horizon(surface):
    """Hills and fields beyond the survey, carrying on from the heights along its edge."""
    cols, rows = surface.z.shape[1], surface.z.shape[0]
    x0, y0, x1, y1 = surface.x0, surface.y0, surface.x0 + (cols - 1) * 2, surface.y0 + (rows - 1) * 2
    rng = np.random.default_rng(7)
    # Rings of points, each further out than the last.
    outs = np.array([0, 60, 160, 320, 560, 900, 1400, 2100, 3200, BEYOND])
    sides = [np.column_stack([np.linspace(x0, x1, 27)[:-1], np.full(26, y0)]), np.column_stack([np.full(34, x1), np.linspace(y0, y1, 35)[:-1]]),
             np.column_stack([np.linspace(x1, x0, 27)[:-1], np.full(26, y1)]), np.column_stack([np.full(34, x0), np.linspace(y1, y0, 35)[:-1]])]
    rim = np.concatenate(sides)
    away = rim - [(x0 + x1) / 2, (y0 + y1) / 2]
    away /= np.linalg.norm(away, axis=1, keepdims=True)
    foot = ndimage.gaussian_filter1d(surface(rim), 1, mode="wrap")
    foot[:] = surface(rim)
    calm = ndimage.gaussian_filter1d(foot, 9, mode="wrap")
    points = np.concatenate([rim + away * out for out in outs])
    noise = ndimage.gaussian_filter(rng.normal(size=(64, 64)), 2.2, mode="wrap") * 90
    at = lambda p: ndimage.map_coordinates(noise, [(p[:, 1] / 260) % 63, (p[:, 0] / 260) % 63], order=1, mode="wrap")
    z = np.concatenate([foot * max(0, 1 - out / 300) + calm * min(1, out / 300) * max(0, 1 - out / 4000) + 82 * min(1, out / 4000) + at(rim + away * out) * min(1, out / 900) for out in outs])
    patch = rng.random((40, 40))
    pick = patch[(points[:, 1] // 230).astype(int) % 40, (points[:, 0] // 230).astype(int) % 40]
    colours = np.where(pick[:, None] < .42, WOOD, np.where(pick[:, None] < .8, GRASS, CROP)).astype(float)
    # Trees stand up from the land where there's a wood.
    z = z + np.where((pick < .42) & (np.repeat(outs, len(rim)) > 0), 9.0, 0)
    n, index = len(rim), []
    for ring in range(len(outs) - 1):
        k = np.arange(n) + ring * n
        m = (np.arange(n) + 1) % n + ring * n
        index += [np.column_stack([k, k + n, m + n]), np.column_stack([k, m + n, m])]
    index = np.concatenate(index)
    v = np.column_stack([points, z - SUNK * (np.repeat(outs, len(rim)) == 0)])
    normal = np.zeros_like(v)
    faces = np.cross(v[index[:, 1]] - v[index[:, 0]], v[index[:, 2]] - v[index[:, 0]])
    if (faces[:, 2] < 0).mean() > .5:
        index, faces = index[:, [0, 2, 1]], -faces
    for k in range(3):
        np.add.at(normal, index[:, k], faces)
    return dict(position=v, normal=normal / np.linalg.norm(normal, axis=1, keepdims=True), colour=colours, index=index)


def build(whole, records, out, root):
    """`records` holds what each tile found its buildings to look like: {tile: {id: [wall, roof]}}."""
    from plan import MAP, tile_box
    surface, layout = whole.surface, whole.layout
    looks = {k: v for found in records.values() for k, v in found.items()}
    centres = np.array([Polygon(b["poly"]).centroid.coords[0] for b in whole.world["buildings"]])
    column = np.floor(centres / TILE).astype(int)
    nodes, beyond = [], 0
    detailed = set(whole.tiles)
    for j in range(MAP[1], MAP[3]):
        for i in range(MAP[0], MAP[2]):
            tile = tile_box(i, j)
            gx, gy = np.meshgrid(np.linspace(tile.bounds[0], tile.bounds[2], STEPS + 1), np.linspace(tile.bounds[1], tile.bounds[3], STEPS + 1))
            points = np.column_stack([gx.ravel(), gy.ravel()])
            z = surface(points) - SUNK
            parts = [lit(sheet(points, z, cover(layout, points), STEPS + 1, STEPS + 1, 2.5), np.concatenate([z, z[:STEPS * 4]]))]
            batch = Batch()
            for k in np.flatnonzero((column == (i, j)).all(1)):
                home = whole.world["buildings"][k]
                block(batch, home, float(surface(np.array(home["poly"])).min()), looks)
            for part in batch.parts().values():
                parts.append(lit(part, surface(part["position"][:, :2])))
            name = f"{i}_{j}" if (i, j) in detailed else f"beyond_{(beyond := beyond + 1)}"
            nodes.append(dict(name=name, parts=dict(solid=stitched(parts))))
    rim = horizon(surface)
    nodes.append(dict(name=f"beyond_{beyond + 1}", parts=dict(solid=lit(rim, rim["position"][:, 2]))))
    raw = root / "out" / "world" / "far_raw.glb"
    glb.write(raw, nodes, dict(solid={}))
    subprocess.run(["node", root / "tools" / "optimise.mjs", raw, out / "far.glb"], check=True, stdout=subprocess.DEVNULL)
    raw.unlink()
    print("far.glb", sum(len(n["parts"]["solid"]["index"]) for n in nodes), "triangles", f"{(out / 'far.glb').stat().st_size / 1e6:.2f} MB")
