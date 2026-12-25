"""The files that the whole world shares: world.json, map.json, trees.json and far.glb."""
import json

import numpy as np
from shapely.ops import unary_union

import far
import map_data
from plan import OUT, ROOT, tile_box
from ground import CELL, KERB, TILE


def write(whole, out):
    built = [t for t in whole.tiles if all((out / f"{t[0]}_{t[1]}.{kind}").exists() for kind in ("glb", "bin", "json"))]
    town = whole.layout.town
    at, ahead = town.interpolate(300), town.interpolate(301)
    spawn = dict(x=round(at.x, 2), y=round(at.y, 2), heading=round(float(np.arctan2(ahead.y - at.y, ahead.x - at.x)), 4))
    routes = {name: [[round(x, 2), round(y, 2)] for x, y in line.coords] for name, line in whole.layout.lines.items()}
    # A sample of the parked cars, whose looks the traffic borrows.
    looks = [{k: c[k] for k in ("type", "wheel", "colour", "metallic", "dirt")} for t in built[::max(1, len(built) // 40)] for c in json.loads((out / f"{t[0]}_{t[1]}.json").read_text())["parked"][:4]]
    (out / "world.json").write_text(json.dumps(dict(cars=looks[:60], tile=TILE, tiles=built, heights=dict(cell=CELL, scale=.001), kerb=dict(cell=.5, height=KERB), spawn=spawn, routes=routes), separators=(",", ":")))
    (out / "trees.json").write_text(json.dumps(whole.trees, separators=(",", ":")))
    (out / "map.json").write_text(json.dumps(map_data.build(whole.world, unary_union([tile_box(*t) for t in built]).buffer(-9)), separators=(",", ":")))
    records = {t: json.loads((OUT / f"{t[0]}_{t[1]}.json").read_text())["looks"] for t in built if (OUT / f"{t[0]}_{t[1]}.json").exists()}
    far.build(whole, records, out, ROOT)
