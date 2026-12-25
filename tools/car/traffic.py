"""Ordinary unbranded cars to park along the street: public/assets/parked.glb and the number plates in parked.png.

traffic.py [names, comma separated] builds only those cars, into out/parked.glb, for a quick look with studio.mjs --draft.
"""
import json
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "car"), str(ROOT / "tools" / "world")]
import glb
import parts as P
import plates
import wheels
from bodywork import LOOKS
from designs import CARS
from parking import SIZES, WHEELS

DRAWN = ("paint", "solid", "cabin", "glass", "plate")
# Most triangles, and most error in metres, for each piece of a car.
LIMITS = {"shell": (16000, .0025), "extras": (3500, .0026), "cabin": (2500, .018), "far": (1750, .05), "wheel": (1700, .030)}
# Larger vehicles use a coarser base voxel cell; refine() still sharpens cut details to half that.
CELLS = {"bus": (.032, .065)}


# Lamps that can light up are marked in the colour's alpha, which is otherwise 1 on solid parts. src/world/cars.ts has the same list.
LAMPS = {"brake": .85, "running": .70, "indicator": .55, "display": .40}


def lamp(label, part):
    """What each vertex lights up as, or 1. Cars point along +x, with their middle at the origin."""
    front, high = part[0][:, 0] > 0, part[0][:, 2] > .55
    if label == "glow_red":
        return np.where(high, LAMPS["brake"], 1)
    if label == "red":
        # Lower ones are reflectors in the bumper.
        return np.where((part[0][:, 2] > .65) & ~front, LAMPS["brake"], 1)
    if label == "amber":
        return np.full(len(front), LAMPS["indicator"])
    if label == "dest_amber":
        return np.full(len(front), LAMPS["display"])
    if label == "lamp_silver":
        return np.where(high & ~front, LAMPS["indicator"], 1)
    if label == "lamp_white":
        return np.where(front, LAMPS["running"], 1)
    return np.ones(len(front))


def joined(group):
    """
    Labelled parts as one mesh that keeps each vertex's look: colour (as square roots, for depth in the darks) and opacity or
    lamp, then roughness and metalness, or where it is on the number plate.
    """
    v, n, t, colour, uv, drawn, base = [], [], [], [], [], [], 0
    for label, part in group:
        kind, tint, opacity, rough, metal = LOOKS[label]
        k = len(part[0])
        v.append(part[0]), n.append(part[1]), t.append(part[2] + base)
        colour.append(np.column_stack([np.tile(np.sqrt(tint), (k, 1)), lamp(label, part) if kind == "solid" else np.full(k, opacity)]).astype("f4"))
        uv.append(part[3] if len(part) > 3 else np.tile(np.array([rough, metal], "f4"), (k, 1)))
        drawn.append(np.tile(np.array([DRAWN.index(kind), 0], "f4"), (k, 1)))
        base += k
    return dict(position=np.concatenate(v), normal=np.concatenate(n), index=np.concatenate(t), colour=np.concatenate(colour), uv=np.concatenate(uv), uv1=np.concatenate(drawn))


def placed(group, s,):
    """Moves the origin from the rear axle to the middle of the car's length, where parked cars are placed by."""
    shift = np.eye(4)
    shift[0, 3] = -(s.x0 + s.x1) / 2
    return [(label, (*P.moved(part[:3], shift), *part[3:])) for label, part in group]


def far_look(label, part):
    """From a distance everything is opaque: windows are dark, and alpha is 1 on what takes the car's own colour, a lamp's mark, or 0."""
    kind, tint, opacity, *_ = LOOKS[label]
    if label == "dest_amber":
        return (*np.sqrt(tint), LAMPS["display"])
    if label in ("deep_red", "red") and part[0][:, 2].mean() > .55:
        return (*np.sqrt(tint), LAMPS["brake"])
    if label in ("lamp_black", "lamp_silver") and part[0][:, 0].mean() > 1 and part[0][:, 2].mean() > .55:
        return (*np.sqrt(tint), LAMPS["running"])
    if kind == "paint":
        return 1, 1, 1, 1
    if kind == "plate":
        return (.85, .68, .12, 0) if part[3][0, 0] > .5 else (.80, .80, .78, 0)
    if label == "wheel_trim":
        return .30, .30, .31, 0  # As dark as the gaps between spokes make it.
    return (*np.sqrt(tint), 0)


def build(name):
    cell, far_cell = CELLS.get(name, (.0135, .040))
    car, far = CARS[name](False, cell), CARS[name](True, far_cell)
    car.arches(), far.arches()
    s = car.shape
    nodes = [("shell", car.shell_parts()), ("extras", car.extras), ("cabin", car.cabin + car.lining())]
    nodes = [dict(name=f"{name}:{k}", parts={"x": joined(placed(g, s))}) for k, g in nodes]
    # Plates stand off a little further, clear of the simplified body.
    group = far.shell_parts() + [(label, (part[0] + part[1] * .025, *part[1:]) if label == "plate" else part) for label, part in far.extras]
    for x in (0, s.base):
        for side in (1, -1):
            m = np.diag([s.radius, s.radius * side, s.radius, 1.0])
            m[:3, 3] = x, side * hub(s), s.radius
            group += [(label, P.moved(part, m)) for label, part in wheels.distant(s.radius)]
    whole = joined(placed(group, s))
    whole["colour"] = np.concatenate([np.tile(np.array(far_look(label, part), "f4"), (len(part[0]), 1)) for label, part in group])
    whole["uv1"][:] = 0
    nodes.append(dict(name=f"{name}:far", parts={"x": whole}))
    real = (s.x1 - s.x0, 2 * s.half, s.height)
    if name in SIZES and not np.allclose(real, SIZES[name], atol=.006):
        raise ValueError(f"parking.py has {name} as {SIZES[name]}, but it's {np.round(real, 3)}")
    seat = (round(car.seat[0] - (s.x0 + s.x1) / 2, 3), round(car.seat[1], 3), *([round(car.seat[2], 3)] if len(car.seat) > 2 else []))
    size = dict(seat=seat, length=round(s.x1 - s.x0, 3), width=round(2 * s.half, 3), height=s.height, radius=s.radius, rear=round(-(s.x0 + s.x1) / 2, 4), base=s.base, hub=round(hub(s), 4))
    return nodes, size


def hub(s):
    """How far out the middle of each wheel sits: its face is just inside the arch."""
    return s.half - .022 - wheels.HALF * s.radius


def main():
    names = sys.argv[1].split(",") if len(sys.argv) > 1 else list(CARS)
    unknown = set(names) - set(CARS)
    if unknown:
        raise SystemExit(f"no such car: {unknown}")
    if not set(SIZES).issubset(CARS) or not {w for mix in WHEELS.values() for w in mix}.issubset(wheels.WHEELS):
        raise SystemExit("parking.py lists cars or wheels that traffic.py doesn't build")
    (ROOT / "out").mkdir(exist_ok=True)
    with Pool(min(4, len(names))) as pool:
        built = pool.map(build, names, 1)
    nodes = [n for group, _ in built for n in group]
    nodes += [dict(name=f"{k}:wheel", parts={"x": joined(make())}) for k, make in wheels.WHEELS.items()]
    raw = ROOT / "out" / "parked_raw.glb"
    glb.write(raw, nodes, {"x": {}})
    sizes = {name: size for name, (_, size) in zip(names, built)}
    (ROOT / "out" / "parked_raw.json").write_text(json.dumps(dict(drawn=DRAWN, limits=LIMITS, sizes=sizes)))
    out = ROOT / ("out" if len(sys.argv) > 1 else "public/assets")
    subprocess.run(["node", ROOT / "tools" / "car" / "pack_parked.mjs", raw, out / "parked.glb"], check=True)
    plates.atlas(ROOT / "public" / "assets" / "parked.png")
    for name, size in sizes.items():
        print(name, size)


if __name__ == "__main__":
    main()
