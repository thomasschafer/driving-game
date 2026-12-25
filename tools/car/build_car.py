"""Build the EX90 and write out/car.npz (for previews) and public/assets/ex90.glb: build_car.py [cell size in metres]."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ex90
import glb
import fittings as F
import occlusion
import parts as P
from ex90 import AXLE, WHEEL_Z, body

ROOT = Path(__file__).resolve().parents[2]
TRACK = 1.675


# Error in metres allowed when simplifying, and how much a change of angle counts, as slim.mjs describes.
FULL_LIMITS = dict(default=(.0004, .010), paint=(.0002, .080), gloss=(.0003, .045), glass=(.0010, .030), glass_dark=(.0010, .030), lens=(.0008, .015), lamp_dark=(.0008, .008),
                   cloth=(.0020, .015), lining=(.010, .005), gap=(.0006, .003), trim=(.006, .005), shadow=(.0025, .001), satin=(.0008, .010))
LITE_LIMITS = dict(default=(.0010, .008), paint=(.0005, .030), gloss=(.0007, .018), glass=(.0020, .012), glass_dark=(.0020, .012), lamp_dark=(.0020, .005),
                   cloth=(.0060, .010), gap=(.0008, .002), trim=(.010, .004), shadow=(.0025, .001), satin=(.0020, .008), plate_text=(.0005, .001))
# What a phone's screen can't show.
LITE_LEAVES_OUT = ("lens", "lining", "indicator", "screen")


def welded(part, corner=.45):
    """Join vertices that meet at much the same angle, so that the simplifier can work across them."""
    v, n, t = part
    key = np.concatenate([np.round(v / 2e-6), np.round(n / corner)], 1).astype("i8")
    _, first, index = np.unique(key, axis=0, return_index=True, return_inverse=True)
    index = index.ravel()
    normal = np.zeros((len(first), 3))
    np.add.at(normal, index, n)
    t = index[t]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
    return v[first], normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9), t


def shadow():
    """One low-detail part for the whole car, including its wheels, that only the shadow maps draw."""
    half = ex90.shadow_caster()
    parts = [half, P.moved(half, np.diag([1, -1, 1, 1]))]
    for side in (1, -1):
        for x in (AXLE, -AXLE):
            parts.append(P.moved(P.lathe([(.0001, -.12), (.36, -.12), (.375, -.09), (.375, .09), (.36, .12), (.0001, .12)][::-1], 24), P.frame((1, 0, 0), (0, 1, 0), (x, side * TRACK / 2, WHEEL_Z))))
        parts.append(F.block((.73, side * 1.04, 1.248), (.15, .20, .10), .03))
    v, n, t = F.merge(parts)
    return v, np.tile([0., 0, 1], (len(v), 1)), t


def assemble(cell, lite=False):
    # Only the left side has the charging flap.
    left, right = (ex90.build(cell, .012 if lite else .006, flap) for flap in (True, False))
    out = {}
    if lite:
        for shell in (left, right):
            shell.depth[np.isin(shell.label.astype(str), ["gap"])] = 0
            shell.depth = np.minimum(shell.depth, .010)

    def add(label, part, mirror=False):
        if not all(np.isfinite(a).all() for a in part[:2]):
            raise ValueError(f"part of {label} has bad positions or normals")
        out.setdefault(label, []).append(part)
        if mirror:
            out[label].append(P.moved(part, np.diag([1, -1, 1, 1])))

    for label, part in left.parts().items():
        add(label, part)
    for label, part in right.parts().items():
        add(label, P.moved(part, np.diag([1, -1, 1, 1])))
    add("lens", ex90.lenses(left), True)
    add("lining", ex90.lining(), True)
    for label, part in F.mirrors().items():
        add(label, part, True)
    for label, group in F.lamps().items():
        for part in group:
            add(label, part, True)
    for group in (F.badges(), F.tail_fittings(), F.plates(), F.wiper(), F.roof_fittings(), F.cabin(), F.driver(), {} if lite else F.underside()):
        for label, parts in group.items():
            for part in parts:
                add(label, part)
    if lite:
        out = {k: v for k, v in out.items() if k not in LITE_LEAVES_OUT}
    # The badge sits upright on the nose, with its slash running up to the left as you face it.
    nose_at = lambda y, z: F.on_nose(y, z)[0, 0]
    stand = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
    emblem = P.frame((0, 1, 0), (nose_at(0, .84) - nose_at(0, .75), 0, .09), (nose_at(0, .796), 0, .796)) @ stand
    add("gloss", P.moved(P.lathe([(.064, -.02), (.064, .006), (.061, .009), (.0001, .010)], 48), emblem))
    add("chrome", P.moved(P.lathe([(.071, -.02), (.071, .009), (.068, .012), (.064, .010), (.064, .004)], 48), emblem))
    add("chrome", P.moved(P.flat(P.extrude(P.text_shape("VOLVO", .017, "Rockwell", "bold", .25), .002)), emblem @ np.linalg.inv(stand) @ np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, .0095], [0, 0, 0, 1]])))
    slash = np.array([(nose_at(y, z) + .001, y, z) for y, z in zip(np.linspace(-.262, .205, 14), np.linspace(.712, .880, 14))])
    for part in (slash[:6], slash[8:]):
        add("chrome", P.tube(part, .0055, 8))
    groups = {name: {k: welded(F.merge(v)) for k, v in group.items()} for name, group in (("body", out), ("wheel", F.wheel()), ("hub", F.hub()), ("wheel_blur", F.wheel_blur()))}
    return occlusion.add({**groups, "shadow": {"shadow": shadow()}}, TRACK)


def export(name, groups, limits):
    names = sorted({str(k) for group in groups.values() for k in group})
    pack = lambda group: {str(k): dict(position=v, normal=n, index=t, **({} if c is None else dict(colour=c))) for k, (v, n, t, c) in group.items()}
    raw = ROOT / "out" / f"{name}_raw.glb"
    glb.write(raw, [dict(name=k, parts=pack(group)) for k, group in groups.items()], {n: dict(pbrMetallicRoughness=dict(baseColorFactor=[.5, .5, .5, 1])) for n in names})
    subprocess.run(["node", ROOT / "tools" / "car" / "slim.mjs", raw, ROOT / "public" / "assets" / f"{name}.glb", json.dumps(limits)], check=True)


def main():
    cell = float(sys.argv[1]) if len(sys.argv) > 1 else .014
    groups = assemble(cell)
    (ROOT / "out").mkdir(exist_ok=True)
    data = {}
    for prefix, group in groups.items():
        for label, (v, n, t, _) in group.items():
            data[f"{prefix}|{label}|v"], data[f"{prefix}|{label}|n"], data[f"{prefix}|{label}|t"] = v.astype("f4"), n.astype("f4"), t.astype("i4")
    np.savez(ROOT / "out" / "car.npz", axle=AXLE, wheel_z=WHEEL_Z, track=TRACK, **data)
    if "--glb" in sys.argv:
        export("ex90", groups, FULL_LIMITS)
        export("ex90-lite", assemble(.014, lite=True), LITE_LIMITS)
    for name, group in groups.items():
        print(name, sum(len(t) for _, _, t, _ in group.values()), {str(k): len(t) for k, (_, _, t, _) in group.items()})


if __name__ == "__main__":
    main()
