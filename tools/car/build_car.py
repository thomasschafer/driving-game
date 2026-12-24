"""Build the EX90 and write out/car.npz (for previews) and public/assets/ex90.glb: build_car.py [cell size in metres]."""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ex90
import glb
import parts as P
from ex90 import AXLE, WHEEL_Z, body

ROOT = Path(__file__).resolve().parents[2]
TRACK = 1.675


def on_surface(shape, depth, x_guess, z, y=0.0, lift=.001):
    """Stand an extruded outline on the car's tail at height z, facing backwards, following the body's curve."""
    m = P.extrude(shape, depth)
    v = m.vertices
    ys, zs = y - v[:, 0], z + v[:, 1]
    lo, hi = np.full(len(v), x_guess - .3), np.full(len(v), x_guess + .3)
    for _ in range(30):
        mid = (lo + hi) / 2
        inside = body(mid, ys, zs) < 0
        lo, hi = np.where(inside, lo, mid), np.where(inside, mid, hi)
    m.vertices = np.stack([hi - lift - v[:, 2], ys, zs], 1)
    if m.volume < 0:
        m.invert()
    return P.flat(m)


def assemble(cell):
    shell, wheels, out = ex90.build(cell), P.wheel(), {}

    def add(label, part, mirror=False):
        out.setdefault(label, []).append(part)
        if mirror:
            out[label].append(P.moved(part, np.diag([1, -1, 1, 1])))

    for label, part in shell.parts().items():
        add(label, part, True)
    # The inside of the shell, seen through the glass.
    lining = ~np.isin(shell.label.astype(str), ["glass", "glass_dark"]) & (shell.v[shell.t].mean(1)[:, 2] > .95)
    used, idx = np.unique(shell.t[lining], return_inverse=True)
    n = shell.normals(shell.v[used])
    add("lining", (shell.v[used] - n * .035, -n, idx.reshape(-1, 3)[:, [0, 2, 1]]), True)
    for label, part in P.mirror().items():
        add(label, part, True)
    for label, group in P.interior().items():
        for part in group:
            add(label, part, label == "cloth")

    add("chrome", on_surface(P.text_shape("VOLVO", .030, "Rockwell", "bold", 1.15), .004, -2.56, 1.054))
    add("chrome", on_surface(P.text_shape("EX90", .028), .002, -2.49, .889, .53))
    plate = P.extrude(P.Polygon([(-.26, -.0555), (.26, -.0555), (.26, .0555), (-.26, .0555)]), .004)
    add("plate_rear", P.moved(P.flat(plate), P.frame((0, -1, 0), (.06, 0, 1), (-2.588, 0, .626))))
    add("plate_front", P.moved(P.flat(plate), P.frame((0, 1, 0), (-.02, 0, 1), (2.385, 0, .505))))
    for label, frame, depth in (("plate_text", P.frame((0, -1, 0), (.06, 0, 1), (-2.5925, 0, .6255)), .0006), ("plate_text", P.frame((0, 1, 0), (-.02, 0, 1), (2.3895, 0, .5045)), .0006)):
        add(label, P.moved(P.flat(P.extrude(P.text_shape("EX90 EVS", .079, "DIN Condensed", "bold", .10), depth)), frame))
    # The badge sits upright on the nose, with its slash running up to the left as you face it.
    def nose_at(y, z):
        lo, hi = 1.5, 2.6
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if body(np.array([mid]), np.array([y]), np.array([z]))[0] < 0 else (lo, mid)
        return lo

    stand = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
    emblem = P.frame((0, 1, 0), (nose_at(0, .84) - nose_at(0, .75), 0, .09), (nose_at(0, .796), 0, .796)) @ stand
    add("gloss", P.moved(P.lathe([(.064, -.02), (.064, .006), (.061, .009), (.0001, .010)], 48), emblem))
    add("chrome", P.moved(P.lathe([(.071, -.02), (.071, .009), (.068, .012), (.064, .010), (.064, .004)], 48), emblem))
    add("chrome", P.moved(P.flat(P.extrude(P.text_shape("VOLVO", .017, "Rockwell", "bold", .25), .002)), emblem @ np.linalg.inv(stand) @ np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, .0095], [0, 0, 0, 1]])))
    slash = np.array([(nose_at(y, z) + .001, y, z) for y, z in zip(np.linspace(-.262, .205, 14), np.linspace(.712, .880, 14))])
    for part in (slash[:6], slash[8:]):
        add("chrome", P.tube(part, .0055, 8))
    # Wiper: an arm from a pivot low on the window, curving out to a slim blade that rests on the glass.
    def glass_at(y, z, lift):
        lo, hi = -2.7, -1.9
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if body(np.array([mid]), np.array([y]), np.array([z]))[0] < 0 else (mid, hi)
        return np.array([lo - lift, y, z])

    add("wiper", P.tube([glass_at(-y, 1.268 + .030 * y, .016 + .016 * np.sin(min(y / .30, 1) * np.pi)) for y in np.linspace(-.02, .30, 12)], .0085, 8))
    add("wiper", P.tube([glass_at(-y, 1.283 + .012 * y, .009) for y in np.linspace(.04, .43, 16)], .0055, 6))
    add("wiper", P.moved(P.box((0, 0, 0), (.040, .060, .044), .016), P.frame((1, 0, 0), (0, 1, 0), glass_at(0, 1.268, .012))))
    for sign in (1, -1):
        x = np.linspace(.10, -2.05, 50)
        rise = np.minimum(1, np.minimum(.10 - x, x + 2.05) / .10) ** .5
        rail = np.stack([x, sign * (.606 + ex90.cabin_plan(x)), ex90.roof(x) - .056 + .038 * rise], 1)
        add("gloss", P.tube(rail, .013))
    merged = {k: merge(v) for k, v in out.items()}
    wheel = {k: merge(v) for k, v in wheels.items()}
    return merged, wheel


def merge(group):
    vs, ns, ts, base = [], [], [], 0
    for v, n, t in group:
        vs.append(v), ns.append(n), ts.append(t + base)
        base += len(v)
    return np.concatenate(vs), np.concatenate(ns), np.concatenate(ts)


def main():
    cell = float(sys.argv[1]) if len(sys.argv) > 1 else .014
    car, wheel = assemble(cell)
    (ROOT / "out").mkdir(exist_ok=True)
    data = {}
    for prefix, group in (("body", car), ("wheel", wheel)):
        for label, (v, n, t) in group.items():
            data[f"{prefix}|{label}|v"], data[f"{prefix}|{label}|n"], data[f"{prefix}|{label}|t"] = v.astype("f4"), n.astype("f4"), t.astype("i4")
    np.savez(ROOT / "out" / "car.npz", axle=AXLE, wheel_z=WHEEL_Z, track=TRACK, **data)
    if "--glb" in sys.argv:
        names = sorted({str(k) for k in [*car, *wheel]})
        pack = lambda group: {str(k): dict(position=v, normal=n, index=t) for k, (v, n, t) in group.items()}
        raw = ROOT / "out" / "ex90_raw.glb"
        glb.write(raw, [dict(name="body", parts=pack(car)), dict(name="wheel", parts=pack(wheel))], {n: dict(pbrMetallicRoughness=dict(baseColorFactor=[.5, .5, .5, 1])) for n in names})
        (ROOT / "public" / "assets").mkdir(parents=True, exist_ok=True)
        for name, error, coarse in (("ex90", ".0003", "lining,cloth,mirror,gap,trim"), ("ex90-lite", ".0008", "lining,cloth,mirror,gap,trim")):
            subprocess.run(["node", ROOT / "tools" / "optimise.mjs", raw, ROOT / "public" / "assets" / f"{name}.glb", error, coarse], check=True)
    print({k: len(v[2]) for k, v in car.items()}, sum(len(v[2]) for v in car.values()), "wheel", sum(len(v[2]) for v in wheel.values()))


if __name__ == "__main__":
    main()
