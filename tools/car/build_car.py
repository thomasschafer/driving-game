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

    add("chrome", on_surface(P.text_shape("VOLVO", .030, "Rockwell", "bold", .95), .004, -2.58, 1.112))
    add("chrome", on_surface(P.text_shape("EX90", .030), .002, -2.56, .897, .645))
    plate = P.extrude(P.Polygon([(-.26, -.0555), (.26, -.0555), (.26, .0555), (-.26, .0555)]), .004)
    add("plate_rear", P.moved(P.flat(plate), P.frame((0, -1, 0), (.06, 0, 1), (-2.612, 0, .555))))
    add("plate_front", P.moved(P.flat(plate), P.frame((0, 1, 0), (-.02, 0, 1), (2.388, 0, .400))))
    for label, frame, depth in (("plate_text", P.frame((0, -1, 0), (.06, 0, 1), (-2.6165, 0, .5545)), .0006), ("plate_text", P.frame((0, 1, 0), (-.02, 0, 1), (2.3925, 0, .4)), .0006)):
        add(label, P.moved(P.flat(P.extrude(P.text_shape("EX90 EVS", .079, "DIN Condensed", "bold", .10), depth)), frame))
    emblem = P.frame((0, 1, 0), (-.05, 0, 1), (2.372, 0, .735))
    disc = P.lathe([(.082, -.02), (.082, .004), (.079, .007), (.0001, .008)], 48)
    ring = P.lathe([(.086, -.02), (.086, .006), (.083, .009), (.080, .006)], 48)
    stand = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
    add("gloss", P.moved(disc, emblem @ stand)), add("chrome", P.moved(ring, emblem @ stand))
    for y in (.0,):
        wiper = P.extrude(P.Polygon([(-.02, -.012), (.36, -.006), (.36, .006), (-.02, .012)]), .014)
        add("trim", P.moved(P.flat(wiper), P.frame((0, -1, .03), (.50, 0, 1), (-2.522, y + .10, 1.375))))
    for sign in (1, -1):
        x = np.linspace(.12, -2.0, 50)
        rise = np.minimum(1, np.minimum(.12 - x, x + 2.0) / .10) ** .5
        rail = np.stack([x, sign * (.628 + ex90.cabin_plan(x)), ex90.roof(x) - .060 + .034 * rise], 1)
        add("gloss", P.tube(rail, .013))
        for x, z in ((.60, .965), (-.78, .990)):
            handle = P.box((0, 0, 0), (.205, .030, .034), .0145)
            y = ex90.plan(np.array([x]))[0] + ex90.flank(np.array([z]))[0]
            add("paint", P.moved(handle, P.frame((1, 0, 0), (0, 1, 0), (x - .28 if x > 0 else x, sign * (y + .003), z))))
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
        for name, error, coarse in (("ex90", ".00035", "lining,cloth,trim,mirror"), ("ex90-lite", ".001", "lining,cloth,trim,mirror,gap,gloss")):
            subprocess.run(["node", ROOT / "tools" / "optimise.mjs", raw, ROOT / "public" / "assets" / f"{name}.glb", error, coarse], check=True)
    print({k: len(v[2]) for k, v in car.items()}, sum(len(v[2]) for v in car.values()), "wheel", sum(len(v[2]) for v in wheel.values()))


if __name__ == "__main__":
    main()
