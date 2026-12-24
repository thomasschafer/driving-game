"""Build the EX90 and write out/car.npz (for previews) and public/assets/ex90.glb: build_car.py [cell size in metres]."""
import sys
from pathlib import Path

import numpy as np

import ex90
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
    for y in (.0,):
        wiper = P.extrude(P.Polygon([(-.02, -.012), (.36, -.006), (.36, .006), (-.02, .012)]), .014)
        add("trim", P.moved(P.flat(wiper), P.frame((0, -1, .03), (.50, 0, 1), (-2.522, y + .10, 1.375))))
    for sign in (1, -1):
        rail = np.linspace(.05, -1.95, 40)
        tube = []
        for a, b in zip(rail[:-1], rail[1:]):
            p, q = [np.array([x, sign * (.612 + ex90.cabin_plan(np.array([x]))[0]), ex90.roof(np.array([x]))[0] - .043]) for x in (a, b)]
            seg = P.box((0, 0, 0), (float(np.linalg.norm(q - p)) + .012, .030, .030), .0145) if not tube else tube[0]
            tube.append(seg)
            add("gloss", P.moved(seg, P.frame(q - p, (0, 1, 0), (p + q) / 2)))
        for x, z in ((.66 - .06, .905), (-.78, .935)):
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
    print({k: len(v[2]) for k, v in car.items()}, sum(len(v[2]) for v in car.values()), "wheel", sum(len(v[2]) for v in wheel.values()))


if __name__ == "__main__":
    main()
