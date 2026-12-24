"""Ordinary unbranded cars to park along the street: public/assets/parked.glb, one node per type."""
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "car")]
import glb
import parts as P
from ex90 import both, curve, front, mirrored, poly, rear, side, above
from surface import Surface, polygon_sdf, smax, smin


@dataclass
class Type:
    length: float
    width: float
    height: float
    base: float          # Wheelbase
    nose: float          # Front overhang
    bonnet: float        # Height at the windscreen's foot
    lead: float          # Height of the bonnet's front edge
    screen: tuple        # Windscreen foot and head, as x ahead of the rear axle
    back: tuple          # Rear window foot and head, likewise
    sill: float          # Bottom of the side windows
    radius: float = .315
    pillars: tuple = ()  # Side window splits, as x ahead of the rear axle
    solid: bool = False  # A van's sides have no windows behind the driver.


TYPES = {
    "hatch": Type(4.28, 1.79, 1.46, 2.63, .85, .98, .76, (2.02, 1.18), (-.66, -.36), .94, pillars=(.95, .02)),
    "estate": Type(4.66, 1.83, 1.48, 2.72, .88, .98, .76, (2.12, 1.26), (-.98, -.72), .95, pillars=(1.02, .08)),
    "suv": Type(4.45, 1.85, 1.66, 2.67, .90, 1.10, .88, (2.02, 1.22), (-.80, -.52), 1.07, .345, pillars=(.98, .05)),
    "city": Type(3.65, 1.66, 1.49, 2.40, .72, 1.00, .80, (1.92, 1.16), (-.46, -.22), .96, .29, pillars=(.90, .06)),
    "van": Type(5.05, 1.98, 1.97, 3.10, .95, 1.18, .95, (2.98, 2.28), (-.96, -.90), 1.14, .33, pillars=(1.95,), solid=True),
}


def build(t, cell):
    x0 = -(t.length - t.base - t.nose)
    x1, half = t.base + t.nose, t.width / 2
    tall = t.height > 1.8
    plan = curve([(x0, half - .07), (x0 + .4, half - .02), (0, half), (t.base, half - .005), (x1 - .4, half - .035), (x1, half - .10)])
    flank = curve([(.15, -.07), (.30, -.03), (.45, -.022), (.60, -.004), (.75, 0), (t.sill - .12, -.012), (t.sill, -.045), (t.sill + .1, -.12)])
    lid = curve([(x0, t.sill + .07), (t.screen[0] - .15, t.bonnet + .035), (t.screen[0] + .25, t.bonnet - .02), (x1 - .22, t.lead + .02), (x1 - .02, t.lead - .08)])
    top = curve([(t.back[1] - .25, t.height - .055), (t.back[1] + .4, t.height - .012), (.9, t.height), (t.screen[1], t.height - .035), (t.screen[1] + .4, t.height - .15)])
    bend = curve([(0, 0), (.45, .03), (.65, .10), (.78, .22), (.88, .40), (1.0, .75)])
    lean = .10 if tall else .30

    def f(x, y, z):
        a = np.abs(y)
        wheels = np.minimum(np.hypot(x, z - t.radius), np.hypot(x - t.base, z - t.radius))
        lip = .012 * np.exp(-(((wheels - t.radius - .055) / .045) ** 2))
        low = smax(a - (plan(x) + flank(z) + lip), z - (lid(x) - .07 * a ** 2), .05)
        low = smax(low, x - (x1 - bend(a / half) - .10 * np.clip(z - .55, 0, 1) - .22 * np.clip(.38 - z, 0, 1)), .05)
        low = smax(low, (x0 + bend(a / half) * .8 + .06 * np.clip(z - .6, 0, 1) + .25 * np.clip(.38 - z, 0, 1)) - x, .05)
        low = smax(low, .19 - z, .02)
        k = (z - t.sill) / (t.height - t.sill)
        wall = a - (half - .055 - lean * (z - t.sill) * (1 + .35 * np.clip(k, 0, 1)))
        fore = x - (t.screen[0] + (t.screen[1] - t.screen[0]) * (z - t.bonnet) / (t.height - .04 - t.bonnet) - .16 * (a / half) ** 2)
        aft = (t.back[0] + (t.back[1] - t.back[0]) * (z - t.sill) / (t.height - .05 - t.sill) + .10 * (a / half) ** 2) - x
        cab = smax(smax(smax(wall * .95, z - (top(x) - .06 * (a / half) ** 2), .05), fore * .62, .035), aft * .92, .035)
        body = smin(low, smax(cab, t.sill - .1 - z, .02), .03)
        return smax(body, -smax(wheels - t.radius - .055, .5 * half - a, .03), .008)

    s = Surface(f, (x0 - .06, 0, .12), (x1 + .06, half + .06, t.height + .06), cell, "paint")
    wheels = lambda p: np.minimum(np.hypot(p[:, 0], p[:, 2] - t.radius), np.hypot(p[:, 0] - t.base, p[:, 2] - t.radius))
    s.paint(lambda p: np.maximum(wheels(p) - t.radius - .059, p[:, 1] - (plan(p[:, 0]) + flank(p[:, 2]) - .004)), "trim")
    s.paint(lambda p: p[:, 2] - .25, "trim", 0, ("paint",))
    on = ("paint",)
    # Side windows follow the windscreen and back window.
    high = t.height - (.16 if tall else .115)
    slope = lambda ends, z, low: ends[0] + (ends[1] - ends[0]) * (z - low) / (t.height - low)
    window = [(slope(t.screen, t.sill, t.bonnet) - .20, t.sill + .015), (slope(t.screen, high, t.bonnet) - .20, high), (slope(t.back, high, t.sill) + .22, high - .012), (slope(t.back, t.sill, t.sill) + .24, t.sill + .03)]
    if t.solid:
        window = [window[0], window[1], (t.pillars[0], high), (t.pillars[0], t.sill + .015)]
    s.paint(side(poly(window, .03)), "gloss", .003, on)
    xs = [window[2][0] - .05, *sorted(() if t.solid else t.pillars), window[1][0] + 1.0]
    for a, b in zip(xs[:-1], xs[1:]):
        pane = lambda q, a=a, b=b: np.maximum(polygon_sdf(q, window) + .022, np.maximum(a + .03 - q[:, 0], q[:, 0] - b + .03))
        s.paint(side(pane), "glass", .005, ("gloss",))
    foot, head = t.screen[0] - .02, t.screen[1] + .06
    s.paint(above(poly(both([(foot, 0), (foot - .05, half * .5), (foot - .19, half * .80), (head - .10, half * .63), (head, half * .3), (head, 0)]), .03), t.bonnet + .02), "glass", .004, on)
    if not t.solid:
        s.paint(rear(poly(mirrored([(half * .70, t.sill + .06), (half * .60, t.height - .15), (0, t.height - .13)]), .04), t.back[1] + .1), "glass", .004, on)
    lamp = t.sill - .10
    s.paint(rear(poly([(half * .62, lamp - .22), (half * .60, lamp - .02), (half * .72, lamp + .06), (half + .1, lamp + .05), (half + .1, lamp - .22)], .02), x0 + .42), "tail_lamp", .003, on)
    s.paint(rear(poly(mirrored([(half * .42, .42), (half * .40, .56), (0, .56)]), .02), x0 + .3), "trim", .01, on)
    s.paint(rear(lambda q: q[:, 1] - .36, x0 + .5), "trim", .004, on)
    level = t.lead - .16
    s.paint(front(poly([(half * .50, level), (half * .52, level + .10), (half * .75, level + .16), (half + .1, level + .19), (half + .1, level + .02), (half * .8, level - .02)], .02), x1 - .62), "head_lamp", .004, on)
    s.paint(front(poly(mirrored([(half * .40, level + .01), (half * .42, level + .09), (0, level + .09)]), .015), x1 - .5), "trim", .012, on)
    s.paint(front(poly(mirrored([(half * .60, .27), (half * .52, level - .13), (0, level - .13)]), .03), x1 - .6), "trim", .018, on)
    doors = sorted([*t.pillars, .42 if not t.solid else .9])[-2:] if not t.solid else [t.pillars[0]]
    front_edge = t.screen[0] - .10
    s.groove(side(poly([(front_edge - .06, t.sill + .3), (front_edge, t.sill - .1), (front_edge - .03, .30), (t.pillars[0], .30), (t.pillars[0], t.sill + .3)], .02)), .007, "gap", .01, on)
    if not t.solid:
        s.groove(side(poly([(t.pillars[0], t.sill + .3), (t.pillars[0], .30), (.52, .30), (.30, .62), (.06, t.sill - .1), (t.pillars[1], t.sill + .3)], .02)), .007, "gap", .01, on)
    s.groove(rear(poly(mirrored([(half * .66, .60), (half * .66, t.sill + .3), (0, t.sill + .3)]), .03), x0 + .4), .007, "gap", .01, on)
    parts = {}

    def add(label, part, mirror=False):
        parts.setdefault(label, []).append(part)
        if mirror:
            parts[label].append(P.moved(part, np.diag([1, -1, 1, 1])))

    for label, part in s.parts().items():
        add(label, part, True)
    lined = ~np.isin(s.label.astype(str), ["glass"]) & (s.v[s.t].mean(1)[:, 2] > t.sill - .05)
    used, index = np.unique(s.t[lined], return_inverse=True)
    n = s.normals(s.v[used])
    add("lining", (s.v[used] - n * .04, -n, index.reshape(-1, 3)[:, [0, 2, 1]]), True)
    for x, y in ((t.screen[1] - .35, .36), *(() if t.solid else ((.25, .36),))):
        add("lining", P.box((x, y, t.sill + .02), (.20, .46, .74), .08), True)
    ear = t.screen[0] - .42
    add("paint", P.box((ear, half + .03, t.sill + .09), (.12, .20, .14), .05), True)
    plate = P.flat(P.extrude(P.Polygon([(-.26, -.055), (.26, -.055), (.26, .055), (-.26, .055)]), .006))
    add("plate_rear", P.moved(plate, P.frame((0, -1, 0), (.05, 0, 1), (x0 - .004, 0, .50))))
    add("plate_front", P.moved(plate, P.frame((0, 1, 0), (-.02, 0, 1), (x1 - .012, 0, level - .22))))
    for x in (0, t.base):
        for sign in (1, -1):
            turn = np.diag([1., sign, 1, 1])
            turn[:3, 3] = x, sign * (half - .115), t.radius
            for label, group in wheel(t.radius).items():
                for part in group:
                    add(label, P.moved(part, turn))
    middle = (x0 + x1) / 2
    merged = {}
    for label, group in parts.items():
        v = np.concatenate([g[0] for g in group]) - [middle, 0, 0]
        base = np.cumsum([0] + [len(g[0]) for g in group[:-1]])
        merged[str(label)] = dict(position=v, normal=np.concatenate([g[1] for g in group]), index=np.concatenate([g[2] + b for g, b in zip(group, base)]))
    return merged


def wheel(r):
    rim, w = r * .70, .10
    side_ = [(rim, w - .01), (rim + .02, w), (r - .02, w - .004), (r, w - .03)]
    tyre = P.lathe(([*side_, *[(a, -b) for a, b in reversed(side_)]])[::-1], 28)
    dish = P.lathe([(rim, w - .02), (rim - .012, w - .035), (rim - .02, .01), (.0001, .02)][::-1][::-1], 28)
    face = []
    shape = P.Polygon([(.03, -.030), (rim - .012, -.045), (rim - .012, .020), (.03, .030)])
    for i in range(5):
        m = P.extrude(shape, .03)
        a, v = i * 2 * np.pi / 5, m.vertices.copy()
        import trimesh
        m = trimesh.Trimesh(np.stack([v[:, 0] * np.cos(a) - v[:, 1] * np.sin(a), v[:, 2] + w - .055, v[:, 0] * np.sin(a) + v[:, 1] * np.cos(a)], 1), m.faces, process=False)
        if m.volume < 0:
            m.invert()
        face.append(P.flat(m))
    return {"tyre": [tyre], "gap": [dish], "alloy": [*face, P.lathe([(rim + .004, w - .012), (rim, w - .004), (rim - .012, w - .004), (rim - .014, w - .02)], 28), P.lathe([(.045, w - .03), (.04, w - .018), (.0001, w - .018)], 12)]}


def distant(parts):
    """One piece, coloured by vertex: alpha is 1 for paint, which takes the car's own colour, and 0 for everything else."""
    looks = {"paint": (1, 1, 1, 1), "glass": (.010, .012, .014, 0), "trim": (.006, .006, .006, 0), "tyre": (.008, .008, .008, 0), "head_lamp": (.3, .32, .34, 0),
             "tail_lamp": (.10, .002, .003, 0), "plate_rear": (.62, .40, .02, 0), "plate_front": (.6, .6, .58, 0), "alloy": (.25, .25, .26, 0)}
    kept = [(parts[k], look) for k, look in looks.items() if k in parts]
    base = np.cumsum([0] + [len(p["position"]) for p, _ in kept[:-1]])
    return {"distant": dict(position=np.concatenate([p["position"] for p, _ in kept]), normal=np.concatenate([p["normal"] for p, _ in kept]),
                            colour=np.concatenate([np.tile(np.array(look, "f4"), (len(p["position"]), 1)) for p, look in kept]), index=np.concatenate([p["index"] + b for (p, _), b in zip(kept, base)]))}


if __name__ == "__main__":
    nodes = [dict(name=name, parts=build(t, .026)) for name, t in TYPES.items()]
    # Again for a distance, without what can't be seen from there.
    nodes += [dict(name=f"{n['name']}_far", parts=distant(n["parts"])) for n in nodes]
    labels = sorted({k for n in nodes for k in n["parts"]})
    raw = ROOT / "out" / "parked_raw.glb"
    glb.write(raw, nodes, {k: {} for k in labels})
    subprocess.run(["node", ROOT / "tools" / "optimise.mjs", raw, ROOT / "public" / "assets" / "parked.glb", ".003", "lining,trim", ".03"], check=True)
    print(labels, {n["name"]: sum(len(p["index"]) for p in n["parts"].values()) for n in nodes})
