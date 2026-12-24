"""List the buildings that face the main route, in order along it, with their real frontage widths and heights."""
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import linemerge

DATA = Path(__file__).resolve().parent.parent / "data"
ROUTE_WAYS = [24584817, 23059981, 4755905, 33127354, 23915959, 23915960, 23059740]


def load():
    return json.loads((DATA / "world.json").read_text())


def route(world):
    """The centre line from Bridge Road, up Bridge Street and west along the High Street."""
    ways = {r["id"]: r for r in world["roads"]}
    merged = linemerge([LineString(ways[i]["pts"]) for i in ROUTE_WAYS])
    if merged.geom_type != "LineString":
        raise ValueError("route ways don't join up")
    return merged if merged.coords[0][0] > merged.coords[-1][0] else LineString(merged.coords[::-1])


def frontages(world, reach=11.0):
    line = route(world)
    polys = {b["id"]: Polygon(b["poly"]) for b in world["buildings"]}
    near = {k: p for k, p in polys.items() if p.distance(line) < reach}
    out = []
    for b in world["buildings"]:
        if b["id"] not in near:
            continue
        pts = np.array(b["poly"])
        if Polygon(pts).exterior.is_ccw is False:
            pts = pts[::-1]
        for i in range(len(pts)):
            p, q = pts[i], pts[(i + 1) % len(pts)]
            width = np.linalg.norm(q - p)
            if width < 1.5:
                continue
            mid, normal = (p + q) / 2, np.array([q[1] - p[1], p[0] - q[0]]) / width
            s = line.project(Point(mid))
            foot = np.array(line.interpolate(s).coords[0])
            gap = np.linalg.norm(foot - mid)
            if gap > reach or normal @ (foot - mid) / gap < .75:
                continue
            sight = LineString([mid + normal * .05, foot])
            if any(sight.crosses(o) or o.contains(sight) for k, o in near.items() if k != b["id"]) or sight.intersection(polys[b["id"]]).length > .3:
                continue
            ahead = np.array(line.interpolate(min(s + 1, line.length)).coords[0]) - np.array(line.interpolate(max(s - 1, 0)).coords[0])
            left = ahead[0] * (mid - foot)[1] - ahead[1] * (mid - foot)[0] > 0
            out.append(dict(id=b["id"], edge=i, s=round(s, 1), side="L" if left else "R", width=round(float(width), 1), gap=round(float(gap), 1),
                            eaves=round(b["eaves"] - b["ground"], 1), ridge=round(b["ridge"] - b["ground"], 1), a=p.round(3).tolist(), b=q.round(3).tolist(), tags=b["tags"]))
    # Some buildings are mapped twice, with one outline on top of the other. Keep the front that says more about itself.
    kept = []
    for f in sorted(out, key=lambda f: (-len(f["tags"]), f["id"])):
        if not any(np.hypot(*np.subtract(f["a"], g["a"])) < .3 and np.hypot(*np.subtract(f["b"], g["b"])) < .3 for g in kept):
            kept.append(f)
    return sorted(kept, key=lambda f: (f["side"], f["s"]))


if __name__ == "__main__":
    world = load()
    print("route", round(route(world).length), "m")
    for f in frontages(world):
        t = f["tags"]
        print(f["side"], f["s"], f["id"], f"w{f['width']} gap{f['gap']} e{f['eaves']} r{f['ridge']}", t.get("addr:housenumber", ""), t.get("name", ""), t.get("shop") or t.get("amenity") or t.get("office") or "")
