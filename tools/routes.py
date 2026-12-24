"""The roads that get full detail, as named centre lines on the local grid."""
import heapq

import numpy as np
from shapely.geometry import LineString, MultiLineString

from frontage import route

DRIVABLE = ("primary", "tertiary", "unclassified", "residential")


class Network:
    """Shortest paths along the real roads, passing through given points."""

    def __init__(self, world):
        self.links = {}
        for road in world["roads"]:
            if road["tags"]["highway"] not in DRIVABLE:
                continue
            for a, b in zip(road["pts"][:-1], road["pts"][1:]):
                a, b = tuple(a), tuple(b)
                d = float(np.hypot(a[0] - b[0], a[1] - b[1]))
                self.links.setdefault(a, []).append((b, d))
                self.links.setdefault(b, []).append((a, d))

    def nearest(self, xy):
        return min(self.links, key=lambda p: np.hypot(p[0] - xy[0], p[1] - xy[1]))

    def path(self, *through):
        nodes = [self.nearest(p) for p in through]
        out = [nodes[0]]
        for start, goal in zip(nodes[:-1], nodes[1:]):
            best, came, queue = {start: 0.0}, {}, [(0.0, start)]
            while queue:
                d, u = heapq.heappop(queue)
                if u == goal:
                    break
                for v, length in self.links[u]:
                    if d + length < best.get(v, np.inf):
                        best[v], came[v] = d + length, u
                        heapq.heappush(queue, (d + length, v))
            if goal not in best:
                raise ValueError(f"no road from {start} to {goal}")
            leg = [goal]
            while leg[-1] != start:
                leg.append(came[leg[-1]])
            out += leg[::-1][1:]
        return LineString(out)


def lines(world):
    """
    {section: centre line}. Sections are separate files, streamed in as needed. Together they make a figure of eight: the
    town's one-way circuit (town, flambard), joined by link to the way out to Farncombe and back (wey, farncombe, nightingale).
    """
    town, roads = route(world), Network(world)
    station, junction = (518.0, 1290.0), (255.9, 1211.9)
    wey = roads.path(town.coords[0], (320, 330), (640, 470))
    meadrow = roads.path(wey.coords[-1], station)
    corner = meadrow.coords[int(np.argmin([np.hypot(x - 450, y - 1170) for x, y in meadrow.coords]))]
    back = roads.path(corner, junction, wey.interpolate(330).coords[0])
    # From the end of the High Street, along Flambard Way, and up Wharf Street to where it started.
    flambard = roads.path(town.coords[-1], (-260, -145), (217, -22), (161, 19))
    # Flambard Way carries on past Wharf Street to Bridge Road.
    link = roads.path((217, -22), (355, 143), (307, 191))
    return {"town": town, "flambard": flambard, "link": link, "wey": wey, "farncombe": meadrow, "nightingale": back}


def everything(sections):
    return MultiLineString(list(sections.values()))


if __name__ == "__main__":
    from pathlib import Path

    from scipy import ndimage

    from frontage import load
    world = load()
    data = np.load(Path(__file__).resolve().parent.parent / "data" / "terrain.npz")
    names = {tuple(p): r["tags"].get("name") for r in world["roads"] if r["tags"]["highway"] in DRIVABLE for p in r["pts"]}
    for name, line in lines(world).items():
        s = np.arange(0, line.length, 5)
        p = np.array([line.interpolate(d).coords[0] for d in s])
        z = ndimage.map_coordinates(data["z"] / 100.0, [float(data["y1"]) - p[:, 1] - .5, p[:, 0] - float(data["x0"]) - .5], order=1)
        steep = [(int(s[i]), round(float(z[i + 1] - z[i]), 2)) for i in np.nonzero(np.abs(np.diff(z)) > .6)[0]]
        print(name, round(line.length), "m", "ends", [tuple(map(round, line.coords[k])) for k in (0, -1)], "z", z.min().round(1), z.max().round(1), "sudden", steep)
        print("  ", list(dict.fromkeys(names.get(tuple(c)) for c in line.coords)))
