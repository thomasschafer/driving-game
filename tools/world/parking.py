"""Parked cars: marked bays beside the kerb, and which car stands in each."""
import random

import numpy as np
from shapely.geometry import LineString, Polygon

from kit import flat_polygon

# (from, to, side): metres along the route, +1 for the left going west.
BAYS = [(82, 120, 1), (128, 160, -1), (262, 292, -1), (326, 352, 1), (392, 424, -1), (442, 470, 1), (504, 530, -1), (566, 604, 1), (612, 636, -1)]
SIZES = {"hatch": (4.28, 1.79, 1.46), "estate": (4.66, 1.83, 1.48), "suv": (4.45, 1.85, 1.66), "city": (3.65, 1.66, 1.49), "van": (5.05, 1.98, 1.97)}
PAINTS = [((.72, .73, .74), .24), ((.012, .012, .014), .20), ((.12, .125, .135), .20), ((.42, .44, .46), .12), ((.02, .05, .16), .12), ((.30, .012, .015), .07), ((.03, .07, .05), .05)]
KERB_SIDE, BAY = 2.52, 5.7


def frame_at(line, s):
    p, q = np.array(line.interpolate(s - .5).coords[0]), np.array(line.interpolate(s + .5).coords[0])
    d = (q - p) / np.linalg.norm(q - p)
    return (p + q) / 2, d, np.array([-d[1], d[0]])


def park(batch, line, height):
    """Mark the bays and fill most of them. Returns the cars and the strips of kerb that they use."""
    rng, cars, strips = random.Random(21), [], []
    for start, end, side in BAYS:
        count = int((end - start) / BAY)
        path = np.array([frame_at(line, s)[0] + frame_at(line, s)[2] * side * (KERB_SIDE - 1.98) for s in np.linspace(start, start + count * BAY, count * 4 + 1)])
        marks = [LineString(path[i:i + 2] if i % 2 else [path[i] + (path[i + 1] - path[i]) * .2, path[i + 1]]) for i in range(0, len(path) - 1)]
        for i in range(count + 1):
            p, _, n = frame_at(line, start + i * BAY)
            marks.append(LineString([p + n * side * (KERB_SIDE - 1.98), p + n * side * (KERB_SIDE + .02)]))
        for m in marks:
            flat_polygon(batch, "marking", m.buffer(.04, cap_style="flat"), lambda q: height(q) + .006, (.62, .62, .59))
        strips.append(LineString([frame_at(line, s)[0] for s in np.linspace(start - .5, start + count * BAY + .5, 20)]).buffer(7, cap_style="flat").intersection(
            Polygon([*(frame_at(line, s)[0] for s in np.linspace(start - .5, start + count * BAY + .5, 20)), *(frame_at(line, s)[0] + frame_at(line, s)[2] * side * 7 for s in np.linspace(start + count * BAY + .5, start - .5, 20))]).buffer(0)))
        for i in range(count):
            if rng.random() < .16:
                continue
            kind = rng.choices(list(SIZES), (.34, .16, .28, .16, .06))[0]
            length, width, tall = SIZES[kind]
            p, d, n = frame_at(line, start + (i + .5) * BAY + rng.uniform(-.25, .25))
            at = p + n * side * (KERB_SIDE - width / 2 - rng.uniform(.04, .20))
            heading = np.arctan2(d[1], d[0]) + rng.gauss(0, .012)
            ahead = np.array([np.cos(heading), np.sin(heading)])
            h = [float(height(at + ahead * a)[0]) for a in (1.4, 0, -1.4)]
            cars.append(dict(type=kind, x=round(float(at[0]), 3), y=round(float(at[1]), 3), z=round((h[0] + h[2]) / 2, 3), heading=round(float(heading), 4), pitch=round(float(np.arctan2(h[0] - h[2], 2.8)), 4),
                             colour=rng.choices([c for c, _ in PAINTS], [w for _, w in PAINTS])[0]))
    return cars, strips


def outline(car, grow=0.0):
    length, width, _ = SIZES[car["type"]]
    d = np.array([np.cos(car["heading"]), np.sin(car["heading"])])
    n, a, b = np.array([-d[1], d[0]]), length / 2 + grow, width / 2 + grow
    c = np.array([car["x"], car["y"]])
    return [c + d * a * i + n * b * j for i, j in ((1, 1), (-1, 1), (-1, -1), (1, -1))]


def blockers(cars):
    """Boxes standing in for the cars while light is baked."""
    position, index = [], []
    for car in cars:
        tall, k = SIZES[car["type"]][2], len(position)
        for lift, inset in ((.22, 0), (.95, 0), (tall, -.32)):
            position += [[*p, car["z"] + lift] for p in outline(car, inset)]
        for ring in (0, 4):
            for i in range(4):
                a, b = k + ring + i, k + ring + (i + 1) % 4
                index += [[a, a + 4, b], [b, a + 4, b + 4]]
        index += [[k + 8, k + 10, k + 9], [k + 8, k + 11, k + 10], [k, k + 1, k + 2], [k, k + 2, k + 3]]
    position = np.array(position, float)
    return {"cars": dict(position=position, colour=np.full((len(position), 4), .25, "f4"), index=np.array(index))}
