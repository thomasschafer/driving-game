"""Car parks: bays marked out along both sides of their aisles, and the cars in them."""
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from kit import flat_polygon
from parking import SIZES, TOWN, Fleet, outline
from streets import frame_at, road_width, seeded

BAY, DEEP = 2.45, 4.8
WHITE = (.55, .55, .53)
FULL = .46                    # The share of bays with a car in them.


def fill(batch, world, layout, height):
    """Mark the bays out, and park cars in some of them. Returns the cars."""
    cars, taken = [], []
    blocked = unary_union([layout.lanes, layout.walk, layout.solid.buffer(.5), layout.water, layout.ballast, layout.woods])
    shapely.prepare(blocked)
    for road in world["roads"]:
        if road["tags"].get("service") != "parking_aisle":
            continue
        line, half = LineString(road["pts"]), road_width(road) / 2 + .15
        for side in (1, -1):
            marked = None
            for k, s in enumerate(np.arange(3.0, line.length - 3.0, BAY)):
                p, d, n = frame_at(line, float(s))
                if not batch.near(p, 14):
                    continue
                n = n * side
                corners = [p + n * half - d * BAY / 2, p + n * half + d * BAY / 2, p + n * (half + DEEP) + d * BAY / 2, p + n * (half + DEEP) - d * BAY / 2]
                bay = Polygon(corners)
                if blocked.intersects(bay.buffer(-.15)) or any(bay.intersects(t) and bay.intersection(t).area > .6 for t in taken):
                    marked = None
                    continue
                taken.append(bay)
                for a, b in ((corners[0], corners[3]), (corners[1], corners[2])) if marked is None else ((corners[1], corners[2]),):
                    flat_polygon(batch, "marking", LineString([a, b]).segmentize(2.1).buffer(.045, cap_style="flat"), lambda q: height(q) + .008, WHITE)
                marked = k
                rng = seeded("bay", road["id"], side, k)
                if rng.random() > FULL:
                    continue
                fleet = Fleet(rng, TOWN, (range(8, 28), range(72, 120)))
                kind = fleet.kind()
                at = p + n * (half + DEEP / 2 + rng.uniform(-.15, .25)) + d * rng.uniform(-.12, .12)
                heading = np.arctan2(n[1], n[0]) + (np.pi if rng.random() < .35 else 0) + rng.gauss(0, .025)
                car = fleet.car(kind, at, heading, height, plate=(rng.random(), rng.random()))
                if SIZES[kind][0] < DEEP + .35 and max(abs(car["pitch"]), abs(car["roll"])) < .135 and not blocked.intersects(Polygon(outline(car))):
                    cars.append(car)
    return cars
