"""Parked cars: marked bays beside the kerb, and which car stands in each."""
import random

import numpy as np
from shapely.geometry import LineString, Polygon

from kit import flat_polygon
from streets import frame_at

# (from, to, side): metres along the route, +1 for the left going west.
BAYS = [(82, 120, 1), (128, 160, -1), (262, 292, -1), (326, 352, 1), (392, 424, -1), (442, 470, 1), (504, 530, -1), (566, 604, 1), (612, 636, -1)]
# Length, width and height of each design in tools/car/designs.py, which traffic.py checks against these.
SIZES = {
    "supermini": (4.06, 1.74, 1.475), "hatchback": (4.28, 1.80, 1.462), "runabout": (3.98, 1.69, 1.505), "estate": (4.66, 1.83, 1.482),
    "crossover": (4.40, 1.836, 1.62), "carrier": (4.702, 1.88, 1.72), "panel": (4.44, 1.83, 1.84), "courier": (4.98, 1.97, 1.97),
}
# How common each is in the town's bays, and outside people's homes.
TOWN = {"supermini": .22, "hatchback": .18, "runabout": .11, "estate": .10, "crossover": .20, "carrier": .11, "panel": .05, "courier": .03}
HOMES = {"supermini": .20, "hatchback": .17, "runabout": .13, "estate": .10, "crossover": .18, "carrier": .11, "panel": .06, "courier": .05}
WHEELS = {
    "supermini": {"five": .55, "ten": .15, "steel": .30}, "hatchback": {"ten": .55, "five": .45}, "runabout": {"steel": .85, "five": .15}, "estate": {"ten": .6, "five": .4},
    "crossover": {"blades": .6, "five": .4}, "carrier": {"blades": .55, "ten": .45}, "panel": {"steel": .6, "van": .4}, "courier": {"van": .75, "five": .25},
}
# Linear colour, whether it's metallic, and how common it is on British roads.
PAINTS = [
    ((.085, .090, .098), True, .17), ((.19, .20, .21), True, .07), ((.008, .008, .010), True, .15), ((.012, .012, .013), False, .05), ((.72, .73, .73), False, .15), ((.36, .375, .39), True, .13),
    ((.012, .035, .115), True, .08), ((.030, .105, .27), True, .05), ((.075, .13, .19), True, .02), ((.34, .010, .012), False, .05), ((.15, .010, .016), True, .03),
    ((.018, .045, .032), True, .02), ((.30, .26, .20), True, .02), ((.55, .12, .015), True, .01),
]
VAN_PAINTS = [((.72, .73, .73), False, .72), ((.36, .375, .39), True, .10), ((.085, .090, .098), True, .08), ((.012, .035, .115), True, .06), ((.34, .010, .012), False, .04)]
# The sheet of number plates in tools/car/plates.py starts with old ones, for the oldest cars, and ends with those kept for traffic.
# The bays in the town have some to themselves.
OLD_PLATES, PLATES = 28, 120
TOWN_PLATES, HOME_PLATES = (range(0, 8), range(OLD_PLATES, 72)), (range(8, OLD_PLATES), range(72, PLATES))
KERB_SIDE, BAY = 2.52, 5.7


class Fleet:
    """Chooses cars, and gives each its own number plate until the share runs out and they come round again."""

    def __init__(self, rng, mix, plates):
        self.rng, self.mix, self.plates, self.given, self.last = rng, mix, plates, [0, 0], None

    def pick(self, options):
        return self.rng.choices(list(options), list(options.values()))[0]

    def kind(self):
        """Never the same twice running, as a row of matching cars looks like a mistake."""
        self.last = self.pick({k: w for k, w in self.mix.items() if k != self.last})
        return self.last

    def car(self, kind, at, heading, height, kerb=0.0, side=0, plate=None):
        """
        A car standing at a point. With `kerb`, its wheels on one side (+1 for its left) are up on a kerb that high. `plate` is
        two numbers from 0 to 1 that pick its number plate, for when the cars aren't chosen one after another.
        """
        rng = self.rng
        ahead = np.array([np.cos(heading), np.sin(heading)])
        left = np.array([-ahead[1], ahead[0]])
        front, back, l, r = (float(height(at + d)[0]) for d in (ahead * 1.4, ahead * -1.4, left * .75, left * -.75))
        l, r = l + kerb * (side > 0), r + kerb * (side < 0)
        colour, metallic, _ = rng.choices(paints := VAN_PAINTS if kind in ("panel", "courier") else PAINTS, [w for *_, w in paints])[0]
        new = kind != "runabout"
        if plate is None:
            number = self.plates[new][self.given[new] % len(self.plates[new])]
            self.given[new] += 1
        else:
            number = self.plates[new][int(plate[new] * len(self.plates[new]))]
        dirt = min(1.0, rng.betavariate(1.5, 3.6) + (.12 if kind in ("panel", "courier", "runabout") else 0))
        return dict(type=kind, wheel=self.pick(WHEELS[kind]), x=round(float(at[0]), 3), y=round(float(at[1]), 3), z=round((front + back) / 2 + kerb / 2, 3), heading=round(float(heading), 4),
                    pitch=round(float(np.arctan2(front - back, 2.8)), 4), roll=round(float(np.arctan2(l - r, 1.5)), 4), colour=colour, metallic=metallic, dirt=round(dirt, 2), plate=number)


def park(batch, line, height):
    """Mark the bays and fill most of them. Returns the cars and the strips of kerb that they use."""
    rng, cars, strips = random.Random(21), [], []
    fleet = Fleet(rng, TOWN, TOWN_PLATES)
    if batch.bounds is not None and not any(batch.near(p, 80) for p in line.segmentize(20).coords):
        return cars, strips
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
            kind = fleet.kind()
            p, d, n = frame_at(line, start + (i + .5) * BAY + rng.uniform(-.3, .3))
            at = p + n * side * (KERB_SIDE - SIZES[kind][1] / 2 - rng.uniform(.04, .22))
            # Now and then somebody comes in the other way round, or doesn't bother to straighten up.
            heading = np.arctan2(d[1], d[0]) + (np.pi if rng.random() < .15 else 0) + rng.gauss(0, .030 if rng.random() < .2 else .010)
            cars.append(fleet.car(kind, at, heading, height))
    return cars, strips


def outline(car, grow=0.0):
    length, width, _ = SIZES[car["type"]]
    d = np.array([np.cos(car["heading"]), np.sin(car["heading"])])
    n, a, b = np.array([-d[1], d[0]]), length / 2 + grow, width / 2 + grow
    c = np.array([car["x"], car["y"]])
    return [c + d * a * i + n * b * j for i, j in ((1, 1), (-1, 1), (-1, -1), (1, -1))]


def blockers(cars):
    """Boxes standing in for the cars while light is baked."""
    if not cars:
        return {}
    position, index = [], []
    for car in cars:
        tall, k = SIZES[car["type"]][2], len(position)
        van = car["type"] in ("panel", "courier")
        for lift, inset in ((.22, 0), (tall * .62, 0), (tall, -.12 if van else -.32)):
            position += [[*p, car["z"] + lift] for p in outline(car, inset)]
        for ring in (0, 4):
            for i in range(4):
                a, b = k + ring + i, k + ring + (i + 1) % 4
                index += [[a, a + 4, b], [b, a + 4, b + 4]]
        index += [[k + 8, k + 10, k + 9], [k + 8, k + 11, k + 10], [k, k + 1, k + 2], [k, k + 2, k + 3]]
    position = np.array(position, float)
    return {"cars": dict(position=position, colour=np.full((len(position), 4), .25, "f4"), index=np.array(index))}
