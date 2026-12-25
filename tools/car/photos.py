"""Reference photos as calibrated cameras, so that the model can be measured from them and drawn over them.

Each photo lists points whose place on the car is known: wheel rims (standard sizes), number plate corners and lettering.
A named coordinate, such as ("px", -2.6), is
solved for from that starting guess. `pairs` are matching points on the left and right of the car, which must mirror each other. The photos themselves are in refs/, which isn't committed.
"""
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

REFS = Path(__file__).resolve().parents[2] / "refs"
AXLE, HUB, RIM, FACE = 2.985 / 2, .382, .2667, .955


def wheel(x, side, hub, top, bottom):
    return [((x, side * (FACE - .012), HUB), hub), ((x, side * FACE, HUB + RIM), top), ((x, side * FACE, HUB - RIM), bottom)]


def tail_point(y, z):
    """The point on the back of the car at a given width and height."""
    from ex90 import body
    x = np.linspace(-2.8, -2.0, 4001)
    return (float(x[np.argmax(body(x, np.full_like(x, y), np.full_like(x, z)) < 0)]), y, z)


def scaled(points, k, dy=0):
    return [(p, (u / k, v / k + dy)) for p, (u, v) in points]


PHOTOS = {
    "rear34": dict(file="ex90/Volvo_EX90_Twin_Motor_Plus_h_14022026.jpg", start=(-6, -5, 1.6),
                   pairs=[((250, 187), (51, 177), (-2.5, .7, 1.25)), ((173, 362), (37, 345), (-2.55, .47, .65)), ((176, 276), (36, 262), (-2.5, .47, .95))], points=scaled([
        *wheel(-AXLE, -1, (783, 630), (789, 510), (787, 750)), *wheel(AXLE, -1, (1674, 572), (1690, 465), (1672, 670)),
        ((("px", -2.6), .26, ("pt", .625)), (85, 483)), ((("px", -2.6), -.26, ("pt", .625)), (209, 500)),
        ((-2.58, .297, 1.054), (101, 318)), ((-2.58, -.297, 1.054), (212, 326))], 1.45, 20)),
    "front34": dict(file="ex90/Volvo_EX90_Twin_Motor_Plus_f_14022026.jpg", start=(6, -5, 1.6),
                    pairs=[((862, 550), (1234, 507), (2.2, .75, .4)), ((965.5, 450), (1213.8, 433), (2.3, .45, .62)), ((919, 339), (1200, 319), (2.2, .52, .89))], points=scaled([
        *wheel(-AXLE, -1, (165, 645), (155, 532), (170, 757)), *wheel(AXLE, -1, (876, 760), (872, 617), (868, 913)),
        ((("px", 2.42), -.26, ("pt", .50)), (1472, 655)), ((("px", 2.42), .26, ("pt", .50)), (1693, 640)), ((("px", 2.42), .26, ("pb", .39)), (1693, 717)), ((("px", 2.42), -.26, ("pb", .39)), (1478, 732)),
        ((("ex", 2.4), 0, ("ez", .74)), (1573, 531))], 1.45)),
    "tail": dict(file="ex90/Volvo_EX90_Twin_Motor_Performance_Ultra_SPA2_Crystal_White_8_.jpg", focal=2.55, start=(-8.5, 0, 1.1), points=[
        (tail_point(y, z), uv) for y, z, uv in (
            (.634, 1.180, (297, 323)), (.634, .908, (291, 468)), (.410, .961, (411, 442)), (-.410, .961, (875, 442)), (.553, .528, (332, 687)),
            (-.553, .528, (950, 687)), (.428, .698, (406, 593)), (-.428, .698, (880, 593)), (0, .744, (642, 566)))]),
    "lamp": dict(file="ex90/Volvo_EX90_Twin_Motor_Performance_Ultra_SPA2_Crystal_White_13_.jpg", focal=2.6, start=(-5, .5, 1.5), points=[
        (tail_point(y, z), uv) for y, z, uv in (
            (.634, 1.180, (513, 449)), (.634, .908, (506, 782)), (.410, .961, (788, 739)), (.690, .994, (441, 670)), (.677, 1.137, (446, 515)),
            (.617, 1.240, (523, 390)), (.460, .910, (735, 787)))]),
    "blue": dict(file="ex90/Volvo_EX90_MY2026_IMG02.jpg", start=(-6, 5, 1.6), points=[
        *wheel(-AXLE, 1, (577, 725), (569, 629), (573, 824)), *wheel(AXLE, 1, (166, 635.5), (162, 565), (166, 704)),
        *((tail_point(y, z), uv) for y, z, uv in (
            (.247, 1.0565, (1001, 480)), (-.247, 1.0565, (1124, 469)), (.634, 1.180, (862, 439.5)), (.634, .908, (863.5, 548.5)), (.782, .6575, (795, 652)),
            (.494, .693, (943, 630)), (.553, .528, (923, 689.5)), (.617, 1.239, (853, 416))))]),
    "rear": dict(file="press/rear.png", focal=3.29, start=(-12, 0, 1.1), points=[
        ((-AXLE, .975, .02), (190, 664)), ((-AXLE, -.975, .02), (770, 664)), ((-2.585, 0, .748), (479.5, 460)), ((-2.53, 0, 1.250), (479.5, 296)),
        ((-2.44, .636, .82), (272, 432)), ((-2.44, -.636, .82), (687.5, 432)), ((-.6, 0, 1.737), (479.5, 163))]),
}


class Camera:
    def __init__(self, name):
        from PIL import Image
        spec = PHOTOS[name]
        self.path = REFS / spec["file"]
        self.size = Image.open(self.path).size
        points = [(p, q) for p, q in spec["points"] if q is not None]
        free = sorted({c[0]: c[1] for p, _ in points for c in p if isinstance(c, tuple)}.items())
        names, pairs = [k for k, _ in free], spec.get("pairs", [])
        eye = np.array(spec["start"], float)
        z = -eye + [0, 0, .8]
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1])
        x /= np.linalg.norm(x)
        self.r0 = np.stack([x, np.cross(z, x), z])

        def unpack(v):
            extra = dict(zip(names, v[7:]))
            return np.array([[extra[c[0]] if isinstance(c, tuple) else c for c in p] for p, _ in points])

        image = np.array([q for _, q in points])

        def residual(v):
            self.set(v)
            # A light pull towards the starting guesses for anything the photo can't pin down.
            # One flat view can't fix its own distance, so a photo may give the focal length instead.
            lens = [(v[0] - np.log(spec["focal"] * self.size[0])) * 100] if "focal" in spec else []
            spots = v[7 + len(names):].reshape(-1, 3)
            mirror = [(self.project(p * [1, sign, 1]) - uv) for p, pair in zip(spots, pairs) for sign, uv in ((-1, pair[0]), (1, pair[1]))]
            return np.concatenate([(self.project(unpack(v)) - image).ravel(), (v[7:7 + len(names)] - [g for _, g in free]) * 25, lens, *(m.ravel() for m in mirror)])

        best = min((least_squares(residual, [np.log(f * self.size[0]), 0, 0, 0, *(eye * k), *(g for _, g in free), *(c for pair in pairs for c in pair[2])], loss="soft_l1", f_scale=2) for f, k in ((1.2, 1), (2.2, 1.7), (4, 3))), key=lambda s: s.cost)
        self.set(best.x)
        self.free = dict(zip(names, best.x[7:].round(3).tolist()))
        self.pairs = best.x[7 + len(names):].reshape(-1, 3).round(3)
        self.error = np.abs(residual(best.x)[:2 * len(points)]).reshape(-1, 2).max(1).round(1)

    def set(self, v):
        self.f, self.r, self.eye = np.exp(v[0]), Rotation.from_rotvec(v[1:4]).as_matrix() @ self.r0, np.array(v[4:7])

    def project(self, p):
        c = (np.atleast_2d(np.asarray(p, float)) - self.eye) @ self.r.T
        return c[:, :2] / c[:, 2:3] * self.f + np.array(self.size) / 2

    def ray(self, u, v):
        d = np.array([u - self.size[0] / 2, v - self.size[1] / 2, self.f]) @ self.r
        return d / np.linalg.norm(d)

    def on(self, uv, axis, value):
        """Where the line of sight through a pixel meets the plane axis = value."""
        d = self.ray(*uv)
        return self.eye + d * (value - self.eye[axis]) / d[axis]


if __name__ == "__main__":
    for name in PHOTOS:
        c = Camera(name)
        print(name, "f", round(c.f), "eye", c.eye.round(2), "errors px", c.error.tolist(), c.free, "pairs", c.pairs.tolist())
