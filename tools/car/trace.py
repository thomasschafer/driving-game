"""Find which points of the modelled body lie under given photo pixels: trace.py PHOTO 'name:u,v name:u,v ...'"""
import sys

import numpy as np

from ex90 import body
from photos import Camera


def hit(camera, uv):
    d = camera.ray(*uv)
    t = np.linspace(1, 25, 12000)
    f = body(*(camera.eye + d * t[:, None]).T)
    inside = np.nonzero(f < 0)[0]
    return camera.eye + d * t[inside[0]] if len(inside) else None


if __name__ == "__main__":
    camera = Camera(sys.argv[1])
    for item in sys.argv[2].split():
        name, uv = item.split(":")
        p = hit(camera, tuple(map(float, uv.split(","))))
        print(f"{name:10s}", "misses" if p is None else "x %.3f  |y| %.3f  z %.3f" % (p[0], abs(p[1]), p[2]))
