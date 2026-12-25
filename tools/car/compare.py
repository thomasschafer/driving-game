"""Fixed views of the car in the running game: compare.py OUTDIR [photos|chase|close] [place]. Needs `npm run dev`, with PORT if it isn't 5173.

`photos` puts the game's render from each solved camera beside its photo, `chase` shows the car as the player sees it, as sharp as on a laptop's screen, and
`close` looks at its details. Sheets are written as OUTDIR/photos.jpg and so on.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from photos import PHOTOS, Camera

ROOT = Path(__file__).resolve().parents[2]
# The model's origin, mid-wheelbase, is this far ahead of the centre of mass that the game's cameras are placed from.
AHEAD = .0075
SIZE = (1280, 1020)
# The High Street in sun and in shade, open road, and under trees.
HIGH_STREET, SHADE, OPEN, TREES = "town:215", "town:300", "wey:120", "nightingale:300"
# Photos whose camera would be behind a wall anywhere else.
ELSEWHERE = {"rear34": "farncombe:100"}


def view(place, eye, target, lens):
    return "/".join((place, ",".join(f"{q:.4f}" for q in eye), ",".join(f"{q:.4f}" for q in target), f"{lens:.3f}"))


def chase(place, bearing=0., back=8.6, lens=34, up=2.95, ahead=6):
    """The chase camera, as src/camera.ts places it, swung round the car by some degrees, as when it lags behind in a corner."""
    a = np.radians(bearing)
    return view(place, (-back * np.cos(a), back * np.sin(a), up), (ahead * np.cos(a), -ahead * np.sin(a), 1.), lens)


# In sun, in the shade of buildings, under trees, on setts, in corners both ways, uphill, by a wall, and with the sun ahead.
CHASE = [chase(OPEN), chase(SHADE), chase(TREES), chase(HIGH_STREET), chase(OPEN, 25), chase(SHADE, -25), chase("nightingale:120"), chase("farncombe:60"), chase("wey:-120")]
CLOSE = [("-4.2,1.6,1.5", "-2.2,.5,.9", 34), ("-3.6,-2.6,1.0", "-1.5,-.9,.5", 34), ("-2.5,3.4,.9", "-1.4,.95,.45", 30), ("0,4.2,1.35", "0,.9,.85", 44), ("-4.5,-.6,2.3", "-1.6,0,1.5", 34), ("4.4,2.6,1.2", "2,.6,.75", 34)]


def shoot(out, views, size):
    subprocess.run(["node", ROOT / "tools" / "tour.mjs", out, " ".join(views), f"{size[0]}x{size[1]}"], check=True)
    return [out / f"{i:02}.png" for i in range(len(views))]


def beside(out, place):
    names, views, photos = list(PHOTOS), [], []
    for name in names:
        c = Camera(name)
        k = SIZE[0] / c.size[0]
        eye = c.eye + [AHEAD, 0, 0]
        views.append(view(ELSEWHERE.get(name, place), eye, eye + c.r[2] * 5, np.degrees(2 * np.arctan(SIZE[1] / 2 / (c.f * k)))))
        photos.append(Image.open(c.path).convert("RGB").resize((SIZE[0], round(c.size[1] * k)), 3))
    pairs = []
    for photo, shot in zip(photos, shoot(out / "photos", views, SIZE)):
        image, top = Image.open(shot).convert("RGB"), (SIZE[1] - photo.height) // 2
        pair = Image.new("RGB", (SIZE[0] * 2, photo.height))
        pair.paste(photo, (0, 0))
        pair.paste(image.crop((0, top, SIZE[0], top + photo.height)), (SIZE[0], 0))
        pairs.append(pair)
    for name, pair in zip(names, pairs):
        pair.save(out / f"photo-{name}.jpg", quality=90)
    sheet = Image.new("RGB", (SIZE[0] * 2, sum(p.height for p in pairs)))
    y = 0
    for p in pairs:
        sheet.paste(p, (0, y))
        y += p.height
    sheet.thumbnail((1700, 10000))
    sheet.save(out / "photos.jpg", quality=88)


def tiled(out, name, views, columns, size=(1280, 720), crop=None):
    shots = shoot(out / name, views, size)
    if crop:
        for shot in shots:
            Image.open(shot).crop(crop).save(shot)
    subprocess.run([sys.executable, ROOT / "tools" / "contact.py", out / f"{name}.jpg", str(columns), "760", *shots], check=True)


def main():
    out, kinds = Path(sys.argv[1]), (sys.argv[2] if len(sys.argv) > 2 else "photos,chase,close").split(",")
    place = sys.argv[3] if len(sys.argv) > 3 else OPEN
    for kind in kinds:
        if kind == "photos":
            beside(out, place)
        elif kind == "chase":
            tiled(out, kind, CHASE, 3, (2560, 1440), (800, 700, 1760, 1440))
        elif kind == "close":
            tiled(out, kind, ["/".join((place, eye, target, str(lens))) for eye, target, lens in CLOSE], 2)
        else:
            raise ValueError(f"no such comparison: {kind}")


if __name__ == "__main__":
    main()
