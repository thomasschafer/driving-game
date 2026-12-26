"""
Two painted atlases for the street: cutout.webp has signs, plates and plants with hard-edged holes, and decals.webp has what
lies on the road (cracks, patches, covers, gullies, wheel tracks) and on walls (streaks, damp, old signs). Sprites are found by name in CUTOUT and DECAL.
"""
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

BOLD, PLAIN = ("/System/Library/Fonts/HelveticaNeue.ttc", 1), ("/System/Library/Fonts/HelveticaNeue.ttc", 10)
WHITE, BLACK, RED, BLUE, YELLOW = (238, 238, 232), (18, 18, 20), (186, 20, 26), (12, 62, 142), (236, 180, 20)
CUTOUT, DECAL = {}, {}
# Letters for street name plates: the sprite of each, and its width as a share of its height.
GLYPHS = {}
LEAVES = [(70, 96, 34), (84, 110, 42), (58, 84, 30), (98, 122, 50), (76, 104, 44)]


class Sheet:
    """Packs sprites in rows, keeping a gap between them so that they don't bleed together when small."""

    def __init__(self, size, table):
        self.image, self.size, self.table = Image.new("RGBA", size, (0, 0, 0, 0)), size, table
        self.x = self.y = self.row = 0
        table.clear()

    def put(self, name, image):
        w, h = image.size
        if self.x + w > self.size[0]:
            self.x, self.y, self.row = 0, self.y + self.row + 8, 0
        if self.y + h > self.size[1]:
            raise ValueError(f"no room in the atlas for {name}")
        self.image.paste(image, (self.x, self.y))
        inset = 1.0
        self.table[name] = ((self.x + inset) / self.size[0], 1 - (self.y + h - inset) / self.size[1], (self.x + w - inset) / self.size[0], 1 - (self.y + inset) / self.size[1], w / h)
        self.x, self.row = self.x + w + 8, max(self.row, h)

    def save(self, path):
        self.image.save(path, quality=90, method=6, exact=True)


def corners(table, name, flip=False):
    """Texture coordinates for a quad's four corners, anticlockwise from the bottom left."""
    u0, v0, u1, v1, _ = table[name]
    if flip:
        u0, u1 = u1, u0
    return [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]


def bled(image, fallback):
    """Carry colour out past the edges of what's painted, so that small copies have no dark fringe."""
    a = np.asarray(image).astype("f4")
    rgb, alpha = a[..., :3], a[..., 3:] / 255
    out, weight = rgb.copy(), alpha.copy()
    spread = rgb * alpha
    for radius in (2, 6, 18, 60):
        c, w = (ndimage.gaussian_filter(k, (radius, radius, 0)) for k in (spread, weight))
        fill = np.where(w > 1e-3, c / np.maximum(w, 1e-3), np.array(fallback, "f4"))
        out = np.where(weight > .02, out, fill)
        weight = np.maximum(weight, (w > 1e-3) * .05)
        spread = out * weight
    return Image.fromarray(np.concatenate([np.clip(out, 0, 255), alpha * 255], 2).astype("u1"), "RGBA")


def blade(draw, at, tip, wide, colour, bend=0.0):
    """One leaf or stem, lighter on one side of its rib."""
    at, tip = np.array(at, float), np.array(tip, float)
    d = tip - at
    across = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-6)
    u = np.linspace(0, 1, 9)
    rib = at + d * u[:, None] + across * (np.sin(u * np.pi / 2) ** 2 * bend)[:, None]
    half = wide * np.sin(np.pi * np.clip(u, 0, 1) ** .7) ** .8
    for side, light in ((1, 1.12), (-1, .82)):
        draw.polygon([tuple(p) for p in (*rib, *(rib + across * (half * side)[:, None])[::-1])], fill=(*(int(np.clip(c * light, 0, 255)) for c in colour), 255))


def text(draw, box, words, colour, face=BOLD, fill=.86):
    """Words centred in a box, as big as fits."""
    x0, y0, x1, y1 = box
    size = 200
    while size > 6:
        font = ImageFont.truetype(face[0], size, index=face[1])
        l, t, r, b = draw.textbbox((0, 0), words, font=font)
        if r - l <= (x1 - x0) * fill and b - t <= (y1 - y0) * fill:
            break
        size -= 2
    draw.text(((x0 + x1 - l - r) / 2, (y0 + y1 - t - b) / 2), words, font=font, fill=colour)


def smooth(size, paint, k=3):
    image = Image.new("RGBA", (size[0] * k, size[1] * k), (0, 0, 0, 0))
    paint(ImageDraw.Draw(image), size[0] * k, size[1] * k)
    return image.resize(size, Image.LANCZOS)


def spray(rng, size, leaf, greens, count, reach=.47, wide=.42, blooms=(), upright=False):
    """A rounded cluster of leaves, darker inside, with flowers over it if asked for."""
    def paint(d, w, h):
        for i in range(count):
            depth = i / count
            a, r = rng.uniform(0, 2 * np.pi), reach * w * (1 - .55 * depth * rng.random()) * rng.random() ** .5
            x, y = w / 2 + np.cos(a) * r, h / 2 + np.sin(a) * r
            turn = a + rng.gauss(0, .8) if not upright else -np.pi / 2 + rng.gauss(0, .5)
            base = np.array(rng.choice(greens)) * (.42 + .68 * depth) * rng.uniform(.85, 1.15)
            long = leaf * w * rng.uniform(.75, 1.2)
            tip = np.clip([x + np.cos(turn) * long, y + np.sin(turn) * long], 2, w - 3)
            blade(d, (x, y), tip, long * wide / 2, base)
        for colour, number, radius in blooms:
            for _ in range(number):
                a, r = rng.uniform(0, 2 * np.pi), reach * .92 * w * rng.random() ** .5
                x, y, k = w / 2 + np.cos(a) * r, h / 2 + np.sin(a) * r, rng.uniform(.75, 1.2) * radius * w
                shade = rng.uniform(.8, 1.1)
                for p in range(6):
                    t = p * np.pi / 3 + a
                    px, py = x + np.cos(t) * k * .55, y + np.sin(t) * k * .55
                    lit = shade * (1 - .18 * np.sin(t))
                    d.ellipse((px - k * .6, py - k * .6, px + k * .6, py + k * .6), fill=(*(int(np.clip(c * lit, 0, 255)) for c in colour), 255))
                d.ellipse((x - k * .3, y - k * .3, x + k * .3, y + k * .3), fill=(*(int(c * .72) for c in colour), 255))
    return bled(smooth((size, size), paint), greens[0])


def blades(rng, size, count, tall, wide, greens, heads=None):
    """Grass, reeds or the like, growing from the bottom edge."""
    def paint(d, w, h):
        for i in range(count):
            depth = i / count
            x = w * rng.uniform(.16, .84)
            top = h * (1 - rng.uniform(tall * .55, tall))
            tip = (np.clip(x + rng.gauss(0, .13) * w, 3, w - 4), top)
            base = np.array(rng.choice(greens)) * (.55 + .55 * depth) * rng.uniform(.85, 1.15)
            blade(d, (x, h - 1), tip, wide * w, base, rng.uniform(-.06, .06) * w)
            if heads:
                heads(d, rng, tip, w, i)
    return bled(smooth(size, paint), greens[0])


def daisies(d, rng, tip, w, i):
    if i % 7 == 0:
        x, y, k = *tip, w * .032
        yellow = i % 3 == 0
        d.ellipse((x - k, y - k * .7, x + k, y + k * .7), fill=(236, 200, 30, 255) if yellow else (240, 240, 236, 255))
        d.ellipse((x - k * .35, y - k * .3, x + k * .35, y + k * .3), fill=(214, 160, 20, 255))


def umbels(d, rng, tip, w, i):
    if i % 5 == 0:
        x, y = tip
        for _ in range(26):
            a, r = rng.uniform(0, 6.3), w * .085 * rng.random() ** .5
            px, py, k = x + np.cos(a) * r, y + np.sin(a) * r * .45, w * .010
            d.ellipse((px - k, py - k, px + k, py + k), fill=(236, 238, 226, 255))


def plumes(d, rng, tip, w, i):
    if i % 6 == 0:
        x, y = tip
        blade(d, (x, y + w * .16), (x + w * .02, y), w * .022, (112, 84, 52))


def triangle(paint, size=256, up=True):
    def draw(d, w, h):
        r = w * .06
        def tri(k, colour):
            c, top, low = w / 2, h * .07 + k * 1.9, h * .93 - k
            half = (w / 2 - w * .03) - k * 1.75
            pts = [(c, top), (c + half, low), (c - half, low)]
            pts = pts if up else [(x, h - y) for x, y in pts]
            m = r * max(0, 1 - k / (w * .2))
            d.polygon(pts, fill=(*colour, 255))
            if m > 1:
                d.line([*pts, pts[0], pts[1]], fill=(*colour, 255), width=int(m), joint="curve")
        tri(w * .03, RED), tri(w * .115, WHITE)
        paint(d, w, h)
    return smooth((size, int(size * .89)), draw)


def disc(paint, face=WHITE, rim=RED, band=.12, size=256):
    def draw(d, w, h):
        d.ellipse((w * .02, h * .02, w * .98, h * .98), fill=(*rim, 255))
        k = .02 + band
        d.ellipse((w * k, h * k, w * (1 - k), h * (1 - k)), fill=(*face, 255))
        paint(d, w, h)
    return smooth((size, size), draw)


def plate(size, face, edge, paint, border=.05, radius=.10):
    def draw(d, w, h):
        k = h * border
        d.rounded_rectangle((0, 0, w - 1, h - 1), h * radius, fill=(*face, 255))
        d.rounded_rectangle((k, k, w - 1 - k, h - 1 - k), h * radius * .7, outline=(*edge, 255), width=int(max(2, k * .8)))
        paint(d, w, h)
    return smooth(size, draw, 2)


def lines_of(rows, colour, face=PLAIN, left=False, pad=.10):
    def paint(d, w, h):
        tall = h * (1 - 2 * pad) / len(rows)
        size = tall * .74
        while True:
            font = ImageFont.truetype(face[0], max(8, int(size)), index=face[1])
            if max(d.textlength(r, font=font) for r in rows) < w * (1 - 2 * pad) or size < 10:
                break
            size *= .95
        for i, row in enumerate(rows):
            y = h * pad + tall * (i + .5)
            long = d.textlength(row, font=font)
            d.text((w * pad if left else (w - long) / 2, y), row, font=font, fill=(*colour, 255), anchor="lm")
    return paint


def arrow_sign(rows):
    """A white direction sign for a road that isn't a primary route: rows of (words, arrow direction)."""
    def paint(d, w, h):
        tall = h * .84 / len(rows)
        for i, (words, way) in enumerate(rows):
            y, k = h * .08 + tall * (i + .5), tall * .30
            x = w - k * 2.1 if way != "left" else k * 2.1
            t = {"left": np.pi, "right": 0, "up": -np.pi / 2}[way]
            at = lambda a, b: (x + (np.cos(t) * a - np.sin(t) * b) * k, y + (np.sin(t) * a + np.cos(t) * b) * k)
            d.polygon([at(1.2, 0), at(.1, -.95), at(.1, -.35), at(-1.2, -.35), at(-1.2, .35), at(.1, .35), at(.1, .95)], fill=(*BLACK, 255))
            size = tall * .62
            while ImageFont.truetype(PLAIN[0], int(size), index=PLAIN[1]).getlength(words) > w - k * 5.6:
                size *= .95
            font = ImageFont.truetype(PLAIN[0], int(size), index=PLAIN[1])
            d.text((k * 1.2 if way != "left" else k * 4.2, y), words, font=font, fill=(*BLACK, 255), anchor="lm")
    return plate((384, 84 * len(rows)), WHITE, BLACK, paint, .035 * 3 / len(rows), .06)


def bus(d, x, y, w, h, colour, gap):
    d.rounded_rectangle((x, y, x + w, y + h * .84), h * .1, fill=colour)
    for i in range(4):
        d.rectangle((x + w * (.07 + i * .22), y + h * .14, x + w * (.25 + i * .22), y + h * .42), fill=gap)
    for u in (.24, .76):
        r = h * .15
        d.ellipse((x + w * u - r, y + h * .84 - r, x + w * u + r, y + h * .84 + r), fill=colour)


def glyphs(sheet, letters, tall=56):
    """Black capitals on white, as on street name plates."""
    font = ImageFont.truetype(BOLD[0], 58, index=BOLD[1])
    GLYPHS.clear()
    sheet.put("glyph blank", Image.new("RGBA", (16, tall), (*WHITE, 255)))
    for letter in sorted(set(letters) - {" "}):
        wide = int(font.getlength(letter)) + 5
        image = Image.new("RGBA", (wide, tall), (*WHITE, 255))
        ImageDraw.Draw(image).text((2, -7), letter, font=font, fill=(*BLACK, 255))
        sheet.put(f"glyph {letter}", image)
        GLYPHS[letter] = f"glyph {letter}", wide / tall
    GLYPHS[" "] = "", .34


def cutouts(path, letters):
    """letters: every letter that a street name plate needs."""
    rng = random.Random(41)
    sheet = Sheet((2048, 2048), CUTOUT)
    box, laurel = [(52, 84, 30), (66, 100, 36), (78, 112, 40), (90, 120, 46)], [(40, 78, 30), (52, 92, 36), (64, 104, 40), (86, 122, 52)]
    sheet.put("hedge", spray(rng, 384, .095, box, 900, .45, .55))
    sheet.put("shrub", spray(rng, 384, .115, laurel, 760, .44, .50))
    sheet.put("pink", spray(rng, 256, .12, LEAVES, 420, .44, .55, [((214, 92, 132), 26, .034)]))
    sheet.put("white", spray(rng, 256, .12, LEAVES, 420, .44, .55, [((236, 234, 222), 34, .030)]))
    sheet.put("red", spray(rng, 256, .11, LEAVES, 420, .44, .55, [((188, 26, 34), 24, .036)]))
    sheet.put("blue", spray(rng, 256, .12, [(92, 110, 70), (104, 122, 80), (80, 100, 62)], 360, .44, .3, [((122, 98, 182), 90, .016)], upright=True))
    greens = [(96, 126, 44), (112, 140, 54), (84, 114, 40), (134, 148, 74)]
    sheet.put("grass", blades(rng, (256, 192), 130, .95, .010, greens))
    sheet.put("daisies", blades(rng, (256, 160), 130, .85, .010, greens, daisies))
    sheet.put("parsley", blades(rng, (256, 384), 90, .96, .011, [(82, 112, 44), (98, 126, 56), (74, 100, 40)], umbels))
    sheet.put("reeds", blades(rng, (256, 448), 80, .98, .014, [(104, 124, 52), (122, 138, 62), (92, 112, 48), (150, 146, 84)], plumes))
    sheet.put("iris", blades(rng, (256, 256), 60, .94, .022, [(78, 112, 52), (92, 126, 60), (70, 104, 48)],
                             lambda d, r, t, w, i: i % 11 == 0 and d.ellipse((t[0] - w * .03, t[1] - w * .02, t[0] + w * .03, t[1] + w * .035), fill=(230, 190, 30, 255))))

    sheet.put("give way", triangle(lambda d, w, h: (text(d, (w * .25, h * .16, w * .75, h * .34), "GIVE", BLACK), text(d, (w * .31, h * .34, w * .69, h * .50), "WAY", BLACK)), up=False))
    def ring(d, w, h):
        for k in range(3):
            a = -90 + k * 120
            d.arc((w * .36, h * .43, w * .64, h * .43 + w * .28), a + 14, a + 92, fill=(*BLACK, 255), width=int(w * .045))
            t = np.radians(a + 104)
            c = np.array([w * .5 + np.cos(t) * w * .118, h * .43 + w * .14 + np.sin(t) * w * .118])
            f, s = np.array([-np.sin(t), np.cos(t)]) * w * .055, np.array([np.cos(t), np.sin(t)]) * w * .055
            d.polygon([tuple(c + f), tuple(c - f * .6 + s), tuple(c - f * .6 - s)], fill=(*BLACK, 255))
    sheet.put("roundabout", triangle(ring))
    def gate(d, w, h):
        for y in (.55, .66, .77):
            d.rectangle((w * .32, h * y, w * .68, h * (y + .035)), fill=(*BLACK, 255))
        for x in (.32, .42, .52, .64):
            d.rectangle((w * x, h * .50, w * (x + .035), h * .84), fill=(*BLACK, 255))
        d.line((w * .33, h * .80, w * .67, h * .54), fill=(*BLACK, 255), width=int(w * .022))
    sheet.put("level crossing", triangle(gate))
    sheet.put("30", disc(lambda d, w, h: text(d, (w * .16, h * .24, w * .84, h * .76), "30", BLACK, fill=.92)))
    def keep(d, w, h):
        at = lambda a, b: (w * (.5 + (-a - b) * .7071), h * (.5 + (a - b) * .7071))
        d.polygon([at(.36, 0), at(.10, .22), at(.10, .085), at(-.34, .085), at(-.34, -.085), at(.10, -.085), at(.10, -.22)], fill=(*WHITE, 255))
    sheet.put("keep left", disc(keep, BLUE, WHITE, .03))
    def chevrons(d, w, h):
        for i in range(3):
            x = w * (.30 + i * .32)
            d.polygon([(x, h * .06), (x + w * .13, h * .06), (x - w * .06, h * .5), (x + w * .13, h * .94), (x, h * .94), (x - w * .19, h * .5)], fill=(*WHITE, 255))
    sheet.put("chevrons", plate((384, 160), BLACK, BLACK, chevrons, .02, .04))
    sheet.put("no waiting", disc(lambda d, w, h: d.line((w * .2, h * .2, w * .8, h * .8), fill=(*RED, 255), width=int(w * .1)), BLUE, RED, size=128))
    sheet.put("times", plate((128, 176), YELLOW, BLACK, lines_of(["At any", "time"], BLACK), .03))
    sheet.put("parking", plate((128, 192), WHITE, BLUE, lambda d, w, h: (d.rounded_rectangle((w * .14, h * .08, w * .5, h * .36), 6, fill=(*BLUE, 255)), text(d, (w * .14, h * .08, w * .5, h * .36), "P", WHITE),
                                                                             lines_of(["", "", "Mon - Sat", "8 am - 6 pm", "1 hour"], BLUE, left=True)(d, w, h)), .02))
    sheet.put("bus stop", plate((192, 256), WHITE, RED, lambda d, w, h: (d.rounded_rectangle((w * .06, h * .05, w * .94, h * .60), 10, fill=(*RED, 255)), bus(d, w * .2, h * .16, w * .6, h * .32, (*WHITE, 255), (*RED, 255)),
                                                                              text(d, (w * .08, h * .64, w * .92, h * .78), "Bus Stop", BLACK), text(d, (w * .1, h * .80, w * .9, h * .92), "Towards Guildford", RED)), .02, .05))
    sheet.put("timetable", plate((128, 192), WHITE, (120, 124, 130), lambda d, w, h: [d.rectangle((w * .12, h * (.1 + i * .045), w * (.88 if i % 6 else .6), h * (.118 + i * .045)), fill=(90, 96, 110, 255)) for i in range(18)], .02, .03))
    def station(d, w, h):
        d.rectangle((0, h * .74, w, h), fill=(*BLUE, 255))
        text(d, (w * .02, h * .06, w * .98, h * .70), "Farncombe", BLUE)
        text(d, (w * .2, h * .75, w * .8, h * .99), "Railway station", WHITE, PLAIN)
    sheet.put("station", plate((448, 160), WHITE, WHITE, station, .01, .03))
    def warning(d, w, h):
        text(d, (w * .05, h * .08, w * .95, h * .36), "Another train", BLACK), text(d, (w * .05, h * .36, w * .95, h * .62), "coming if lights", BLACK), text(d, (w * .05, h * .62, w * .95, h * .90), "continue to show", BLACK)
    sheet.put("another train", plate((256, 128), WHITE, RED, warning, .05))
    sheet.put("to guildford", arrow_sign([("Farncombe", "left"), ("Guildford A3100", "up"), ("Town centre", "right")]))
    sheet.put("to town", arrow_sign([("Town centre", "up"), ("Farncombe", "right"), ("Milford A3100", "left")]))
    sheet.put("to a3100", arrow_sign([("Guildford A3100", "up"), ("Town centre", "left")]))
    sheet.put("to milford", arrow_sign([("Milford A3100", "up"), ("Station", "right")]))
    sheet.put("to station", arrow_sign([("Railway station", "left")]))
    sheet.put("fire station", plate((256, 128), WHITE, RED, lines_of(["FIRE STATION", "KEEP CLEAR"], RED, BOLD), .05))
    sheet.put("louvres", smooth((96, 96), lambda d, w, h: (d.rectangle((0, 0, w, h), fill=(34, 52, 40, 255)), [d.rectangle((w * .1, h * (.08 + i * .09), w * .9, h * (.12 + i * .09)), fill=(12, 20, 15, 255)) for i in range(10)])))
    glyphs(sheet, letters)
    sheet.save(path)


def speckle(shape, seed, *scales):
    rng = np.random.default_rng(seed)
    total = sum(ndimage.gaussian_filter(rng.random(shape), s, mode="wrap") * s for s in scales)
    lo, hi = np.percentile(total, [2, 98])
    return np.clip((total - lo) / (hi - lo), 0, 1)


def soft(rgb, alpha):
    a = np.clip(alpha, 0, 1)
    c = np.broadcast_to(np.asarray(rgb, "f4"), (*a.shape, 3))
    return Image.fromarray(np.concatenate([np.clip(c, 0, 255), a[..., None] * 255], 2).astype("u1"), "RGBA")


def crack(seed, w=504, h=96, forks=3):
    """Bitumen poured along a crack, seen from above."""
    rng, k = random.Random(seed), 2
    image = Image.new("L", (w * k, h * k), 0)
    d = ImageDraw.Draw(image)
    def run(x, y, end, wide):
        slope = 0
        while x < end:
            slope = slope * .7 + rng.gauss(0, .5)
            slope -= (y / (h * k) - .5) * .7
            nx, ny = x + 7 * k, float(np.clip(y + slope * 4 * k, 10 * k, (h - 10) * k))
            r = wide * rng.uniform(.6, 1.35)
            d.line((x, y, nx, ny), fill=255, width=int(r * 2)), d.ellipse((nx - r, ny - r, nx + r, ny + r), fill=255)
            if rng.random() < .035 * forks and wide > 2.4:
                run(nx, ny, min(end, nx + rng.uniform(40, 130) * k), wide * rng.uniform(.3, .6))
            x, y = nx, ny
    run(0, h * k * .5, w * k, 3.6)
    a = np.asarray(image.resize((w, h), Image.LANCZOS)).astype("f4") / 255
    fade = np.minimum(1, np.minimum(np.arange(w), np.arange(w)[::-1]) / 30)
    return soft((13, 13, 14), a * fade * (.35 + .65 * speckle((h, w), seed, 6, 20)))


def patch(seed, tone, strength, size=(256, 256)):
    """A rectangle of newer surfacing, saw-cut square, with bitumen round it that has worn away in places."""
    w, h = size
    y, x = np.mgrid[0:h, 0:w]
    wobble = (speckle((h, w), seed, 9) - .5) * 2.2
    edge = np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y)) + wobble - 5
    inside, joint = np.clip(edge / 1.5, 0, 1), np.exp(-((edge - 3) / 2.0) ** 2) * np.clip(speckle((h, w), seed + 2, 7) * 1.7 - .25, 0, 1)
    grain, stones = speckle((h, w), seed + 1, 1, 14)[..., None], np.random.default_rng(seed + 3).random((h, w, 1))
    rgb = np.array(tone, "f4") * (.70 + .5 * grain + .5 * stones ** 5) * (1 - joint[..., None] * .75)
    return soft(rgb, inside * np.maximum(strength * (.85 + .3 * grain[..., 0]), joint * .9))


def grate(size=192):
    def paint(d, w, h):
        d.rectangle((0, 0, w, h), fill=(46, 45, 44, 255))
        d.rectangle((w * .07, h * .07, w * .93, h * .93), fill=(8, 8, 9, 255))
        for i in range(7):
            x = w * (.12 + i * .125)
            d.line((x, h * .07, x + w * .06, h * .93), fill=(66, 62, 58, 255), width=int(w * .042))
        d.rectangle((w * .07, h * .47, w * .93, h * .53), fill=(66, 62, 58, 255))
    return smooth((size, size), paint)


def cover(size, square):
    """A cast iron cover with a raised pattern, in its frame."""
    def paint(d, w, h):
        shape = d.rectangle if square else d.ellipse
        shape((w * .01, h * .01, w * .99, h * .99), fill=(30, 29, 29, 255)), shape((w * .05, h * .05, w * .95, h * .95), fill=(84, 80, 76, 255))
        shape((w * .085, h * .085, w * .915, h * .915), fill=(24, 23, 23, 255)), shape((w * .105, h * .105, w * .895, h * .895), fill=(62, 58, 55, 255))
        n = 9
        for i in range(n):
            for j in range(n):
                x, y, k = w * (.17 + .66 * i / (n - 1)), h * (.17 + .66 * j / (n - 1)), w * .026
                if square or np.hypot(x / w - .5, y / h - .5) < .36:
                    d.line((x - k, y - k * (1 if (i + j) % 2 else -1), x + k, y + k * (1 if (i + j) % 2 else -1)), fill=(104, 98, 92, 255), width=int(w * .017))
        for u in (.28, .72):
            d.rectangle((w * (u - .025), h * .48, w * (u + .025), h * .52), fill=(10, 10, 10, 255))
    return smooth((size, size), paint)


def tactile(size=256):
    def paint(d, w, h):
        d.rectangle((0, 0, w, h), fill=(176, 150, 104, 255))
        for i in range(12):
            for j in range(12):
                x, y, k = w * (i + .5) / 12, h * (j + .5) / 12, w * .021
                d.ellipse((x - k, y - k + w * .006, x + k, y + k + w * .008), fill=(118, 98, 66, 255)), d.ellipse((x - k, y - k, x + k, y + k), fill=(200, 176, 130, 255))
        for i in (0, .5, 1):
            d.line((w * i, 0, w * i, h), fill=(96, 84, 64, 255), width=5), d.line((0, h * i, w, h * i), fill=(96, 84, 64, 255), width=5)
    return smooth((size, size), paint)


def runs(size=256):
    """Dirt washed down a wall from a ledge along the top, in streaks of different lengths."""
    y, x = np.mgrid[0:size, 0:size] / size
    streaks = speckle((1, size), 31, 1.5, 5, 14)[0]
    reach = .12 + .85 * streaks ** 1.6
    fall = np.clip(1 - y / reach, 0, 1) ** 1.3 * (.35 + .65 * streaks)
    sides = np.clip(np.minimum(x, 1 - x) * 9, 0, 1)
    return soft((40, 36, 30), fall * sides * (.7 + .5 * speckle((size, size), 32, 2, 9)))


def rising_damp(w=256, h=88):
    """Salts and moss creeping up from the foot of a wall. v = 0 is the ground."""
    up = np.arange(h)[::-1, None] / h
    level = .30 + .55 * speckle((1, w), 33, 5, 18)
    edge = np.exp(-((up - level) / .07) ** 2)
    below = np.clip((level - up) / .22, 0, 1)
    ends = np.clip(np.minimum(np.arange(w), np.arange(w)[::-1]) / 26, 0, 1)
    tone = np.array((52, 50, 38), "f4") * (1 - edge[..., None]) + np.array((178, 170, 156), "f4") * edge[..., None]
    return soft(tone, np.maximum(below * .5, edge * .34) * ends * (.5 + .6 * speckle((h, w), 34, 2, 8)))


def repointed(w=160, h=88):
    """Fresh mortar smeared over a patch of old brickwork."""
    y, x = np.mgrid[0:h, 0:w]
    inside = np.clip((np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y)) - 16 * speckle((h, w), 35, 7, 16)) / 5, 0, 1)
    return soft((172, 160, 140), inside * (.16 + .30 * speckle((h, w), 36, 1.2, 9)))


def ghost_sign(rows, seed, size=(352, 256)):
    """An advertisement painted on the bricks a century ago, and mostly gone."""
    w, h = size
    image = Image.new("RGBA", size, (206, 196, 170, 255))
    d = ImageDraw.Draw(image)
    d.rectangle((8, 8, w - 9, h - 9), outline=(44, 48, 62, 255), width=5)
    for i, words in enumerate(rows):
        text(d, (w * .08, h * (.08 + .84 * i / len(rows)), w * .92, h * (.08 + .84 * (i + .9) / len(rows))), words, (44, 48, 62))
    # Most is lost in blotches, and a little along every course of bricks.
    left = np.clip(speckle((h, w), seed, 2, 12, 30) * 1.5 - .25, 0, 1) * (.72 + .28 * (np.arange(h) % 8 > 1))[:, None]
    return soft(np.asarray(image)[..., :3], left * .62)


def decals(path):
    sheet = Sheet((1024, 1024), DECAL)
    for i in range(4):
        sheet.put(f"crack{i}", crack(i + 3, forks=1 + i % 3))
    sheet.put("patch dark", patch(1, (30, 30, 32), .74)), sheet.put("patch grey", patch(2, (74, 73, 72), .50)), sheet.put("trench", patch(3, (36, 36, 38), .66, (384, 96)))
    def litter(shape, count, seed):
        """Grit and scraps of leaf, more of them towards the kerb: how much each hides, and its colour."""
        rng = np.random.default_rng(seed)
        cover, colour = np.zeros(shape, "f4"), np.zeros((*shape, 3), "f4") + (58, 50, 40)
        for _ in range(count):
            r, c = shape[0] - 1 - int(min(rng.exponential(shape[0] * .16), shape[0] - 1)), rng.integers(shape[1])
            tall, wide = rng.integers(1, 3), rng.integers(1, 4)
            at = slice(max(r - tall, 0), r + 1), slice(c, c + wide)
            cover[at] = rng.uniform(.5, .95)
            colour[at] = np.array([(150, 142, 128), (112, 88, 56), (84, 66, 40), (94, 98, 50)][rng.choice(4, p=[.45, .25, .2, .1])]) * rng.uniform(.75, 1.15)
        return cover, colour

    # Tyres polish and darken two bands of each lane, in streaks along the road.
    y, x = np.mgrid[0:128, 0:192]
    across = np.exp(-((y - 63.5) / 27) ** 2) * np.clip(np.minimum(y, 127 - y) / 18, 0, 1)
    streaks = np.broadcast_to(speckle((128, 1), 21, 1.5, 5), (128, 192))
    sheet.put("track", soft((26, 25, 25), across * (.20 + .22 * streaks + .12 * speckle((128, 192), 8, 2, 16))))
    # Dust and grit washed against the kerb, which is along the top edge.
    fall = np.exp(-(127 - y) / 34.0) * np.clip(y / 40, 0, 1)
    bits, colours = litter((128, 192), 420, 5)
    dust = fall * (.25 + .6 * speckle((128, 192), 9, 2, 10))
    sheet.put("grime", soft(colours, np.maximum(dust, bits * np.clip(y / 30, 0, 1))).transpose(Image.FLIP_TOP_BOTTOM))
    sheet.put("grate", grate()), sheet.put("cover round", cover(192, False)), sheet.put("cover square", cover(192, True))
    r = np.hypot((x[:, :128] - 63.5) / 64, (y[:, :128] - 63.5) / 64)
    sheet.put("stain", soft((16, 15, 15), np.clip(1 - r, 0, 1) ** 1.3 * (.2 + .9 * speckle((128, 128), 12, 5, 12)) * .8))
    sheet.put("tactile", tactile())
    # What lies on walls.
    sheet.put("runs", runs()), sheet.put("ghost sign", ghost_sign(["FAMILY", "GROCERS", "Teas & Provisions"], 37))
    sheet.put("rising damp", rising_damp()), sheet.put("repointed", repointed())
    sheet.save(path)


if __name__ == "__main__":
    cutouts("/tmp/cutout.webp", ["Nightingale Road", "Saint John's Street"]), decals("/tmp/decals.webp")
    for name in ("cutout", "decals"):
        image = Image.open(f"/tmp/{name}.webp")
        grey = Image.new("RGBA", image.size, (120, 120, 125, 255))
        Image.alpha_composite(grey, image).convert("RGB").resize((1024, 1024)).save(f"/tmp/{name}.png")
