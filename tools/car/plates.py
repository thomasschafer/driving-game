"""Number plates for the parked cars, in the current British format but never issued: Q is not used in the last three letters."""
import random

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from parking import OLD_PLATES, PLATES

COLUMNS, ROWS = 4, 40
CELL = (256, 56)
FONT = ("/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf", 0)
# In millimetres: letters are 50 by 79 on a 520 by 111 plate.
PLATE, TALL, WIDE, GAP, SPACE, NARROW = (520, 111), 79, 50, 11, 33, 14
AREAS = ("GK", "GL", "GN", "GP", "GU", "GV", "GX", "GY", "LB", "LC", "LD", "LF", "LG", "LM", "LR", "LT", "HN", "HX", "HY", "RE", "RV", "OE", "KP", "BD", "EA", "WR", "SF", "YK")
LETTERS = "BCDFGHJKLMNPRSTVWXYZ"


def numbers(count, old, seed=11):
    """Registrations with ages spread as on an ordinary street, after `old` ones from 2005 to 2010."""
    rng, out = random.Random(seed), []
    while len(out) < count:
        year = rng.randint(5, 10) if len(out) < old else round(rng.triangular(11.5, 24.4, 18))
        last = [rng.choice(LETTERS), rng.choice(LETTERS)]
        last.insert(rng.randrange(3), "Q")
        made = f"{rng.choice(AREAS)}{year + rng.choice((0, 50)):02d} {''.join(last)}"
        if made not in out:
            out.append(made)
    return out


def glyph(ch, k):
    """One character stretched to the size that the rules give, with strokes near their 14 mm. A 1 is a plain bar."""
    if ch == "1":
        return Image.new("L", (round(NARROW * k), round(TALL * k)), 255)
    font = ImageFont.truetype(FONT[0], int(TALL * k * 1.5), index=FONT[1])
    l, t, r, b = font.getbbox(ch)
    image = Image.new("L", (r - l, b - t), 0)
    ImageDraw.Draw(image).text((-l, -t), ch, font=font, fill=255)
    return image.resize((round(WIDE * k), round(TALL * k)), Image.LANCZOS).filter(ImageFilter.MaxFilter(5))


def draw(text, scale=4):
    """White letters on black, so that the game can choose the plate's own colour."""
    k = CELL[0] * scale / PLATE[0]
    image = Image.new("L", (CELL[0] * scale, CELL[1] * scale), 0)
    widths = [SPACE - GAP if c == " " else (NARROW if c == "1" else WIDE) + GAP for c in text]
    x, y = (PLATE[0] - sum(widths) + GAP) / 2, (PLATE[1] - TALL) / 2 - 3
    for ch, w in zip(text, widths):
        if ch != " ":
            image.paste(255, (round(x * k), round(y * k)), glyph(ch, k))
        x += w
    # The supplier's line along the bottom, too small to read.
    pen, rng = ImageDraw.Draw(image), random.Random(text)
    x = 215
    while x < 305:
        w = rng.uniform(4, 12)
        pen.rectangle((x * k, 101.5 * k, (x + w) * k, 104.5 * k), fill=120)
        x += w + 3
    return image.resize(CELL, Image.LANCZOS)


def atlas(path):
    if COLUMNS * ROWS != PLATES:
        raise ValueError("the sheet doesn't hold as many plates as parking.py gives out")
    sheet = Image.new("L", (COLUMNS * CELL[0], ROWS * CELL[1]), 0)
    for i, text in enumerate(numbers(COLUMNS * ROWS, OLD_PLATES)):
        sheet.paste(draw(text), (i % COLUMNS * CELL[0], i // COLUMNS * CELL[1]))
    sheet.quantize(16).save(path, optimize=True)
