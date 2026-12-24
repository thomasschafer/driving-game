"""Shop names drawn into one texture atlas, white on transparent, to be tinted per shop."""
from PIL import Image, ImageDraw, ImageFont

FONTS = [("/System/Library/Fonts/Supplemental/Georgia.ttf", 0), ("/System/Library/Fonts/Supplemental/Georgia Bold.ttf", 0), ("/System/Library/Fonts/Supplemental/Futura.ttc", 0),
         ("/System/Library/Fonts/HelveticaNeue.ttc", 1), ("/System/Library/Fonts/Supplemental/GillSans.ttc", 0), ("/System/Library/Fonts/Supplemental/Baskerville.ttc", 0),
         ("/System/Library/Fonts/Optima.ttc", 0), ("/System/Library/Fonts/Avenir Next.ttc", 0), ("/System/Library/Fonts/Supplemental/Times New Roman.ttf", 0)]
SIZE, LINE = 2048, 72


def atlas(names, path):
    """names: {key: (text, font number)}. Returns {key: {uv: (left, bottom, right, top), aspect}}."""
    image = Image.new("L", (SIZE, SIZE), 0)
    draw = ImageDraw.Draw(image)
    x = y = 4
    out = {}
    for key, (text, number) in names.items():
        file, index = FONTS[number % len(FONTS)]
        font = ImageFont.truetype(file, 58, index=index)
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        w = r - l + 8
        if x + w > SIZE - 4:
            x, y = 4, y + LINE + 6
        if y + LINE > SIZE:
            raise ValueError("the sign atlas is full")
        a, d = font.getmetrics()
        draw.text((x + 4 - l, y + (LINE - a - d) / 2), text, font=font, fill=255)
        out[key] = dict(uv=(x / SIZE, 1 - (y + LINE) / SIZE, (x + w) / SIZE, 1 - y / SIZE), aspect=w / LINE)
        x += w + 8
    white = Image.new("RGB", (SIZE, SIZE), (255, 255, 255))
    white.putalpha(image)
    white.save(path, quality=90, method=6, exact=True)
    return out
