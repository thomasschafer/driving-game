"""Shop names drawn into one texture atlas, white on transparent, to be tinted per shop."""
from PIL import Image, ImageDraw, ImageFont

FONTS = [("/System/Library/Fonts/Supplemental/Georgia.ttf", 0), ("/System/Library/Fonts/Supplemental/Georgia Bold.ttf", 0), ("/System/Library/Fonts/Supplemental/Futura.ttc", 0),
         ("/System/Library/Fonts/HelveticaNeue.ttc", 1), ("/System/Library/Fonts/Supplemental/GillSans.ttc", 0), ("/System/Library/Fonts/Supplemental/Baskerville.ttc", 0),
         ("/System/Library/Fonts/Optima.ttc", 0), ("/System/Library/Fonts/Avenir Next.ttc", 0), ("/System/Library/Fonts/Supplemental/Times New Roman.ttf", 0)]
SIZE, LINE = 2048, 72

# Overrides for known buildings: (display text, font index) and optional extra lettering parts.
OVERRIDES = {
    403694936: ("KINGS ARMS", 1),
    403735949: ("LLOYDS BANK LIMITED", 5),
    403735987: ("CORAL", 2),
    403735977: ("Robert Dyas", 1),
    403694894: ("Boots", 1),
    403735918: ("COSTA", 2),
    403701172: ("MASELLA COUPE", 6),
    598645780: ("Chandlers Opticians", 6),
    403735970: ("MANN Countrywide", 4),
    403735969: ("British Heart Foundation", 3),
    403735978: ("CANCER RESEARCH UK", 7),
    403703575: ("Oxfam", 2),
    403735923: ("WHSmith", 3),
    403735937: ("NatWest", 4),
    403694911: ("Superdrug", 2),
    403735919: ("between the lines", 0),
    403735973: ("Boots Opticians", 1),
    403735942: ("Lorimers", 5),
    598649097: ("Wayfarer's Rest", 1),
    1016231487: ("Club 66", 1),
    403694910: ("Waterstones", 5),
    403735917: ("Biggie Best", 6),
    403735943: ("Specsavers", 2),
    403735939: ("iSpy", 2),
    1016231485: ("Timpson", 1),
    403735925: ("Card Factory", 2),
    403694898: ("Arthouse", 6),
    403703569: ("Piazza Firenze", 5),
}

EXTRA_PARTS = {
    403694936: {"left": ("KINGS ARMS", 1), "right": ("ROYAL HOTEL", 1)},
    403735942: {"wall": ("MANCHESTER HOUSE", 8)},
    403735949: {"number": ("49", 5)},
}


def atlas(names, path):
    """names: {key: (text, font number)}. Returns {key: {uv: (left, bottom, right, top), aspect, ...}}."""
    image = Image.new("L", (SIZE, SIZE), 0)
    draw = ImageDraw.Draw(image)
    x = y = 4

    def put(text, number):
        nonlocal x, y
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
        entry = dict(uv=(x / SIZE, 1 - (y + LINE) / SIZE, (x + w) / SIZE, 1 - y / SIZE), aspect=w / LINE)
        x += w + 8
        return entry

    out = {}
    for key, (text, number) in names.items():
        if key in OVERRIDES:
            text, number = OVERRIDES[key]
        out[key] = put(text, number)
        if key in EXTRA_PARTS:
            out[key]["parts"] = {slot: put(t, n) for slot, (t, n) in EXTRA_PARTS[key].items()}
    white = Image.new("RGB", (SIZE, SIZE), (255, 255, 255))
    white.putalpha(image)
    white.save(path, quality=90, method=6, exact=True)
    return out
