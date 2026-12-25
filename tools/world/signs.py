"""Shop names, hanging-sign lettering, trade icons and Flemish-bond diaper overlay packed into one alpha atlas."""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = [("/System/Library/Fonts/Supplemental/Georgia.ttf", 0), ("/System/Library/Fonts/Supplemental/Georgia Bold.ttf", 0), ("/System/Library/Fonts/Supplemental/Futura.ttc", 0),
         ("/System/Library/Fonts/HelveticaNeue.ttc", 1), ("/System/Library/Fonts/Supplemental/GillSans.ttc", 0), ("/System/Library/Fonts/Supplemental/Baskerville.ttc", 0),
         ("/System/Library/Fonts/Optima.ttc", 0), ("/System/Library/Fonts/Avenir Next.ttc", 0), ("/System/Library/Fonts/Supplemental/Times New Roman.ttf", 0)]
SIZE, LETTERS = 2048, 40

# Reserved bottom-right block for the seamless Flemish-bond header tile (384 px + 12 px wrapped bleed border).
DIAPER_INNER, DIAPER_PAD = 384, 12
DIAPER_BOX = DIAPER_INNER + 2 * DIAPER_PAD
DIAPER_TILE_M = 2.8   # Exact 2x2 repeat of brick_red's 1.4 m texture (40 brick courses tall, 8 Flemish pairs wide).

ICONS = ("spectacles", "book", "house", "key", "shoe", "shield", "cup", "scissors", "crown", "garter_charges")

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
    403701187: ("THE SUN", 1),
    403694864: ("Godalming Museum", 6),
    403735979: ("BURNS & WEBBER", 5),
    403735967: ("Warren & Powell-Richards", 5),
    403735934: ("Gascoigne-Pees", 5),
    403735947: ("WHITLEY'S", 5),
    403701176: ("Calico", 6),
    403382401: ("BETFRED", 2),
    403703576: ("scullyscully", 6),
    403735972: ("Vision Express", 3),
    403735968: ("KENDREWS", 1),
    403735956: ("Coffee#1", 1),
    295058588: ("HAMPTONS INTERNATIONAL", 5),
    403382412: ("Seymours", 5),
    403382399: ("GAIL's", 5),
    403382395: ("ESQUIRES", 2),
    403701168: ("The Works", 3),
    403703568: ("beauty secrets", 6),
    403703566: ("The Godalming Art Shop", 5),
}

EXTRA_PARTS = {
    403694936: {"left": ("KINGS ARMS", 1), "right": ("ROYAL HOTEL", 1)},
    403735942: {"wall": ("MANCHESTER HOUSE", 8)},
    403735949: {"number": ("49", 5)},
}

# Populated by atlas() so facade.py can fetch diaper UVs, icons and hanging-sign text for any edge.
_REGISTRY: dict = {}


def _require_registry():
    if not _REGISTRY:
        raise RuntimeError("signs.atlas() must be called before building facades")
    return _REGISTRY


def get_diaper():
    return _require_registry()["diaper"]


def get_icon(name):
    icons = _require_registry()["icons"]
    if name not in icons:
        raise ValueError(f"Unknown hanging-sign icon: {name!r}")
    return icons[name]


def get_text(text, font_idx=1):
    texts = _require_registry()["texts"]
    key = (text, font_idx % len(FONTS))
    if key not in texts:
        raise ValueError(f"Hanging-sign text not packed in atlas: {key!r}")
    return texts[key]


def get_building_sign(key):
    return _require_registry().get("buildings", {}).get(key)


def get_agent_sign(label):
    return _require_registry().get("agent_boards", {}).get(label)


def get_house_number(num_str):
    nums = _require_registry().get("house_numbers", {})
    if num_str in nums:
        return nums[num_str]
    return None


def _make_diaper_tile():
    """Seamless 512x512 alpha mask of Flemish-bond vitrified headers aligned to brick_red's 20 courses per 1.4 m."""
    n = DIAPER_INNER
    rng = np.random.default_rng(1753)
    tile = np.zeros((n, n), dtype=np.float32)
    courses, pairs = 40, 8
    course_h = n / courses       # 12.8 px = 70 mm course
    pair_w = n / pairs           # 64.0 px = 350 mm stretcher+header pitch
    header_w = pair_w * 0.31     # ~20 px = 108 mm header width
    mortar_y = 1.2               # Leaves brick_red's horizontal mortar joints clean
    # Fine surface grain so each glazed header reads as weathered handmade brick rather than a flat rectangle.
    yy, xx = np.mgrid[0:n, 0:n]
    grain = (0.88 + 0.12 * np.sin(xx * 0.65 + yy * 0.25) * np.cos(xx * 0.23 - yy * 0.71)
             + rng.normal(0, 0.055, (n, n)))

    for row in range(courses):
        # Row 0 is at the bottom of the tile (y = n), matching OpenGL t = 0..1 going upwards.
        y1 = n - row * course_h - mortar_y
        y0 = n - (row + 1) * course_h + mortar_y
        iy0, iy1 = max(0, int(math.floor(y0))), min(n, int(math.ceil(y1)))
        offset = (pair_w * 0.5) if (row % 2) else 0.0
        for col in range(pairs):
            cx = (col * pair_w + offset + pair_w * 0.25 + rng.uniform(-1.1, 1.1)) % n
            hw = header_w * rng.uniform(0.92, 1.08) * 0.5
            # Realistic kiln variation: most headers are subtle mid-opacity blue-grey, a few paler or deeper.
            strength = float(np.clip(rng.normal(0.62, 0.14), 0.30, 0.88))
            x0, x1 = cx - hw, cx + hw
            xs = np.arange(int(math.floor(x0)) - 1, int(math.ceil(x1)) + 2)
            # 1-pixel anti-aliased horizontal and vertical masks.
            mx = np.clip(np.minimum(xs + 0.5 - x0, x1 - (xs - 0.5)), 0.0, 1.0)
            ys = np.arange(iy0, iy1)
            my = np.clip(np.minimum(ys + 0.5 - y0, y1 - (ys - 0.5)), 0.0, 1.0)
            if not len(ys) or not len(xs):
                continue
            ix = xs % n
            patch = (my[:, None] * mx[None, :]) * strength
            tile[np.ix_(ys, ix)] = np.maximum(tile[np.ix_(ys, ix)], patch)

    tile = np.clip(tile * grain, 0.0, 1.0)
    padded = np.pad(tile, DIAPER_PAD, mode="wrap")
    return Image.fromarray(np.round(padded * 255).astype(np.uint8), mode="L")


def _draw_icon(name, size=128):
    """Draw a clean, crisp vector trade or heraldic silhouette at 2x resolution and downsample."""
    s = size * 2
    img = Image.new("L", (s, s), 0)
    d = ImageDraw.Draw(img)
    m = s // 10

    if name == "spectacles":
        r = s * 0.19
        cy = s * 0.52
        c1, c2 = s * 0.30, s * 0.70
        w = max(4, s // 26)
        for cx in (c1, c2):
            d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=255, width=w)
        d.arc((c1 + r * 0.7, cy - r * 0.45, c2 - r * 0.7, cy + r * 0.35), 195, 345, fill=255, width=w)
        d.line((m, cy - r * 0.25, c1 - r, cy - r * 0.1), fill=255, width=w)
        d.line((c2 + r, cy - r * 0.1, s - m, cy - r * 0.25), fill=255, width=w)
    elif name == "book":
        w = max(4, s // 28)
        cx, top, bot = s * 0.5, s * 0.26, s * 0.78
        d.polygon([(cx, top + s * 0.06), (s * 0.16, top), (s * 0.14, bot - s * 0.06), (cx, bot)], outline=255, width=w)
        d.polygon([(cx, top + s * 0.06), (s * 0.84, top), (s * 0.86, bot - s * 0.06), (cx, bot)], outline=255, width=w)
        for frac in (0.38, 0.50, 0.62):
            y = top + (bot - top) * frac
            d.line((s * 0.22, y - s * 0.02, cx - s * 0.05, y + s * 0.02), fill=200, width=max(2, w // 2))
            d.line((cx + s * 0.05, y + s * 0.02, s * 0.78, y - s * 0.02), fill=200, width=max(2, w // 2))
    elif name == "house":
        d.polygon([(s * 0.5, s * 0.16), (s * 0.86, s * 0.48), (s * 0.14, s * 0.48)], fill=255)
        d.rectangle((s * 0.68, s * 0.20, s * 0.78, s * 0.40), fill=255)
        d.rectangle((s * 0.22, s * 0.48, s * 0.78, s * 0.84), fill=255)
        # Cut out door and two windows so it reads cleanly as a house.
        d.rectangle((s * 0.44, s * 0.62, s * 0.56, s * 0.84), fill=0)
        d.rectangle((s * 0.28, s * 0.54, s * 0.39, s * 0.66), fill=0)
        d.rectangle((s * 0.61, s * 0.54, s * 0.72, s * 0.66), fill=0)
    elif name == "key":
        w = max(5, s // 22)
        cx, cy, r = s * 0.30, s * 0.50, s * 0.17
        d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=255, width=w)
        d.line((cx + r - 2, cy, s * 0.86, cy), fill=255, width=w)
        d.line((s * 0.68, cy, s * 0.68, cy + s * 0.16), fill=255, width=w)
        d.line((s * 0.80, cy, s * 0.80, cy + s * 0.14), fill=255, width=w)
    elif name == "shoe":
        pts = [(s * 0.14, s * 0.68), (s * 0.14, s * 0.42), (s * 0.34, s * 0.36), (s * 0.48, s * 0.48),
               (s * 0.72, s * 0.52), (s * 0.88, s * 0.60), (s * 0.88, s * 0.68), (s * 0.44, s * 0.68),
               (s * 0.38, s * 0.64), (s * 0.34, s * 0.70), (s * 0.14, s * 0.70)]
        d.polygon(pts, fill=255)
    elif name == "shield":
        w = max(5, s // 24)
        pts = [(s * 0.22, s * 0.18), (s * 0.78, s * 0.18), (s * 0.78, s * 0.52), (s * 0.66, s * 0.72),
               (s * 0.50, s * 0.86), (s * 0.34, s * 0.72), (s * 0.22, s * 0.52)]
        d.polygon(pts, outline=255, width=w)
        d.line((s * 0.50, s * 0.20, s * 0.50, s * 0.83), fill=210, width=max(3, w // 2))
        d.line((s * 0.24, s * 0.48, s * 0.76, s * 0.48), fill=210, width=max(3, w // 2))
    elif name == "cup":
        w = max(5, s // 24)
        d.pieslice((s * 0.20, s * 0.28, s * 0.70, s * 0.76), 0, 180, fill=255)
        d.rectangle((s * 0.20, s * 0.40, s * 0.70, s * 0.54), fill=255)
        d.arc((s * 0.60, s * 0.42, s * 0.84, s * 0.66), 270, 90, fill=255, width=w)
        d.rectangle((s * 0.16, s * 0.76, s * 0.74, s * 0.82), fill=255)
        for sx in (0.36, 0.48, 0.58):
            d.arc((s * sx - 10, s * 0.16, s * sx + 10, s * 0.36), 90, 270, fill=220, width=max(3, w // 2))
    elif name == "scissors":
        w = max(5, s // 24)
        d.ellipse((s * 0.16, s * 0.24, s * 0.38, s * 0.46), outline=255, width=w)
        d.ellipse((s * 0.16, s * 0.56, s * 0.38, s * 0.78), outline=255, width=w)
        d.line((s * 0.36, s * 0.38, s * 0.84, s * 0.70), fill=255, width=w)
        d.line((s * 0.36, s * 0.64, s * 0.84, s * 0.32), fill=255, width=w)
    elif name == "crown":
        pts = [(s * 0.16, s * 0.74), (s * 0.12, s * 0.34), (s * 0.34, s * 0.52), (s * 0.50, s * 0.24),
               (s * 0.66, s * 0.52), (s * 0.88, s * 0.34), (s * 0.84, s * 0.74)]
        d.polygon(pts, fill=255)
        d.rectangle((s * 0.16, s * 0.76, s * 0.84, s * 0.84), fill=255)
        for cx, cy in ((0.12, 0.32), (0.50, 0.21), (0.88, 0.32)):
            r = s * 0.045
            d.ellipse((s * cx - r, s * cy - r, s * cx + r, s * cy + r), fill=255)
    elif name == "garter_charges":
        # Stylized heraldic charges (3 fleurs-de-lis in Q1/Q4 and 3 passant lions bars in Q2/Q3) for the royal arms.
        def fleur(cx, cy, r):
            d.ellipse((cx - r * 0.28, cy - r, cx + r * 0.28, cy + r * 0.9), fill=255)
            d.ellipse((cx - r * 0.85, cy - r * 0.45, cx - r * 0.10, cy + r * 0.45), fill=255)
            d.ellipse((cx + r * 0.10, cy - r * 0.45, cx + r * 0.85, cy + r * 0.45), fill=255)
            d.rectangle((cx - r * 0.65, cy + r * 0.15, cx + r * 0.65, cy + r * 0.36), fill=255)
        # Top-left & bottom-right quarters: 3 fleurs-de-lis.
        for qx, qy in ((0.27, 0.27), (0.73, 0.73)):
            for ox, oy in ((-0.09, -0.08), (0.09, -0.08), (0.0, 0.09)):
                fleur(s * (qx + ox), s * (qy + oy), s * 0.065)
        # Top-right & bottom-left quarters: 3 horizontal heraldic lions.
        for qx, qy in ((0.73, 0.27), (0.27, 0.73)):
            for oy in (-0.11, 0.0, 0.11):
                y = s * (qy + oy)
                d.rounded_rectangle((s * (qx - 0.15), y - s * 0.032, s * (qx + 0.15), y + s * 0.032), radius=5, fill=255)
    else:
        raise ValueError(f"Unknown icon: {name!r}")

    return img.resize((size, size), Image.LANCZOS)


def _collect_hanging_texts():
    """Gather all (text, font_idx) pairs referenced by hanging signs in styles.py."""
    from styles import KNOWN, KNOWN_EDGES
    seen = []
    for spec in (*KNOWN.values(), *KNOWN_EDGES.values()):
        hs = spec.get("hanging_sign")
        if not hs:
            continue
        f_idx = hs.get("font", 1) % len(FONTS)
        if hs.get("text"):
            key = (hs["text"], f_idx)
            if key not in seen:
                seen.append(key)
        if hs.get("sub_text"):
            key = (hs["sub_text"], hs.get("sub_font", 1) % len(FONTS))
            if key not in seen:
                seen.append(key)
    return seen


def atlas(names, path):
    """names: {key: (text, font number)}. Returns {key: {uv: (left, bottom, right, top), aspect, ...}}."""
    image = Image.new("L", (SIZE, SIZE), 0)
    draw = ImageDraw.Draw(image)
    cached, waiting = {}, []

    def later(w, h, paint):
        """Everything is placed at the end, tallest first, which leaves the fewest gaps. `paint` is given where it goes."""
        entry = dict(aspect=w / h)
        waiting.append((h, w, paint, entry))
        return entry

    def put(text, number, pt=LETTERS):
        key = (text, number % len(FONTS), pt)
        if key in cached:
            return cached[key]
        file, index = FONTS[key[1]]
        lines = text.split("\n")
        if len(lines) == 1:
            h = int(pt * 1.24)
            font = ImageFont.truetype(file, pt, index=index)
            l, t, r, b = draw.textbbox((0, 0), text, font=font)
            w = r - l + 8
            a, d = font.getmetrics()
            entry = later(w, h, lambda px, py: draw.text((px + 4 - l, py + (h - a - d) / 2), text, font=font, fill=255))
        else:
            pt = 40 if len(lines) == 2 else 32
            font = ImageFont.truetype(file, pt, index=index)
            boxes = [draw.textbbox((0, 0), ln, font=font) for ln in lines]
            line_h = int(pt * 1.16)
            w, h = max(r - l for l, _, r, _ in boxes) + 12, line_h * len(lines) + 8
            a, d = font.getmetrics()
            def paint(px, py):
                for i, (ln, (l, _, r, _)) in enumerate(zip(lines, boxes)):
                    draw.text((px + (w - r + l) / 2 - l, py + 4 + i * line_h + (line_h - a - d) / 2), ln, font=font, fill=255)
            entry = later(w, h, paint)
        cached[key] = entry
        return entry

    out = {}
    for key, (text, number) in names.items():
        if key in OVERRIDES:
            text, number = OVERRIDES[key]
        out[key] = put(text, number)
        if key in EXTRA_PARTS:
            out[key]["parts"] = {slot: put(t, n) for slot, (t, n) in EXTRA_PARTS[key].items()}

    # Pack suburban shop, pub, station and church names from houses.py, plus custom landmark signs.
    from houses import sign_names as suburban_sign_names
    from landmarks import LANDMARK_SIGNS
    # Signs away from the drives round the town are packed smaller, as there are so many.
    buildings = {key: put(text, number, 32 if near else 18) for key, (text, number, near) in suburban_sign_names().items()}
    for key, (text, number) in LANDMARK_SIGNS.items():
        buildings[key] = put(text, number, 40)

    # Pack hanging-sign lettering and trade/heraldic icons into the remaining atlas space.
    hanging_texts = {}
    for text, f_idx in _collect_hanging_texts():
        hanging_texts[(text, f_idx)] = put(text, f_idx)

    agent_boards = {lbl: put(lbl, 2) for lbl in ("FOR\nSALE", "TO\nLET", "SOLD")}
    num_pool = [str(n) for n in range(1, 25)] + ["27", "31", "36", "42", "48", "53", "64", "72", "85", "96", "108", "124"]
    house_numbers = {s: put(s, 1, 28) for s in num_pool}

    icons = {}
    for icon_name in ICONS:
        im = _draw_icon(icon_name, 84)
        icons[icon_name] = later(84, 84, lambda px, py, im=im: image.paste(im, (px, py)))

    shelves, y = [], 4
    for h, w, paint, entry in sorted(waiting, key=lambda item: -item[0]):
        shelf = next((s for s in shelves if s[1] + w <= s[2]), None)
        if shelf is None:
            # The bottom right corner is kept for the bricks.
            shelf = [y, 4, SIZE - (DIAPER_BOX + 8 if y + h > SIZE - DIAPER_BOX - 8 else 4)]
            if y + h > SIZE - 4 or 4 + w > shelf[2]:
                raise ValueError("the sign atlas is full")
            shelves.append(shelf)
            y += h + 6
        paint(shelf[1], shelf[0])
        entry["uv"] = (shelf[1] / SIZE, 1 - (shelf[0] + h) / SIZE, (shelf[1] + w) / SIZE, 1 - shelf[0] / SIZE)
        shelf[1] += w + 8

    # Paste seamless Flemish-bond diaper tile into the reserved bottom-right corner.
    dx0, dy0 = SIZE - DIAPER_BOX, SIZE - DIAPER_BOX
    image.paste(_make_diaper_tile(), (dx0, dy0))
    diaper_uv = (
        (dx0 + DIAPER_PAD) / SIZE,
        1 - (dy0 + DIAPER_PAD + DIAPER_INNER) / SIZE,
        (dx0 + DIAPER_PAD + DIAPER_INNER) / SIZE,
        1 - (dy0 + DIAPER_PAD) / SIZE,
    )

    _REGISTRY.clear()
    _REGISTRY.update(diaper=dict(uv=diaper_uv, tile=DIAPER_TILE_M), icons=icons, texts=hanging_texts,
                     buildings=buildings, agent_boards=agent_boards, house_numbers=house_numbers)

    white = Image.new("RGB", (SIZE, SIZE), (255, 255, 255))
    white.putalpha(image)
    white.save(path, quality=90, method=6, exact=True)
    return out
