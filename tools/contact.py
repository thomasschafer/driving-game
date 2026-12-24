"""Tile images into one labelled contact sheet, so many can be reviewed at once: contact.py OUT COLS CELL FILES..."""
import sys
from pathlib import Path
from PIL import Image, ImageDraw

out, cols, cell, files = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
rows = -(-len(files) // cols)
sheet = Image.new("RGB", (cols * cell, rows * (cell + 14)), "white")
draw = ImageDraw.Draw(sheet)
for i, name in enumerate(files):
    im = Image.open(name).convert("RGB")
    im.thumbnail((cell - 4, cell))
    x, y = i % cols * cell, i // cols * (cell + 14)
    sheet.paste(im, (x, y))
    draw.text((x + 2, y + cell), f"{i} {Path(name).stem[:cell // 7]}", fill="black")
sheet.save(out, quality=85)
