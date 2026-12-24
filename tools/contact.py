"""Tile images into one labelled contact sheet, so many can be reviewed at once: contact.py OUT COLS CELL FILES..."""
import sys
from pathlib import Path
from PIL import Image, ImageDraw

out, cols, cell, files = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
tiles = []
for name in files:
    im = Image.open(name).convert("RGB")
    im.thumbnail((cell - 4, cell))
    tiles.append((name, im))
rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
heights = [max(im.height for _, im in row) + 14 for row in rows]
sheet = Image.new("RGB", (cols * cell, sum(heights)), "white")
draw = ImageDraw.Draw(sheet)
y = 0
for r, row in enumerate(rows):
    for c, (name, im) in enumerate(row):
        sheet.paste(im, (c * cell, y))
        draw.text((c * cell + 2, y + heights[r] - 13), f"{r * cols + c} {Path(name).stem[:cell // 7]}", fill="black")
    y += heights[r]
sheet.save(out, quality=88)
