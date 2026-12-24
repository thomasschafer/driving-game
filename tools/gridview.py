"""Show a photo with a labelled pixel grid, for reading off coordinates: gridview.py IN OUT STEP [x0 y0 x1 y1] [scale]."""
import sys

from PIL import Image, ImageDraw

source, out, step = sys.argv[1], sys.argv[2], int(sys.argv[3])
image = Image.open(source).convert("RGB")
x0, y0, x1, y1 = map(int, sys.argv[4:8]) if len(sys.argv) > 7 else (0, 0, *image.size)
k = float(sys.argv[8]) if len(sys.argv) > 8 else 1
image = image.crop((x0, y0, x1, y1)).resize((int((x1 - x0) * k), int((y1 - y0) * k)), 3)
draw = ImageDraw.Draw(image, "RGBA")
for x in range(-(-x0 // step) * step, x1, step):
    draw.line(((x - x0) * k, 0, (x - x0) * k, image.height), fill=(255, 255, 0, 90))
    draw.text(((x - x0) * k + 2, 0), str(x), fill=(255, 0, 0))
for y in range(-(-y0 // step) * step, y1, step):
    draw.line((0, (y - y0) * k, image.width, (y - y0) * k), fill=(255, 255, 0, 90))
    draw.text((0, (y - y0) * k + 1), str(y), fill=(255, 0, 0))
image.save(out, quality=90)
