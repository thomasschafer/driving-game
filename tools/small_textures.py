"""Make the phone-sized copies of the textures and sky, in public/assets/textures/small. Run after changing any of them."""
from pathlib import Path

from PIL import Image

ASSETS = Path(__file__).resolve().parent.parent / "public" / "assets"
OUT = ASSETS / "textures" / "small"
LIMITS = {"signs": 2048, "cutout": 1024, "leaves": 1024, "sky": 4096}

OUT.mkdir(exist_ok=True)
for source in [*sorted((ASSETS / "textures").glob("*.webp")), ASSETS / "sky.webp"]:
    image = Image.open(source)
    image.thumbnail((LIMITS.get(source.stem, 512),) * 2, Image.LANCZOS)
    image.save(OUT / source.name, quality=95 if source.stem == "sky" else 84, method=6, exact=True)
print(sum(f.stat().st_size for f in OUT.iterdir()) // 1000, "kB")
