"""Download CC0 Poly Haven surface scans and pack them for the game.

Each becomes NAME_c.webp (colour), NAME_n.webp (normal) and NAME_r.webp (occlusion, roughness, metalness), with its real size in
public/assets/textures/textures.json.
"""
import io, json, sys, time, urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "public" / "assets" / "textures"
CACHE = ROOT / "assets-src" / "textures"
UA = {"User-Agent": "driving-game-dev/0.1"}
SURFACES = {  # our name: (Poly Haven asset, pixels)
    "brick_old": ("church_bricks_02", 2048), "brick_red": ("red_brick", 1024), "brick_dark": ("brick_wall_001", 2048),
    "stone": ("rustic_stone_wall", 1024), "render": ("white_stucco", 1024),
    "ashlar": ("white_sandstone_bricks_03", 1024),
    "tiles": ("clay_roof_tiles_03", 2048), "slate": ("roof_slates_03", 1024), "paving": ("concrete_pavement", 2048),
    "asphalt": ("asphalt_04", 2048), "asphalt_old": ("asphalt_02", 2048), "grass": ("leafy_grass", 2048),
    "setts": ("herringbone_pavement_03", 2048),
    "concrete": ("concrete_wall_008", 1024), "bark": ("bark_brown_02", 1024),
}

REAL_SIZE = {"brick_dark": [1.35, 1.35]}  # Metres, where the published size gives bricks twice too big.


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180).read()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    listing = json.loads(get("https://api.polyhaven.com/assets?type=textures"))
    # Surfaces that other scripts make are kept.
    meta = {k: v for k, v in json.loads((OUT / "textures.json").read_text()).items() if v["source"].startswith("tools/")} if (OUT / "textures.json").exists() else {}
    for name, (asset, size) in SURFACES.items():
        meta[name] = dict(source=f"https://polyhaven.com/a/{asset}", size=REAL_SIZE.get(name) or [round(d / 1000, 3) for d in listing[asset]["dimensions"][:2]])
        files = None
        for keys, suffix, quality in ((("Diffuse", "diff_png"), "c", 86), (("nor_gl",), "n", 88), (("arm",), "r", 82)):
            target = OUT / f"{name}_{suffix}.webp"
            if target.exists() or (name == "bark" and suffix != "c"):
                continue
            files = files or json.loads(get(f"https://api.polyhaven.com/files/{asset}"))
            res = "2k" if size > 1024 else "1k"
            key = next((k for k in keys if k in files), None)
            if key is None:
                raise KeyError(f"{asset} has none of {keys}, only {list(files)}")
            raw = CACHE / f"{asset}_{key}_{res}.jpg"
            if not raw.exists():
                raw.write_bytes(get(files[key][res]["jpg"]["url"]))
                time.sleep(.3)
            image = Image.open(io.BytesIO(raw.read_bytes())).convert("RGB")
            if suffix != "c" and size > 1024 and name not in ("asphalt", "paving", "brick_old"):
                image = image.resize((1024, 1024), Image.LANCZOS)
            image.save(target, quality=quality, method=6)
        if name in sys.argv:
            print(name, meta[name])
    (OUT / "textures.json").write_text(json.dumps(meta, indent=1))
    print({k: v["size"] for k, v in meta.items()})


if __name__ == "__main__":
    main()
