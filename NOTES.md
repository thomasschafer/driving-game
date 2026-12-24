# Project notes

Read this first when picking the project up. It describes how things are now.

## Goal and scope

A photorealistic browser driving game on an M2 Pro MacBook (16 GB) in Chrome. One car (Volvo EX90), one place (Godalming, then Farncombe), one chase camera, one fixed time of day, dry weather, parked cars but no moving traffic or people. The first stretch is the High Street and Bridge Street.

## Constraints

- The repo is public, so everything committed must be redistributable. Don't use Google Maps or Street View: their terms forbid deriving models or textures.
- Reference photos go in `refs/` (ignored by git), with licences in `credits.json`. They're CC BY-SA, so model from them but don't bake their pixels into textures without adding attribution.
- Keep committed assets small: no file over 50 MB.

## Pipeline

| Step | Command | Output |
| --- | --- | --- |
| Raw data | `python3 tools/fetch_data.py` | `data/osm`, `data/lidar` (ignored) |
| World description | `uv run python tools/extract_world.py` | `data/world.json`, `data/terrain.npz` |
| Reference photos | `python3 tools/fetch_refs.py [ex90] [highstreet]` | `refs/` (ignored; slow, as Wikimedia rate-limits) |
| Textures | `uv run python tools/fetch_textures.py` | `public/assets/textures` |
| Phone-sized textures | `uv run python tools/small_textures.py` | `public/assets/textures/small`; run after changing any texture, the signs or the sky |
| Sky | `.venv-bpy/bin/python tools/build_sky.py` | `sky.webp`, `sky.json`; needs `assets-src/hdri/sky.hdr`, the 4k .hdr of Poly Haven's kloofendal_48d_partly_cloudy_puresky |
| Car | `uv run python tools/car/build_car.py .010 --glb` | `ex90.glb`, `ex90-lite.glb` (about a minute) |
| Street, trees, ground, baked light | `uv run python tools/world/build_street.py` | `street.glb`, `trees.*`, `ground.*`, `signs.webp` (about two minutes) |

Built assets are committed, so the game runs from a fresh clone without any of this.

Blender runs as a Python module (`bpy` 5.0.1, Python 3.11) in `.venv-bpy`; there's no GUI. Create it with `uv venv --python 3.11 .venv-bpy && uv pip install --python .venv-bpy/bin/python bpy==5.0.1 numpy pillow scipy shapely pyproj`. Only the sky and the car previews need it.

World coordinates are metres east (x) and north (y) of British National Grid 497050, 143850. Heights are metres above sea level. three.js uses (x, height, -y).

## How it works

- `tools/car/surface.py`: the car body is an implicit surface built from profile curves in `ex90.py`. Lamps, glass and shut lines are 2D outlines cut into the mesh, and normals come from the maths, so reflections stay clean. To change the shape, edit the curves; `tools/car/look.sh OUT.jpg rear,side .014` renders a check sheet.
- `tools/world/facade.py` builds one street front from a `Style`. `styles.py` picks styles: `KNOWN` holds buildings matched to photos by OpenStreetMap id, and the rest are seeded random. Improving realism building by building means adding to `KNOWN`.
- `tools/frontage.py` lists the buildings along the route with their real widths. Eaves and ridge heights come from LIDAR in `build_street.py`.
- `tools/world/bake.py` traces sky light and bounced sunlight to every vertex (`COLOR_1`). Direct sun is live, with cascaded shadows. The sun's bearing is set in both `bake.py` and `src/render/sky.ts` and must match.
- `src/render/reflections.ts` redraws one face of a cube map each frame, for the car's paint and all street glass. Shadows are held during that pass, and the main view must render first, because the cascades follow whichever camera draws first.
- `src/car/vehicle.ts` is the physics, tested against published figures in `vehicle.test.ts`.

- `src/quality.ts` picks high or low quality. Touch devices get low: a lighter car, small textures, shorter shadows, no ambient occlusion or bloom. `?quality=high` or `low` overrides it. Resolution drops by itself while frames are slow.

- `src/assets.ts` downloads everything, a few files at a time with retries. The loading bar's total comes from the file sizes at build time, so every file in `public/assets` must be one the game loads (or be excluded there), or the bar won't reach 100%.

## Serving to a phone

WebGPU needs HTTPS, which Tailscale provides. `npm run serve` builds and serves on 127.0.0.1:8795, and `tailscale serve --bg --https=8445 http://127.0.0.1:8795` puts it on the tailnet. Tailscale remembers its half after a restart, but `npm run serve` has to be started again. This build also reports the browser, errors and frame rate to `out/client.log`, which is the way to debug a phone. Ordinary builds report nothing.

## Checking work

`npm run dev` first, then:

- `tools/views.sh OUT.jpg spawn,kings,costa` screenshots fixed viewpoints into one sheet and prints the frame rate. Views are metres along the route; numbers work too.
- `node tools/drive.mjs 215 'ArrowUp:4,ArrowDown:2' OUT.png` drives with real key presses and reports speed, pose and frame times.
- `node tools/eval.mjs 60 'game.vehicle.z'` evaluates an expression inside the running game.
- `node tools/phone.mjs URL OUTDIR` plays by touch on an emulated phone screen, in both orientations. It can't tell you how fast a real phone is.
- `?s=300` starts 300 m along the route (negative faces back) and `?still` freezes the car.

## Known gaps, most visible first

- Most fronts are invented. About a dozen are set from photos, and only the Pepperpot has its own model. The Kings Arms needs its pediment, tall central window and coach arch.
- No parked cars.
- Shop interiors are boxes on shelves.
- Trees look solid close up.
- The pavement brick reads as flat red.
- Side streets have roads and plain houses only. Collision ends about 100 m from the route.
- The car has 640,000 triangles and could be simplified a lot.
- Farncombe isn't detailed yet: the houses and terrain are there as a backdrop.

## Saving tokens

- Review images with `tools/contact.py` or `tools/views.sh`, which tile many into one sheet.
- Compare renders from the same fixed viewpoints each time.
