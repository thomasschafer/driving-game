# Project notes

Read this first when picking the project up. It describes how things are now.

## Goal and scope

A photorealistic browser driving game on an M2 Pro MacBook (16 GB) in Chrome. It also has to run well on a Pixel 9 Pro. One car (Volvo EX90), one place (all of Godalming and Farncombe, about 100 km of road), one chase camera, one fixed time of day, dry weather, with parked cars, traffic and people. The player can jump to any road from the map. Tests and tools also use a loop through both town centres, whose named parts (`town`, `flambard`, `link`, `wey`, `farncombe`, `nightingale`) `tools/routes.py` defines.

## Constraints

- The repo is public, so everything committed must be redistributable. Don't use Google Maps or Street View: their terms forbid deriving models or textures.
- Reference photos go in `refs/` (ignored by git), with licences in `credits.json`. They're CC BY-SA, so model from them but don't bake their pixels into textures without adding attribution.
- Don't commit built files. `public/assets` is ignored by git, and `assets.lock` says which upload of it goes with each commit.

## Pipeline

| Step | Command | Output |
| --- | --- | --- |
| Raw data | `uv run python tools/fetch_data.py` | `data/osm`, `data/lidar` (ignored) |
| World description | `uv run python tools/extract_world.py` | `data/world.json`, `data/terrain.npz` (ignored) |
| Reference photos | `python3 tools/fetch_refs.py [ex90] [highstreet]` | `refs/` (ignored; slow, as Wikimedia rate-limits) |
| Textures | `uv run python tools/fetch_textures.py` | `public/assets/textures`, from Poly Haven and, for grass, ambientCG's `Grass004` (both CC0; `textures.json` has each one's source) |
| Phone-sized textures | `uv run python tools/small_textures.py` | `public/assets/textures/small`; run after changing any texture, the signs or the sky |
| Sky | `.venv-bpy/bin/python tools/build_sky.py` | `sky.webp`, `sky.json`; needs `assets-src/hdri/sky8k.hdr`, the 8k .hdr of Poly Haven's kloofendal_48d_partly_cloudy_puresky |
| Car | `uv run python tools/car/build_car.py .010 --glb` | `ex90.glb`, `ex90-lite.glb` (about seven minutes) |
| Ordinary cars, parked and moving | `uv run python tools/car/traffic.py` | `parked.glb` (two minutes) |
| Traffic lanes | `uv run python tools/world/traffic_data.py [--plot OUT.png]` | `traffic.json` (about a minute). Run it after rebuilding the streets, as the lanes go round the parked cars |
| Pavement bricks | `uv run python tools/make_pavers.py` | `pavers_*.webp` |
| People | `uv run python tools/world/people.py` | `people-vat.bin`, `people.json`; needs CC0 MakeHuman base mesh, targets and rig in `assets-src/mpfb2/` and `makehuman_system_assets_cc0.zip` extracted in `assets-src/makehuman-system-assets/` |
| The world | `uv run python tools/build_world.py [--draft] [--near "Busbridge Lane"] [--tiles 0,-1]` | `world/`: a model, heights and facts for each 256 m tile, and `world.json`, `map.json`, `trees.json` and `far.glb`, which they share; also the atlases `signs`, `cutout` and `decals.webp` (run `small_textures.py` afterwards). All of both towns takes about 15 minutes in draft light and three quarters of an hour in final light. It skips what hasn't changed, and `--minutes 18` stops it starting more after that long, for taking turns with others |
| Hedge texture | `uv run python tools/world/trees.py --hedge` | `hedge_*.webp`, from the same leaf photos as the trees |
| Tree models and leaves | `uv run python tools/world/trees.py --build` | `trees.glb` and `leaves.webp`, from CC0 ambientCG leaf photo sets (`LeafSet016`, `LeafSet019`, `LeafSet022`, `LeafSet023`, `LeafSet024`, CC0 1.0 Universal per `https://docs.ambientcg.com/license/`) extracted in `assets-src/leaf-sets/` |

The game runs from a fresh clone without any of this: `npm run assets` downloads the built files that `assets.lock` names from the GitHub release called `assets`. After building something worth keeping, run `node tools/assets.mjs save` and commit `assets.lock`. `tools/worktree.sh BRANCH` makes a worktree that's ready to run and build in, with its own copy of them.

Blender runs as a Python module (`bpy` 5.0.1, Python 3.11) in `.venv-bpy`; there's no GUI. Create it with `uv venv --python 3.11 .venv-bpy && uv pip install --python .venv-bpy/bin/python bpy==5.0.1 numpy pillow scipy shapely pyproj`. Only the sky and the car previews need it.

World coordinates are metres east (x) and north (y) of British National Grid 497050, 143850. Heights are metres above sea level. three.js uses (x, height, -y).

## How it works

- `tools/car/surface.py`: the car body is an implicit surface built from profile curves in `ex90.py`. Lamps, glass and shut lines are 2D outlines cut into the mesh, and normals come from the maths, so reflections stay clean. `fittings.py` makes the lamps, badges, seats, mirrors and wheels, and `slim.mjs` thins the meshes without making glossy panels ripple. Normals have to keep more than 8 bits, or every reflection comes out ragged.
- `tools/car/photos.py` solves the camera position of the reference photos, using wheel sizes and left-right symmetry. `overlay.py` draws the model's outline over them, and `trace.py` says which point on the model lies under a pixel. Measure from these rather than by eye: a photo's perspective makes the tail look about 8% too wide. `look.sh OUT.jpg press,rear34 .014` renders check views.
- `tools/car/occlusion.py` bakes four things into each vertex of the player's car: how much light gets past the rest of the car, how dusty it is, and how much the car mirrors itself there, seen from the chase camera straight behind and swung round to that side. `src/car/model.ts` reads them as `baked`.
- `tools/world/facade.py` builds one street front from a `Style`. `styles.py` picks styles: `KNOWN` holds buildings matched to photos by OpenStreetMap id, and the rest are seeded random. Improving realism building by building means adding to `KNOWN`. `interiors.py` has a shop interior per trade, `landmarks.py` the Pepperpot, the churches and other buildings that locals know, `landmarks_route.py` more of those along the rest of the route, and `mass.py` everything off the High Street.
- `sidewalls.py` runs once everything else is built. It finds walls in the finished geometry, traces rays to learn which of them a driver can see and what's already on them, and fills the blank ones: windows, doors, flues, pipes, damp, old signs, ivy, and sheets on metal sheds. It prints how many of each it made.
- The world is built in two stages. `plan.py` works out what the whole map has to agree on: the streets (`streets.py`), the shape of the ground, kerbs, plots, drives, front doors and trees. It takes three minutes, is kept in `out/world`, and is cut into one file for each tile. `tile.py` then builds each tile from its file alone, with 64 m of its surroundings so that light and side walls come out right at the edges. Only what belongs to the tile is written: a building belongs whole to the tile that holds its centre, and anything else to the one that holds its middle (`Batch` in `kit.py`).
- Anything random is seeded from an id or a position (`seeded` in `streets.py`), never from what was built before, so tiles can be built in any order and come out the same.
- `ground.py` has the terrain and the layout. The road is levelled from side to side, then `tin.py` turns the land into triangles whose size follows how much it bends, on one grid for the whole map, so that tiles meet without cracks. The heights that the car drives on are those triangles sampled every 2 m, and `laying.py` lays every surface on the same triangles, which keeps the two within 3 cm. `node tools/check_world.mjs` checks that, that a car can get past everything solid on every road, and the budgets.
- `eras.py` says when each street was built, which decides its houses (`houses.py`), front boundaries (`plots.py`) and roofs. `college.py` is Charterhouse, and the roofs of other broad old buildings. `railway.py` has the track, its fences and the bridges over roads. `pedestrians.py` finds where people can walk and stand.
- `suburb.py` adds street lights and parked cars, leaving passing places for the traffic. Parked cars keep clear of junctions, or `traffic_data.py` can't fit the turns. Banks too steep to drive up have a parking space dug into them, behind retaining walls.
- `roads.py` works out who gives way at each junction, paints the markings, and lays wear, patches and covers on the surface as decals. `signage.py` puts up everything on a post, plus the level crossing and the railway track. Signs, crossings, bus stops and post boxes stand where OpenStreetMap has them, and street name plates use its names.
- `plots.py` divides the frontage into plots, one for each house, before the ground is laid, because drives need dropped kerbs. Then it fences and plants them. Shops, pubs, churches and the station get an open forecourt.
- `sprites.py` paints two atlases: `cutout` (signs and plants on cards) and `decals` (what lies on the road or stains the walls). `trees.py` has six kinds of tree (with two crown shapes each for lime and oak), chosen by height, spread and distance from water, and composes a 2048 x 2048 leaf atlas (`leaves.webp`, 16 cells in a 4 x 4 grid) containing photographic near-spray cells from ambientCG CC0 leaf sets and whole-bough far cells orthographically rendered from the detailed models' own boughs. `src/world/trees.ts` generates per-cell coverage-preserving mipmaps on load, packs crown-shape variants into interleaved vertex buffers so each kind stays a single draw call, and swaps nearby trees into its detailed meshes.
- `far.py` makes `far.glb`: every tile again as coarse ground and plain blocks, in the average colours that `tile.py` found, and made-up hills out to the horizon.
- `tools/frontage.py` lists the buildings along the High Street with their real widths. Eaves and ridge heights come from LIDAR in `town.py`.
- `tools/world/bake.py` traces sky light and bounced sunlight to every vertex (`COLOR_1`). Direct sun is live, with cascaded shadows. The sun's bearing is set in both `bake.py` and `src/render/sky.ts` and must match.
- `src/render/reflections.ts` redraws one face of a cube map each frame, for the car's paint and all street glass. Shadows are held during that pass, and the main view must render first, because the cascades follow whichever camera draws first. Its alpha holds one over the distance, so `near` can follow each ray that the player's car reflects to where it lands. It reads that from a small, smooth copy: exact distances jump at the edges of things, which tears reflections there. `src/render/lacquer.ts` draws the sun's own reflection as a sharp disc. Anything see-through has to leave alpha alone, which `refresh` arranges for every material in the scene by then.
- `src/render/pipeline.ts` develops the picture as a camera would: a light meter sets the exposure, shadows are lifted, and one curve on each colour channel adds contrast and saturation together. It's matched to photos of the area in `refs/streets` (`game.look` tunes it live). `air.ts` is the haze, and which way the sun is for everything that glows against it.
- `src/render/noise.ts` is one small texture of random patterns, made on loading, that surfaces take their stains, wear and patchiness from. Use it instead of `mx_noise_float`, which costs far more and shimmers in the distance.
- Sunlight reaches the ground through trees because `maskShadowNode` in `trees.ts` leaves gaps in their shadows. The gaps follow the sun's direction, so they line up through all the leaves of a crown. `penumbra.ts` softens shadows with distance from what casts them.
- The atlas `cutout` has hedge and shrub sprites first, in that order, and `materials.ts` draws those from the leaf atlas instead. Moving them means changing it there too.
- The vertex alpha of `grass` says what grows there: 1 for mown lawn, 0.5 for rough verge and meadow, and 0 for the floor of a wood. A road's tint, from 0.74 to 1.24, says how worn it is.
- `src/car/model.ts` lays the shade under the car and its lamps' light on a `RoadSheet`, which takes the ground's height at each of its points so that it goes over kerbs.
- `src/car/vehicle.ts` is the physics, tested against published figures in `vehicle.test.ts`.

- `tools/world/traffic_data.py` works out the lanes: a smooth path for the rear axle along every road and every turn, clear of kerbs and parked cars, which it checks. It also lists the zones where two paths get in each other's way (narrow stretches and junctions) and what can be seen from where.
- `src/traffic/simulation.ts` drives the cars along those paths and knows nothing of how they look. A car has to be let into a zone before it enters, and no two sides are ever let in at once, so cars can't meet in one. It isn't let in unless there's room beyond, which is what prevents jams. The player, and any car knocked off its line, is watched for by shape instead. Cars come and go only where the player can't see them.
- `src/traffic/fleet.ts` draws them, and `src/world/cars.ts` has the models and materials that they share with the parked cars. Distant ones, parked or moving, are one draw for each type.
- `tools/world/people.py` builds 8 varied adults from MakeHuman's CC0 base mesh, macrodetails targets, game-engine rig/weights (from `makehumancommunity/mpfb2`, CC0 1.0 Universal per `LICENSE.md` and `LICENSE.ASSETS.md`) and MakeHuman's CC0 system assets (`makehuman_system_assets_cc0.zip` — proxymeshes, eyes, clothes, shoes, hair, and skins, each carrying an explicit CC0 header). It simplifies each to ~5,600 triangles near and ~780 far and bakes a 2-bone-IK walk cycle and idle stand into a delta-compressed vertex animation texture (`people-vat.bin`).
- `src/people/` simulates pedestrians walking along pavements, standing at shop windows, bus stops and in pairs, avoiding furniture, trees, each other and cars (stopping the car like a wall if cornered), and draws everyone across all 8 characters in two instanced VAT draw calls (near and far) with per-instance muted clothing colours.

- `src/quality.ts` says what each graphics setting means at each level, from low to ultra. `src/settings.ts` keeps what the player chose in the browser (`src/panel.ts` is where they choose it), and drops it if the game doesn't get going with it. Touch devices start on low, others on high. `?quality=low|medium|high|ultra` overrides everything saved, for comparing. Resolution drops by itself while frames are slow, unless that's switched off.
- `src/bigmap.ts` is the map that opens from the small one, where the player picks a road to drive from. `src/world/roadmap.ts` finds the nearest road and a spot on it with room for the car.

- The world comes in 256 m tiles, described in `docs/world-tiles.md`. `src/world/streamer.ts` decides which to load and unload as the car moves, `src/world/world.ts` puts their parts in place, and `far.glb` stands in for the streets of those that aren't loaded. Anything taken out of the scene has to go through `release()`, or the renderer keeps what it needs to draw it for good.
- `src/assets.ts` downloads everything, a few files at a time with retries. The loading bar's total comes from the file sizes at build time, so every file in `public/assets` must be one the game loads (or be excluded there), or the bar won't reach 100%.

## Serving to a phone

WebGPU needs HTTPS, which Tailscale provides. `npm run serve` builds and serves on 127.0.0.1:8795, and `tailscale serve --bg --https=8445 http://127.0.0.1:8795` puts it on the tailnet. Tailscale remembers its half after a restart, but `npm run serve` has to be started again. This build also reports the browser, errors and frame rate to `out/client.log`, which is the way to debug a phone. Ordinary builds report nothing. `vite.config.ts` compresses the built assets, which nearly halves the download, and puts a fingerprint of each file's contents in its address, so browsers can keep files for good and never mix two builds. Another host would need to serve the `.br` files itself.

## Checking work

`npm run dev` first, then:

- `tools/publish.sh` type-checks, runs the tests, plays the build by touch, and only then updates the copy that `npm run serve` serves.

- `tools/views.sh OUT.jpg spawn,kings,costa` screenshots fixed viewpoints into one sheet and prints the frame rate. Views are metres along the High Street, or another road as in `farncombe:560`; negative faces back.
- `node tools/look.mjs OUT.png 300 '-6,3,1.5' '0,0,.8' 36` points a camera anywhere relative to the car.
- `uv run python tools/car/compare.py OUTDIR` puts the player's car beside each photo from the same camera, and shows it as the player sees it on several roads. `refs/ex90/Volvo_EX90_MY2026_IMG02.jpg` is the same car in the same blue in sunlight, so judge paint and glass from that one.
- `node tools/cost.mjs 300 5184,5185` compares what a frame costs in builds served on those ports, with the frame rate unlocked. Run it while nothing else is busy.
- `node tools/tour.mjs OUTDIR town:60,town:-60,wey:120` photographs any number of views in one sitting, at about a second and a half each. It takes cameras like `look.mjs` too.
- `node tools/drive.mjs 215 'ArrowUp:4,ArrowDown:2' OUT.png` drives with real key presses and reports speed, pose and frame times.
- `node tools/film.mjs OUTDIR 215 'ArrowUp:3,ArrowUp+ArrowLeft:.5' 2 8` drives with real key presses on a clock that waits for each screenshot, and saves frames exactly a thirtieth of a second apart. Use it to look for shimmer, popping and swimming.
- `node tools/eval.mjs 60 'game.vehicle.z'` evaluates an expression inside the running game.
- `node tools/phone.mjs URL OUTDIR` plays by touch on an emulated phone screen, in both orientations. It can't tell you how fast a real phone is.
- `?s=300` starts 300 m along the route (negative faces back) and `?still` freezes the car. `?still` also leaves out the traffic, so that views can be compared, unless `?traffic=19` says how many cars to have.
- `src/traffic/trial.ts` runs the traffic without drawing it, with a stand-in for the player who can stop in the road or drive the wrong way. It gets through an hour in about five seconds, so try many seeds after changing how cars behave.

## Speed

What matters most is the number of draws, then triangles. It draws about 1,300 objects and 3.5 million triangles a frame on a laptop. To keep it there:

- Masonry materials share one texture stack ("masonry"), and flat colours are merged ("solid"), in `tile.py`. The lists there and in `materials.ts` must match.
- Everything is split into 128 m blocks, four to a tile. Away from the drives round the town, thin things such as glazing bars are only their fronts (`Batch.fine`), and tiles over 300,000 triangles have fewer corners for the light to vary between. Small things are hidden beyond a distance (`VISIBLE_TO` in `street.ts`) and left out of reflections and shadows (`DETAIL_LAYER`).
- Trees and parked cars switch to cheap models further off. The two models of a tree show through each other over a few metres, and leaves thin out close to the camera.

`src/world/loop.test.ts` drives every road with the real physics and fails if anything blocks the way.

## Known gaps, most visible first

- Buildings with no photo are plausible inventions, and so are the lawns by the council offices. The Cricketers was modelled from a distant photo only.
- Traffic doesn't use the side streets, and drivers don't sound their horns.
- A player who drives the wrong way up a narrow street full of traffic has to wait while the queue backs up.

## Saving tokens

- Review images with `tools/contact.py` or `tools/views.sh`, which tile many into one sheet.
- Compare renders from the same fixed viewpoints each time.
