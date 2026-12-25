# World tiles

The files that `tools/world` builds and the game loads as the car moves about.

Coordinates are metres east (x) and north (y) from the local origin, as in `NOTES.md`. A tile is a 256 m square: tile (i, j) covers x from 256 i to 256 (i + 1) and y from 256 j to 256 (j + 1). Everything is written to `public/assets/world/`.

## world.json, loaded at the start
{ "tile": 256, "tiles": [[i, j], ...], "heights": { "cell": 2, "scale": 0.001 }, "kerb": { "cell": 0.5, "height": 0.085 }, "spawn": { "x", "y", "heading" }, "routes": { name: [[x, y], ...] }, "cars": [...] }
`cars` holds about 60 looks for the moving traffic to copy: type, wheel, colour, metallic and dirt, as for parked cars, as common as on real roads. Parked cars use number plates below 120 (of the 160 there are); the rest are for the traffic.
`routes` has some named lines (town, flambard, link, wey, farncombe, nightingale), which tools and tests use. `tiles` lists every tile with files. The car can't leave them.

## map.json, for the map, loaded at the start
{ "roads": [{ "name"?: string, "kind": "main" | "street" | "lane", "line": [[x, y], ...] }], "rail": [line, ...], "water": [ring, ...], "green": [ring, ...], "places": [{ "name", "kind": "area" | "landmark" | "station" | "school" | "church" | "pub", "x", "y" }] }
Every road in it can be driven, and its lines run along the middle of the road. One-way roads have "oneway": true and run in the direction of travel.

## I_J.glb, one per tile
Street geometry, with a node for each material in each block, named `material@number`. Vertex colours tint the surface, with a meaning for alpha that depends on the material (see `src/world/materials.ts`), and `COLOR_1` holds the baked light. Positions are in world coordinates, not relative to the tile. Each mesh keeps within one 128 m block, so that what's out of view is skipped. A building belongs whole to the tile that holds its centre. Surfaces are cut exactly at tile edges, with the same heights on both sides.

## I_J.bin, one per tile, little-endian
1. 129 x 129 uint16 heights, from the south-west corner, eastwards along each row, rows going north. Height above sea level = z + value * heights.scale. The outer rows and columns are the neighbours' too, and equal.
2. Raised ground (pavements): 513 x 513 bits at kerb.cell, in the same order, packed eight to a byte with the most significant first, with no padding between rows (32,897 bytes).
3. Setts: the same again.

## I_J.json, one per tile
{ "z": metres, "walls": [[x1, y1, x2, y2], ...], "parked": [...], "people": { "lanes", "spots", "chats", "trees" } }
`walls` is everything solid that touches the tile: every building, wall, fence and railing, posts, parked cars and every trunk, wherever it stands. The other fields are as in `ParkedCar` and `PeoplePlaces` in `src/`, limited to the tile that holds each thing's position (for lanes, their middle).

## trees.json, loaded at the start
{ kind: [[x, y, z, height, width], ...] }
Every tree in and around both towns, near the roads or not, as the woods on the skyline have to show from far away. Round to 0.1 m. The game draws detailed ones close to the camera and simple ones beyond, fewer the further away. Trunks that a car could reach also go in their tiles' `walls`.

## far.glb, loaded at the start
What's seen beyond the detailed tiles: coarse ground, and buildings as plain blocks with roofs, coloured to match their detailed versions. One node for each tile, named "I_J", which the game hides while the detailed tile is shown, and nodes named "beyond_N" for land outside every tile. At most 250,000 triangles and 4 MB in all.

## traffic.json
This one is in `public/assets/`, from `traffic_data.py`, and covers the whole network.

## What has to be true, and `tools/check_world.mjs` checks
- The visible ground and the heights in I_J.bin agree to within 3 cm everywhere a car can get to, gardens and fields included, at every point and not just at the grid points.
- Nothing visible and taller than 0.4 m can be driven through, apart from hedges' loose leaves, flowers and long grass.
- Tiles don't depend on the order they're built in, and building one again gives the same file.
