# Driving game

A browser driving game that aims for photorealism. You drive a Volvo EX90, seen from behind, around Godalming and Farncombe in Surrey. More cars and places may follow.

It's a work in progress. All the public roads of both towns can be driven, about 100 km of them, with traffic and people. Click the map to jump to any of them.

## Running it

```sh
npm install
npm run assets   # downloads the built models and textures, about 340 MB
npm run dev
```

Then open the printed address in a recent version of Chrome (it needs WebGPU).

Drive with the arrow keys or WASD, or a gamepad. Space is the handbrake and R puts you back at the start. Holding the brake at a standstill reverses. On a phone, slide a thumb on the left to steer and use the pedals on the right.

## How the world is made

Road layouts and building footprints come from OpenStreetMap, and terrain, roof heights and trees come from Environment Agency LIDAR. Scripts in `tools/` turn those into models. `NOTES.md` covers the pipeline. The shops have their real names where OpenStreetMap knows them, but most fronts are plausible inventions, not copies.

## Licences and credits

The code is under the MIT licence (see `LICENSE`). The data has its own terms:

- Surface textures and the sky are from [Poly Haven](https://polyhaven.com), under CC0. `public/assets/textures/textures.json` links to each one.
- Map data © OpenStreetMap contributors, under the [Open Database Licence](https://www.openstreetmap.org/copyright). The world is derived from it by the scripts in `tools/`, and what they derive is under the same licence.
- Terrain and surface heights: © Environment Agency copyright and/or database right 2022. All rights reserved. Used under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

This is an unofficial hobby project with no connection to Volvo Cars or to any business shown in it. Names and trademarks belong to their owners.
