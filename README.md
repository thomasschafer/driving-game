# Driving game

A browser driving game that aims for photorealism. You drive a Volvo EX90, seen from behind, around Godalming and Farncombe in Surrey. More cars and places may follow.

It's an early work in progress. The first stretch is Godalming High Street and Bridge Street.

## Running it

```sh
npm install
npm run dev
```

Then open the printed address in a recent version of Chrome.

## How the world is made

Road layouts and building footprints come from OpenStreetMap, and terrain, roof heights and trees come from Environment Agency LIDAR. Scripts in `tools/` turn those into models. `NOTES.md` covers the pipeline.

## Licences and credits

The code is under the MIT licence (see `LICENSE`). The data has its own terms:

- Map data © OpenStreetMap contributors, under the [Open Database Licence](https://www.openstreetmap.org/copyright). `data/world.json` is derived from it and is under the same licence.
- Terrain and surface heights: © Environment Agency copyright and/or database right 2022. All rights reserved. Used under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

This is an unofficial hobby project with no connection to Volvo Cars or to any business shown in it. Names and trademarks belong to their owners.
