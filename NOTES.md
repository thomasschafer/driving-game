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
| Reference photos | `python3 tools/fetch_refs.py` | `refs/` (ignored; slow, as Wikimedia rate-limits) |

Blender runs as a Python module (`bpy` 5.0.1, Python 3.11) in `.venv-bpy`; there's no GUI. Create it with `uv venv --python 3.11 .venv-bpy && uv pip install --python .venv-bpy/bin/python bpy==5.0.1 numpy pillow scipy shapely pyproj`.

World coordinates are metres east (x) and north (y) of British National Grid 497050, 143850. Heights are metres above sea level.

## Saving tokens

- Review images with `tools/contact.py`, which tiles many into one sheet.
- Compare renders from the same fixed cameras each time.
