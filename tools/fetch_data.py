"""Download the raw OpenStreetMap and Environment Agency LIDAR data that extract_world.py reads."""
import urllib.parse, urllib.request
from pathlib import Path

from rasterio.merge import merge

DATA = Path(__file__).resolve().parent.parent / "data"
UA = {"User-Agent": "driving-game-dev/0.1"}
# All of Godalming and Farncombe: Charterhouse and Binscombe to Busbridge, and Ockford Ridge to Catteshall.
BBOX = "(51.1680,-0.6400,51.2075,-0.5890)"
GRID = (495100, 498700, 142050, 146500)
SQUARE = 1500
WAYS = ("highway", "building", "natural", "waterway", "landuse", "leisure", "barrier", "railway")
NODES = ('"natural"="tree"', '"highway"', '"shop"', '"amenity"')
LIDAR = {
    "dtm": ("terrain-model-dtm", "13787b9a-26a4-4775-8523-806d13af58fc__Lidar_Composite_Elevation_DTM_1m"),
    "dsm_first": ("surface-model-first-return-dsm", "df4e3ec3-315e-48aa-aaaf-b5ae74d7b2bb__Lidar_Composite_Elevation_FZ_DSM_1m"),
    "dsm_last": ("surface-model-last-return-dsm", "9ba4d5ac-d596-445a-9056-dae3ddec0178__Lidar_Composite_Elevation_LZ_DSM_1m"),
}


def download(url, path, data=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=UA), timeout=300) as res:
        path.write_bytes(res.read())
    print(path.name, path.stat().st_size)


query = "[out:json][timeout:100];(" + "".join(f'way["{k}"]{BBOX};' for k in WAYS) + "".join(f"node[{k}]{BBOX};" for k in NODES)
query += f'relation["building"]{BBOX};);out body geom;'
download("https://overpass-api.de/api/interpreter", DATA / "osm" / "raw.json", urllib.parse.urlencode({"data": query}).encode())
for name, (service, coverage) in LIDAR.items():
    whole = DATA / "lidar" / f"{name}.tif"
    if whole.exists():
        continue
    # The server turns down areas much bigger than this.
    squares = [(x, min(x + SQUARE, GRID[1]), y, min(y + SQUARE, GRID[3])) for x in range(GRID[0], GRID[1], SQUARE) for y in range(GRID[2], GRID[3], SQUARE)]
    pieces = []
    for x0, x1, y0, y1 in squares:
        params = [("service", "WCS"), ("version", "2.0.1"), ("request", "GetCoverage"), ("CoverageId", coverage), ("format", "image/tiff"),
                  ("subset", f"E({x0},{x1})"), ("subset", f"N({y0},{y1})")]
        pieces.append(DATA / "lidar" / "pieces" / f"{name}_{x0}_{y0}.tif")
        download(f"https://environment.data.gov.uk/spatialdata/lidar-composite-digital-{service}-1m/wcs?" + urllib.parse.urlencode(params), pieces[-1])
    merge(pieces, dst_path=whole)
    for piece in pieces:
        piece.unlink()
