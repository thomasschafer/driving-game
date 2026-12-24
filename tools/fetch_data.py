"""Download the raw OpenStreetMap and Environment Agency LIDAR data that extract_world.py reads."""
import urllib.parse, urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
UA = {"User-Agent": "driving-game-dev/0.1"}
BBOX = "(51.181,-0.622,51.200,-0.598)"
GRID = (496400, 498100, 143300, 145500)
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
    params = [("service", "WCS"), ("version", "2.0.1"), ("request", "GetCoverage"), ("CoverageId", coverage), ("format", "image/tiff"),
              ("subset", "E({},{})".format(*GRID[:2])), ("subset", "N({},{})".format(*GRID[2:]))]
    download(f"https://environment.data.gov.uk/spatialdata/lidar-composite-digital-{service}-1m/wcs?" + urllib.parse.urlencode(params),
             DATA / "lidar" / f"{name}.tif")
