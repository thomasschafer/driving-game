"""Turn raw OpenStreetMap and Environment Agency LIDAR data into data/world.json and data/terrain.npz.

Coordinates are metres east (x) and north (y) of ORIGIN on the British National Grid; heights are metres above sea level.
"""
import json
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask
from scipy import ndimage
from shapely.geometry import LineString, Polygon, mapping
from shapely.ops import unary_union

DATA = Path(__file__).resolve().parent.parent / "data"
ORIGIN = (497050.0, 143850.0)
TREE_MIN_HEIGHT = 3.5
KEEP_TAGS = ("name", "shop", "amenity", "office", "building", "building:levels", "addr:housenumber", "addr:street",
             "roof:shape", "historic", "tourism", "brand", "disused:shop")

to_grid = Transformer.from_crs(4326, 27700, always_xy=True).transform


def local(points):
    return [tuple(round(c - o, 3) for c, o in zip(to_grid(p["lon"], p["lat"]), ORIGIN)) for p in points]


class Raster:
    def __init__(self, name):
        with rasterio.open(DATA / "lidar" / f"{name}.tif") as src:
            self.a, self.transform = src.read(1).astype("f4"), src.transform
        if not np.isfinite(self.a).all() or self.a.min() < -10:
            raise ValueError(f"{name} has gaps in it")
        self.x0, self.y1 = self.transform.c - ORIGIN[0], self.transform.f - ORIGIN[1]

    def at(self, x, y):
        """Bilinear sample; cell values sit at cell centres."""
        return ndimage.map_coordinates(self.a, [np.atleast_1d(self.y1 - np.asarray(y) - 0.5),
                                                np.atleast_1d(np.asarray(x) - self.x0 - 0.5)], order=1, mode="nearest")

    def inside(self, poly):
        shifted = rasterio.Affine(1, 0, self.x0, 0, -1, self.y1)
        return ~geometry_mask([mapping(poly)], self.a.shape, shifted, all_touched=False)

    def covers(self, poly):
        x0, y0, x1, y1 = poly.bounds
        return x0 > self.x0 and x1 < self.x0 + self.a.shape[1] and y1 < self.y1 and y0 > self.y1 - self.a.shape[0]

    def around(self, poly, margin=3):
        """The part of the raster round a shape, as looking for one building in all of it is slow."""
        x0, y0, x1, y1 = poly.bounds
        left, right = max(int(x0 - self.x0) - margin, 0), int(np.ceil(x1 - self.x0)) + margin
        top, bottom = max(int(self.y1 - y1) - margin, 0), int(np.ceil(self.y1 - y0)) + margin
        part = object.__new__(Raster)
        part.a, part.x0, part.y1 = self.a[top:bottom, left:right], self.x0 + left, self.y1 - top
        return part


def building(el, poly, dtm, dsm):
    """Eaves come from a ring just inside the walls, the ridge from the highest interior cells."""
    dtm, dsm = dtm.around(poly), dsm.around(poly)
    core = dsm.a[dsm.inside(poly.buffer(-0.6))]
    if core.size < 6:
        return None
    ring = poly.buffer(-0.7).difference(poly.buffer(-1.9))
    edge = dsm.a[dsm.inside(ring)] if not ring.is_empty else core
    edge = edge if edge.size >= 4 else core
    xs, ys = np.array(poly.exterior.coords).T
    ground = dtm.at(xs, ys)
    mask = dsm.inside(poly.buffer(-1.0))
    gy, gx = np.gradient(dsm.a)
    gx, gy = gx[mask], -gy[mask]
    steep = np.hypot(gx, gy)
    pitched = (steep > 0.35) & (steep < 2.2)
    # Opposite roof slopes share an axis, so average the doubled angle; the ridge runs perpendicular to the slope.
    axis = np.angle(np.sum(steep[pitched] * np.exp(2j * np.arctan2(gy[pitched], gx[pitched])))) / 2 if pitched.any() else 0.0
    return dict(id=el["id"], poly=[list(map(lambda c: round(c, 3), p)) for p in poly.exterior.coords[:-1]],
                ground=round(float(ground.min()), 2), eaves=round(float(np.percentile(edge, 35)), 2),
                ridge=round(float(np.percentile(core, 96)), 2), ridge_angle=round(float(axis + np.pi / 2), 3),
                pitched=round(float(pitched.mean()) if pitched.size else 0.0, 2),
                tags={k: v for k, v in el.get("tags", {}).items() if k in KEEP_TAGS})


def trees(dtm, dsm, footprints):
    h = dsm.a - dtm.a
    h[dsm.inside(unary_union([p.buffer(1.0) for p in footprints]))] = 0
    smooth = ndimage.gaussian_filter(h, 1.2)
    peak = (smooth == ndimage.maximum_filter(smooth, size=5)) & (smooth > TREE_MIN_HEIGHT * 0.6)
    found = []
    for r, c in zip(*np.nonzero(peak)):
        window = h[max(r - 2, 0):r + 3, max(c - 2, 0):c + 3]
        height = float(window.max())
        if height < TREE_MIN_HEIGHT or height > 40:
            continue
        radius = 1.0
        while radius < 9:
            ring = [smooth[min(max(int(r + radius * np.sin(t)), 0), h.shape[0] - 1),
                           min(max(int(c + radius * np.cos(t)), 0), h.shape[1] - 1)] for t in np.linspace(0, 6.28, 12)]
            if np.median(ring) < 0.45 * height:
                break
            radius += 0.5
        found.append([round(float(dsm.x0 + c + 0.5), 1), round(float(dsm.y1 - r - 0.5), 1), round(height, 1), radius])
    return found


def main():
    elements = json.loads((DATA / "osm" / "raw.json").read_text())["elements"]
    elements += json.loads((DATA / "osm" / "places.json").read_text())["elements"]
    dtm, first, last = Raster("dtm"), Raster("dsm_first"), Raster("dsm_last")
    roads, buildings, areas, lines, points, footprints, outside = [], [], [], [], [], [], 0
    for el in elements:
        tags = el.get("tags", {})
        if el["type"] == "node":
            points.append(dict(p=local([el])[0], tags=tags))
            continue
        if el["type"] != "way" or "geometry" not in el:
            continue
        pts = local(el["geometry"])
        if "building" in tags and len(pts) >= 4:
            poly = Polygon(pts).buffer(0)
            if poly.geom_type != "Polygon" or poly.area < 4:
                continue
            if not dtm.covers(poly):
                outside += 1
                continue
            footprints.append(poly)
            b = building(el, poly, dtm, last)
            if b:
                buildings.append(b)
        elif "highway" in tags:
            roads.append(dict(id=el["id"], pts=pts, z=[round(float(z), 2) for z in dtm.at(*np.array(pts).T)],
                              length=round(LineString(pts).length, 1),
                              tags={k: v for k, v in tags.items() if k in ("highway", "name", "oneway", "lanes", "surface", "sidewalk", "bridge", "service", "footway", "layer", "junction", "maxspeed", "ref", "cycleway:both", "lane_markings", "access", "width", "sidewalk:left", "sidewalk:right", "sidewalk:both")}))
        elif pts[0] == pts[-1] and len(pts) >= 4:
            areas.append(dict(id=el["id"], pts=pts[:-1], tags=tags))
        else:
            lines.append(dict(id=el["id"], pts=pts, tags=tags))
    world = dict(origin=ORIGIN, roads=roads, buildings=buildings, areas=areas, lines=lines, points=points,
                 trees=trees(dtm, first, footprints))
    (DATA / "world.json").write_text(json.dumps(world, separators=(",", ":")))
    np.savez_compressed(DATA / "terrain.npz", z=(dtm.a * 100).round().astype("i4"), x0=dtm.x0, y1=dtm.y1)
    print({k: len(v) for k, v in world.items()}, "left out", outside, "buildings beyond the edge of the LIDAR")
    near = [b for b in buildings if abs(b["poly"][0][0]) < 280 and -110 < b["poly"][0][1] < 60]
    for name, pick in (("eaves", lambda b: b["eaves"] - b["ground"]), ("ridge", lambda b: b["ridge"] - b["ground"])):
        print("town centre", len(near), name, np.percentile([pick(b) for b in near], [10, 25, 50, 75, 90]).round(1))


if __name__ == "__main__":
    main()
