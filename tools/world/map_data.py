"""What the map shows: public/assets/map.json, straight from OpenStreetMap. Run it after build_street.py."""
import json
import sys
from pathlib import Path

import shapely
from shapely.geometry import LineString, Point, Polygon

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "world")]
from ground import WIDTHS

KINDS = {"primary": "main", "secondary": "main", "tertiary": "main", "unclassified": "street", "residential": "street", "living_street": "street", "service": "lane"}
GREEN = {"leisure": ("park", "garden", "pitch", "recreation_ground", "golf_course", "nature_reserve", "common"), "landuse": ("grass", "recreation_ground", "village_green", "cemetery", "meadow", "forest", "farmland"),
         "natural": ("wood", "scrub", "grassland", "heath")}


def rounded(points):
    return [[round(float(x), 1), round(float(y), 1)] for x, y in points]


def rings(shape):
    return [rounded(g.exterior.coords) for g in getattr(shape, "geoms", [shape]) if g.geom_type == "Polygon" and g.area > 60]


def lines(shape):
    return [rounded(g.simplify(.4).coords) for g in getattr(shape, "geoms", [shape]) if g.geom_type == "LineString" and g.length > 4]


def places(world, area):
    """Buildings and spots worth finding, one for each name."""
    found = {}
    def add(tags, at):
        name, amenity = tags.get("name"), tags.get("amenity")
        kind = {"pub": "pub", "school": "school", "place_of_worship": "church"}.get(amenity) or ("station" if tags.get("railway") == "station" or tags.get("building") == "train_station" else None) \
            or ("church" if tags.get("building") in ("church", "chapel") else None) or ("landmark" if tags.get("historic") or tags.get("tourism") in ("museum", "attraction") else None)
        if name and kind and area.contains(at):
            found.setdefault((name, kind), dict(name=name, kind=kind, x=round(at.x, 1), y=round(at.y, 1)))
    for b in world["buildings"]:
        add(b["tags"], Polygon(b["poly"]).representative_point())
    for a in world["areas"]:
        add(a["tags"], Polygon(a["pts"]).buffer(0).representative_point())
    for p in world["points"]:
        add(p["tags"], Point(p["p"]))
    return list(found.values())


def build(world, area):
    """The map of an area. Every road in it can be driven."""
    out = dict(roads=[], rail=[], water=[], green=[], places=places(world, area))
    for r in world["roads"]:
        tags = r["tags"]
        if tags["highway"] not in WIDTHS or tags["highway"] not in KINDS:
            continue
        for line in lines(LineString(r["pts"]).intersection(area)):
            road = dict(kind=KINDS[tags["highway"]], line=line)
            if tags.get("name"):
                road["name"] = tags["name"]
            if tags.get("oneway") == "yes":
                road["oneway"] = True
            out["roads"].append(road)
    for l in world["lines"]:
        if l["tags"].get("railway") == "rail":
            out["rail"] += lines(LineString(l["pts"]).intersection(area))
        elif l["tags"].get("waterway") in ("river", "canal"):
            out["water"] += rings(LineString(l["pts"]).intersection(area).buffer(5))
    for a in world["areas"]:
        shape, tags = Polygon(a["pts"]).buffer(0).intersection(area), a["tags"]
        if tags.get("natural") == "water":
            out["water"] += rings(shape.simplify(1))
        elif any(tags.get(key) in values for key, values in GREEN.items()):
            out["green"] += rings(shape.simplify(1.5))
    return out


if __name__ == "__main__":
    from frontage import load
    from routes import everything, lines as driven
    world = load()
    # Roads further out are only roughly built.
    found = build(world, everything(driven(world)).buffer(70))
    (ROOT / "public" / "assets" / "map.json").write_text(json.dumps(found, separators=(",", ":")))
    print({k: len(v) for k, v in found.items()})
