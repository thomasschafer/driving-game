"""Suburban and village houses, shops, flats, pubs and chapels along the outer loop roads."""
from collections import defaultdict
import random

import mapbox_earcut as earcut
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import split

import college
import details
from eras import era_of
from facade import BLACK, CREAM, GOLD, WHITE, Style, _hanging_sign, _draw_sign_quad, front as build_front
from kit import Frame
from streets import seeded
import modern
import signs as sign_atlas
import styles as street_styles

# Linear RGB palettes (Three.js multiplies materials in linear space).
SOFFIT = (.32, .31, .29)
STONE_SILL = (.72, .68, .59)
STONE_LINTEL = (.78, .73, .62)
RED_ARCH = (1.06, .70, .54)
ASHLAR_COL = (.95, .92, .84)
BARGATE_COL = (1.00, .90, .74)
DARK_TIMBER = (.06, .045, .035)
UPVC_WHITE = (.88, .88, .85)
DARK_GREY = (.10, .105, .115)
GARAGE_COLS = ((.86, .85, .82), (.12, .08, .05), (.02, .05, .03), (.18, .19, .20), (.78, .74, .64))

RED_BRICK_TINTS = (
    (1.00, .78, .66),
    (.96, .76, .66),
    (1.04, .82, .70),
    (.92, .74, .64),
)
# Yellow-grey Surrey / London stock brick via brick_old with warm buff-grey linear tints.
STOCK_BRICK_TINTS = (
    (1.04, .95, .76),
    (.98, .90, .74),
    (1.06, .96, .80),
    (.94, .88, .76),
)
MODERN_BRICK_TINTS = (
    (.96, .84, .70),
    (1.02, .88, .72),
    (.90, .76, .64),
    (.88, .82, .72),
)
RENDER_TINTS = (
    (.96, .95, .91),
    (.95, .92, .83),
    (.92, .88, .76),
    (.90, .90, .86),
    (.93, .87, .78),
)
# What the clay tiles' own colour is multiplied by to make them brown, grey-brown, dark grey, dark red, and left as they are.
CONCRETE_TILES = ((.60, .80, .92), (.50, .86, 1.10), (.36, .74, 1.05), (.74, .70, .72), (.92, .86, .82))
DOOR_COLOURS = (
    (.008, .042, .020),  # racing green
    (.014, .026, .075),  # navy
    (.15, .014, .018),   # burgundy
    (.025, .026, .030),  # charcoal
    (.045, .080, .125),  # slate blue
    (.12, .07, .04),     # dark oak
    (.24, .022, .024),   # crimson
    (.18, .26, .20),     # heritage sage
)
TRIMS = (UPVC_WHITE, (.84, .82, .76), (.82, .77, .66), (.16, .18, .16))

VALID_ARCHETYPES = (
    "victorian_terrace",
    "edwardian_semi",
    "interwar_1930s",
    "postwar_infill",
    "council",
    "estate_1970s",
    "estate_modern",
    "villa",
    "cottage",
    "college",
    "grand",
    "modern_townhouse",
    "bungalow",
    "flats",
    "shop",
    "pub",
    "church",
    "supermarket",
    "modern_office",
    "historic_club",
    "commercial",
    "station",
    "garage",
)

# Buildings with known suburban roles from OSM / local geography.
SUBURB_SIGN_LIMIT_M = 46.0

# Where the front doors of the houses built so far are, for the paths that lead to them.
DOORS = []

_CONTEXT = None


def _outward_normal(p, q):
    d = q - p
    w = float(np.linalg.norm(d))
    if w < 1e-6:
        return np.array([0.0, 0.0])
    return np.array([d[1] / w, -d[0] / w])


def _merge_poi_tags(world, all_b, tree):
    """Merge OSM point-of-interest tags into the building polygon that contains each point."""
    merged = {bid: dict(b["tags"]) for bid, _, b, _ in all_b}
    for pt in world["points"]:
        t = pt["tags"]
        if not any(k in t for k in ("name", "shop", "amenity", "office", "brand")):
            continue
        if t.get("highway") or t.get("public_transport") or t.get("railway") or t.get("amenity") in (
            "post_box", "bench", "waste_basket", "recycling", "parking", "bicycle_parking",
            "telephone", "atm", "grit_bin", "vending_machine", "drinking_water", "parcel_locker",
        ):
            continue
        for i in tree.query(Point(pt["p"]), predicate="intersects")[:1]:
            dst = merged[all_b[i][0]]
            for key in ("name", "shop", "amenity", "office", "brand", "cuisine", "trade"):
                if key in t and (key not in dst or dst[key] == "yes"):
                    dst[key] = t[key]
    return merged


def prepare(world, streets, driven, slabs_ids):
    """Work out what every building in the world needs to know about its neighbours and its street. `use` puts it, or part of it, to work."""
    all_routes = shapely.geometry.MultiLineString([s.line for s in streets])
    drivable_roads = [(s.line, s.name, s.kind) for s in streets]
    service_roads = [(LineString(r["pts"]), r["tags"].get("name", ""), "service") for r in world["roads"] if r["tags"]["highway"] == "service"]
    roads = shapely.STRtree([s.line for s in streets])
    all_b = []
    for b in world["buildings"]:
        poly = Polygon(b["poly"])
        if not poly.is_valid or poly.area < 4.0:
            continue
        if not poly.exterior.is_ccw:
            poly = Polygon(poly.exterior.coords[::-1])
        all_b.append((b["id"], poly, b, 0.0))
    _, gaps = roads.query_nearest(np.array([poly for _, poly, _, _ in all_b]), all_matches=False, return_distance=True)
    all_b = [(bid, poly, b, float(gap)) for (bid, poly, b, _), gap in zip(all_b, gaps)]

    by_id = {bid: (poly, b, d_route) for bid, poly, b, d_route in all_b}
    # Touching-building clusters (Union-Find over buildings within 0.35 m of each other).
    tree = shapely.STRtree([poly for _, poly, _, _ in all_b])
    eff_tags = _merge_poi_tags(world, all_b, tree)
    parent = list(range(len(all_b)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    touching = defaultdict(list)
    for i, (bid, poly, _, _) in enumerate(all_b):
        for j in sorted(tree.query(poly, predicate="dwithin", distance=0.35)):
            if j <= i:
                continue
            other_id, other_poly, _, _ = all_b[j]
            if poly.distance(other_poly) < 0.35:
                touching[bid].append(other_id)
                touching[other_id].append(bid)
                # Only cluster buildings of compatible residential/shop scale together.
                if poly.area < 240 and other_poly.area < 240:
                    union(i, j)

    comp_members = defaultdict(list)
    for i, (bid, _, _, _) in enumerate(all_b):
        comp_members[find(i)].append(bid)

    # Map each building to its cluster metadata.
    cluster_of = {}
    for root, mids in comp_members.items():
        dwellings = [m for m in mids if by_id[m][0].area >= 22.0]
        cid = min(mids)
        # Cluster-wide healed relative eaves and ridge (ignoring low-eaves LIDAR dropouts).
        valid_eaves = []
        valid_ridges = []
        for m in dwellings:
            _, mb, _ = by_id[m]
            ev = mb["eaves"] - mb["ground"]
            rg = mb["ridge"] - mb["ground"]
            valid_ridges.append(rg)
            if ev >= 3.6 or rg < 6.0:
                valid_eaves.append(ev)
        med_ridge = float(np.median(valid_ridges)) if valid_ridges else 7.5
        med_eaves = float(np.percentile(valid_eaves, 65)) if valid_eaves else max(4.8, med_ridge - 2.6)
        info = dict(
            id=cid,
            members=sorted(mids),
            dwelling_count=len(dwellings),
            med_eaves=med_eaves,
            med_ridge=med_ridge,
        )
        for m in mids:
            cluster_of[m] = info

    return dict(
        all_routes=all_routes,
        driven=driven,
        slabs_ids=slabs_ids,
        drivable_roads=drivable_roads,
        service_roads=service_roads,
        by_id=by_id,
        eff_tags=eff_tags,
        touching=touching,
        cluster_of=cluster_of,
        tree=tree,
        all_b=all_b,
    )


def cut(ctx, bounds):
    """The part of a context that buildings within some bounds need."""
    area = shapely.box(*bounds)
    wider = area.buffer(60)
    all_b = [b for b in ctx["all_b"] if b[1].intersects(area)]
    ids = {b[0] for b in all_b}
    near = lambda roads: [r for r in roads if r[0].intersects(wider)]
    return dict(
        all_routes=shapely.clip_by_rect(ctx["all_routes"], *area.buffer(120).bounds),
        driven=ctx["driven"],
        slabs_ids=ctx["slabs_ids"] & ids,
        drivable_roads=near(ctx["drivable_roads"]),
        service_roads=near(ctx["service_roads"]),
        by_id={bid: ctx["by_id"][bid] for bid in ids},
        eff_tags={bid: ctx["eff_tags"][bid] for bid in ids},
        touching={bid: ctx["touching"][bid] for bid in ids if bid in ctx["touching"]},
        cluster_of={bid: ctx["cluster_of"][bid] for bid in ids},
        all_b=all_b,
    )


def use(ctx):
    global _CONTEXT
    _CONTEXT = dict(ctx, tree=shapely.STRtree([poly for _, poly, _, _ in ctx["all_b"]]))


def get_context():
    if _CONTEXT is None:
        raise RuntimeError("houses.use() must be called before building houses")
    return _CONTEXT


def _nearest_street(ctx, poly):
    best_line, best_name, best_d = None, "", 1e9
    for line, name, _ in ctx["drivable_roads"]:
        d = float(poly.distance(line))
        if d < best_d:
            best_line, best_name, best_d = line, name, d
    if best_line is None or best_d > 35.0 and ctx["service_roads"]:
        for line, name, _ in ctx["service_roads"]:
            d = float(poly.distance(line))
            if d < best_d:
                best_line, best_name, best_d = line, name, d
    return best_line, best_name, best_d


def _era(ctx, poly, street):
    """When a house was built, away from the drives round the town, whose houses are chosen street by street."""
    if poly.distance(ctx["driven"]) < 40:
        return None
    kind = next((k for _, name, k in ctx["drivable_roads"] if name == street), "residential")
    return era_of(street, kind)


def _dwelling(era, homes, area, eaves, ridge, rng):
    """The kind of house for an era, a size, and how many are joined together."""
    if era == "victorian":
        if homes >= 3 or area < 62:
            return "victorian_terrace"
        return "villa" if homes == 1 and area > 135 else "edwardian_semi"
    if era == "villa":
        return ("villa" if area > 95 else "cottage") if homes == 1 else "edwardian_semi" if homes == 2 else "victorian_terrace"
    if era == "cottage":
        return "villa" if area > 125 and homes == 1 else "cottage"
    if era == "interwar":
        return "interwar_1930s" if homes < 3 else "council"
    if era == "council":
        return "council"
    if era == "modern":
        return "estate_modern"
    return "estate_1970s"


def _classify_archetype(ctx, bid, poly, b, tags, street_name, cluster):
    """Determine the real Godalming/Farncombe building archetype from OSM tags, cluster and street."""
    btype = tags.get("building", "yes")
    amenity = tags.get("amenity", "")
    shop = tags.get("shop", "")
    office = tags.get("office", "")
    name = tags.get("name", "")
    area = poly.area
    ev_h = b["eaves"] - b["ground"]
    rg_h = b["ridge"] - b["ground"]
    n_dwell = cluster["dwelling_count"]

    if btype == "train_station":
        return "station"
    if college.belongs(bid, poly) and area > 60:
        return "college"
    if poly.distance(ctx["driven"]) > 40 and area > 230 and amenity != "place_of_worship" and btype not in ("industrial", "warehouse", "retail", "commercial", "office", "church", "apartments") and not shop and b.get("pitched", 0) > .42 and rg_h - ev_h > 2.2:
        # Big old houses, and schools from before the war.
        return "grand"
    if btype == "garages" or (area < 24.0 and rg_h < 4.0 and not shop and not amenity):
        return "garage"
    if amenity == "place_of_worship" or btype in ("church", "chapel") or "Church" in name or "Chapel" in name:
        return "church"
    if amenity == "pub":
        return "pub"
    if bid == 403701192 or "Conservative Club" in name:
        return "historic_club"
    if amenity == "fire_station" or shop in ("car", "car_repair"):
        return "commercial"
    if (shop in ("supermarket", "doityourself", "trade", "alcohol")
            or bid in (301054186, 154801264, 154801262, 1034603990, 402531509, 1016921167, 150975674, 1016921156)
            or (btype in ("retail", "industrial", "warehouse") and area > 260)):
        return "supermarket"
    if btype == "apartments":
        if shop or amenity in ("cafe", "fast_food", "restaurant"):
            return "shop"
        return "flats"
    if amenity in ("social_facility", "library", "community_centre", "childcare") or btype == "office":
        return "modern_office"
    if office and not shop and area > 110:
        return "modern_office"
    if btype in ("commercial", "retail") and area > 220:
        return "modern_office"
    if btype == "shop" or shop or amenity in ("cafe", "fast_food", "restaurant", "pharmacy", "post_office", "veterinary", "bar", "dentist"):
        return "shop"
    if area > 250 and btype == "yes":
        return "modern_office"
    if (ev_h >= 7.8 and (rg_h - ev_h) < 1.8 and area < 120) or (
            cluster["dwelling_count"] >= 3 and cluster["med_eaves"] >= 8.2 and (cluster["med_ridge"] - cluster["med_eaves"]) < 1.8 and area < 130):
        return "modern_townhouse"
    if btype == "bungalow" or (ev_h < 3.3 and rg_h < 5.9 and area > 50 and n_dwell <= 2):
        return "bungalow"

    # Residential archetypes: pick consistently for the entire cluster (terrace or semi pair).
    crng = random.Random(cluster["id"] * 31 + 7)
    st = street_name or ""

    era = _era(ctx, poly, st)
    if era is not None:
        return _dwelling(era, n_dwell, area, ev_h, rg_h, crng)

    if n_dwell >= 3:
        # Llanaway Close / Little Thatch are late-20th-century townhouses; Farncombe/Nightingale/Flambard rows are Victorian terraces.
        if st in ("Llanaway Close", "Little Thatch", "Mayen Place"):
            return "postwar_infill"
        return "victorian_terrace"

    if n_dwell == 2:
        if st in ("Meadrow", "Hallam Road", "Llanaway Road"):
            return "interwar_1930s" if crng.random() < .78 else "edwardian_semi"
        if st in ("Wolseley Road", "Upper Manor Road", "Tottenham Road", "Hare Lane", "Saint John's Street",
                  "Farncombe Street", "North Street", "Station Road", "Grays Road", "Pound Lane",
                  "Lower South Street", "Croft Road", "Upper Queen Street", "Wharf Street"):
            return "edwardian_semi" if crng.random() < .62 else ("victorian_terrace" if area < 62 else "interwar_1930s")
        if st in ("Filmer Grove", "Mayen Place", "Deanery Road", "Llanaway Close"):
            return "postwar_infill" if crng.random() < .60 else "interwar_1930s"
        if st == "Nightingale Road":
            return "edwardian_semi" if area < 95 else ("interwar_1930s" if crng.random() < .6 else "postwar_infill")
        return crng.choices(("edwardian_semi", "interwar_1930s", "victorian_terrace"), (.45, .35, .20))[0]

    # Detached houses.
    if st in ("Filmer Grove", "Mayen Place", "Deanery Road", "Llanaway Close", "Little Thatch"):
        return "postwar_infill"
    if st in ("Meadrow", "Hallam Road", "Llanaway Road"):
        return "interwar_1930s" if crng.random() < .55 else "postwar_infill"
    if st in ("Nightingale Road", "Chalk Road", "Shadyhanger", "Bridge Road"):
        if area > 125:
            return crng.choices(("interwar_1930s", "postwar_infill", "edwardian_semi"), (.40, .35, .25))[0]
        return crng.choices(("edwardian_semi", "interwar_1930s", "victorian_terrace"), (.45, .35, .20))[0]
    if st in ("Hare Lane", "Saint John's Street", "Farncombe Street", "North Street", "Station Road",
              "Wolseley Road", "Fern Road", "Pound Lane", "Lower South Street", "Croft Road",
              "Upper Queen Street", "Wharf Street", "Brighton Road"):
        return "victorian_terrace" if area < 72 else "edwardian_semi"
    return crng.choices(("edwardian_semi", "interwar_1930s", "postwar_infill"), (.40, .35, .25))[0]


def sign_names():
    """Collect (key -> (display_text, font_idx, whether it's on one of the named drives)) for road-visible suburban shops, pubs, stations, supermarkets and offices."""
    from landmarks import LANDMARKS
    ctx = get_context()
    out = {}
    for bid, (poly, b, d_route) in ctx["by_id"].items():
        limit = 45.0 if poly.area > 300.0 else 26.0
        if d_route >= limit or bid in ctx["slabs_ids"] or bid in LANDMARKS:
            continue
        tags = ctx["eff_tags"].get(bid, b["tags"])
        name = tags.get("name", "").strip()
        if not name:
            continue
        # Pack signage for buildings that display a fascia or noticeboard.
        if any(k in tags for k in ("shop", "amenity", "office")) or tags.get("building") in ("shop", "train_station", "commercial", "retail", "office") or bid == 403701192:
            label = name.replace("Farncombe railway station", "FARNCOMBE")
            if len(label) > 26:
                label = label.split(" - ")[0].split(" Ltd")[0][:24].strip()
            out[f"suburb:{bid}"] = (label, (bid // 7) % 9, poly.distance(ctx["driven"]) < 30)
    return out


def _classify_edges(ctx, bid, poly, pts):
    """Classify every edge of poly as party, front, return_side, or plain, and find the facing road."""
    n = len(pts)
    touching_polys = [ctx["by_id"][oid][0] for oid in ctx["touching"].get(bid, ()) if oid in ctx["by_id"]]

    party = [False] * n
    edges = []
    for i in range(n):
        p, q = pts[i], pts[(i + 1) % n]
        w = float(np.linalg.norm(q - p))
        mid = (p + q) * 0.5
        out = _outward_normal(p, q)
        edges.append((p, q, w, mid, out))
        if w >= 0.4 and touching_polys:
            seg = LineString([p, q])
            for op in touching_polys:
                if op.distance(Point(mid)) < 0.40 and seg.buffer(0.38).intersection(op).area > min(w * 0.25, 0.8):
                    party[i] = True
                    break

    # Pick which road this building faces: prefer a driven route if close and unblocked, else nearest drivable road.
    route_line = ctx["all_routes"]
    d_route = float(poly.distance(route_line))
    near_line, near_name, d_near = _nearest_street(ctx, poly)

    # Gather nearby blocking buildings to test clear sightlines.
    blockers = [ctx["all_b"][j][1] for j in ctx["tree"].query(poly.buffer(28.0), predicate="intersects") if ctx["all_b"][j][0] != bid]

    def edge_faces(idx, target_line):
        p, q, w, mid, out = edges[idx]
        if party[idx] or w < 1.8 or target_line.is_empty:
            return -1.0, 999.0, False
        foot = np.array(target_line.interpolate(target_line.project(Point(mid))).coords[0])
        vec = foot - mid
        gap = float(np.linalg.norm(vec))
        if gap < 1e-4:
            return 1.0, 0.0, True
        dot = float(out @ (vec / gap))
        if dot < 0.52:
            return dot, gap, False
        sight = LineString([mid + out * 0.12, foot])
        clear = not any(sight.crosses(ob) or ob.contains(sight) for ob in blockers)
        return dot, gap, clear

    # Choose primary road: driven route if clearly faced and within 22 m (and not much farther than a side street).
    best_route = max((edge_faces(i, route_line) for i in range(n)), key=lambda x: (x[2], x[0] - x[1] * 0.02), default=(-1.0, 999.0, False))
    use_route = d_route < 22.0 and best_route[2] and best_route[0] > 0.65 and (near_line is None or d_route <= d_near + 4.5)
    primary_line = route_line if use_route else (near_line if near_line is not None else route_line)

    scored = []
    for i in range(n):
        dot, gap, clear = edge_faces(i, primary_line)
        scored.append((i, dot, gap, clear))

    # Front edges: clearly facing primary road and near the foremost plane of the building.
    front_cands = [s for s in scored if s[1] > 0.65 and edges[s[0]][2] >= 2.1]
    clear_cands = [s for s in front_cands if s[3]]
    pool = clear_cands or front_cands
    front_idxs = []
    if pool:
        min_gap = min(s[2] for s in pool)
        front_idxs = [s[0] for s in pool if s[2] <= min_gap + 3.8]
        # Order primary front first (longest clear edge closest to road).
        front_idxs.sort(key=lambda idx: (edges[idx][2] - scored[idx][2] * 0.15), reverse=True)
    else:
        # Fallback: longest non-party edge facing closest to primary_line.
        non_party = [i for i in range(n) if not party[i] and edges[i][2] >= 2.0]
        if non_party:
            front_idxs = [max(non_party, key=lambda i: scored[i][1] * 2.0 + edges[i][2] * 0.15 - scored[i][2] * 0.05)]

    # Corner/return edges: non-party side edge that faces the driven route cleanly (visible flank).
    return_idxs = []
    for i in range(n):
        if party[i] or i in front_idxs or edges[i][2] < 3.0:
            continue
        dot_r, gap_r, clear_r = edge_faces(i, route_line)
        if clear_r and dot_r > 0.35 and gap_r < 34.0:
            return_idxs.append(i)

    # Identify party wall left/right relative to primary front edge for semi-detached symmetry.
    party_left = False
    party_right = False
    if front_idxs:
        fi = front_idxs[0]
        # In CCW order, edge (fi - 1) meets p (u=0, left); edge (fi + 1) meets q (u=w, right).
        party_left = party[(fi - 1) % n]
        party_right = party[(fi + 1) % n]

    return dict(
        edges=edges,
        party=party,
        front_idxs=front_idxs,
        return_idxs=return_idxs,
        party_left=party_left,
        party_right=party_right,
        street_name=near_name,
        d_route=d_route,
    )


def _add_roof_face(batch, mat, verts, uv, tint):
    """Add a 3- or 4-vertex roof face guaranteed to face upwards (+z)."""
    v = np.asarray(verts, float)
    n = np.cross(v[1] - v[0], v[-1] - v[0])
    size = np.linalg.norm(n)
    if size < 1e-10:
        return
    if n[2] < 0:
        v, n = v[::-1], -n
        uv = uv[::-1]
    n = n / size
    idx = [[0, 1, 2]] if len(v) == 3 else [[0, 1, 2], [0, 2, 3]]
    batch.add(mat, v, [n] * len(v), uv, idx, tint)


def _try_hipped_roof(poly, axis, across, eaves, rise, overhang, hip_w=True, hip_e=True):
    """Build full-hipped or half-hipped (for 1930s semis) roof on a near-rectangular 4-corner footprint."""
    pts = np.array(poly.exterior.coords)[:-1]
    if len(pts) != 4 or (not hip_w and not hip_e):
        return None
    mrr = poly.minimum_rotated_rectangle
    if mrr.area <= 1e-3 or poly.area / mrr.area < 0.85:
        return None
    along = pts @ axis
    lat = pts @ across
    length = float(along.max() - along.min())
    width = float(lat.max() - lat.min())
    if width < 3.6 or length < 3.6 or rise < 0.55:
        return None
    am, lm = (along.min() + along.max()) * 0.5, (lat.min() + lat.max()) * 0.5
    quads = {}
    for p, a, l in zip(pts, along, lat):
        quads[(1 if a >= am else 0, 1 if l >= lm else 0)] = p
    if len(quads) != 4:
        return None
    sw, se, ne, nw = quads[(0, 0)], quads[(1, 0)], quads[(1, 1)], quads[(0, 1)]
    half = width * 0.5
    hip_d = min(half * 0.88, length * (0.34 if (hip_w and hip_e) else 0.48))
    centre = am * axis + lm * across
    r_w = centre - axis * (length * 0.5 - (hip_d if hip_w else 0.0))
    r_e = centre + axis * (length * 0.5 - (hip_d if hip_e else 0.0))
    drop = overhang * rise / max(half, 0.5)
    z_e = eaves - drop
    z_r = eaves + rise
    ov_w = overhang if hip_w else 0.0
    ov_e = overhang if hip_e else 0.0
    sw_o = sw - axis * ov_w - across * overhang
    se_o = se + axis * ov_e - across * overhang
    ne_o = ne + axis * ov_e + across * overhang
    nw_o = nw - axis * ov_w + across * overhang
    slope_s = float(np.hypot(half + overhang, rise + drop))
    slope_e = float(np.hypot(hip_d + overhang, rise + drop))
    faces = [
        ([[*sw_o, z_e], [*se_o, z_e], [*r_e, z_r], [*r_w, z_r]], [(0, 0), (length, 0), (length - (hip_d if hip_e else 0), slope_s), (hip_d if hip_w else 0, slope_s)]),
        ([[*ne_o, z_e], [*nw_o, z_e], [*r_w, z_r], [*r_e, z_r]], [(0, 0), (length, 0), (length - (hip_d if hip_w else 0), slope_s), (hip_d if hip_e else 0, slope_s)]),
    ]
    if hip_e:
        faces.append(([[*se_o, z_e], [*ne_o, z_e], [*r_e, z_r]], [(0, 0), (width, 0), (width * 0.5, slope_e)]))
    if hip_w:
        faces.append(([[*nw_o, z_e], [*sw_o, z_e], [*r_w, z_r]], [(0, 0), (width, 0), (width * 0.5, slope_e)]))
    return faces, (r_w, r_e), hip_w, hip_e, am, lm, length, half


def _chimney_stack(batch, pos_xy, axis, ridge_z, mat, tint, rng, pots=2):
    """Brick chimney stack with corbelled oversailing cap and square terracotta pots."""
    w = max(0.75, 0.42 * pots + 0.20)
    d, h = 0.50, rng.uniform(1.05, 1.55)
    f = Frame(batch, pos_xy - axis * (w * 0.5), axis, ridge_z - 0.70)
    f.box(mat, 0, w, 0, h + 0.70, -d * 0.5, d * 0.5, tint, "flrt")
    back = f.shifted(w, 0, -d * 0.5)
    back.u, back.w = -f.u, -f.w
    back.rect(mat, 0, w, 0, h + 0.70, 0, tint)
    top = h + 0.70
    cap_col = tuple(c * 0.90 for c in tint)
    f.box(mat, -0.07, w + 0.07, top - 0.14, top, -d * 0.5 - 0.07, d * 0.5 + 0.07, cap_col, "flrtb")
    bcap = f.shifted(w + 0.07, 0, -d * 0.5 - 0.07)
    bcap.u, bcap.w = -f.u, -f.w
    bcap.rect(mat, 0, w + 0.14, top - 0.14, top, 0, cap_col)
    pot_h = rng.uniform(0.36, 0.48)
    for i in range(pots):
        pu = w * (i + 0.5) / pots
        f.box("clay", pu - 0.085, pu + 0.085, top, top + pot_h, -0.085, 0.085, (1.02, .78, .66), "flrt")
        bp = f.shifted(pu + 0.085, 0, -0.085)
        bp.u, bp.w = -f.u, -f.w
        bp.rect("clay", 0, 0.17, top, top + pot_h, 0, (1.02, .78, .66))


def _eaves_and_gutter(f, w, eaves_v, rise, half, roof_mat, roof_tint, trim, has_roof_skirt=True):
    """Overhanging eaves with dark soffit, fascia board and black half-round gutter."""
    ov = 0.22
    drop = ov * min(rise / max(half, 0.5), 1.1)
    low = eaves_v - drop
    if has_roof_skirt:
        f.quad(roof_mat, [(0, low, ov), (w, low, ov), (w, eaves_v, 0), (0, eaves_v, 0)], roof_tint, [(0, 0), (w, 0), (w, ov), (0, ov)])
    f.quad("plain", [(0, low - 0.02, ov), (0, eaves_v - 0.02, 0), (w, eaves_v - 0.02, 0), (w, low - 0.02, ov)], SOFFIT)
    f.rect("plain", 0, w, low - 0.12, low + 0.01, ov, trim)
    f.box("metal", 0, w, low - 0.07, low + 0.01, ov, ov + 0.085, BLACK, "ftb")


def _bargeboards(f, u_left, v_left, u_peak, v_peak, u_right, v_right, trim):
    """Raking timber bargeboards along a gable roof slope."""
    for (a0, b0), (a1, b1) in (((u_left, v_left), (u_peak, v_peak)), ((u_peak, v_peak), (u_right, v_right))):
        f.quad("plain", [(a0, b0 - 0.15, 0.12), (a1, b1 - 0.15, 0.12), (a1, b1 + 0.03, 0.12), (a0, b0 + 0.03, 0.12)], trim)
        f.quad("plain", [(a0, b0 + 0.03, 0.12), (a1, b1 + 0.03, 0.12), (a1, b1 + 0.03, 0.0), (a0, b0 + 0.03, 0.0)][::-1], tuple(c * 0.85 for c in trim))


def _window_in_opening(f, u0, u1, v0, v1, kind, trim, sill_col, lintel_kind, wall_mat, rng, recessed=True):
    """Window frame, glass, sill and lintel inside a wall opening (or surface-mounted on simple sides)."""
    w, h = u1 - u0, v1 - v0
    if w < 0.35 or h < 0.45:
        return
    depth = 0.11 if recessed else -0.02
    back = -depth
    room_id = rng.random()

    if recessed:
        # Shadowed masonry/painted reveals.
        rev_col = tuple(c * 0.86 for c in trim)
        for side, u in ((1, u0), (-1, u1)):
            g = f.shifted(u, 0, 0).turned(side)
            g.rect("plain", *((0, depth) if side > 0 else (-depth, 0)), v0, v1, 0, rev_col)
        f.quad("plain", [(u0, v1, -depth), (u0, v1, 0), (u1, v1, 0), (u1, v1, -depth)][::-1], rev_col)
    else:
        # Lightweight surface reveal for side/back or distant windows.
        f.box("plain", u0 - 0.04, u0 + 0.04, v0, v1, 0, 0.055, trim, "flr")
        f.box("plain", u1 - 0.04, u1 + 0.04, v0, v1, 0, 0.055, trim, "flr")

    # Projecting stone or painted sill.
    f.box("plain", u0 - 0.06, u1 + 0.06, v0 - 0.085, v0 + 0.005, min(back, 0.0), 0.085, sill_col, "flrtb")

    # Glass pane + outer frame bars (with occasional open upper sash window!).
    room_id = details.glass_alpha(rng, "residential")
    open_sash = (recessed and kind in ("sash", "sash_plain") and v0 > 2.4 and h > 0.95 and rng.random() < 0.15)
    open_h = rng.uniform(0.22, 0.34) if open_sash else 0.0
    fw = 0.048
    if open_sash:
        f.rect("inside", u0 + fw, u1 - fw, v0 + fw, v0 + fw + open_h, back - 0.035, (.012, .013, .016))
        f.rect("glass", u0 + 0.03, u1 - 0.03, v0 + fw + open_h, v1 - 0.03, back - 0.008, (rng.uniform(0.92, 1.08),) * 3,
               [(0, 0), (1, 0), (1, 1), (0, 1)], room_id)
        f.box("plain", u0 + fw, u1 - fw, v0 + fw + open_h - 0.01, v0 + fw + open_h + 0.036, back - 0.008, back + 0.034, trim, "ftb")
    else:
        edge = 0.03 if f.batch.fine else fw
        f.rect("glass", u0 + edge, u1 - edge, v0 + edge, v1 - edge, back - 0.008 if f.batch.fine else back + 0.004, (rng.uniform(0.92, 1.08),) * 3,
               [(0, 0), (1, 0), (1, 1), (0, 1)], room_id)
    if recessed and not f.batch.fine:
        # The frame is one sheet with the glass laid on it.
        f.rect("plain", u0, u1, v0, v1, back - 0.012, trim)
    elif recessed:
        f.rect("plain", u0, u0 + fw, v0, v1, back + 0.028, trim)
        f.rect("plain", u1 - fw, u1, v0, v1, back + 0.028, trim)
        f.rect("plain", u0, u1, v0, v0 + fw * 1.15, back + 0.028, trim)
        f.rect("plain", u0, u1, v1 - fw, v1, back + 0.028, trim)
    else:
        f.rect("plain", u0, u1, v1 - fw, v1, 0.045, trim)

    bar_w = back + 0.034
    if kind == "sash":
        # Victorian 2-over-2 or 1-over-1 sliding sash.
        mid = v0 + h * 0.50 + (open_h * 0.55 if open_sash else 0.0)
        f.box("plain", u0 + fw, u1 - fw, mid - 0.022, mid + 0.022, back, bar_w + 0.015, trim, "ftb")
        if w > 0.78:
            cu = (u0 + u1) * 0.5
            f.rect("plain", cu - 0.015, cu + 0.015, v0 + fw + open_h, v1 - fw, bar_w, trim)
    elif kind == "sash_plain":
        # Late Victorian / Edwardian 1-over-1 plate-glass sash.
        mid = v0 + h * 0.50 + (open_h * 0.55 if open_sash else 0.0)
        f.box("plain", u0 + fw, u1 - fw, mid - 0.022, mid + 0.022, back, bar_w + 0.015, trim, "ftb")
    elif kind == "casement_1930s":
        # 1930s casements with high fanlight transom and vertical mullions.
        transom = v1 - min(0.36, h * 0.28)
        f.box("plain", u0 + fw, u1 - fw, transom - 0.02, transom + 0.02, back, bar_w + 0.01, trim, "ftb")
        cols = max(2, round(w / 0.55))
        for i in range(1, cols):
            cu = u0 + w * i / cols
            f.box("plain", cu - 0.02, cu + 0.02, v0 + fw, v1 - fw, back, bar_w + 0.01, trim, "flr")
    elif kind == "wide_casement":
        # Post-war / modern wide picture or uPVC casement.
        cols = max(2, round(w / 0.72))
        for i in range(1, cols):
            cu = u0 + w * i / cols
            f.box("plain", cu - 0.024, cu + 0.024, v0 + fw, v1 - fw, back, bar_w + 0.012, trim, "flr")
        if w > 1.25:
            transom = v1 - min(0.34, h * 0.27)
            f.rect("plain", u0 + fw, u0 + w / cols, transom - 0.018, transom + 0.018, bar_w, trim)
            f.rect("plain", u1 - w / cols, u1 - fw, transom - 0.018, transom + 0.018, bar_w, trim)
    else:
        # Simple 2-pane casement.
        cu = (u0 + u1) * 0.5
        f.rect("plain", cu - 0.018, cu + 0.018, v0 + fw, v1 - fw, bar_w, trim)

    # Window header lintel.
    if lintel_kind == "stone":
        f.box("plain", u0 - 0.08, u1 + 0.08, v1 - 0.005, v1 + 0.19, 0, 0.055, STONE_LINTEL, "flrtb")
    elif lintel_kind == "painted_hood":
        c = (u0 + u1) * 0.5
        f.box("plain", u0 - 0.09, u1 + 0.09, v1 - 0.005, v1 + 0.17, 0, 0.055, trim, "flrtb")
        f.box("plain", c - 0.085, c + 0.085, v1 + 0.04, v1 + 0.24, 0, 0.075, trim, "flrtb")
    elif lintel_kind == "arch_keystone":
        c = (u0 + u1) * 0.5
        arch_mat = "brick_red" if wall_mat in ("brick_old", "stone") else wall_mat
        f.quad(arch_mat, [(u0 - 0.02, v1, 0.008), (u1 + 0.02, v1, 0.008), (u1 + 0.11, v1 + 0.22, 0.008), (u0 - 0.11, v1 + 0.22, 0.008)],
               RED_ARCH, [(0, u0), (0, u1), (0.22, u1 + 0.1), (0.22, u0 - 0.1)])
        f.box("plain", c - 0.075, c + 0.075, v1 - 0.01, v1 + 0.26, 0, 0.055, STONE_LINTEL, "flrtb")
    elif lintel_kind == "soldier":
        arch_mat = "brick_red" if wall_mat == "brick_old" else wall_mat
        f.rect(arch_mat, u0 - 0.04, u1 + 0.04, v1, v1 + 0.20, 0.008, RED_ARCH)


def _canted_bay(f, u0, u1, v_ground, v_top, proj, wall_mat, wall_tint, roof_mat, roof_tint, trim, sill_col,
                win_kind, rng, two_storey=False, spandrel_mat=None, spandrel_tint=None, first_floor_v=3.05, skirt=True):
    """3-facet canted Victorian/Edwardian bay window grounded to v_ground - 0.6, with slate/tile skirt roof."""
    w = u1 - u0
    side_u = min(0.50, w * 0.24)
    a, b = u0 + side_u, u1 - side_u
    facets = [((u0, 0.0), (a, proj)), ((a, proj), (b, proj)), ((b, proj), (u1, 0.0))]
    band_alphas = [details.glass_alpha(rng, "residential"), details.glass_alpha(rng, "residential")]

    # Ground-floor sill & head heights, and optional 1st-floor sill & head heights (realistic British proportions).
    if two_storey:
        gf_w0, gf_w1 = v_ground + 0.72, v_ground + 2.18
        ff_w0 = first_floor_v + 0.70
        ff_w1 = min(v_top - 0.16, ff_w0 + 1.38)
        bands = [
            (v_ground - 0.6, gf_w0, wall_mat, wall_tint),
            (gf_w1, ff_w0, spandrel_mat or wall_mat, spandrel_tint or wall_tint),
        ]
        if v_top - ff_w1 > 0.14:
            bands.append((ff_w1, v_top - 0.08, spandrel_mat or wall_mat, spandrel_tint or wall_tint))
        win_bands = [(gf_w0, gf_w1), (ff_w0, ff_w1)]
    else:
        gf_w0, gf_w1 = v_ground + 0.72, min(v_top - 0.10, v_ground + 2.24)
        bands = [(v_ground - 0.6, gf_w0, wall_mat, wall_tint)]
        if v_top - gf_w1 > 0.12:
            bands.append((gf_w1, v_top - 0.08, wall_mat, wall_tint))
        win_bands = [(gf_w0, gf_w1)]

    for (p0, w0), (p1, w1) in facets:
        seg_w = float(np.hypot(p1 - p0, w1 - w0))
        if seg_w < 0.18:
            continue
        du, dw = (p1 - p0) / seg_w, (w1 - w0) / seg_w
        sub = Frame.__new__(Frame)
        sub.batch, sub.v = f.batch, f.v
        sub.u = du * f.u + dw * f.w
        sub.w = np.cross(sub.u, sub.v)
        sub.o = f.at(p0, 0.0, w0)

        for vb, vt, bmat, bcol in bands:
            if vt > vb + 0.05:
                sub.rect(bmat, 0, seg_w, vb, vt, 0.0, bcol)
        # Crisp trim fascia band at bay cornice.
        sub.rect("plain", 0, seg_w, v_top - 0.09, v_top, 0.02, trim)

        for wi, (wv0, wv1) in enumerate(win_bands):
            if wv1 - wv0 < 0.45:
                continue
            # Stone/painted projecting sill + recessed bay glazing + timber/stone corner mullions.
            sub.box("plain", -0.02, seg_w + 0.02, wv0 - 0.08, wv0 + 0.01, -0.02, 0.075, sill_col, "ftb")
            sub.rect("glass", 0.05, seg_w - 0.05, wv0 + 0.04, wv1 - 0.04, -0.02,
                     (rng.uniform(0.92, 1.08),) * 3, [(0, 0), (1, 0), (1, 1), (0, 1)], band_alphas[wi])
            sub.box("plain", 0, 0.065, wv0, wv1, -0.02, 0.04, trim, "flr")
            sub.box("plain", seg_w - 0.065, seg_w, wv0, wv1, -0.02, 0.04, trim, "flr")
            sub.rect("plain", 0, seg_w, wv1 - 0.055, wv1, 0.035, trim)
            if win_kind in ("sash", "sash_plain"):
                mid = (wv0 + wv1) * 0.5
                sub.box("plain", 0.05, seg_w - 0.05, mid - 0.02, mid + 0.02, -0.02, 0.03, trim, "ftb")
                if seg_w > 0.95 and win_kind == "sash":
                    sub.rect("plain", seg_w * 0.5 - 0.014, seg_w * 0.5 + 0.014, wv0 + 0.04, wv1 - 0.04, 0.025, trim)
            else:
                transom = wv1 - min(0.34, (wv1 - wv0) * 0.28)
                sub.box("plain", 0.05, seg_w - 0.05, transom - 0.018, transom + 0.018, -0.02, 0.028, trim, "ftb")
                if seg_w > 0.85:
                    sub.box("plain", seg_w * 0.5 - 0.018, seg_w * 0.5 + 0.018, wv0 + 0.04, wv1 - 0.04, -0.02, 0.026, trim, "flr")

    if skirt:
        # Pitched slate or clay-tile hipped skirt roof over the bay with lead flashing at the wall.
        ov = 0.08
        roof_rise = min(0.55, proj * 0.72)
        top_v = v_top + roof_rise
        a_o, b_o, p_o = a - 0.04, b + 0.04, proj + ov
        # Front roof slope + left & right canted hips.
        f.quad(roof_mat, [(a_o, v_top - 0.03, p_o), (b_o, v_top - 0.03, p_o), (b, top_v, 0.0), (a, top_v, 0.0)],
               roof_tint, [(0, 0), (b - a, 0), (b - a, np.hypot(p_o, roof_rise)), (0, np.hypot(p_o, roof_rise))])
        f.quad(roof_mat, [(u0 - ov, v_top - 0.03, 0.0), (a_o, v_top - 0.03, p_o), (a, top_v, 0.0), (u0, top_v, 0.0)],
               roof_tint, [(0, 0), (side_u, 0), (side_u, roof_rise), (0, roof_rise)])
        f.quad(roof_mat, [(b_o, v_top - 0.03, p_o), (u1 + ov, v_top - 0.03, 0.0), (u1, top_v, 0.0), (b, top_v, 0.0)],
               roof_tint, [(0, 0), (side_u, 0), (side_u, roof_rise), (0, roof_rise)])
        # Lead wall flashing & slim gutter lip along bay front.
        f.rect("lead", u0, u1, top_v - 0.02, top_v + 0.07, 0.015, (.34, .36, .38))
        f.box("metal", a_o, b_o, v_top - 0.07, v_top - 0.01, p_o, p_o + 0.06, BLACK, "ftb")


def _curved_bay(f, u0, u1, v_ground, v_top, proj, wall_mat, wall_tint, spandrel_mat, spandrel_tint,
                roof_mat, roof_tint, trim, rng, two_storey=True, first_floor_v=3.0):
    """1930s 5-facet curved bow bay window with rendered or tile-hung spandrel panel and lead/tile cap."""
    cx = (u0 + u1) * 0.5
    rx = (u1 - u0) * 0.5
    # 5 segments along a gentle half-ellipse from left (pi) to right (0).
    angles = np.linspace(np.pi, 0.0, 6)
    ring = [(cx + rx * np.cos(t), proj * np.sin(t)) for t in angles]
    band_alphas = [details.glass_alpha(rng, "residential"), details.glass_alpha(rng, "residential")]

    if two_storey:
        gf_w0, gf_w1 = v_ground + 0.72, v_ground + 2.16
        ff_w0 = first_floor_v + 0.70
        ff_w1 = min(v_top - 0.14, ff_w0 + 1.36)
        bands = [
            (v_ground - 0.6, gf_w0, wall_mat, wall_tint),
            (gf_w1, ff_w0, spandrel_mat, spandrel_tint),
        ]
        if v_top - ff_w1 > 0.12:
            bands.append((ff_w1, v_top - 0.08, spandrel_mat, spandrel_tint))
        win_bands = [(gf_w0, gf_w1), (ff_w0, ff_w1)]
    else:
        gf_w0, gf_w1 = v_ground + 0.72, min(v_top - 0.10, v_ground + 2.20)
        bands = [(v_ground - 0.6, gf_w0, wall_mat, wall_tint)]
        if v_top - gf_w1 > 0.12:
            bands.append((gf_w1, v_top - 0.08, wall_mat, wall_tint))
        win_bands = [(gf_w0, gf_w1)]

    for (p0, w0), (p1, w1) in zip(ring[:-1], ring[1:]):
        seg_w = float(np.hypot(p1 - p0, w1 - w0))
        if seg_w < 0.14:
            continue
        du, dw = (p1 - p0) / seg_w, (w1 - w0) / seg_w
        sub = Frame.__new__(Frame)
        sub.batch, sub.v = f.batch, f.v
        sub.u = du * f.u + dw * f.w
        sub.w = np.cross(sub.u, sub.v)
        sub.o = f.at(p0, 0.0, w0)

        for vb, vt, bmat, bcol in bands:
            if vt > vb + 0.05:
                sub.rect(bmat, 0, seg_w, vb, vt, 0.0, bcol)
        sub.rect("plain", 0, seg_w, v_top - 0.09, v_top, 0.02, trim)
        for wi, (wv0, wv1) in enumerate(win_bands):
            if wv1 - wv0 < 0.45:
                continue
            sub.box("plain", -0.01, seg_w + 0.01, wv0 - 0.07, wv0 + 0.01, -0.01, 0.065, trim, "ftb")
            sub.rect("glass", 0.035, seg_w - 0.035, wv0 + 0.035, wv1 - 0.035, -0.018,
                     (rng.uniform(0.92, 1.08),) * 3, [(0, 0), (1, 0), (1, 1), (0, 1)], band_alphas[wi])
            sub.box("plain", 0, 0.048, wv0, wv1, -0.018, 0.032, trim, "flr")
            sub.box("plain", seg_w - 0.048, seg_w, wv0, wv1, -0.018, 0.032, trim, "flr")
            transom = wv1 - min(0.32, (wv1 - wv0) * 0.27)
            sub.rect("plain", 0.04, seg_w - 0.04, transom - 0.016, transom + 0.016, 0.024, trim)

    # Sloped hipped cap tying the curved bay smoothly back into the eaves/wall.
    top_v = v_top + min(0.38, proj * 0.55)
    for (p0, w0), (p1, w1) in zip(ring[:-1], ring[1:]):
        f.quad(roof_mat, [(p0, v_top - 0.02, w0 * 1.06), (p1, v_top - 0.02, w1 * 1.06), (cx, top_v, 0.0), (cx, top_v, 0.0)],
               roof_tint, [(0, 0), (0.6, 0), (0.3, 0.6), (0.3, 0.6)])


def _front_porch(f, u0, u1, v_ground, kind, wall_mat, wall_tint, trim, door_col, roof_mat, roof_tint, rng, house_num=None, with_light=False):
    """British residential front door with recessed Victorian, timber Edwardian, arched 1930s or modern canopy porch."""
    w = u1 - u0
    cx = (u0 + u1) * 0.5
    dw = min(0.96, w - 0.16)
    du0, du1 = cx - dw * 0.5, cx + dw * 0.5
    v0 = v_ground + 0.12
    v1 = v_ground + 2.16

    # Stone threshold step grounded to v_ground - 0.6.
    step_d = 0.28 if kind in ("victorian", "arched_1930s") else 0.42
    f.box("plain", u0 - 0.08, u1 + 0.08, v_ground - 0.6, v0, -0.50, step_d, STONE_SILL, "flrt")

    if kind in ("victorian", "arched_1930s"):
        depth = 0.48
        # Recessed lobby cheeks & ceiling.
        lobby_col = (.86, .84, .79) if kind == "victorian" else wall_tint
        for side, u in ((1, u0), (-1, u1)):
            g = f.shifted(u, 0, 0).turned(side)
            g.rect("render", *((0, depth) if side > 0 else (-depth, 0)), v0, v1 + 0.16, 0, lobby_col)
        f.quad("plain", [(u0, v1 + 0.16, -depth), (u0, v1 + 0.16, 0), (u1, v1 + 0.16, 0), (u1, v1 + 0.16, -depth)][::-1], (.78, .76, .72))
        # Recessed painted panelled door + glazed fanlight transom.
        d = f.shifted(0, 0, -depth)
        d.rect("plain", u0, u1, v0, v1 + 0.16, 0.01, trim)
        transom = v1 - 0.34
        d.rect("paint", du0 + 0.04, du1 - 0.04, v0 + 0.02, transom, 0.025, door_col)
        # Raised Victorian door panels & brass letterbox/knocker accent.
        pw = (du1 - du0 - 0.24) * 0.5
        if pw > 0.14:
            pcol = tuple(c * 0.80 for c in door_col)
            for px in (du0 + 0.09, cx + 0.03):
                d.box("paint", px, px + pw, v0 + 0.16, v0 + 0.86, 0.025, 0.042, pcol, "flrtb")
                d.box("paint", px, px + pw, v0 + 1.02, transom - 0.14, 0.025, 0.042, pcol, "flrtb")
        d.box("metal", cx - 0.11, cx + 0.11, v0 + 0.90, v0 + 0.96, 0.03, 0.055, (.76, .64, .30), "flrtb")
        d.rect("glass", du0 + 0.04, du1 - 0.04, transom + 0.04, v1 + 0.08, 0.02, (.95, .95, .95))

        if kind == "arched_1930s":
            # Iconic 1930s semi-circular arched porch spandrels & brick arch ring.
            r = w * 0.5
            spring = v1 + 0.16 - min(r, 0.52)
            ry = v1 + 0.16 - spring
            arc = [(cx + r * np.cos(t), spring + ry * np.sin(t)) for t in np.linspace(0, np.pi, 9)]
            f.polygon(wall_mat, [(u0, spring), *arc[::-1], (u1, spring), (u1, v1 + 0.16), (u0, v1 + 0.16)], 0.005, wall_tint)
            for p, q in zip(arc[:-1], arc[1:]):
                f.quad("brick_red", [(p[0], p[1], 0.015), (q[0], q[1], 0.015), (q[0], q[1] + 0.18, 0.015), (p[0], p[1] + 0.18, 0.015)], RED_ARCH)
        else:
            # Victorian stone or rubbed-brick porch lintel + keystone + side quoins/jambs.
            f.box("plain", u0 - 0.08, u1 + 0.08, v1 + 0.14, v1 + 0.34, 0, 0.075, STONE_LINTEL, "flrtb")
            f.box("plain", cx - 0.09, cx + 0.09, v1 + 0.12, v1 + 0.38, 0, 0.095, STONE_LINTEL, "flrtb")
    elif kind == "edwardian":
        # Projecting Edwardian pitched clay-tile timber porch on posts.
        proj = 0.72
        f.rect("plain", u0, u1, v0, v1 + 0.06, 0.01, trim)
        f.rect("paint", du0 + 0.04, du1 - 0.04, v0 + 0.02, v1 - 0.04, 0.025, door_col)
        # Upper glazed door panels + brass letterbox.
        f.rect("glass", du0 + 0.12, du1 - 0.12, v0 + 1.05, v1 - 0.16, 0.032, (.95, .95, .95))
        f.rect("plain", cx - 0.016, cx + 0.016, v0 + 1.05, v1 - 0.16, 0.038, trim)
        details.letterbox(f, cx, v0 + 0.88, brass=True)
        # Timber corner posts standing on low brick piers.
        pu0, pu1 = u0 - 0.14, u1 + 0.14
        for pu in (pu0 + 0.06, pu1 - 0.06):
            f.box("brick_red", pu - 0.09, pu + 0.09, v_ground - 0.6, v0 + 0.55, proj - 0.18, proj, wall_tint, "flrt")
            f.box("plain", pu - 0.055, pu + 0.055, v0 + 0.55, v1 + 0.14, proj - 0.14, proj - 0.02, trim, "flr")
        # Pitched porch gable canopy (outward-upward normals on both slopes).
        eave_v = v1 + 0.14
        peak_v = eave_v + 0.58
        f.polygon("plain", [(pu0 - 0.06, eave_v), (pu1 + 0.06, eave_v), (cx, peak_v)], proj + 0.04, trim)
        f.quad(roof_mat, [(pu0 - 0.10, eave_v - 0.04, proj + 0.10), (cx, peak_v, proj + 0.10), (cx, peak_v, 0.0), (pu0 - 0.10, eave_v - 0.04, 0.0)], roof_tint)
        f.quad(roof_mat, [(cx, peak_v, proj + 0.10), (pu1 + 0.10, eave_v - 0.04, proj + 0.10), (pu1 + 0.10, eave_v - 0.04, 0.0), (cx, peak_v, 0.0)], roof_tint)
    else:
        # Clean modern canopy porch (1960s-90s infill & bungalows).
        proj = 0.58
        f.rect("plain", u0, u1, v0, v1, 0.01, trim)
        f.rect("paint", du0 + 0.04, du1 - 0.04, v0 + 0.02, v1 - 0.04, 0.025, door_col)
        f.rect("glass", du0 + 0.14, du1 - 0.14, v0 + 0.92, v1 - 0.18, 0.032, (.95, .95, .95))
        details.letterbox(f, cx, v0 + 0.78, brass=False)
        # Flat or monopitch canopy hood on neat brackets.
        f.box("plain", u0 - 0.16, u1 + 0.16, v1 + 0.02, v1 + 0.14, 0.0, proj, trim, "flrtb")
        f.quad(roof_mat, [(u0 - 0.16, v1 + 0.14, proj), (u1 + 0.16, v1 + 0.14, proj), (u1 + 0.16, v1 + 0.42, 0.0), (u0 - 0.16, v1 + 0.42, 0.0)], roof_tint)

    # Crisp house-number plaque and occasional exterior wall light beside the entrance.
    if house_num:
        details.house_number(f, u1 + 0.16, v0 + 1.56, house_num, dark=(kind != "modern"))
    if with_light:
        details.wall_light(f, u0 - 0.18, v0 + 1.72, style="modern" if kind == "modern" else "lantern")


def _garage_door(f, u0, u1, v_ground, v_top, door_col, trim):
    """Recessed up-and-over integral garage door with horizontal panel ribbing."""
    depth = 0.14
    f.box("plain", u0 - 0.06, u1 + 0.06, v_top, v_top + 0.14, 0.0, 0.04, STONE_SILL, "flrtb")
    for side, u in ((1, u0), (-1, u1)):
        g = f.shifted(u, 0, 0).turned(side)
        g.rect("plain", *((0, depth) if side > 0 else (-depth, 0)), v_ground, v_top, 0, trim)
    f.rect("paint", u0 + 0.04, u1 - 0.04, v_ground, v_top - 0.04, -depth + 0.02, door_col)
    rib_col = tuple(c * 0.80 for c in door_col)
    for v in np.linspace(v_ground + 0.35, v_top - 0.30, 5):
        f.rect("paint", u0 + 0.06, u1 - 0.06, v - 0.015, v + 0.015, -depth + 0.032, rib_col)
    # Central handle.
    cx = (u0 + u1) * 0.5
    f.box("metal", cx - 0.06, cx + 0.06, v_ground + 0.92, v_ground + 0.97, -depth + 0.02, -depth + 0.07, BLACK, "flrtb")


def _front_cross_gable(f, u0, u1, eaves_v, rise, wall_mat, wall_tint, roof_mat, roof_tint, trim, gable_finish, rng):
    """Edwardian/Victorian projecting front gable over a bay wing, tying cleanly back into the main roof."""
    span = u1 - u0
    mc = (u0 + u1) * 0.5
    peak = eaves_v + rise
    # Gable triangle wall (tile-hung, half-timbered render, or matching masonry).
    if gable_finish == "tile_hung":
        f.polygon("tiles", [(u0, eaves_v), (u1, eaves_v), (mc, peak)], 0.03, (.90, .70, .58))
        f.quad("tiles", [(u0, eaves_v - 0.12, 0.09), (u1, eaves_v - 0.12, 0.09), (u1, eaves_v + 0.02, 0.03), (u0, eaves_v + 0.02, 0.03)], (.84, .64, .54))
    elif gable_finish == "timber":
        f.polygon("render", [(u0, eaves_v), (u1, eaves_v), (mc, peak)], 0.01, (.95, .94, .89))
        f.box("wood", u0, u1, eaves_v - 0.04, eaves_v + 0.10, 0.01, 0.045, DARK_TIMBER, "ftb")
        for frac in (0.25, 0.50, 0.75):
            tu = u0 + span * frac
            top_t = eaves_v + rise * (1.0 - abs(2.0 * frac - 1.0)) - 0.08
            if top_t > eaves_v + 0.20:
                f.box("wood", tu - 0.055, tu + 0.055, eaves_v + 0.10, top_t, 0.01, 0.042, DARK_TIMBER, "flr")
    else:
        f.polygon(wall_mat, [(u0, eaves_v), (u1, eaves_v), (mc, peak)], 0.005, wall_tint)

    # Crisp raking bargeboards and projecting pitched gable roof tying 2.6 m back into the main slope.
    ov = 0.22
    back = -2.6
    _bargeboards(f, u0 - 0.10, eaves_v - 0.06, mc, peak + 0.04, u1 + 0.10, eaves_v - 0.06, trim)
    f.quad(roof_mat, [(u0 - 0.12, eaves_v - 0.08, back), (u0 - 0.12, eaves_v - 0.08, ov), (mc, peak + 0.06, ov), (mc, peak + 0.06, back)], roof_tint)
    f.quad(roof_mat, [(u1 + 0.12, eaves_v - 0.08, ov), (u1 + 0.12, eaves_v - 0.08, back), (mc, peak + 0.06, back), (mc, peak + 0.06, ov)], roof_tint)
    f.box("clay" if roof_mat == "tiles" else "lead", mc - 0.06, mc + 0.06, peak + 0.02, peak + 0.12, back, ov, roof_tint, "flrt")
    # Decorative vertical timber gable finial.
    f.box("plain", mc - 0.035, mc + 0.035, peak - 0.12, peak + 0.42, ov - 0.04, ov + 0.04, trim, "flrt")


def _build_roof_and_shells(batch, poly, pts, info, ground, eaves, ridge, angle, wall_mat, wall_tint,
                           roof_mat, roof_tint, trim, rng, roof_kind="gable", chimney_mode="standard"):
    """Build the main roof (gable, full_hip, half_hip, flat) and return (z_func, axis, across, middle, half, hip_info)."""
    # Align ridge axis parallel to primary front wall for terraces/semis/rectangular houses.
    front_idxs = info["front_idxs"]
    if front_idxs and (len(pts) <= 6 or roof_kind in ("full_hip", "half_hip")):
        fp, fq, fw, _, _ = info["edges"][front_idxs[0]]
        axis = (fq - fp) / max(fw, 1e-6)
    else:
        axis = np.array([np.cos(angle), np.sin(angle)])
    across = np.array([-axis[1], axis[0]])
    offset = pts @ across
    middle = float((offset.min() + offset.max()) * 0.5)
    half = max(float((offset.max() - offset.min()) * 0.5), 0.5)
    rise = min(max(ridge - eaves, 0.0), half * 1.05)

    hip_data = None
    if roof_kind == "full_hip" and rise > 0.55:
        hip_data = _try_hipped_roof(poly, axis, across, eaves, rise, 0.22, hip_w=True, hip_e=True)
    elif roof_kind == "half_hip" and rise > 0.55:
        # Hip only the outer (non-party) end of a semi-detached house so the pair forms one hipped roof!
        hip_w = not info["party_left"]
        hip_e = not info["party_right"]
        if hip_w or hip_e:
            hip_data = _try_hipped_roof(poly, axis, across, eaves, rise, 0.22, hip_w=hip_w, hip_e=hip_e)

    ridge_seg = None
    if roof_kind == "flat" or rise <= 0.40:
        z_fn = lambda p: np.full(len(np.atleast_2d(p)), eaves, float)
        t = earcut.triangulate_float64(pts, np.array([len(pts)], "u4")).reshape(-1, 3)
        v = np.column_stack([pts, z_fn(pts)])
        face = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        t[face[:, 2] < 0] = t[face[:, 2] < 0][:, [0, 2, 1]]
        batch.add("lead", v, [[0, 0, 1]] * len(pts), pts, t, (.42, .43, .44))
    elif hip_data is not None:
        faces, ridge_seg, hip_w, hip_e, am, lm, length, half_h = hip_data
        # On a half-hipped semi, the non-hipped party end has a vertical gable wall up to the ridge!
        if hip_w and hip_e:
            z_fn = lambda p: np.full(len(np.atleast_2d(p)), eaves, float)
        else:
            def z_fn(p):
                pp = np.atleast_2d(p)
                out_z = np.full(len(pp), eaves, float)
                al = pp @ axis
                lt = pp @ across
                # On the party end, roof ridge reaches full eaves + rise at middle.
                for idx_p in range(len(pp)):
                    at_w = al[idx_p] < am
                    if (at_w and not hip_w) or ((not at_w) and not hip_e):
                        out_z[idx_p] = eaves + rise * max(0.0, 1.0 - abs(lt[idx_p] - lm) / max(half_h, 0.5))
                return out_z
        for verts, uv in faces:
            _add_roof_face(batch, roof_mat, verts, uv, roof_tint)
    else:
        z_fn = lambda p: eaves + rise * (1.0 - np.abs(np.atleast_2d(p) @ across - middle) / half)
        c = np.array(poly.centroid.coords[0])
        c = c + across * (middle - c @ across)
        ridge_line = LineString([c - axis * 200.0, c + axis * 200.0])
        halves = split(poly, ridge_line)
        slope = float(np.hypot(1.0, rise / half))
        for g in halves.geoms:
            p = np.array(g.exterior.coords)[:-1]
            side = np.sign(np.array(g.centroid.coords[0]) @ across - middle) or 1.0
            n = np.array([*(across * side * rise / half), 1.0])
            n /= np.linalg.norm(n)
            t = earcut.triangulate_float64(p, np.array([len(p)], "u4")).reshape(-1, 3)
            v = np.column_stack([p, z_fn(p)])
            face = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
            t[face[:, 2] < 0] = t[face[:, 2] < 0][:, [0, 2, 1]]
            batch.add(roof_mat, v, [n] * len(p),
                      np.column_stack([p @ axis, (middle + half * side - p @ across) * side * slope]), t, roof_tint)
        clipped = poly.intersection(ridge_line)
        if clipped.geom_type == "LineString" and clipped.length > 1.0:
            rc = np.array(clipped.coords)
            ridge_seg = (rc[0], rc[-1])

    # Ridge tiles / lead cap and authentic party-wall or gable chimneys.
    if ridge_seg is not None and rise > 0.45:
        r0, r1 = ridge_seg
        r_len = float(np.linalg.norm(r1 - r0))
        if r_len > 0.7:
            rf = Frame(batch, r0, r1 - r0, eaves + rise)
            rf.box("clay" if roof_mat == "tiles" else "lead", 0, r_len, -0.03, 0.085, -0.08, 0.08, roof_tint, "flrtb")
        ch_mat = wall_mat if wall_mat.startswith("brick") else "brick_old"
        ch_tint = wall_tint if wall_mat.startswith("brick") else (.94, .78, .68)
        ch_dir = (r1 - r0) / max(r_len, 1e-6)
        if chimney_mode == "party_right" and r_len > 1.2:
            # Place stack near the party-wall end (shared between neighbours in a terrace/semi).
            pos = r0 * 0.08 + r1 * 0.92 if (r1 - r0) @ axis > 0 else r0 * 0.92 + r1 * 0.08
            _chimney_stack(batch, pos, ch_dir, eaves + rise, ch_mat, ch_tint, rng, pots=4 if r_len > 4.0 else 2)
            if rng.random() < 0.30:
                details.tv_aerial(batch, pos, ch_dir, eaves + rise + 1.25, rng)
        elif chimney_mode == "party_left" and r_len > 1.2:
            pos = r0 * 0.92 + r1 * 0.08 if (r1 - r0) @ axis > 0 else r0 * 0.08 + r1 * 0.92
            _chimney_stack(batch, pos, ch_dir, eaves + rise, ch_mat, ch_tint, rng, pots=4 if r_len > 4.0 else 2)
            if rng.random() < 0.30:
                details.tv_aerial(batch, pos, ch_dir, eaves + rise + 1.25, rng)
        elif chimney_mode == "standard" and r_len > 2.4 and poly.area > 34:
            frac = 0.50 if r_len < 8.5 else 0.22
            pos = r0 * (1.0 - frac) + r1 * frac
            if poly.contains(Point(pos)):
                _chimney_stack(batch, pos, ch_dir, eaves + rise, ch_mat, ch_tint, rng, pots=2)
                if rng.random() < 0.28:
                    details.tv_aerial(batch, pos, ch_dir, eaves + rise + 1.25, rng)
            if r_len >= 8.5:
                pos2 = r0 * 0.22 + r1 * 0.78
                if poly.contains(Point(pos2)):
                    _chimney_stack(batch, pos2, ch_dir, eaves + rise, ch_mat, ch_tint, rng, pots=2)

    return z_fn, axis, across, middle, half, rise, hip_data


def _build_residential(batch, bid, poly, pts, info, cluster, ground, eaves, ridge, angle, archetype):
    """Build a Victorian terrace, Edwardian semi, 1930s semi/detached, 1960s-90s infill or bungalow."""
    crng = random.Random(cluster["id"] * 97 + 13)
    hrng = random.Random(bid * 53 + 19)
    close = info["d_route"] < 24.0

    # Heal low-eaves LIDAR dropouts using cluster median or sensible 2-storey house minimum.
    rel_eaves = eaves - ground
    rel_ridge = ridge - ground
    if archetype == "bungalow":
        rel_eaves = float(np.clip(rel_eaves, 2.65, 3.45))
        rel_ridge = max(rel_ridge, rel_eaves + 1.8)
    else:
        if cluster["dwelling_count"] >= 2 and rel_eaves < cluster["med_eaves"] - 1.1 and abs(rel_ridge - cluster["med_ridge"]) < 2.0:
            rel_eaves = cluster["med_eaves"]
        if rel_ridge >= 6.4 and rel_eaves < 4.7:
            rel_eaves = min(rel_ridge - 2.1, max(5.1, cluster["med_eaves"]))
        elif rel_eaves < 2.65:
            rel_eaves = 2.8
    eaves = ground + rel_eaves
    ridge = max(ground + rel_ridge, eaves + 1.4)
    levels = 1 if (archetype == "bungalow" or rel_eaves < 4.0) else (3 if rel_eaves >= 7.6 else 2)

    # Cluster-shared materials & architectural style (so terrace & semi neighbours match!).
    # Whole estates were built of the same bricks and tiles, whatever the houses do among themselves.
    erng = seeded("estate", info["street_name"], archetype)
    if archetype == "victorian_terrace":
        use_stock = crng.random() < 0.38
        wall_mat = "brick_old" if use_stock else "brick_red"
        wall_tint = crng.choice(STOCK_BRICK_TINTS if use_stock else RED_BRICK_TINTS)
        roof_mat = "slate" if crng.random() < 0.76 else "tiles"
        upper_mat, upper_tint = wall_mat, wall_tint
        lintel_kind = crng.choices(("stone", "painted_hood", "arch_keystone"), (.42, .33, .25))[0]
        bay_kind = "canted"
        two_storey_bay = (levels >= 2 and rel_eaves > 5.8 and crng.random() < 0.40)
        porch_kind = "victorian"
        win_kind = "sash" if hrng.random() < 0.78 else "wide_casement"  # Occasional uPVC replacement
        roof_kind = "gable"
        has_string = True
        front_gable = False
        gable_finish = "brick"
    elif archetype == "edwardian_semi":
        wall_mat = "brick_red" if crng.random() < 0.75 else "brick_old"
        wall_tint = crng.choice(RED_BRICK_TINTS if wall_mat == "brick_red" else STOCK_BRICK_TINTS)
        upper_style = crng.choices(("tile_hung", "render", "brick"), (.44, .34, .22))[0]
        if upper_style == "tile_hung":
            upper_mat, upper_tint = "tiles", crng.choice(((.92, .72, .60), (.72, .62, .56), (.80, .60, .52)))
        elif upper_style == "render":
            upper_mat, upper_tint = "render", crng.choice(RENDER_TINTS[:3])
        else:
            upper_mat, upper_tint = wall_mat, wall_tint
        roof_mat = "tiles" if crng.random() < 0.78 else "slate"
        lintel_kind = "stone" if upper_mat.startswith("brick") else "none"
        bay_kind = "canted"
        two_storey_bay = (levels >= 2 and crng.random() < 0.65)
        porch_kind = "edwardian"
        win_kind = "sash_plain" if hrng.random() < 0.70 else "casement_1930s"
        roof_kind = "gable"
        has_string = upper_mat == wall_mat
        front_gable = (levels >= 2 and crng.random() < 0.80)
        gable_finish = "timber" if (upper_style == "render" and crng.random() < 0.65) else ("tile_hung" if upper_style == "tile_hung" else "brick")
    elif archetype == "interwar_1930s":
        half_render = crng.random() < 0.68
        wall_mat = "brick_red" if (half_render or crng.random() < 0.55) else "render"
        wall_tint = crng.choice(RED_BRICK_TINTS) if wall_mat == "brick_red" else crng.choice(RENDER_TINTS)
        upper_mat = "render" if half_render else wall_mat
        upper_tint = crng.choice(RENDER_TINTS[:3]) if upper_mat == "render" else wall_tint
        roof_mat = "tiles"
        lintel_kind = "none" if upper_mat == "render" else "soldier"
        bay_kind = "curved" if crng.random() < 0.60 else "canted"
        two_storey_bay = (levels >= 2 and crng.random() < 0.78)
        porch_kind = "arched_1930s"
        win_kind = "casement_1930s"
        roof_kind = "half_hip" if cluster["dwelling_count"] == 2 else "full_hip"
        has_string = False
        front_gable = False
        gable_finish = "render"
    elif archetype == "bungalow":
        wall_mat = crng.choices(("render", "brick_red", "brick_old"), (.45, .35, .20))[0]
        wall_tint = crng.choice(RENDER_TINTS) if wall_mat == "render" else crng.choice(MODERN_BRICK_TINTS)
        upper_mat, upper_tint = wall_mat, wall_tint
        roof_mat = "tiles"
        lintel_kind = "none" if wall_mat == "render" else "soldier"
        bay_kind = "canted" if crng.random() < 0.45 else "none"
        two_storey_bay = False
        porch_kind = "modern"
        win_kind = "wide_casement"
        roof_kind = "full_hip" if crng.random() < 0.65 else "gable"
        has_string = False
        front_gable = False
        gable_finish = "brick"
    elif archetype == "council":
        rendered = erng.random() < 0.38
        wall_mat = "render" if rendered else erng.choice(("brick_red", "brick_old", "brick_old"))
        wall_tint = erng.choice(RENDER_TINTS) if rendered else erng.choice(((.78, .62, .54), (.90, .78, .66), (.84, .70, .58)))
        upper_mat, upper_tint = (wall_mat, wall_tint) if rendered or erng.random() < 0.6 else ("render", RENDER_TINTS[0])
        roof_mat = "tiles"
        lintel_kind = "none" if rendered else "soldier"
        bay_kind = "none"
        two_storey_bay = False
        porch_kind = "modern"
        win_kind = "casement_1930s" if hrng.random() < 0.35 else "wide_casement"
        roof_kind = "full_hip" if erng.random() < 0.55 else "gable"
        has_string = False
        front_gable = False
        gable_finish = "brick"
    elif archetype == "estate_1970s":
        wall_mat = erng.choice(("brick_old", "brick_old", "brick_dark", "brick_red"))
        wall_tint = {"brick_old": erng.choice(((.88, .76, .60), (.80, .68, .56), (.96, .84, .66))), "brick_dark": (1.25, 1.05, .90), "brick_red": (.82, .68, .60)}[wall_mat]
        upper_style = erng.choices(("tile_hung", "weatherboard", "brick", "render"), (.40, .28, .20, .12))[0]
        if upper_style == "tile_hung":
            upper_mat, upper_tint = "tiles", erng.choice(((.66, .50, .42), (.80, .60, .48), (.52, .44, .42)))
        elif upper_style == "weatherboard":
            upper_mat, upper_tint = "plain", erng.choice(((.84, .83, .78), (.84, .83, .78), (.12, .09, .07), (.42, .47, .46)))
        else:
            upper_mat, upper_tint = (wall_mat, wall_tint) if upper_style == "brick" else ("render", RENDER_TINTS[0])
        roof_mat = "tiles"
        lintel_kind = "none"
        bay_kind = "none"
        two_storey_bay = False
        porch_kind = "modern"
        win_kind = "wide_casement"
        roof_kind = "gable"
        has_string = False
        front_gable = False
        gable_finish = "tile_hung" if upper_style == "tile_hung" else "brick"
    elif archetype == "estate_modern":
        wall_mat = erng.choice(("brick_red", "brick_red", "brick_old"))
        wall_tint = erng.choice(((1.02, .82, .70), (.92, .72, .60))) if wall_mat == "brick_red" else erng.choice(((1.06, .95, .74), (.98, .84, .68)))
        upper_style = crng.choices(("brick", "render", "tile_hung"), (.60, .20, .20))[0]
        upper_mat, upper_tint = {"brick": (wall_mat, wall_tint), "render": ("render", RENDER_TINTS[1]), "tile_hung": ("tiles", (.78, .58, .48))}[upper_style]
        roof_mat = "tiles" if erng.random() < 0.72 else "slate"
        lintel_kind = "arch_keystone" if erng.random() < 0.4 else "soldier"
        bay_kind = "canted" if crng.random() < 0.3 else "none"
        two_storey_bay = False
        porch_kind = "edwardian"
        win_kind = "casement_1930s"
        roof_kind = "gable"
        has_string = upper_mat == wall_mat and erng.random() < 0.5
        front_gable = levels >= 2 and crng.random() < 0.45
        gable_finish = "timber" if upper_style == "render" and erng.random() < 0.5 else "brick"
    elif archetype == "villa":
        # The big houses of the 1890s to 1920s, many by followers of Lutyens: Bargate stone or soft brick, tile-hung above.
        wall_mat = crng.choices(("stone", "brick_red", "brick_old"), (.40, .38, .22))[0]
        wall_tint = BARGATE_COL if wall_mat == "stone" else crng.choice(RED_BRICK_TINTS) if wall_mat == "brick_red" else crng.choice(STOCK_BRICK_TINTS)
        upper_style = crng.choices(("tile_hung", "render", "same"), (.55, .20, .25))[0]
        upper_mat, upper_tint = {"tile_hung": ("tiles", crng.choice(((.86, .62, .50), (.74, .54, .44)))), "render": ("render", RENDER_TINTS[1]), "same": (wall_mat, wall_tint)}[upper_style]
        roof_mat = "tiles" if crng.random() < 0.85 else "slate"
        lintel_kind = "stone" if upper_style == "same" and wall_mat != "stone" else "none"
        bay_kind = "canted" if crng.random() < 0.6 else "none"
        two_storey_bay = levels >= 2 and crng.random() < 0.4
        porch_kind = "edwardian"
        win_kind = crng.choice(("casement_1930s", "sash_plain", "casement_1930s"))
        roof_kind = "gable" if crng.random() < 0.7 else "full_hip"
        has_string = False
        front_gable = levels >= 2 and crng.random() < 0.75
        gable_finish = {"tile_hung": "tile_hung", "render": "timber", "same": "brick"}[upper_style]
    elif archetype == "cottage":
        wall_mat = crng.choices(("stone", "brick_old", "render"), (.50, .28, .22))[0]
        wall_tint = {"stone": BARGATE_COL, "brick_old": (.98, .84, .72), "render": RENDER_TINTS[0]}[wall_mat]
        upper_mat, upper_tint = ("tiles", (.80, .58, .46)) if levels >= 2 and crng.random() < 0.4 else (wall_mat, wall_tint)
        roof_mat = "tiles"
        lintel_kind = "none" if wall_mat != "brick_old" else "arch_keystone"
        bay_kind = "none"
        two_storey_bay = False
        porch_kind = "edwardian" if crng.random() < 0.5 else "modern"
        win_kind = "casement_1930s"
        roof_kind = "gable"
        has_string = False
        front_gable = False
        gable_finish = "tile_hung" if upper_mat == "tiles" else "brick"
    else:  # postwar_infill
        wall_mat = crng.choices(("brick_old", "brick_red", "render"), (.45, .40, .15))[0]
        wall_tint = crng.choice(RENDER_TINTS) if wall_mat == "render" else crng.choice(MODERN_BRICK_TINTS)
        upper_style = crng.choices(("brick", "tile_hung", "weatherboard"), (.48, .32, .20))[0]
        if upper_style == "tile_hung":
            upper_mat, upper_tint = "tiles", (.86, .68, .56)
        elif upper_style == "weatherboard":
            upper_mat, upper_tint = "plain", (.86, .85, .80) if crng.random() < 0.6 else (.14, .11, .09)
        else:
            upper_mat, upper_tint = wall_mat, wall_tint
        roof_mat = "tiles"
        lintel_kind = "soldier" if wall_mat.startswith("brick") else "none"
        bay_kind = "none"
        two_storey_bay = False
        porch_kind = "modern"
        win_kind = "wide_casement"
        roof_kind = "gable"
        has_string = False
        front_gable = False
        gable_finish = "brick"

    # Subtle individual house variation (paint, door colour, replacement trim, tiny weathering shift).
    k_house = hrng.uniform(0.96, 1.04)
    wall_tint = tuple(min(1.08, c * k_house) for c in wall_tint)
    if upper_mat == wall_mat:
        upper_tint = wall_tint
    rk = crng.uniform(0.82, 1.04)
    if archetype in ("council", "estate_1970s", "estate_modern", "interwar_1930s") and roof_mat == "tiles":
        # Concrete tiles, which have gone brown or grey, all alike down the road. Clay stays redder.
        rk = erng.uniform(0.82, 1.08) * crng.uniform(0.95, 1.05)
        roof_tint = tuple(rk * c for c in erng.choice(CONCRETE_TILES))
    else:
        roof_tint = (rk, rk * 0.96, rk * 0.92) if roof_mat == "tiles" else (rk * 0.94, rk * 0.96, rk * 1.02)
    base_trim = crng.choice(TRIMS[:2])
    trim = base_trim if hrng.random() < 0.72 else hrng.choice(TRIMS)
    door_col = hrng.choice(DOOR_COLOURS)
    sill_col = STONE_SILL if (archetype == "victorian_terrace" and hrng.random() < 0.65) else trim

    # Party-wall chimney placement: every 2nd terrace wall or shared centre of a semi pair.
    if cluster["dwelling_count"] >= 2:
        idx_in_cluster = cluster["members"].index(bid) if bid in cluster["members"] else 0
        if info["party_right"] and (cluster["dwelling_count"] == 2 or idx_in_cluster % 2 == 0):
            chimney_mode = "party_right"
        elif info["party_left"] and not info["party_right"] and cluster["dwelling_count"] == 2:
            chimney_mode = "none"  # Twin owns the shared central chimney!
        elif not info["party_left"] and not info["party_right"]:
            chimney_mode = "standard"
        else:
            chimney_mode = "none"
    else:
        chimney_mode = "standard" if archetype not in ("postwar_infill", "estate_1970s", "estate_modern") or crng.random() < 0.45 else "none"

    z_fn, axis, across, middle, half, rise, hip_data = _build_roof_and_shells(
        batch, poly, pts, info, ground, eaves, ridge, angle, wall_mat, wall_tint,
        roof_mat, roof_tint, trim, crng, roof_kind=roof_kind, chimney_mode=chimney_mode
    )

    # Mirror handedness on semis and alternating terraces so bays & doors pair naturally!
    if info["party_right"] and not info["party_left"]:
        door_on_right = True
    elif info["party_left"] and not info["party_right"]:
        door_on_right = False
    else:
        idx_in_cluster = cluster["members"].index(bid) if bid in cluster["members"] else 0
        door_on_right = (idx_in_cluster % 2 == 0)

    # Build walls around the footprint: detailed front(s), neat corner return(s), simple sides/back.
    front_idxs = info["front_idxs"]
    return_idxs = info["return_idxs"]
    primary_front = front_idxs[0] if front_idxs else -1
    first_v = 2.95 if levels >= 2 else rel_eaves

    for idx, (p, q, w, mid, out) in enumerate(info["edges"]):
        if w < 0.08:
            continue
        f = Frame(batch, p, q - p, ground)
        zp, zq = float(z_fn(p)[0]) - ground, float(z_fn(q)[0]) - ground
        dp, dq = float(p @ across - middle), float(q @ across - middle)
        is_gable = (hip_data is None and rise > 0.40 and dp * dq < 0)
        is_party = info["party"][idx]

        # Build wall top outline (including gable peak if the ridge hits this wall).
        tops = [(0.0, zp), (w, zq)]
        u_peak = None
        if is_gable:
            u_peak = w * dp / (dp - dq)
            tops.insert(1, (u_peak, rel_eaves + rise))

        if is_party:
            f.polygon(wall_mat, [(0.0, -0.6), (w, -0.6), *tops[::-1]], 0.0, wall_tint)
            continue

        is_front = idx in front_idxs
        is_return = idx in return_idxs

        # Eaves overhang + gutter, or raking bargeboards on non-party walls.
        if rise > 0.40:
            if hip_data is not None and abs(zp - rel_eaves) < 0.25 and abs(zq - rel_eaves) < 0.25:
                _eaves_and_gutter(f, w, rel_eaves, rise, half, roof_mat, roof_tint, trim, has_roof_skirt=False)
            elif not is_gable and abs(zp - rel_eaves) < 0.25 and abs(zq - rel_eaves) < 0.25:
                _eaves_and_gutter(f, w, rel_eaves, rise, half, roof_mat, roof_tint, trim, has_roof_skirt=True)
            elif is_gable and u_peak is not None:
                _bargeboards(f, 0.0, zp, u_peak, rel_eaves + rise, w, zq, trim)

        if not is_front:
            # Simple side or rear wall, split cleanly at first_v so lower/upper materials never overlap.
            if upper_mat != wall_mat and levels >= 2 and min(zp, zq) > first_v + 0.6:
                f.rect(wall_mat, 0.0, w, -0.6, first_v, 0.0, wall_tint)
                upper_tops = [(u, max(v, first_v)) for u, v in tops]
                f.polygon(upper_mat, [(0.0, first_v), (w, first_v), *upper_tops[::-1]], 0.015 if upper_mat == "tiles" else 0.0, upper_tint)
            else:
                f.polygon(wall_mat, [(0.0, -0.6), (w, -0.6), *tops[::-1]], 0.0, wall_tint)
            if (is_return or (info["d_route"] < 32.0 and w >= 3.4)) and min(zp, zq) > 2.3:
                cols = 2 if ((is_return or w > 7.2) and w > 6.5) else 1
                ww = 1.05 if win_kind == "wide_casement" else 0.88
                wh = 1.15
                for lvl in range(levels):
                    wv0 = 0.85 if lvl == 0 else first_v + 0.72 + (lvl - 1) * 2.65
                    if wv0 + wh + 0.35 > min(zp, zq):
                        continue
                    for ci in range(cols):
                        cu = w * (ci + 0.5) / cols
                        _window_in_opening(f, cu - ww * 0.5, cu + ww * 0.5, wv0, wv0 + wh,
                                           win_kind, trim, sill_col, "none", wall_mat, hrng, recessed=False)
                # Small attic window in tall visible gable ends so flank gables don't read as blank triangles.
                if is_gable and u_peak is not None and rise > 1.85 and w >= 4.2 and info["d_route"] < 30.0:
                    gw, gh = 0.72, 0.85
                    gv0 = rel_eaves + 0.28
                    if gv0 + gh + 0.35 < rel_eaves + rise:
                        _window_in_opening(f, u_peak - gw * 0.5, u_peak + gw * 0.5, gv0, gv0 + gh,
                                           win_kind, trim, sill_col, "none", upper_mat, hrng, recessed=False)
            continue

        # === FRONT WALL ===
        # Lay out ground-floor door, bay / integral garage, and upper windows cleanly inside [0, w].
        holes = []
        win_specs = []
        bay_spec = None
        porch_spec = None
        garage_spec = None

        eave_min = min(zp, zq)
        is_primary = (idx == primary_front)

        if is_primary and w >= 3.5:
            # Decide porch position & bay/garage span based on width and handedness.
            porch_w = min(1.22, max(0.96, w * 0.22))
            has_garage = (archetype in ("postwar_infill", "bungalow", "estate_1970s", "estate_modern") and w >= 6.8 and crng.random() < 0.72)

            if has_garage:
                gw = 2.38
                if door_on_right:
                    g0, g1 = 0.45, 0.45 + gw
                    p0, p1 = w - 0.55 - porch_w, w - 0.55
                    rem0, rem1 = g1 + 0.35, p0 - 0.35
                else:
                    p0, p1 = 0.55, 0.55 + porch_w
                    g0, g1 = w - 0.45 - gw, w - 0.45
                    rem0, rem1 = p1 + 0.35, g0 - 0.35
                garage_spec = (g0, g1, 0.0, min(2.12, eave_min - 0.45))
                holes.append(garage_spec)
                porch_spec = (p0, p1)
                if rem1 - rem0 >= 1.35:
                    ww = min(2.10, rem1 - rem0 - 0.30)
                    cu = (rem0 + rem1) * 0.5
                    rect = (cu - ww * 0.5, cu + ww * 0.5, 0.82, min(2.18, eave_min - 0.35))
                    holes.append(rect)
                    win_specs.append((*rect, "wide_casement", lintel_kind))
            elif w >= 8.2 and cluster["dwelling_count"] == 1:
                # Double-fronted detached house: centred front porch with symmetrical flanking bays or windows!
                cx = w * 0.5
                porch_spec = (cx - porch_w * 0.5, cx + porch_w * 0.5)
                for side0, side1 in ((0.45, porch_spec[0] - 0.35), (porch_spec[1] + 0.35, w - 0.45)):
                    sw = side1 - side0
                    if sw >= 2.1 and bay_kind != "none" and close:
                        bw = min(2.55, sw - 0.25)
                        bc = (side0 + side1) * 0.5
                        # Store secondary bay as a list of bays
                        if bay_spec is None:
                            bay_spec = []
                        bay_spec.append((bc - bw * 0.5, bc + bw * 0.5))
                    elif sw >= 1.1:
                        ww = min(1.85 if win_kind == "wide_casement" else 1.25, sw - 0.35)
                        bc = (side0 + side1) * 0.5
                        rect = (bc - ww * 0.5, bc + ww * 0.5, 0.80, min(2.22, eave_min - 0.35))
                        holes.append(rect)
                        win_specs.append((*rect, win_kind, lintel_kind))
            else:
                # Classic British terrace / semi front: door on one side, bay or picture window on the other!
                margin = max(0.32, min(0.65, w * 0.08))
                if door_on_right:
                    p0, p1 = w - margin - porch_w, w - margin
                    bay_zone = (margin, p0 - 0.28)
                else:
                    p0, p1 = margin, margin + porch_w
                    bay_zone = (p1 + 0.28, w - margin)
                porch_spec = (p0, p1)
                bz_w = bay_zone[1] - bay_zone[0]
                if bz_w >= 1.75 and bay_kind != "none":
                    bw = min(2.55, bz_w - 0.12)
                    bc = (bay_zone[0] + bay_zone[1]) * 0.5
                    bay_spec = [(bc - bw * 0.5, bc + bw * 0.5)]
                elif bz_w >= 1.0:
                    ww = min(2.05 if win_kind == "wide_casement" else 1.28, bz_w - 0.20)
                    bc = (bay_zone[0] + bay_zone[1]) * 0.5
                    rect = (bc - ww * 0.5, bc + ww * 0.5, 0.80, min(2.22, eave_min - 0.35))
                    holes.append(rect)
                    win_specs.append((*rect, win_kind, lintel_kind))

            if porch_spec and porch_kind in ("victorian", "arched_1930s"):
                holes.append((porch_spec[0], porch_spec[1], 0.0, min(2.28, eave_min - 0.25)))
        else:
            # Secondary front wing on a stepped footprint: place clean ground windows.
            cols = max(1, round(w / 3.0))
            for ci in range(cols):
                cu = w * (ci + 0.5) / cols
                ww = min(1.55 if win_kind == "wide_casement" else 1.05, w / cols - 0.55)
                if ww >= 0.65 and eave_min > 2.4:
                    rect = (cu - ww * 0.5, cu + ww * 0.5, 0.82, min(2.18, eave_min - 0.35))
                    holes.append(rect)
                    win_specs.append((*rect, win_kind, lintel_kind))

        # Upper-storey windows (skipping columns occupied by a 2-storey bay!).
        bays = bay_spec or []
        storey_h = (eave_min - first_v) / max(levels - 1, 1) if levels >= 2 else 0.0
        for lvl in range(1, levels):
            v_floor = first_v + (lvl - 1) * storey_h
            wh = min(1.38 if win_kind.startswith("sash") else 1.24, storey_h - 0.72)
            wv0 = v_floor + max(0.58, (storey_h - wh) * 0.45)
            wv1 = wv0 + wh
            if wv1 + 0.22 > eave_min or wh < 0.60:
                continue

            # Align upper windows cleanly over the porch, bays, and garage!
            upper_slots = []
            if is_primary and porch_spec:
                pcx = (porch_spec[0] + porch_spec[1]) * 0.5
                pw_up = min(1.00, w * 0.24)
                upper_slots.append((pcx, pw_up))
                if garage_spec:
                    gcx = (garage_spec[0] + garage_spec[1]) * 0.5
                    upper_slots.append((gcx, min(1.65, garage_spec[1] - garage_spec[0] - 0.45)))
                for b0, b1 in bays:
                    if not (two_storey_bay and lvl == 1):
                        upper_slots.append(((b0 + b1) * 0.5, min(1.50 if win_kind != "sash" else 1.12, b1 - b0 - 0.25)))
                if not bays and not garage_spec:
                    # Place matching window over ground-floor main window.
                    for r0, r1, _, _, _, _ in list(win_specs):
                        if abs((r0 + r1) * 0.5 - pcx) > 1.2:
                            upper_slots.append(((r0 + r1) * 0.5, min(1.45 if win_kind == "wide_casement" else 1.05, r1 - r0)))
            else:
                cols = max(1, round(w / 2.9))
                for ci in range(cols):
                    upper_slots.append((w * (ci + 0.5) / cols, min(1.45 if win_kind == "wide_casement" else 1.00, w / cols - 0.60)))

            for cu, ww in upper_slots:
                u_l, u_r = max(0.28, cu - ww * 0.5), min(w - 0.28, cu + ww * 0.5)
                if u_r - u_l < 0.50:
                    continue
                if any(not (u_r < h[0] - 0.12 or u_l > h[1] + 0.12) and abs(wv0 - h[2]) < 0.5 for h in holes):
                    continue
                rect = (u_l, u_r, wv0, wv1)
                holes.append(rect)
                win_specs.append((*rect, win_kind, lintel_kind))

        # Front wall masonry with real window/porch openings!
        wall_top_rect = eave_min
        if upper_mat != wall_mat and levels >= 2 and eave_min > first_v + 0.6:
            f.wall(wall_mat, 0.0, w, -0.6, first_v, holes, 0.0, wall_tint)
            f.wall(upper_mat, 0.0, w, first_v, wall_top_rect, holes, 0.025 if upper_mat == "tiles" else 0.008, upper_tint)
            if upper_mat == "tiles":
                f.quad("tiles", [(0.0, first_v - 0.12, 0.085), (w, first_v - 0.12, 0.085), (w, first_v + 0.02, 0.025), (0.0, first_v + 0.02, 0.025)], (.84, .64, .54))
            elif upper_mat == "plain":
                # Horizontal weatherboarding shadow lines.
                for bv in np.arange(first_v + 0.22, wall_top_rect - 0.12, 0.24):
                    if not any(h[2] < bv < h[3] for h in holes):
                        f.rect("plain", 0.0, w, bv - 0.015, bv, 0.022, tuple(c * 0.82 for c in upper_tint))
        else:
            f.wall(wall_mat, 0.0, w, -0.6, wall_top_rect, holes, 0.0, wall_tint)

        # Fill gable triangle above wall_top_rect if the front edge itself is gabled.
        if is_gable and u_peak is not None:
            corners = dict.fromkeys([(0.0, wall_top_rect), (w, wall_top_rect), (w, zq), (u_peak, rel_eaves + rise), (0.0, zp)])
            f.polygon(upper_mat, list(corners), 0.01 if upper_mat != wall_mat else 0.0, upper_tint)
        elif abs(zp - zq) > 0.12:
            f.polygon(upper_mat, [(0.0, wall_top_rect), (w, wall_top_rect), (w, zq), (0.0, zp)], 0.0, upper_tint)

        # Victorian brick string course & red-brick corner dressings on stock-brick terraces.
        if has_string and levels >= 2 and eave_min > first_v + 0.4:
            sc_mat = "brick_red" if wall_mat == "brick_old" else "plain"
            sc_col = RED_ARCH if sc_mat == "brick_red" else STONE_SILL
            f.box(sc_mat, 0.0, w, first_v - 0.06, first_v + 0.07, 0.0, 0.055, sc_col, "ftb")

        # Recessed windows.
        for u0, u1, v0, v1, wkind, lkind in win_specs:
            _window_in_opening(f, u0, u1, v0, v1, wkind, trim, sill_col, lkind, wall_mat, hrng, recessed=close)

        # Bay window(s) + optional Edwardian front cross-gable above the bay.
        for b0, b1 in bays:
            proj = 0.62 if close else 0.48
            bay_v_top = min(eave_min - 0.10, first_v + 2.30) if two_storey_bay else min(2.42, eave_min - 0.35)
            want_gable = (front_gable and not is_gable and rise > 1.2 and b1 - b0 >= 1.9)
            if bay_kind == "curved":
                use_tile_sp = (wall_mat == "render" or crng.random() < 0.55)
                _curved_bay(f, b0, b1, 0.0, bay_v_top, proj, wall_mat, wall_tint,
                            "tiles" if use_tile_sp else "render",
                            (.88, .68, .56) if use_tile_sp else upper_tint,
                            roof_mat, roof_tint, trim, hrng, two_storey=two_storey_bay, first_floor_v=first_v)
            else:
                _canted_bay(f, b0, b1, 0.0, bay_v_top, proj, wall_mat, wall_tint, roof_mat, roof_tint,
                            trim, sill_col, win_kind, hrng, two_storey=two_storey_bay,
                            spandrel_mat=upper_mat, spandrel_tint=upper_tint, first_floor_v=first_v,
                            skirt=True)
            if want_gable:
                g0, g1 = max(0.05, b0 - 0.32), min(w - 0.05, b1 + 0.32)
                _front_cross_gable(f, g0, g1, rel_eaves, min(rise * 0.92, (g1 - g0) * 0.48),
                                   wall_mat, wall_tint, roof_mat, roof_tint, trim, gable_finish, hrng)

        # Front porch & door (with letterbox, house number and exterior light).
        if porch_spec:
            DOORS.append(f.at((porch_spec[0] + porch_spec[1]) * 0.5, 0.0)[:2])
            num_pool = ("1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "14", "15", "16", "18", "19", "21", "24", "27", "31", "36", "42", "48")
            hnum = num_pool[bid % len(num_pool)] if close else None
            _front_porch(f, porch_spec[0], porch_spec[1], 0.0, porch_kind, wall_mat, wall_tint,
                         trim, door_col, roof_mat, roof_tint, hrng, house_num=hnum, with_light=(close and hrng.random() < 0.55))

        # Integral garage door.
        if garage_spec:
            _garage_door(f, garage_spec[0], garage_spec[1], garage_spec[2], garage_spec[3],
                         hrng.choice(GARAGE_COLS), trim)

        # Party-wall rainwater downpipe, burglar alarm, satellite dish, estate agent board & roof details.
        if close and not is_gable:
            if info["party_left"]:
                pipe_u = 0.08
            elif info["party_right"]:
                pipe_u = w - 0.08
            else:
                pipe_u = 0.14 if door_on_right else w - 0.14
            details.party_drainpipe(f, pipe_u, 0.0, eave_min - 0.08, hopper=(archetype in ("victorian_terrace", "edwardian_semi", "villa")))
        if close and levels >= 2 and eave_min > 4.2 and hrng.random() < 0.42:
            au = (0.38 if door_on_right else w - 0.38)
            av = eave_min - 0.58
            if not any(h[0] - 0.22 < au < h[1] + 0.22 and h[2] - 0.22 < av < h[3] + 0.22 for h in holes):
                details.burglar_alarm(f, au, av, hrng)
        if close and levels >= 2 and archetype in ("victorian_terrace", "edwardian_semi", "interwar_1930s", "postwar_infill") and hrng.random() < 0.18:
            du = (w - 0.55) if door_on_right else 0.55
            if not any(h[0] - 0.25 < du < h[1] + 0.25 and abs(h[3] - (first_v + 1.5)) < 0.9 for h in holes):
                details.satellite_dish(f, du, min(eave_min - 0.55, first_v + 1.55))
        if close and is_primary and w >= 4.2 and hrng.random() < 0.04:
            bu = 0.45 if door_on_right else w - 1.15
            details.estate_agent_board(f, bu, 1.55, hrng, kind="post")
        if close and is_primary and not is_gable and rise > 1.7 and half > 2.3:
            along_dir = (q - p) / max(w, 1e-6)
            if not front_gable and hrng.random() < 0.18:
                ep = p + along_dir * (w * hrng.uniform(0.32, 0.68))
                details.velux_rooflight(batch, ep, along_dir, out, eaves, rise, half, hrng)
            if hrng.random() < 0.20:
                vp = p + along_dir * (w * hrng.uniform(0.20, 0.80)) - out * (half * 0.65)
                if poly.contains(Point(vp)):
                    details.roof_vent(batch, vp, eaves + rise * 0.65, hrng)


def _build_shop(batch, bid, poly, pts, info, cluster, tags, ground, eaves, ridge, angle):
    """Village shop with flats above (Farncombe Street, St John's Street, Meadrow) reusing facade.front."""
    if not info["front_idxs"]:
        return False
    fi = info["front_idxs"][0]
    a, b, w, _, out = info["edges"][fi]
    if w < 2.6:
        return False

    crng = random.Random(cluster["id"] * 67 + 5)
    rng = random.Random(bid * 37 + 11)

    # Heal low eaves on village shop parades (where LIDAR hit single-storey porches/extensions).
    rel_eaves = eaves - ground
    rel_ridge = ridge - ground
    if cluster["dwelling_count"] >= 2 and rel_eaves < cluster["med_eaves"] - 1.2 and rel_ridge > 6.5:
        rel_eaves = cluster["med_eaves"]
    if rel_ridge >= 7.8 and rel_eaves < 5.6:
        rel_eaves = min(rel_ridge - 1.6, 6.4)
    elif rel_ridge >= 6.0 and rel_eaves < 4.8:
        rel_eaves = min(rel_ridge - 1.5, 5.6)
    rel_eaves = max(rel_eaves, 3.6)
    rel_ridge = max(rel_ridge, rel_eaves + 0.8)

    # Compute front-range depth from building footprint depth behind (a, b).
    u_dir = (b - a) / w
    back_dir = -out  # Points into the building from the front edge.
    depths = (pts - a) @ back_dir
    total_depth = max(float(depths.max()), 4.0)
    deep = float(np.clip(total_depth * 0.5, 2.2, 5.2))

    # Build a cluster-coherent Style so Farncombe Street / St John's Street parades match upstairs!
    wall_mat = crng.choices(("brick_red", "brick_old", "render"), (.48, .34, .18))[0]
    if wall_mat == "render":
        wall_tint = crng.choice(RENDER_TINTS[:3])
    elif wall_mat == "brick_red":
        wall_tint = crng.choice(RED_BRICK_TINTS)
    else:
        wall_tint = crng.choice(STOCK_BRICK_TINTS)
    floors = 0 if rel_eaves < 4.5 else max(1, min(2, round((rel_eaves - 3.35) / 2.65)))
    roof_mat = "slate" if crng.random() < 0.55 else "tiles"
    top_style = "parapet" if (rel_ridge - rel_eaves < 1.5 or crng.random() < 0.45) else "eaves"
    name = tags.get("name", "")
    trade = tags.get("shop") or tags.get("amenity") or tags.get("office") or ""
    if trade == "yes":
        trade = ""

    shop_cols = street_styles.paints(name, rng)
    shop_cfg = dict(
        shop_cols,
        sill=rng.choice((.40, .46, .52)),
        pane=rng.choice((1.25, 1.55, 1.85)),
        transom=rng.random() < 0.65,
        splayed=w > 5.2 and rng.random() < 0.25,
        double=w > 6.5 and rng.random() < 0.40,
        door=rng.choice((.20, .50, .80)),
        trade=trade,
    )
    style = Style(
        wall=wall_mat,
        tint=wall_tint,
        floors=floors,
        window="sash" if crng.random() < 0.65 else "casement",
        size=(1.02, 1.42) if floors >= 1 else (1.0, 1.3),
        trim=WHITE,
        lintel="stone" if wall_mat.startswith("brick") else "none",
        top=top_style,
        roof=roof_mat,
        string=(floors >= 2 and wall_mat.startswith("brick")),
        cornice="dentil" if (top_style == "eaves" and crng.random() < 0.4) else "none",
        shop=shop_cfg,
        chimneys=1 if (w > 4.6 and not info["party_right"]) else 0,
    )
    if trade in ("cafe", "bakery", "butcher", "florist", "fast_food", "restaurant") and w > 4.2 and rng.random() < 0.55:
        style.awning = dict(kind="canvas", colour=shop_cols["fascia"], reach=0.68)

    sign = sign_atlas.get_building_sign(f"suburb:{bid}")
    ends = (not info["party_left"], not info["party_right"])
    if not name and w > 12.5:
        # Split long unnamed parade blocks into two varied village shopfronts.
        mid_pt = (a + b) * 0.5
        s2 = Style(**{k: getattr(style, k) for k in style.__dataclass_fields__})
        s2_cols = street_styles.paints("", random.Random(bid + 99), avoid_paint=shop_cols["paint"])
        s2.shop = dict(shop_cfg, **s2_cols, door=0.80)
        build_front(batch, a, mid_pt, ground, rel_eaves, rel_ridge, deep, style, None, bid, ends=(ends[0], False))
        build_front(batch, mid_pt, b, ground, rel_eaves, rel_ridge, deep, s2, None, bid + 17, ends=(False, ends[1]))
    else:
        build_front(batch, a, b, ground, rel_eaves, rel_ridge, deep, style, sign, bid, ends=ends)

    # If the building extends significantly behind facade.front's 2*deep slab, cover the rear cleanly.
    slab = Polygon([a, b, b + back_dir * (deep * 2.0), a + back_dir * (deep * 2.0)])
    rest = poly.difference(slab.buffer(0.05))
    for g in getattr(rest, "geoms", [rest]):
        if g.geom_type == "Polygon" and g.area > 6.0:
            gp = Polygon(g.exterior).simplify(0.08)
            if not gp.exterior.is_ccw:
                gp = Polygon(gp.exterior.coords[::-1])
            gpts = np.array(gp.exterior.coords)[:-1]
            # Simple rear annex box with flat/low roof so there are no missing rear walls.
            rear_eaves = ground + min(rel_eaves, 5.2)
            t = earcut.triangulate_float64(gpts, np.array([len(gpts)], "u4")).reshape(-1, 3)
            v = np.column_stack([gpts, np.full(len(gpts), rear_eaves)])
            face = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
            t[face[:, 2] < 0] = t[face[:, 2] < 0][:, [0, 2, 1]]
            batch.add("lead", v, [[0, 0, 1]] * len(gpts), gpts, t, (.38, .39, .40))
            for p0, p1 in zip(gpts, np.roll(gpts, -1, 0)):
                ew = float(np.linalg.norm(p1 - p0))
                if ew < 0.1 or slab.buffer(0.15).contains(Point((p0 + p1) * 0.5)):
                    continue
                rf = Frame(batch, p0, p1 - p0, ground)
                rf.rect(wall_mat, 0.0, ew, -0.6, rear_eaves - ground, 0.0, wall_tint)
    return True


def _build_pub(batch, bid, poly, pts, info, tags, ground, eaves, ridge, angle):
    """Surrey village pub (The Cricketers, Fox & Finch, Volunteer, Richmond Arms) with inn sign & lantern."""
    rng = random.Random(bid * 29 + 7)
    rel_eaves = max(eaves - ground, 5.4) if (ridge - ground) > 6.5 else max(eaves - ground, 4.4)
    rel_ridge = max(ridge - ground, rel_eaves + 2.2)
    eaves, ridge = ground + rel_eaves, ground + rel_ridge

    # Warm cream painted render or weathered Surrey brick.
    use_render = rng.random() < 0.55
    wall_mat = "render" if use_render else "brick_old"
    wall_tint = (.95, .92, .83) if use_render else (.96, .80, .70)
    pub_col = rng.choice(((.008, .040, .020), (.14, .012, .018), (.014, .024, .065)))
    roof_mat = "tiles"
    roof_tint = (.86, .74, .64)
    trim = WHITE

    z_fn, axis, across, middle, half, rise, hip_data = _build_roof_and_shells(
        batch, poly, pts, info, ground, eaves, ridge, angle, wall_mat, wall_tint,
        roof_mat, roof_tint, trim, rng, roof_kind="gable", chimney_mode="standard"
    )

    sign = sign_atlas.get_building_sign(f"suburb:{bid}")
    primary_front = info["front_idxs"][0] if info["front_idxs"] else -1

    for idx, (p, q, w, mid, out) in enumerate(info["edges"]):
        if w < 0.08:
            continue
        f = Frame(batch, p, q - p, ground)
        zp, zq = float(z_fn(p)[0]) - ground, float(z_fn(q)[0]) - ground
        dp, dq = float(p @ across - middle), float(q @ across - middle)
        is_gable = (hip_data is None and rise > 0.40 and dp * dq < 0)
        tops = [(0.0, zp), (w, zq)]
        u_peak = None
        if is_gable:
            u_peak = w * dp / (dp - dq)
            tops.insert(1, (u_peak, rel_eaves + rise))

        f.polygon(wall_mat, [(0.0, -0.6), (w, -0.6), *tops[::-1]], 0.0, wall_tint)
        if info["party"][idx]:
            continue

        if rise > 0.40:
            if not is_gable and abs(zp - rel_eaves) < 0.25 and abs(zq - rel_eaves) < 0.25:
                _eaves_and_gutter(f, w, rel_eaves, rise, half, roof_mat, roof_tint, trim, has_roof_skirt=True)
            elif is_gable and u_peak is not None:
                _bargeboards(f, 0.0, zp, u_peak, rel_eaves + rise, w, zq, trim)

        is_front = idx in info["front_idxs"]
        is_return = idx in info["return_idxs"]
        if not (is_front or is_return) or w < 2.8:
            continue

        # Dark painted pub plinth along base.
        f.box("paint", 0.0, w, -0.6, 0.65, 0.0, 0.025, pub_col, "ft")
        cols = max(2, round(w / 2.6))
        door_col_idx = cols // 2 if idx == primary_front else -1
        for ci in range(cols):
            cu = w * (ci + 0.5) / cols
            if ci == door_col_idx:
                _front_porch(f, cu - 0.62, cu + 0.62, 0.0, "edwardian", wall_mat, wall_tint, trim, pub_col, roof_mat, roof_tint, rng)
                # Warm brass pub lantern beside the door.
                lu, lv = cu + 0.85, 2.25
                f.box("metal", lu - 0.08, lu + 0.08, lv + 0.14, lv + 0.22, 0.0, 0.24, BLACK, "flrtb")
                f.box("lantern", lu - 0.07, lu + 0.07, lv - 0.12, lv + 0.14, 0.04, 0.20, (1.0, .86, .55), "flr")
            else:
                ww = min(1.55, w / cols - 0.65)
                _window_in_opening(f, cu - ww * 0.5, cu + ww * 0.5, 0.78, 2.22, "casement_1930s", pub_col, trim, "none", wall_mat, rng, recessed=False)
            if min(zp, zq) > 4.9:
                ww = min(1.05, w / cols - 0.70)
                _window_in_opening(f, cu - ww * 0.5, cu + ww * 0.5, 3.68, min(4.92, min(zp, zq) - 0.28), "sash", trim, trim, "stone" if wall_mat != "render" else "none", wall_mat, rng, recessed=False)

        if idx == primary_front:
            # Painted pub fascia nameboard sitting cleanly above the porch apex + hanging inn sign.
            board_v0, board_v1 = 2.94, 3.44
            bw = min(w - 0.8, 5.8)
            bu0, bu1 = (w - bw) * 0.5, (w + bw) * 0.5
            f.box("paint", bu0, bu1, board_v0, board_v1, 0.0, 0.06, pub_col, "flrtb")
            f.box("paint", bu0 - 0.04, bu1 + 0.04, board_v1, board_v1 + 0.05, 0.0, 0.09, GOLD, "flrtb")
            if sign:
                _draw_sign_quad(f, sign, w * 0.5, (board_v0 + board_v1) * 0.5, 0.068, bw - 0.4, 0.34, GOLD)
            _hanging_sign(f, min(w - 0.6, max(0.6, w * 0.15)), min(rel_eaves - 0.55, 4.05),
                          dict(size=(0.68, 0.82), shape="inn", colour=pub_col, trim=GOLD, icon="shield", scroll=True),
                          fallback_sign=sign)


def _gothic_lancet(f, u, v0, w, h, stone_col):
    """Pointed Gothic church/chapel window with pale stone surround and dark reflective leaded glass."""
    r = w * 0.5
    spring = v0 + h - r * 1.15
    top = v0 + h
    pts_l = [(u - r + r * (1 - np.cos(t)), spring + (top - spring) * np.sin(t)) for t in np.linspace(0, np.pi * 0.5, 5)]
    pts_r = [(u + r - r * (1 - np.cos(t)), spring + (top - spring) * np.sin(t)) for t in np.linspace(np.pi * 0.5, 0, 5)][1:]
    arch = pts_l + pts_r
    pad = 0.12
    out_l = [(u - (r + pad) + (r + pad) * (1 - np.cos(t)), spring + (top - spring + pad) * np.sin(t)) for t in np.linspace(0, np.pi * 0.5, 5)]
    out_r = [(u + (r + pad) - (r + pad) * (1 - np.cos(t)), spring + (top - spring + pad) * np.sin(t)) for t in np.linspace(np.pi * 0.5, 0, 5)][1:]
    f.polygon("ashlar", [(u - r - pad, v0 - 0.06), (u + r + pad, v0 - 0.06), *(out_l + out_r)[::-1]], 0.035, stone_col)
    f.box("ashlar", u - r - pad - 0.04, u + r + pad + 0.04, v0 - 0.13, v0 - 0.01, 0.0, 0.12, stone_col, "flrtb")
    # extra=0.0 disables domestic curtains/blinds in the glass shader so church glazing stays dark leaded glass.
    f.polygon("glass", [(u - r, v0), (u + r, v0), *arch[::-1]], 0.055, (.04, .045, .06), extra=0.0)
    if w > 0.95:
        f.box("ashlar", u - 0.035, u + 0.035, v0, spring + (top - spring) * 0.45, 0.055, 0.09, stone_col, "flr")
    f.box("ashlar", u - r, u + r, spring - 0.03, spring + 0.03, 0.055, 0.085, stone_col, "ftb")


def _build_church(batch, bid, poly, pts, info, tags, ground, eaves, ridge, angle):
    """Parish church or Victorian chapel (St John the Evangelist, Godalming United Church, Baptist Church)."""
    rng = random.Random(bid * 17 + 1)
    name = tags.get("name", "")
    is_stone = ("St John" in name) or (tags.get("building") == "church")
    wall_mat = "stone" if is_stone else "brick_red"
    wall_tint = BARGATE_COL if is_stone else (.94, .74, .64)
    roof_mat = "tiles" if is_stone else "slate"
    roof_tint = (.82, .68, .58) if is_stone else (.76, .78, .82)

    rel_eaves = max(eaves - ground, 5.2)
    rel_ridge = max(ridge - ground, rel_eaves + 4.2)
    eaves, ridge = ground + rel_eaves, ground + rel_ridge

    z_fn, axis, across, middle, half, rise, hip_data = _build_roof_and_shells(
        batch, poly, pts, info, ground, eaves, ridge, angle, wall_mat, wall_tint,
        roof_mat, roof_tint, ASHLAR_COL, rng, roof_kind="gable", chimney_mode="none"
    )

    # Small roof bellcote / fleche turret near the front end of the ridge.
    c = np.array(poly.centroid.coords[0])
    bf = Frame(batch, c - axis * 0.75, axis, ridge - 0.6)
    bf.box("stone" if is_stone else "wood", 0.0, 1.50, 0.0, 2.8, -0.75, 0.75, ASHLAR_COL if is_stone else (.22, .20, .18), "flrt")
    bf.box("plain", 0.35, 1.15, 0.95, 2.25, -0.78, 0.78, (.08, .08, .09), "f")
    # Pyramidal lead spirelet on top of bellcote.
    tip = bf.at(0.75, 5.2, 0.0)
    corners = [bf.at(0.0, 2.8, -0.75), bf.at(1.50, 2.8, -0.75), bf.at(1.50, 2.8, 0.75), bf.at(0.0, 2.8, 0.75)]
    for c0, c1 in zip(corners, corners[1:] + corners[:1]):
        _add_roof_face(batch, "lead", [c0, c1, tip], [(0, 0), (1.5, 0), (0.75, 2.4)], (.42, .45, .50))

    primary_front = info["front_idxs"][0] if info["front_idxs"] else -1
    sign = sign_atlas.get_building_sign(f"suburb:{bid}")

    for idx, (p, q, w, mid, out) in enumerate(info["edges"]):
        if w < 0.08:
            continue
        f = Frame(batch, p, q - p, ground)
        zp, zq = float(z_fn(p)[0]) - ground, float(z_fn(q)[0]) - ground
        dp, dq = float(p @ across - middle), float(q @ across - middle)
        is_gable = (rise > 0.40 and dp * dq < 0)
        tops = [(0.0, zp), (w, zq)]
        u_peak = None
        if is_gable:
            u_peak = w * dp / (dp - dq)
            tops.insert(1, (u_peak, rel_eaves + rise))
        f.polygon(wall_mat, [(0.0, -0.6), (w, -0.6), *tops[::-1]], 0.0, wall_tint)

        if is_gable and u_peak is not None:
            # Stone gable coping + gable cross at apex.
            for (a0, b0), (a1, b1) in (((0.0, zp), (u_peak, rel_eaves + rise + 0.1)), ((u_peak, rel_eaves + rise + 0.1), (w, zq))):
                f.quad("ashlar", [(a0, b0 - 0.14, 0.12), (a1, b1 - 0.14, 0.12), (a1, b1 + 0.04, 0.12), (a0, b0 + 0.04, 0.12)], ASHLAR_COL)
            f.box("ashlar", u_peak - 0.06, u_peak + 0.06, rel_eaves + rise, rel_eaves + rise + 0.95, -0.05, 0.08, ASHLAR_COL, "flrtb")
            f.box("ashlar", u_peak - 0.28, u_peak + 0.28, rel_eaves + rise + 0.56, rel_eaves + rise + 0.68, -0.05, 0.08, ASHLAR_COL, "flrtb")
        elif abs(zp - rel_eaves) < 0.35 and abs(zq - rel_eaves) < 0.35:
            _eaves_and_gutter(f, w, rel_eaves, rise, half, roof_mat, roof_tint, ASHLAR_COL, has_roof_skirt=True)

        if w < 3.5:
            continue

        # Stepped buttresses along long church walls.
        if not is_gable and w > 7.0:
            n_b = max(2, round(w / 4.8))
            for i in range(n_b + 1):
                bu = 0.40 if i == 0 else (w - 0.40 if i == n_b else w * i / n_b)
                f.box(wall_mat, bu - 0.22, bu + 0.22, -0.6, min(zp, zq) * 0.55, 0.0, 0.36, wall_tint, "flrt")
                f.box(wall_mat, bu - 0.18, bu + 0.18, min(zp, zq) * 0.55, min(zp, zq) - 0.45, 0.0, 0.24, wall_tint, "flrt")

        # Tall pointed Gothic windows & entrance porch on the street-facing front.
        if idx == primary_front:
            cx = w * 0.5
            # Pointed-arch oak entrance doors inside a projecting gabled stone porch.
            pw = min(2.4, w * 0.28)
            f.box(wall_mat, cx - pw * 0.5, cx + pw * 0.5, -0.6, 2.95, 0.0, 0.85, wall_tint, "flr")
            f.polygon(wall_mat, [(cx - pw * 0.5 - 0.12, 2.95), (cx + pw * 0.5 + 0.12, 2.95), (cx, 4.15)], 0.85, wall_tint)
            f.quad(roof_mat, [(cx - pw * 0.5 - 0.16, 2.92, 0.95), (cx, 4.18, 0.95), (cx, 4.18, 0.0), (cx - pw * 0.5 - 0.16, 2.92, 0.0)], roof_tint)
            f.quad(roof_mat, [(cx, 4.18, 0.95), (cx + pw * 0.5 + 0.16, 2.92, 0.95), (cx + pw * 0.5 + 0.16, 2.92, 0.0), (cx, 4.18, 0.0)], roof_tint)
            f.box("ashlar", cx - 0.82, cx + 0.82, 0.0, 2.48, 0.85, 0.92, ASHLAR_COL, "flrt")
            f.rect("wood", cx - 0.68, cx + 0.68, 0.05, 2.38, 0.93, (.14, .08, .04))
            # Tall rose / triplet lancet window above entrance.
            if (rel_eaves + (rise * 0.65 if is_gable else 0.0)) > 6.5:
                _gothic_lancet(f, cx, 4.45, min(2.1, w * 0.24), min(3.4, (rel_eaves + (rise * 0.5 if is_gable else 0)) - 4.9), ASHLAR_COL)
            if w > 8.5:
                for su in (w * 0.20, w * 0.80):
                    _gothic_lancet(f, su, 1.55, 1.15, min(2.9, min(zp, zq) - 2.1), ASHLAR_COL)
            if sign:
                # Church noticeboard beside the porch.
                nu = min(w - 1.2, cx + pw * 0.5 + 1.1)
                f.box("wood", nu - 0.72, nu + 0.72, 1.25, 2.05, 0.0, 0.08, (.02, .05, .03), "flrtb")
                _draw_sign_quad(f, sign, nu, 1.65, 0.088, 1.30, 0.40, GOLD)
        elif idx in info["front_idxs"] or idx in info["return_idxs"] or info["d_route"] < 26.0:
            n_w = max(1, round(w / 4.4))
            for i in range(n_w):
                wu = w * (i + 0.5) / n_w
                wh = min(2.8, min(zp, zq) - 2.0)
                if wh > 1.2:
                    _gothic_lancet(f, wu, 1.45, min(1.25, w / n_w - 1.2), wh, ASHLAR_COL)


def _build_station(batch, bid, poly, pts, info, tags, ground, eaves, ridge, angle):
    """Farncombe railway station: Victorian red-brick station house, stone lintels, slate roof & entrance canopy."""
    rng = random.Random(bid)
    rel_eaves = max(eaves - ground, 4.2)
    rel_ridge = max(ridge - ground, rel_eaves + 2.6)
    eaves, ridge = ground + rel_eaves, ground + rel_ridge
    wall_mat, wall_tint = "brick_red", (.96, .76, .66)
    roof_mat, roof_tint = "slate", (.76, .78, .82)
    trim = CREAM

    z_fn, axis, across, middle, half, rise, hip_data = _build_roof_and_shells(
        batch, poly, pts, info, ground, eaves, ridge, angle, wall_mat, wall_tint,
        roof_mat, roof_tint, trim, rng, roof_kind="gable", chimney_mode="standard"
    )
    sign = sign_atlas.get_building_sign(f"suburb:{bid}")
    station_cands = list(info["front_idxs"]) + list(info["return_idxs"])
    primary_front = max(station_cands, key=lambda i: info["edges"][i][2]) if station_cands else -1

    for idx, (p, q, w, mid, out) in enumerate(info["edges"]):
        if w < 0.08:
            continue
        f = Frame(batch, p, q - p, ground)
        zp, zq = float(z_fn(p)[0]) - ground, float(z_fn(q)[0]) - ground
        dp, dq = float(p @ across - middle), float(q @ across - middle)
        is_gable = (rise > 0.40 and dp * dq < 0)
        tops = [(0.0, zp), (w, zq)]
        if is_gable:
            tops.insert(1, (w * dp / (dp - dq), rel_eaves + rise))
        f.polygon(wall_mat, [(0.0, -0.6), (w, -0.6), *tops[::-1]], 0.0, wall_tint)
        if not is_gable and abs(zp - rel_eaves) < 0.3 and abs(zq - rel_eaves) < 0.3:
            _eaves_and_gutter(f, w, rel_eaves, rise, half, roof_mat, roof_tint, trim, has_roof_skirt=True)
        if idx == primary_front and w > 6.0:
            # Station canopy + rhythmic Victorian arched/lintelled ticket-office windows + station nameboard.
            f.quad("slate", [(0.4, 3.05, 1.55), (w - 0.4, 3.05, 1.55), (w - 0.4, 3.65, 0.0), (0.4, 3.65, 0.0)], (.74, .76, .80))
            f.box("plain", 0.4, w - 0.4, 2.86, 3.05, 1.50, 1.56, trim, "fb")
            n_cols = max(3, round(w / 3.8))
            for i in range(n_cols):
                cu = w * (i + 0.5) / n_cols
                if i == n_cols // 2:
                    f.box("paint", cu - 1.1, cu + 1.1, 0.0, 2.45, 0.0, 0.05, (.01, .03, .08), "flrt")
                    f.rect("glass", cu - 0.95, cu + 0.95, 0.12, 2.35, 0.06, (.92, .95, .98), [(0, 0), (1, 0), (1, 1), (0, 1)], 0.0)
                else:
                    _window_in_opening(f, cu - 0.65, cu + 0.65, 0.95, 2.55, "sash", trim, STONE_SILL, "stone", wall_mat, rng, recessed=False)
            if sign:
                f.box("paint", w * 0.5 - 2.1, w * 0.5 + 2.1, 3.12, 3.62, 1.54, 1.62, (.01, .03, .08), "flrtb")
                _draw_sign_quad(f, sign, w * 0.5, 3.37, 1.628, 3.8, 0.34, WHITE)
        elif w >= 3.2 and idx in station_cands:
            _window_in_opening(f, w * 0.5 - 0.6, w * 0.5 + 0.6, 0.95, 2.50, "sash", trim, STONE_SILL, "stone", wall_mat, rng, recessed=False)


def _build_commercial(batch, bid, poly, pts, info, tags, ground, eaves, ridge, angle):
    """Commercial, retail, fire station, garages, offices, care home and community halls."""
    rng = random.Random(bid * 23 + 11)
    amenity = tags.get("amenity", "")
    shop = tags.get("shop", "")
    name = tags.get("name", "")
    is_fire = amenity == "fire_station"
    is_garage_shop = shop in ("car", "car_repair")
    is_super = shop in ("supermarket", "doityourself", "alcohol", "trade") or tags.get("building") in ("retail", "commercial")
    is_institutional = amenity in ("social_facility", "library", "community_centre") or tags.get("office") or "White House" in name

    rel_eaves = max(eaves - ground, 3.2)
    rel_ridge = max(ridge - ground, rel_eaves + 0.5)
    eaves, ridge = ground + rel_eaves, ground + rel_ridge

    if "White House" in name:
        wall_mat, wall_tint = "render", (.96, .95, .92)
    elif is_fire or is_institutional:
        wall_mat, wall_tint = "brick_red", (.96, .78, .68)
    elif is_super:
        wall_mat, wall_tint = "brick_old", (.94, .84, .74)
    else:
        wall_mat, wall_tint = "brick_old", (.92, .84, .76)

    roof_mat = "tiles" if (is_institutional or is_fire) else "slate"
    roof_tint = (.84, .72, .64) if roof_mat == "tiles" else (.76, .78, .82)
    roof_kind = "flat" if (rel_ridge - rel_eaves < 0.9 or is_fire) else "gable"
    trim = WHITE if is_institutional else DARK_GREY

    z_fn, axis, across, middle, half, rise, hip_data = _build_roof_and_shells(
        batch, poly, pts, info, ground, eaves, ridge, angle, wall_mat, wall_tint,
        roof_mat, roof_tint, trim, rng, roof_kind=roof_kind, chimney_mode="none"
    )

    sign = sign_atlas.get_building_sign(f"suburb:{bid}")
    primary_front = info["front_idxs"][0] if info["front_idxs"] else -1

    for idx, (p, q, w, mid, out) in enumerate(info["edges"]):
        if w < 0.08:
            continue
        f = Frame(batch, p, q - p, ground)
        zp, zq = float(z_fn(p)[0]) - ground, float(z_fn(q)[0]) - ground
        dp, dq = float(p @ across - middle), float(q @ across - middle)
        is_gable = (hip_data is None and rise > 0.40 and dp * dq < 0)
        tops = [(0.0, zp), (w, zq)]
        if is_gable:
            tops.insert(1, (w * dp / (dp - dq), rel_eaves + rise))
        f.polygon(wall_mat, [(0.0, -0.6), (w, -0.6), *tops[::-1]], 0.0, wall_tint)
        if info["party"][idx]:
            continue
        if rise > 0.40 and not is_gable and abs(zp - rel_eaves) < 0.3 and abs(zq - rel_eaves) < 0.3:
            _eaves_and_gutter(f, w, rel_eaves, rise, half, roof_mat, roof_tint, trim, has_roof_skirt=True)
        elif roof_kind == "flat":
            f.box("metal", 0.0, w, rel_eaves - 0.14, rel_eaves + 0.14, -0.04, 0.08, DARK_GREY, "flrtb")

        is_front = idx in info["front_idxs"]
        is_return = idx in info["return_idxs"]
        is_long_side = (not is_front and not is_return and w >= 7.5 and info["d_route"] < 24.0)
        if not (is_front or is_return or is_long_side) or w < 3.2:
            continue

        if is_fire and idx == primary_front:
            # Red fire-engine appliance bay doors + fascia sign.
            bays = max(2, min(3, int(w / 4.2)))
            for i in range(bays):
                cu = w * (i + 0.5) / bays
                bw = min(3.2, w / bays - 0.8)
                f.box("paint", cu - bw * 0.5, cu + bw * 0.5, 0.0, min(2.65, rel_eaves - 0.35), 0.0, 0.04, (.42, .018, .016), "flrt")
                f.rect("glass", cu - bw * 0.42, cu + bw * 0.42, 1.55, 2.25, 0.05, (.92, .95, .98))
            if sign:
                f.box("paint", 0.4, w - 0.4, rel_eaves - 0.30, rel_eaves + 0.16, 0.0, 0.08, (.38, .015, .015), "flrtb")
                _draw_sign_quad(f, sign, w * 0.5, rel_eaves - 0.07, 0.088, min(w - 1.2, 6.5), 0.32, WHITE)
        elif is_garage_shop and idx == primary_front:
            # Service bay roller doors + office glazing + garage fascia.
            bays = max(2, min(4, int(w / 3.8)))
            for i in range(bays):
                cu = w * (i + 0.5) / bays
                bw = min(2.9, w / bays - 0.65)
                if i == 0:
                    f.rect("inside", cu - bw * 0.5, cu + bw * 0.5, 0.45, 2.55, 0.015, (.18, .17, .15))
                    f.rect("shopglass", cu - bw * 0.5, cu + bw * 0.5, 0.45, 2.55, 0.03)
                    f.box("paint", cu - bw * 0.5, cu + bw * 0.5, 0.0, 0.45, 0.0, 0.05, DARK_GREY, "ft")
                else:
                    _garage_door(f, cu - bw * 0.5, cu + bw * 0.5, 0.0, min(2.75, rel_eaves - 0.35), (.20, .21, .23), DARK_GREY)
            if sign:
                f.box("paint", 0.3, w - 0.3, min(rel_eaves - 0.45, 2.95), min(rel_eaves + 0.05, 3.55), 0.0, 0.08, (.015, .04, .14), "flrtb")
                _draw_sign_quad(f, sign, w * 0.5, min(rel_eaves - 0.20, 3.25), 0.088, min(w - 1.0, 7.0), 0.38, WHITE)
        elif is_super and (idx in info["front_idxs"] or idx in info["return_idxs"]):
            # Supermarket / showroom glazed frontage with warm lit interior backing + bold fascia band.
            fascia_col = (.01, .16, .24) if "Co-op" in name else ((.16, .01, .03) if "Majestic" in name else (.01, .06, .16))
            fh0, fh1 = min(rel_eaves - 0.65, 2.75), min(rel_eaves + 0.05, 3.45)
            f.box("paint", 0.0, w, fh0, fh1, 0.0, 0.09, fascia_col, "flrtb")
            f.box("paint", 0.0, w, 0.0, 0.42, 0.0, 0.05, DARK_GREY, "ft")
            n_p = max(2, round(w / 2.2))
            for i in range(n_p):
                u0, u1 = w * i / n_p + 0.12, w * (i + 1) / n_p - 0.12
                f.rect("inside", u0, u1, 0.42, fh0 - 0.04, 0.012, (.22, .20, .17))
                f.rect("shopglass", u0, u1, 0.42, fh0 - 0.04, 0.025)
                f.box("metal", u0 - 0.06, u0 + 0.04, 0.42, fh0, 0.0, 0.06, DARK_GREY, "flr")
            if sign and idx == primary_front:
                _draw_sign_quad(f, sign, w * 0.5, (fh0 + fh1) * 0.5, 0.098, min(w - 1.0, 7.5), 0.42, WHITE)
        else:
            # Rhythmic institutional / office windows (care home, day centre, White House, library).
            lvls = max(1, min(3, round(min(zp, zq) / 2.85)))
            cols = max(2, round(w / 3.0))
            storey = min(zp, zq) / lvls
            if lvls >= 2 and wall_mat.startswith("brick"):
                f.box("plain", 0.0, w, storey - 0.06, storey + 0.07, 0.0, 0.055, STONE_SILL, "ftb")
            for lvl in range(lvls):
                wv0 = lvl * storey + 0.85
                wh = min(1.38, storey - 0.95)
                if wv0 + wh + 0.25 > min(zp, zq):
                    continue
                for ci in range(cols):
                    cu = w * (ci + 0.5) / cols
                    if lvl == 0 and idx == primary_front and ci == cols // 2:
                        _front_porch(f, cu - 0.72, cu + 0.72, 0.0, "edwardian" if wall_mat == "render" else "modern",
                                     wall_mat, wall_tint, trim, (.014, .026, .075), roof_mat, roof_tint, rng)
                    else:
                        ww = min(1.45, w / cols - 0.75)
                        _window_in_opening(f, cu - ww * 0.5, cu + ww * 0.5, wv0, wv0 + wh,
                                           "sash" if "White House" in name else "wide_casement", trim, STONE_SILL,
                                           "stone" if wall_mat.startswith("brick") else "none", wall_mat, rng, recessed=False)
            if idx == primary_front and sign and w > 4.0:
                f.box("paint", w * 0.5 - 1.6, w * 0.5 + 1.6, 2.55, 3.02, 0.0, 0.06, (.02, .035, .05), "flrtb")
                _draw_sign_quad(f, sign, w * 0.5, 2.78, 0.068, 2.9, 0.30, WHITE)


def _build_garage_block(batch, bid, poly, pts, info, ground, eaves, ridge, angle):
    """Low brick garage block or outbuilding with up-and-over doors."""
    rng = random.Random(bid)
    rel_eaves = float(np.clip(eaves - ground, 2.35, 3.0))
    rel_ridge = max(ridge - ground, rel_eaves + 0.2)
    eaves, ridge = ground + rel_eaves, ground + rel_ridge
    wall_mat, wall_tint = "brick_old", (.90, .82, .74)
    z_fn, axis, across, middle, half, rise, _ = _build_roof_and_shells(
        batch, poly, pts, info, ground, eaves, ridge, angle, wall_mat, wall_tint,
        "tiles", (.80, .74, .68), WHITE, rng, roof_kind="flat" if rel_ridge - rel_eaves < 0.7 else "gable", chimney_mode="none"
    )
    primary_front = info["front_idxs"][0] if info["front_idxs"] else -1
    for idx, (p, q, w, mid, out) in enumerate(info["edges"]):
        if w < 0.08:
            continue
        f = Frame(batch, p, q - p, ground)
        zp, zq = float(z_fn(p)[0]) - ground, float(z_fn(q)[0]) - ground
        f.polygon(wall_mat, [(0.0, -0.6), (w, -0.6), (w, zq), (0.0, zp)], 0.0, wall_tint)
        if idx == primary_front and w >= 2.6:
            n_doors = max(1, int(w / 2.85))
            for i in range(n_doors):
                cu = w * (i + 0.5) / n_doors
                dw = min(2.30, w / n_doors - 0.35)
                _garage_door(f, cu - dw * 0.5, cu + dw * 0.5, 0.0, min(2.08, rel_eaves - 0.25), rng.choice(GARAGE_COLS), WHITE)


def build(batch, poly, ground, eaves, ridge, angle, seed):
    """
    Build a detailed suburban/village house, shop, flat block, supermarket, office, pub or chapel if `seed`
    is a near building (within 45 m of a driven route, or 75 m for large footprints > 450 m2).
    """
    ctx = get_context()
    entry = ctx["by_id"].get(seed)
    if entry is None:
        return False
    orig_poly, b, d_route = entry
    if seed in ctx["slabs_ids"]:
        return False
    # Never override a clipped High Street back fragment.
    if abs(poly.area - orig_poly.area) > max(4.0, orig_poly.area * 0.25):
        return False

    sp = poly if poly.exterior.is_ccw else Polygon(poly.exterior.coords[::-1])
    pts = np.array(sp.exterior.coords)[:-1]
    if len(pts) < 3:
        return False

    tags = ctx["eff_tags"].get(seed, b["tags"])
    cluster = ctx["cluster_of"][seed]
    info = _classify_edges(ctx, seed, sp, pts)
    archetype = _classify_archetype(ctx, seed, sp, b, tags, info["street_name"], cluster)
    if archetype not in VALID_ARCHETYPES:
        raise ValueError(f"Unknown house archetype: {archetype!r}")

    if archetype == "shop":
        if _build_shop(batch, seed, sp, pts, info, cluster, tags, ground, eaves, ridge, angle):
            return True
        archetype = "victorian_terrace"

    if archetype in ("college", "grand"):
        college.build(batch, seed, sp, pts, ground, eaves, ridge, angle, stone=archetype == "college")
    elif archetype == "pub":
        _build_pub(batch, seed, sp, pts, info, tags, ground, eaves, ridge, angle)
    elif archetype == "church":
        _build_church(batch, seed, sp, pts, info, tags, ground, eaves, ridge, angle)
    elif archetype == "station":
        _build_station(batch, seed, sp, pts, info, tags, ground, eaves, ridge, angle)
    elif archetype == "supermarket":
        modern.build_supermarket(batch, seed, sp, pts, info, tags, ground, eaves, ridge, angle)
    elif archetype == "modern_office":
        modern.build_modern_office(batch, seed, sp, pts, info, tags, ground, eaves, ridge, angle)
    elif archetype == "historic_club":
        modern.build_historic_club(batch, seed, sp, pts, info, tags, ground, eaves, ridge, angle)
    elif archetype == "modern_townhouse":
        modern.build_modern_townhouse(batch, seed, sp, pts, info, cluster, ground, eaves, ridge, angle)
    elif archetype == "flats":
        modern.build_modern_flats(batch, seed, sp, pts, info, tags, ground, eaves, ridge, angle)
    elif archetype == "commercial":
        _build_commercial(batch, seed, sp, pts, info, tags, ground, eaves, ridge, angle)
    elif archetype == "garage":
        _build_garage_block(batch, seed, sp, pts, info, ground, eaves, ridge, angle)
    else:
        _build_residential(batch, seed, sp, pts, info, cluster, ground, eaves, ridge, angle, archetype)
    return True
