"""Download openly licensed reference photos from Wikimedia Commons into refs/ (not committed)."""
import json, re, sys, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php?"
UA = {"User-Agent": "driving-game-dev/0.1"}
ROOT = Path(__file__).resolve().parent.parent / "refs"
INFO = dict(prop="imageinfo", iiprop="url|size|extmetadata", iiextmetadatafilter="LicenseShortName|Artist", iiurlwidth=1280)


def fetch(url, attempts=6):
    """GET a URL at a polite rate, waiting as long as the server asks when it rate-limits us."""
    for attempt in range(attempts):
        time.sleep(3)
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
        except urllib.error.HTTPError as err:
            if err.code != 429 or attempt == attempts - 1:
                raise
            wait = err.headers.get("Retry-After", "")
            time.sleep(int(wait) if wait.isdigit() else 60 * (attempt + 1))


def query(**params):
    """Return every page, following the API's continuation (it only fills in 50 imageinfos per response)."""
    params.update(format="json", action="query")
    pages, cont = {}, {}
    while True:
        res = json.loads(fetch(API + urllib.parse.urlencode({**params, **cont})))
        for key, page in res.get("query", {}).get("pages", {}).items():
            pages.setdefault(key, {}).update(page)
        cont = res.get("continue")
        if not cont or len(pages) >= 200:
            return [p for p in pages.values() if "imageinfo" in p]


def save(pages, folder):
    out = ROOT / folder
    out.mkdir(parents=True, exist_ok=True)
    credits = []
    for page in pages:
        info = page["imageinfo"][0]
        if not urllib.parse.urlparse(info["url"]).path.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        name = re.sub(r"[^A-Za-z0-9]+", "_", page["title"][5:].rsplit(".", 1)[0])[:80] + ".jpg"
        meta = info.get("extmetadata", {})
        credits.append(dict(file=name, title=page["title"], page=info["descriptionurl"],
                            licence=meta.get("LicenseShortName", {}).get("value"),
                            author=re.sub("<[^>]+>", "", meta.get("Artist", {}).get("value", ""))))
        if not (out / name).exists():
            (out / name).write_bytes(fetch(info.get("thumburl") or info["url"]))
    if not credits:
        raise RuntimeError(f"no usable images found for {folder}")
    (out / "credits.json").write_text(json.dumps(credits, indent=1))
    print(folder, len(credits))
    return [c["file"] for c in credits]


EX90_SETS = ("MY2026", "Crystal White", "Ultra SPA2 Dawn", "Twin Motor Plus", "DSC 7813", "DSC 7862", "LiDAR developed")



def ex90():
    found = query(generator="categorymembers", gcmtitle="Category:Volvo EX90", gcmtype="file", gcmlimit=100, **INFO)
    found += query(generator="search", gsrsearch="Volvo EX90", gsrnamespace=6, gsrlimit=60, **INFO)
    unique = {p["title"]: p for p in found if any(s in p["title"] for s in EX90_SETS)}
    return sorted(unique.values(), key=lambda p: [s in p["title"] for s in EX90_SETS], reverse=True)


def highstreet():
    return query(generator="geosearch", ggscoord="51.1856|-0.6130", ggsradius=380, ggslimit=150, ggsnamespace=6, **INFO)


def church():
    found = query(generator="search", gsrsearch="Godalming parish church St Peter Paul", gsrnamespace=6, gsrlimit=30, **INFO)
    return [p for p in found if "Godalming" in p["title"]]


def town():
    """Bridge Street and the streets around the route."""
    return query(generator="geosearch", ggscoord="51.1868|-0.6092", ggsradius=260, ggslimit=60, ggsnamespace=6, **INFO)


if __name__ == "__main__":
    for name in sys.argv[1:] or ("ex90", "highstreet"):
        save(dict(ex90=ex90, highstreet=highstreet, church=church, town=town)[name](), name)
