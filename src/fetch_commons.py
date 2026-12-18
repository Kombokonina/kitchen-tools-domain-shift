"""Download training images from Wikimedia Commons (free licenses only).

Uses the official MediaWiki API: a file search per class, 500 px thumbnails
(500 is one of the standard Wikimedia thumbnail sizes; other sizes are rate-limited).

Usage:
    python src/fetch_commons.py --per-class 250
    python src/fetch_commons.py --extra     # second pass with EXTRA_QUERIES
"""
import argparse
import csv
import html
import re
import time
from pathlib import Path

import requests

from download import fetch_image
from sources import CLASSES, EXTRA_QUERIES, META_FIELDS, QUERIES, USER_AGENT

API = "https://commons.wikimedia.org/w/api.php"


def clean(text):
    return html.unescape(re.sub(r"<[^>]+>", "", text or "")).strip()[:200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--per-class", type=int, default=250)
    ap.add_argument("--classes", nargs="*", default=CLASSES)
    ap.add_argument("--extra", action="store_true", help="use EXTRA_QUERIES instead of QUERIES")
    args = ap.parse_args()
    queries = EXTRA_QUERIES if args.extra else QUERIES
    classes = [c for c in args.classes if c in queries]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "commons_meta.csv"
    done = set()
    if meta_path.exists():
        for row in csv.DictReader(open(meta_path, encoding="utf-8")):
            done.add((row["class"], row["id"]))
    new_file = not meta_path.exists()
    meta_f = open(meta_path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(meta_f, fieldnames=META_FIELDS)
    if new_file:
        writer.writeheader()

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    for cls in classes:
        (out / cls).mkdir(exist_ok=True)
        got = 0
        for q in queries[cls]:
            cont = {}
            while got < args.per_class:
                params = {
                    "action": "query", "format": "json", "formatversion": "2", "maxlag": "5",
                    "generator": "search", "gsrsearch": f"{q} filetype:bitmap", "gsrnamespace": "6",
                    "gsrlimit": "50", "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata",
                    "iiurlwidth": "500", "iiextmetadatafilter": "LicenseShortName|Artist|LicenseUrl",
                }
                params.update(cont)
                r = session.get(API, params=params, timeout=40)
                if r.status_code != 200:
                    print(f"  HTTP {r.status_code}, waiting 30 s")
                    time.sleep(30)
                    continue
                data = r.json()
                if "error" in data:
                    print("  API error:", data["error"].get("code"), "- waiting 10 s")
                    time.sleep(10)
                    continue
                pages = sorted(data.get("query", {}).get("pages", []), key=lambda p: p.get("index", 0))
                for p in pages:
                    if got >= args.per_class:
                        break
                    info = (p.get("imageinfo") or [{}])[0]
                    if info.get("mime") not in ("image/jpeg", "image/png", "image/webp"):
                        continue
                    key = (cls, str(p["pageid"]))
                    if key in done:
                        continue
                    done.add(key)
                    meta = info.get("extmetadata", {})
                    fname = f"wc_{p['pageid']}.jpg"
                    status = fetch_image(session, info.get("thumburl") or info.get("url"), out / cls / fname)
                    if status == "ok":
                        got += 1
                    writer.writerow({
                        "class": cls, "query": q, "source": "wikimedia_commons", "id": p["pageid"],
                        "title": p.get("title", "")[:200],
                        "creator": clean(meta.get("Artist", {}).get("value")),
                        "license": clean(meta.get("LicenseShortName", {}).get("value")),
                        "license_url": clean(meta.get("LicenseUrl", {}).get("value")),
                        "landing_url": info.get("descriptionurl", ""), "image_url": info.get("url", ""),
                        "category": "", "width": info.get("width", ""), "height": info.get("height", ""),
                        "file": f"{cls}/{fname}" if status == "ok" else "", "status": status,
                    })
                    time.sleep(0.5)
                meta_f.flush()
                if "continue" not in data:
                    break
                cont = data["continue"]
                time.sleep(1)
        print(f"{cls:14s} +{got} images")
    meta_f.close()
    print("done")


if __name__ == "__main__":
    main()
