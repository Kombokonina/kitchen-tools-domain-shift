"""Download training images from Openverse (CC0, Public Domain, CC BY, CC BY-SA).

Anonymous Openverse limits: 20 requests per minute and 200 per day,
and only the first 240 results of a search. This script makes at most
--max-requests API calls and waits between them. The images themselves
come from their original hosts (mostly Flickr and Wikimedia).

Usage:
    python src/fetch_openverse.py
"""
import argparse
import csv
import json
import time
from pathlib import Path

import requests

from download import fetch_image
from sources import CLASSES, META_FIELDS, QUERIES, USER_AGENT

API = "https://api.openverse.org/v1/images/"
LICENSES = "cc0,pdm,by,by-sa"


def api_get(session, params, counter):
    for _ in range(4):
        r = session.get(API, params=params, timeout=40)
        counter[0] += 1
        if r.status_code == 429:
            wait = int(r.headers.get("Retry-After", "60"))
            print(f"  rate limit, waiting {wait} s")
            time.sleep(wait + 1)
            continue
        if r.status_code in (400, 401):
            return None
        r.raise_for_status()
        return r.json()
    raise SystemExit("Openverse keeps refusing (429). Try again later.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--max-requests", type=int, default=150)
    ap.add_argument("--pages", type=int, default=12, help="pages of 20 per class")
    ap.add_argument("--sleep", type=float, default=3.5)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "openverse_meta.csv"
    done = set()
    if meta_path.exists():
        for row in csv.DictReader(open(meta_path, encoding="utf-8")):
            done.add((row["class"], row["id"]))
    new_file = not meta_path.exists()
    meta_f = open(meta_path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(meta_f, fieldnames=META_FIELDS)
    if new_file:
        writer.writeheader()

    state_path = out / "openverse_pages.json"
    pages_done = set(json.load(open(state_path))) if state_path.exists() else set()

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    counter = [0]

    for cls in CLASSES:
        (out / cls).mkdir(exist_ok=True)
        queries = QUERIES[cls]
        pages_per_query = max(1, args.pages // len(queries))
        got = 0
        for q in queries:
            for page in range(1, pages_per_query + 1):
                page_key = f"{cls}|{q}|{page}"
                if page_key in pages_done:
                    continue
                if counter[0] >= args.max_requests:
                    print("request budget used up, stopping. Run again tomorrow to continue.")
                    meta_f.close()
                    return
                params = {"q": q, "license": LICENSES, "page_size": 20, "page": page, "mature": "false",
                          "excluded_source": "wikimedia"}
                data = api_get(session, params, counter)
                time.sleep(args.sleep)
                pages_done.add(page_key)
                last = (not data or not data.get("results")
                        or page >= (data.get("page_count") or 0))
                if last:
                    for later in range(page + 1, pages_per_query + 1):
                        pages_done.add(f"{cls}|{q}|{later}")
                json.dump(sorted(pages_done), open(state_path, "w"))
                if not data or not data.get("results"):
                    break
                for item in data["results"]:
                    key = (cls, item["id"])
                    if key in done:
                        continue
                    done.add(key)
                    fname = f"ov_{item['id']}.jpg"
                    status = fetch_image(session, item["url"], out / cls / fname)
                    if status == "ok":
                        got += 1
                    writer.writerow({
                        "class": cls, "query": q, "source": "openverse/" + str(item.get("source", "")),
                        "id": item["id"], "title": (item.get("title") or "")[:200],
                        "creator": item.get("creator") or "",
                        "license": f"{item.get('license', '')} {item.get('license_version') or ''}".strip(),
                        "license_url": item.get("license_url") or "",
                        "landing_url": item.get("foreign_landing_url") or "",
                        "image_url": item.get("url") or "", "category": item.get("category") or "",
                        "width": item.get("width") or "", "height": item.get("height") or "",
                        "file": f"{cls}/{fname}" if status == "ok" else "", "status": status,
                    })
                meta_f.flush()
                if last:
                    break
        print(f"{cls:14s} +{got} images   (API requests so far: {counter[0]})")
    meta_f.close()
    print("done")


if __name__ == "__main__":
    main()
