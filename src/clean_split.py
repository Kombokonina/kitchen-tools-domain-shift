"""Clean the downloaded images and split them into train and val.

Steps:
  1. keep downloaded files, minus those listed in data/review/drop.txt
  2. drop images that came up for two different classes
  3. drop exact duplicates (same MD5)
  4. group near-duplicates (pHash distance <= 8), images by the same author and
     numbered series with the same title (like "Fork (AM 2267-16)"), so that a group
     never sits in both train and val; keep at most --max-per-group images per group
  5. check that no web image is a near-copy of a test photo (leakage_check.txt)
  6. StratifiedGroupKFold, one fold (about 20%) becomes val

Usage:
    python src/clean_split.py
"""
import argparse
import csv
import hashlib
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from sources import CLASSES, USED_SOURCES


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def phash(path):
    return imagehash.phash(Image.open(path).convert("RGB"))


NO_AUTHOR = re.compile(r"unknown|anonym|not credited|unbekannt|inconnu|неизвест|^n/?a$|^none$")


def series_key(title):
    """'File:Fork (AM 2267-16).jpg' -> 'fork am': same title without numbers."""
    t = re.sub(r"^file:|\.\w+$", "", title.strip().lower())
    return re.sub(r"[\W\d_]+", " ", t).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--drop", default="data/review/drop.txt")
    ap.add_argument("--testset", default="testset/images")
    ap.add_argument("--out", default="data/splits.csv")
    ap.add_argument("--near", type=int, default=8)
    ap.add_argument("--max-per-group", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    raw = Path(args.raw)

    dropped = set()
    if Path(args.drop).exists():
        for line in open(args.drop, encoding="utf-8"):
            line = line.split("#")[0].strip().replace("\\", "/")
            if line:
                dropped.add(line)

    rows = []
    for meta in sorted(raw.glob("*_meta.csv")):
        for r in csv.DictReader(open(meta, encoding="utf-8")):
            if (r["status"] == "ok" and r["source"] in USED_SOURCES and (raw / r["file"]).exists()
                    and r["file"] not in dropped):
                rows.append(r)
    print(f"downloaded and not dropped by hand: {len(rows)}")

    # 2. same source id under two classes
    classes_of = defaultdict(set)
    for r in rows:
        classes_of[(r["source"], r["id"])].add(r["class"])
    rows = [r for r in rows if len(classes_of[(r["source"], r["id"])]) == 1]

    # 3. exact duplicates
    by_md5 = defaultdict(list)
    for r in rows:
        r["md5"] = md5(raw / r["file"])
        by_md5[r["md5"]].append(r)
    kept = []
    for group in by_md5.values():
        if len({r["class"] for r in group}) > 1:
            continue
        kept.append(group[0])
    n_exact = len(rows) - len(kept)
    rows = kept

    # 4. near-duplicates and same author
    hashes = [phash(raw / r["file"]) for r in rows]
    bits = np.array([h.hash.flatten() for h in hashes], dtype=np.uint8)
    uf = UnionFind(len(rows))
    for i in range(len(rows)):
        dist = (bits[i + 1:] != bits[i]).sum(axis=1)
        for j in np.nonzero(dist <= args.near)[0]:
            uf.union(i, i + 1 + int(j))
    by_author = defaultdict(list)
    for i, r in enumerate(rows):
        author = r["creator"].strip().lower()
        if author and not NO_AUTHOR.search(author):
            by_author[(r["source"], author)].append(i)
    by_series = defaultdict(list)
    for i, r in enumerate(rows):
        key = series_key(r["title"])
        if key:
            by_series[(r["source"], key)].append(i)
    for idx in list(by_author.values()) + list(by_series.values()):
        for j in idx[1:]:
            uf.union(idx[0], j)
    groups = [uf.find(i) for i in range(len(rows))]
    group_classes = defaultdict(set)
    for g, r in zip(groups, rows):
        group_classes[g].add(r["class"])
    mixed_near = 0
    keep_idx = []
    for i, (g, r) in enumerate(zip(groups, rows)):
        # near-copies of one picture under two labels are ambiguous: drop them
        twins = [j for j in range(len(rows)) if j != i and groups[j] == g and rows[j]["class"] != r["class"]
                 and (bits[j] != bits[i]).sum() <= args.near] if len(group_classes[g]) > 1 else []
        if twins:
            mixed_near += 1
            continue
        keep_idx.append(i)
    # at most --max-per-group images per group and class, so one museum series cannot fill a class
    rng = random.Random(args.seed)
    members = defaultdict(list)
    for i in keep_idx:
        members[(groups[i], rows[i]["class"])].append(i)
    capped = []
    for idx in members.values():
        capped += idx if len(idx) <= args.max_per_group else rng.sample(idx, args.max_per_group)
    n_capped = len(keep_idx) - len(capped)
    keep_idx = sorted(capped)
    rows = [rows[i] for i in keep_idx]
    groups = [groups[i] for i in keep_idx]
    bits = bits[keep_idx]
    print(f"exact duplicates removed: {n_exact}, near-copies with two labels removed: {mixed_near}, "
          f"over the group cap: {n_capped}")

    # 5. leakage check against the phone test set
    test_files = sorted(Path(args.testset).glob("*.jpg"))
    lines = [f"web images: {len(rows)}, test photos: {len(test_files)}, threshold: pHash distance <= 10"]
    hits = 0
    for tf in test_files:
        tb = phash(tf).hash.flatten().astype(np.uint8)
        dist = (bits != tb).sum(axis=1)
        for j in np.nonzero(dist <= 10)[0]:
            hits += 1
            lines.append(f"{tf.name}  {rows[j]['file']}  distance={int(dist[j])}")
    lines.append(f"pairs found: {hits}")
    Path("leakage_check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"leakage check: {hits} close pairs (see leakage_check.txt)")

    # 6. split by groups
    y = np.array([CLASSES.index(r["class"]) for r in rows])
    g = np.array(groups)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    _, val_idx = next(sgkf.split(np.zeros(len(y)), y, g))
    val = set(val_idx.tolist())

    fields = ["file", "label", "split", "group", "source", "id", "creator", "license", "landing_url"]
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for i, r in enumerate(rows):
            w.writerow({"file": r["file"], "label": r["class"], "split": "val" if i in val else "train",
                        "group": int(groups[i]), "source": r["source"], "id": r["id"], "creator": r["creator"],
                        "license": r["license"], "landing_url": r["landing_url"]})

    cnt = Counter((r["class"], "val" if i in val else "train") for i, r in enumerate(rows))
    print(f"\n{'class':14s} {'train':>6s} {'val':>5s}")
    for c in CLASSES:
        print(f"{c:14s} {cnt[(c, 'train')]:6d} {cnt[(c, 'val')]:5d}")
    print(f"total {len(rows)}  ->  {args.out}")


if __name__ == "__main__":
    main()
