"""Make contact sheets of the downloaded images, one set per class, for a quick manual check.

Usage:
    python src/review_sheets.py
    python src/review_sheets.py --new-only   # only images that are not on earlier sheets
    python src/review_sheets.py --kept       # only images NOT in drop.txt, to check the final set
Writes data/review/<class>_<n>.jpg and index.csv (sheet, number on the sheet, file). Bad images are then listed in data/review/drop.txt
(one path per line, like tongs/wc_1234.jpg).
"""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw

from sources import CLASSES, USED_SOURCES


def load_ok(raw):
    rows = []
    for meta in sorted(raw.glob("*_meta.csv")):
        for r in csv.DictReader(open(meta, encoding="utf-8")):
            if r["status"] == "ok" and r["source"] in USED_SOURCES and (raw / r["file"]).exists():
                rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/review")
    ap.add_argument("--cols", type=int, default=10)
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--size", type=int, default=130)
    ap.add_argument("--new-only", action="store_true")
    ap.add_argument("--kept", action="store_true")
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_ok(raw)
    seen = set()
    index_path = out / "index.csv"
    if args.new_only and index_path.exists():
        seen = {r["file"] for r in csv.DictReader(open(index_path, encoding="utf-8"))}
    prefix = "new_" if args.new_only else ""
    if args.kept:
        drop_path = out / "drop.txt"
        dropped = {line.split("#")[0].strip() for line in open(drop_path, encoding="utf-8")} if drop_path.exists() else set()
        rows = [r for r in rows if r["file"] not in dropped]
        seen, prefix = set(), "kept_"
    index = []
    per_sheet = args.cols * args.rows
    T = args.size
    for cls in CLASSES:
        files = sorted({r["file"] for r in rows if r["class"] == cls} - seen)
        for s in range(0, len(files), per_sheet):
            chunk = files[s:s + per_sheet]
            name = f"{prefix}{cls}_{s // per_sheet + 1:02d}"
            sheet = Image.new("RGB", (args.cols * (T + 6), args.rows * (T + 22)), "white")
            d = ImageDraw.Draw(sheet)
            for i, f in enumerate(chunk):
                im = Image.open(raw / f).convert("RGB")
                im.thumbnail((T, T))
                x = (i % args.cols) * (T + 6)
                y = (i // args.cols) * (T + 22)
                sheet.paste(im, (x + (T - im.size[0]) // 2, y + 20))
                d.text((x + 2, y + 4), str(s + i), fill="black")
                index.append({"sheet": name, "n": s + i, "class": cls, "file": f})
            sheet.save(out / f"{name}.jpg", quality=85)
        print(f"{cls:14s} {len(files)} images")
    if args.kept:
        return
    new_file = not (args.new_only and index_path.exists())
    with open(index_path, "w" if new_file else "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["sheet", "n", "class", "file"])
        if new_file:
            w.writeheader()
        w.writerows(index)
    drop = out / "drop.txt"
    if not drop.exists():
        drop.write_text("# one bad image per line, like: tongs/wc_1234.jpg\n", encoding="utf-8")


if __name__ == "__main__":
    main()
