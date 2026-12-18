"""Build the frozen test set from the original phone photos.

Reads testset/source_labels.csv (one row per original photo, keep=1 or 0)
and writes resized copies to testset/images/ plus testset/test_labels.csv.

Usage:
    python src/make_testset.py --originals ../originals
"""
import argparse
import csv
import hashlib
from pathlib import Path

from PIL import Image, ImageOps

GPS_TAG = 0x8825
ORIENTATION_TAG = 0x0112
EXIF_IFD = 0x8769


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_copy(src, dst, max_side):
    im = Image.open(src)
    icc = im.info.get("icc_profile")
    exif_ifd = dict(im.getexif().get_ifd(EXIF_IFD))
    im = ImageOps.exif_transpose(im)
    exif = im.getexif()
    if GPS_TAG in exif:
        del exif[GPS_TAG]
    exif[ORIENTATION_TAG] = 1
    # keep date, exposure and flash info
    ifd = exif.get_ifd(EXIF_IFD)
    ifd.clear()
    for k in (36867, 36868, 33434, 33437, 34855, 37385, 37386):
        if k in exif_ifd:
            ifd[k] = exif_ifd[k]
    im = im.convert("RGB")
    im.thumbnail((max_side, max_side))
    kwargs = {"quality": 92, "exif": exif.tobytes()}
    if icc:
        kwargs["icc_profile"] = icc
    im.save(dst, "JPEG", **kwargs)
    check = Image.open(dst).getexif()
    if GPS_TAG in check:
        raise SystemExit(f"GPS still present in {dst}")
    return im.size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--originals", required=True)
    ap.add_argument("--source", default="testset/source_labels.csv")
    ap.add_argument("--out", default="testset")
    ap.add_argument("--max-side", type=int, default=1024)
    args = ap.parse_args()

    out = Path(args.out)
    img_dir = out / "images"
    if img_dir.exists() and any(img_dir.iterdir()):
        raise SystemExit(f"{img_dir} is not empty. The test set must not be changed after it is pushed.")
    img_dir.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(open(args.source, encoding="utf-8")))
    keep = [r for r in rows if r["keep"] == "1"]
    order = {"lamp": 0, "dim": 1, "flash": 2, "dusk": 3}
    keep.sort(key=lambda r: (r["label"], order[r["light"]], int(r["shot"])))

    out_rows = []
    for r in keep:
        src = Path(args.originals) / r["original_file"]
        name = f"{r['label']}_{r['light']}_{r['shot']}.jpg"
        dst = img_dir / name
        if dst.exists():
            raise SystemExit(f"duplicate output name {name}")
        w, h = save_copy(src, dst, args.max_side)
        out_rows.append({
            "file": f"images/{name}", "label": r["label"], "light": r["light"], "shot": r["shot"],
            "background": r["background"], "angle": r["angle"], "item": r["item"], "state": r["state"],
            "original_file": r["original_file"], "taken": r["taken"],
            "sha256_original": sha256(src), "sha256_repo": sha256(dst),
            "width": w, "height": h, "note": r["note"],
        })

    with open(out / "test_labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)

    counts = {}
    for r in out_rows:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    print(f"wrote {len(out_rows)} images to {img_dir}")
    for k in sorted(counts):
        print(f"  {k:14s} {counts[k]}")


if __name__ == "__main__":
    main()
