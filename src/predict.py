"""Demo: say which kitchen tool is in a photo.

Usage:
    python src/predict.py photo.jpg
    python src/predict.py folder_with_photos
Downloads the trained weights on first use (link in weights.json).
"""
import argparse
import json
import urllib.request
from pathlib import Path

import torch

from data import eval_transform, load_rgb
from models import load_model
from sources import CLASSES

ROOT = Path(__file__).resolve().parent.parent
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".heic"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+", help="photos or folders")
    ap.add_argument("--run", help="run folder name, default from weights.json")
    args = ap.parse_args()

    info = json.load(open(ROOT / "weights.json"))
    run_dir = ROOT / "runs" / (args.run or info["run_id"])
    if not (run_dir / "best.pt").exists():
        print("downloading weights ...")
        urllib.request.urlretrieve(info["url"], run_dir / "best.pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_model(run_dir, device)
    t = json.load(open(run_dir / "temperature.json"))["temperature"]
    thr = json.load(open(run_dir / "threshold.json"))["threshold"]
    tf = eval_transform(cfg["img_size"])

    paths = []
    for p in map(Path, args.images):
        paths += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_TYPES) if p.is_dir() else [p]
    for path in paths:
        if path.suffix.lower() == ".heic":
            from pillow_heif import register_heif_opener
            register_heif_opener()
        x = tf(load_rgb(path)).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(x).float() / t, dim=1)[0].cpu()
        top = torch.topk(probs, 3)
        best, conf = CLASSES[top.indices[0]], float(top.values[0])
        answer = best if conf >= thr else f"not sure (maybe {best})"
        others = ", ".join(f"{CLASSES[i]} {float(v):.2f}" for v, i in zip(top.values[1:], top.indices[1:]))
        print(f"{path.name}: {answer}  [{best} {conf:.2f}; {others}]")
    print(f"(model {run_dir.name}; it answers only when confidence >= {thr:.3f}, the threshold chosen on validation)")


if __name__ == "__main__":
    main()
