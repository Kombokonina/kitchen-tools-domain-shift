"""Demo: say which kitchen tool is in a photo.

Usage:
    python src/predict.py photo.jpg
    python src/predict.py folder_with_photos
    python src/predict.py photo.jpg --threshold 0.5     # answer more often
    python src/predict.py photo.jpg --temperature 1     # no temperature scaling
    python src/predict.py photo.jpg --run scratch_main_s0
Downloads the trained weights on first use (from the GitHub release in weights.json).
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
    ap.add_argument("--threshold", type=float, help="answer only at this confidence or above (default: chosen on val)")
    ap.add_argument("--temperature", type=float, help="default: fitted on val; 1 = no scaling")
    args = ap.parse_args()
    if args.temperature is not None and args.temperature <= 0:
        ap.error("--temperature must be above 0")
    paths = []
    for p in map(Path, args.images):
        if not p.exists():
            ap.error(f"not found: {p}")
        paths += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_TYPES) if p.is_dir() else [p]

    info = json.load(open(ROOT / "weights.json"))
    run = args.run or info["run_id"]
    run_dir = ROOT / "runs" / run
    if not run_dir.exists():
        ap.error(f"no run folder runs/{run}")
    if not (run_dir / "best.pt").exists():
        url = info["url"].rsplit("/", 1)[0] + f"/{run}.pt"
        print(f"downloading {url} ...")
        urllib.request.urlretrieve(url, run_dir / "download.pt")
        (run_dir / "download.pt").rename(run_dir / "best.pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_model(run_dir, device)
    fitted_t = json.load(open(run_dir / "temperature.json"))["temperature"]
    val_thr = json.load(open(run_dir / "threshold.json"))["threshold"]
    t = fitted_t if args.temperature is None else args.temperature
    thr = val_thr if args.threshold is None else args.threshold
    tf = eval_transform(cfg["img_size"])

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
    t_note = "fitted on val" if args.temperature is None else f"set by hand, fitted {fitted_t:.2f}"
    thr_note = "chosen on val" if args.threshold is None else f"set by hand, val chose {val_thr:.3f}"
    print(f"(model {run}; temperature {t:.2f}, {t_note}; it answers only when confidence >= {thr:.3f}, {thr_note})")


if __name__ == "__main__":
    main()
