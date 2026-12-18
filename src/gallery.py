"""Error analysis on the phone set.

- in --group, takes the run with the best validation macro-F1 (not the phone score)
- results/errors_<run>.csv: every wrong phone photo with a suggested cause
  (edit the 'cause' column by hand and save it as results/error_causes.csv to override)
- figures/failure_gallery.png: errors grouped by cause
- results/breakdown.csv: phone accuracy by light, background, view and class for every group (seeds averaged)
- figures/confusion_<run>.png

Usage:
    python src/gallery.py --group resnet18_main
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import load_rgb
from metrics import load_npz, macro_f1, softmax
from runs import all_groups, runs_in_group
from sources import CLASSES
LOOKALIKE = [{"spoon", "ladle"}, {"spoon", "spatula"}, {"ladle", "spatula"}, {"knife", "peeler"},
             {"knife", "scissors"}, {"tongs", "scissors"}, {"fork", "spoon"}, {"tongs", "spatula"},
             {"garlic_press", "scissors"}, {"garlic_press", "tongs"}]
CAUSES = ["look-alike class", "light", "angle", "background", "label error", "other"]


def best_run(group):
    rids = runs_in_group(group)
    scores = []
    for r in rids:
        _, y, lg = load_npz(f"runs/{r}/val.npz")
        scores.append(macro_f1(y, lg.argmax(1)))
    return rids[int(np.argmax(scores))]


def suggest_cause(true, pred, meta):
    if {true, pred} in LOOKALIKE:
        return "look-alike class"
    if meta["light"] in ("dim", "dusk"):
        return "light"
    if meta["angle"] in ("far", "odd", "close"):
        return "angle"
    if meta["background"] in ("clutter", "hand", "towel"):
        return "background"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="resnet18_main")
    ap.add_argument("--per-cause", type=int, default=6)
    args = ap.parse_args()
    meta = {r["file"]: r for r in csv.DictReader(open("testset/test_labels.csv", encoding="utf-8"))}
    Path("results").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)

    breakdown = defaultdict(list)
    chosen = {}
    for group in all_groups():
        chosen[group] = best_run(group)
        for rid in runs_in_group(group):
            files, y, lg = load_npz(f"runs/{rid}/phone.npz")
            correct = lg.argmax(1) == y
            for key in ("light", "background", "angle", "label"):
                groups = defaultdict(list)
                for f, c in zip(files, correct):
                    groups[meta[f][key]].append(c)
                for value, cs in groups.items():
                    breakdown[(group, key, value)].append(float(np.mean(cs)))
    json.dump(chosen, open("results/chosen_runs.json", "w"), indent=2)

    with open("results/breakdown.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "factor", "value", "phone_accuracy_mean_over_seeds"])
        for (group, key, value), accs in sorted(breakdown.items()):
            w.writerow([group, key, value, round(float(np.mean(accs)), 3)])

    run = chosen[args.group]
    files, y, lg = load_npz(f"runs/{run}/phone.npz")
    t_path = Path(f"runs/{run}/temperature.json")
    t = json.load(open(t_path))["temperature"] if t_path.exists() else 1.0
    probs = softmax(lg, t)
    pred = probs.argmax(1)
    override = {}
    if Path("results/error_causes.csv").exists():
        override = {r["file"]: r["cause"] for r in csv.DictReader(open("results/error_causes.csv", encoding="utf-8"))}
    errors = []
    for i in np.nonzero(pred != y)[0]:
        f = files[i]
        m = meta[f]
        true, guess = CLASSES[y[i]], CLASSES[pred[i]]
        errors.append({"file": f, "true": true, "pred": guess, "confidence": round(float(probs[i].max()), 3),
                       "light": m["light"], "background": m["background"], "angle": m["angle"],
                       "item": m["item"], "cause": override.get(f, suggest_cause(true, guess, m))})
    with open(f"results/errors_{run}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(errors[0]) if errors else ["file"])
        w.writeheader()
        w.writerows(errors)
    print(f"{run}: {len(errors)} errors out of {len(y)} phone photos")

    by_cause = defaultdict(list)
    for e in sorted(errors, key=lambda e: -e["confidence"]):
        by_cause[e["cause"]].append(e)
    rows = [c for c in CAUSES if by_cause[c]]
    if rows:
        cols = args.per_cause
        fig, axes = plt.subplots(len(rows), cols, figsize=(cols * 2.6, len(rows) * 3.1), squeeze=False)
        for r, cause in enumerate(rows):
            for c in range(cols):
                ax = axes[r][c]
                ax.axis("off")
                if c < len(by_cause[cause]):
                    e = by_cause[cause][c]
                    im = load_rgb(Path("testset") / e["file"])
                    im.thumbnail((300, 300))
                    ax.imshow(im)
                    ax.set_title(f"{e['true']} -> {e['pred']}\n{e['confidence']:.2f}  {e['light']}, {e['angle']}",
                                 fontsize=8)
            axes[r][0].text(-0.15, 0.5, cause, transform=axes[r][0].transAxes, rotation=90,
                            va="center", ha="right", fontsize=11, weight="bold")
        fig.suptitle(f"Phone-set errors of {run}, grouped by cause (true -> predicted, confidence)")
        fig.tight_layout()
        fig.savefig("figures/failure_gallery.png", dpi=120)
        plt.close(fig)

    k = len(CLASSES)
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(k), CLASSES, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(k), CLASSES, fontsize=8)
    for i in range(k):
        for j in range(k):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{run} on phone photos")
    fig.tight_layout()
    fig.savefig(f"figures/confusion_{run}.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
