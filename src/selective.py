"""Selective prediction: answer only when the calibrated confidence is high enough.

For every run, the threshold is chosen on validation: the lowest confidence at which
the accuracy on the accepted validation images is still at least --target.
Then the same threshold is used on the phone set.
Writes results/selective.csv, runs/<run_id>/threshold.json, figures/coverage_<group>.png.
Run calibrate.py first.

Usage:
    python src/selective.py --target 0.97
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import load_npz, softmax
from runs import all_groups, runs_in_group


def curve(probs, y):
    """Coverage and accuracy when we keep the k most confident images, k = 1..n."""
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    order = np.argsort(-conf)
    kept = np.arange(1, len(y) + 1)
    return kept / len(y), np.cumsum(correct[order]) / kept, conf[order]


def pick_threshold(probs, y, target):
    cov, acc, conf = curve(probs, y)
    ok = np.nonzero(acc >= target)[0]
    if len(ok) == 0:
        return 1.0
    return float(conf[ok[-1]])


def at_threshold(probs, y, thr):
    keep = probs.max(1) >= thr
    acc = (probs.argmax(1)[keep] == y[keep]).mean() if keep.any() else float("nan")
    return float(keep.mean()), float(acc)


def aurc(probs, y):
    """Area under the risk-coverage curve: mean error over all coverage levels. Lower is better."""
    cov, acc, _ = curve(probs, y)
    return float(np.mean(1 - acc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=0.97)
    args = ap.parse_args()
    rows = []
    Path("figures").mkdir(exist_ok=True)
    for group in all_groups():
        rids = runs_in_group(group)
        fig, ax = plt.subplots(figsize=(5, 4))
        for rid in rids:
            t = json.load(open(f"runs/{rid}/temperature.json"))["temperature"]
            _, yv, lv = load_npz(f"runs/{rid}/val.npz")
            _, yp, lp = load_npz(f"runs/{rid}/phone.npz")
            pv, pp = softmax(lv, t), softmax(lp, t)
            thr = pick_threshold(pv, yv, args.target)
            json.dump({"threshold": thr, "target_val_accuracy": args.target}, open(f"runs/{rid}/threshold.json", "w"))
            cv, av = at_threshold(pv, yv, thr)
            cp, accp = at_threshold(pp, yp, thr)
            rows.append({"run_id": rid, "group": group, "threshold": round(thr, 4),
                         "val_coverage": round(cv, 3), "val_selective_acc": round(av, 3),
                         "phone_coverage": round(cp, 3), "phone_selective_acc": round(accp, 3),
                         "phone_full_acc": round(float((pp.argmax(1) == yp).mean()), 3),
                         "val_aurc": round(aurc(pv, yv), 4), "phone_aurc": round(aurc(pp, yp), 4)})
            for probs, y, color, name in [(pv, yv, "#257de0", "val"), (pp, yp, "#f47230", "phone")]:
                c, a, _ = curve(probs, y)
                ax.plot(c, a, color=color, lw=2, alpha=0.8, label=name if rid == rids[0] else None)
            ax.axvline(cp, color="#f47230", lw=0.8, ls=":")
        ax.axhline(args.target, color="#9c9c9c", lw=0.8, ls="--")
        ax.set_xlabel("coverage (share of images answered)")
        ax.set_ylabel("accuracy on answered images")
        ax.set_title(f"{group}: coverage vs accuracy\n(dotted: phone coverage at the val threshold)", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(f"figures/coverage_{group}.png", dpi=130)
        plt.close(fig)
    with open("results/selective.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'run':24s} {'thr':>5s}  val cov/acc    phone cov/acc   phone acc (all)")
    for r in rows:
        print(f"{r['run_id']:24s} {r['threshold']:5.2f}  {r['val_coverage']:.2f} / {r['val_selective_acc']:.2f}"
              f"    {r['phone_coverage']:.2f} / {r['phone_selective_acc']:.2f}    {r['phone_full_acc']:.2f}")


if __name__ == "__main__":
    main()
