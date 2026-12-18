"""Temperature scaling and ECE for every run that has phone predictions.

T is fitted on the validation logits only, then applied to both splits.
Writes results/calibration.csv, runs/<run_id>/temperature.json and
figures/reliability_<group>.png (the seeds of a group pooled together).

Usage:
    python src/calibrate.py
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import ece, fit_temperature, load_npz, nll, reliability_bins, softmax
from runs import all_groups, runs_in_group


def diagram(ax, probs, y, title):
    bins = reliability_bins(probs, y)
    centers = [(lo + hi) / 2 for lo, hi, *_ in bins]
    acc = [a for *_, a, _ in bins]
    ax.bar(centers, np.nan_to_num(acc), width=1 / len(bins), color="#257de0", edgecolor="white", linewidth=1)
    ax.plot([0, 1], [0, 1], "--", color="#9c9c9c", lw=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    ax.set_title(f"{title}\nECE = {ece(probs, y):.3f}", fontsize=10)


def main():
    Path("results").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)
    rows = []
    for group in all_groups():
        pooled = {k: [] for k in ["val_y", "val_raw", "val_cal", "ph_y", "ph_raw", "ph_cal"]}
        for rid in runs_in_group(group):
            _, yv, lv = load_npz(f"runs/{rid}/val.npz")
            _, yp, lp = load_npz(f"runs/{rid}/phone.npz")
            t = fit_temperature(lv, yv)
            json.dump({"temperature": t}, open(f"runs/{rid}/temperature.json", "w"))
            pv0, pv1, pp0, pp1 = softmax(lv), softmax(lv, t), softmax(lp), softmax(lp, t)
            rows.append({"run_id": rid, "group": group, "temperature": round(t, 3),
                         "val_ece_before": round(ece(pv0, yv), 4), "val_ece_after": round(ece(pv1, yv), 4),
                         "phone_ece_before": round(ece(pp0, yp), 4), "phone_ece_after": round(ece(pp1, yp), 4),
                         "val_nll_before": round(nll(pv0, yv), 4), "val_nll_after": round(nll(pv1, yv), 4),
                         "phone_nll_before": round(nll(pp0, yp), 4), "phone_nll_after": round(nll(pp1, yp), 4)})
            for k, v in zip(pooled, [yv, pv0, pv1, yp, pp0, pp1]):
                pooled[k].append(v)
        p = {k: np.concatenate(v) for k, v in pooled.items()}
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        diagram(axes[0], p["val_raw"], p["val_y"], f"{group}: val, before T")
        diagram(axes[1], p["val_cal"], p["val_y"], f"{group}: val, after T")
        diagram(axes[2], p["ph_raw"], p["ph_y"], f"{group}: phone, before T")
        diagram(axes[3], p["ph_cal"], p["ph_y"], f"{group}: phone, after T")
        fig.tight_layout()
        fig.savefig(f"figures/reliability_{group}.png", dpi=130)
        plt.close(fig)

    with open("results/calibration.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = ["val_ece_before", "val_ece_after", "phone_ece_before", "phone_ece_after"]
    print("mean ± sd over seeds")
    for group in all_groups():
        rs = [r for r in rows if r["group"] == group]
        m = {k: (np.mean([r[k] for r in rs]), np.std([r[k] for r in rs], ddof=1)) for k in keys}
        print(f"{group:20s} val ECE {m[keys[0]][0]:.3f} -> {m[keys[1]][0]:.3f} ± {m[keys[1]][1]:.3f}   "
              f"phone ECE {m[keys[2]][0]:.3f} -> {m[keys[3]][0]:.3f} ± {m[keys[3]][1]:.3f}")


if __name__ == "__main__":
    main()
