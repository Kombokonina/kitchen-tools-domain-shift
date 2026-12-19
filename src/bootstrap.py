"""Compare two groups of runs (A and B) with 95% bootstrap intervals.

1. Phone set: macro-F1 of A minus macro-F1 of B.
   Paired bootstrap: each round draws the phone photos once (with replacement), computes
   macro-F1 for every seed of both groups on that same sample, averages over seeds,
   and takes the difference.
2. Domain drop of each group: macro-F1 on val minus macro-F1 on phone.
   Each round draws val and phone independently.
3. Difference of the two drops (A minus B), from the same rounds
   (added after the first results, to test hypothesis 2 directly).
The interval is the 2.5 and 97.5 percentiles over the rounds.

Usage:
    python src/bootstrap.py                                  # resnet18_main vs scratch_main
    python src/bootstrap.py --a resnet18_strongaug --b resnet18_main
"""
import argparse
import json
from pathlib import Path

import numpy as np

from metrics import load_npz, macro_f1
from runs import runs_in_group


def load(group, split):
    rids = runs_in_group(group)
    data = [load_npz(f"runs/{r}/{split}.npz") for r in rids]
    files, y = data[0][0], data[0][1]
    for f, yy, _ in data:
        assert (f == files).all() and (yy == y).all(), "runs were evaluated on different files"
    return rids, y, np.stack([lg.argmax(1) for _, _, lg in data])


def seed_mean_f1(y, preds, idx):
    return float(np.mean([macro_f1(y[idx], p[idx]) for p in preds]))


def ci(values):
    return [round(float(np.percentile(values, 2.5)), 4), round(float(np.percentile(values, 97.5)), 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="resnet18_main")
    ap.add_argument("--b", default="scratch_main")
    ap.add_argument("--rounds", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    groups = [args.a, args.b]

    data = {g: {s: load(g, s) for s in ("val", "phone")} for g in groups}
    n_val, n_phone = len(data[args.a]["val"][1]), len(data[args.a]["phone"][1])
    result = {"a": args.a, "b": args.b, "rounds": args.rounds, "n_val": n_val, "n_phone": n_phone, "groups": {}}
    for g in groups:
        rids, yv, pv = data[g]["val"]
        _, yp, pp = data[g]["phone"]
        val_f1 = [macro_f1(yv, p) for p in pv]
        phone_f1 = [macro_f1(yp, p) for p in pp]
        result["groups"][g] = {
            "runs": rids,
            "val_macro_f1_per_seed": [round(x, 4) for x in val_f1],
            "phone_macro_f1_per_seed": [round(x, 4) for x in phone_f1],
            "val_mean": round(float(np.mean(val_f1)), 4), "val_sd": round(float(np.std(val_f1, ddof=1)), 4),
            "phone_mean": round(float(np.mean(phone_f1)), 4), "phone_sd": round(float(np.std(phone_f1, ddof=1)), 4),
        }

    diffs = np.empty(args.rounds)
    drops = {g: np.empty(args.rounds) for g in groups}
    for b in range(args.rounds):
        ip = rng.integers(0, n_phone, n_phone)
        iv = rng.integers(0, n_val, n_val)
        phone_f1 = {g: seed_mean_f1(data[g]["phone"][1], data[g]["phone"][2], ip) for g in groups}
        diffs[b] = phone_f1[args.a] - phone_f1[args.b]
        for g in groups:
            drops[g][b] = seed_mean_f1(data[g]["val"][1], data[g]["val"][2], iv) - phone_f1[g]

    ga, gb = result["groups"][args.a], result["groups"][args.b]
    result["phone_diff_a_minus_b"] = {"point": round(ga["phone_mean"] - gb["phone_mean"], 4), "ci95": ci(diffs)}
    for g in groups:
        r = result["groups"][g]
        r["drop_point"] = round(r["val_mean"] - r["phone_mean"], 4)
        r["drop_ci95"] = ci(drops[g])

    result["drop_diff_a_minus_b"] = {"point": round(ga["drop_point"] - gb["drop_point"], 4),
                                     "ci95": ci(drops[args.a] - drops[args.b])}

    Path("results").mkdir(exist_ok=True)
    out = f"results/compare_{args.a}_vs_{args.b}.json"
    json.dump(result, open(out, "w"), indent=2)
    print(f"{'group':20s} {'val macro-F1':>15s} {'phone macro-F1':>16s}   drop (95% CI)")
    for g in groups:
        r = result["groups"][g]
        print(f"{g:20s} {r['val_mean']:.3f} ± {r['val_sd']:.3f}   {r['phone_mean']:.3f} ± {r['phone_sd']:.3f}"
              f"     {r['drop_point']:.3f} [{r['drop_ci95'][0]:.3f}, {r['drop_ci95'][1]:.3f}]")
    d = result["phone_diff_a_minus_b"]
    print(f"\nphone macro-F1, {args.a} minus {args.b}: {d['point']:.3f}  95% CI [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]")
    dd = result["drop_diff_a_minus_b"]
    print(f"drop of {args.a} minus drop of {args.b}: {dd['point']:.3f}  95% CI [{dd['ci95'][0]:.3f}, {dd['ci95'][1]:.3f}]")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
