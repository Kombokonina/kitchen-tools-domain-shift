"""Check: does the macro-F1 rule change the bootstrap intervals? Nothing is written.

Val has only 3 garlic press images, so in about 5% of bootstrap rounds none of them is drawn.
macro_f1 in metrics.py then averages F1 over the classes in the sample (10 instead of 11).
This script repeats the bootstrap of bootstrap.py (same seed, same draws) with three rules:
  in y        classes in the true labels (metrics.py, used for every reported number)
  all 11      a missing class counts as F1 = 0
  y or pred   classes in the true labels or in the predictions (the scikit-learn default)
Only the drop intervals can change: the phone set has 24 photos of every class.

Usage:
    python src/f1_rule_check.py
"""
import numpy as np

from bootstrap import ci, load

GROUPS = ["scratch_main", "resnet18_main", "resnet18_strongaug"]
RULES = ["in y", "all 11", "y or pred"]


def f1_by_rule(y, pred, n=11):
    cm = np.bincount(y * n + pred, minlength=n * n).reshape(n, n)
    tp, support, predicted = np.diag(cm), cm.sum(axis=1), cm.sum(axis=0)
    denom = support + predicted
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return [f1[support > 0].mean(), f1.mean(), f1[denom > 0].mean()]


def main():
    rng = np.random.default_rng(0)
    data = {g: {s: load(g, s) for s in ("val", "phone")} for g in GROUPS}
    y_val = data[GROUPS[0]]["val"][1]
    n_val, n_phone = len(y_val), len(data[GROUPS[0]]["phone"][1])
    rounds = 10000
    drops = np.empty((len(RULES), len(GROUPS), rounds))
    missing = 0
    for b in range(rounds):
        ip = rng.integers(0, n_phone, n_phone)
        iv = rng.integers(0, n_val, n_val)
        if len(np.unique(y_val[iv])) < 11:
            missing += 1
        for j, g in enumerate(GROUPS):
            _, yv, pv = data[g]["val"]
            _, yp, pp = data[g]["phone"]
            val = np.mean([f1_by_rule(yv[iv], p[iv]) for p in pv], axis=0)
            phone = np.mean([f1_by_rule(yp[ip], p[ip]) for p in pp], axis=0)
            drops[:, j, b] = val - phone

    print(f"rounds with a class missing from val: {missing} of {rounds} ({missing / rounds:.1%})")
    print("95% intervals of the drop (val macro-F1 minus phone macro-F1):\n")
    names = ["scratch", "resnet18", "strongaug", "resnet - scratch", "strongaug - resnet"]
    print(("rule".ljust(11) + "".join(n.ljust(19) for n in names)).rstrip())
    for r, rule in enumerate(RULES):
        d = drops[r]
        cols = [ci(d[0]), ci(d[1]), ci(d[2]), ci(d[1] - d[0]), ci(d[2] - d[1])]
        print((rule.ljust(11) + "".join(f"[{lo:.3f}, {hi:.3f}]".ljust(19) for lo, hi in cols)).rstrip())


if __name__ == "__main__":
    main()
