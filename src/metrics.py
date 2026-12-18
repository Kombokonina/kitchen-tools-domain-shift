"""Metrics: macro-F1, accuracy, NLL, ECE, temperature scaling."""
import numpy as np


def softmax(logits, temperature=1.0):
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def macro_f1(y, pred, n_classes=11):
    """Mean F1 over the classes that appear in y."""
    cm = np.bincount(y * n_classes + pred, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    tp = np.diag(cm)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    denom = support + predicted
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return float(f1[support > 0].mean())


def accuracy(y, pred):
    return float((y == pred).mean())


def nll(probs, y):
    return float(-np.log(probs[np.arange(len(y)), y] + 1e-12).mean())


def ece(probs, y, n_bins=15):
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def reliability_bins(probs, y, n_bins=15):
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        rows.append((lo, hi, int(m.sum()), correct[m].mean() if m.any() else np.nan,
                     conf[m].mean() if m.any() else np.nan))
    return rows


def fit_temperature(logits, y):
    """The temperature T that gives the lowest NLL on the given (validation) logits.
    Tries 1000 values of T between 0.05 and 20."""
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 1000))
    losses = [nll(softmax(logits, t), y) for t in grid]
    return float(grid[int(np.argmin(losses))])


def load_npz(path):
    d = np.load(path, allow_pickle=False)
    return d["files"], d["y_true"], d["logits"]
