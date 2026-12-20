"""What if: the same saved predictions with another threshold or temperature.

Reads runs/<run>/val.npz and phone.npz and prints, for each split: macro-F1, accuracy, ECE,
how many photos the model answers (confidence >= threshold) and how many of those are right.
Nothing is retrained and no file is written.

Usage:
    python src/whatif.py                          # demo model with its own settings
    python src/whatif.py --threshold 0.5
    python src/whatif.py --temperature 1          # no temperature scaling
    python src/whatif.py --run resnet18_main_s0
"""
import argparse
import json
from pathlib import Path

from metrics import accuracy, ece, load_npz, macro_f1, softmax

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="run folder name, default from weights.json")
    ap.add_argument("--threshold", type=float, help="default: chosen on val")
    ap.add_argument("--temperature", type=float, help="default: fitted on val; 1 = no scaling")
    args = ap.parse_args()
    if args.temperature is not None and args.temperature <= 0:
        ap.error("--temperature must be above 0")

    run = args.run or json.load(open(ROOT / "weights.json"))["run_id"]
    run_dir = ROOT / "runs" / run
    if not run_dir.exists():
        ap.error(f"no run folder runs/{run}")
    t = args.temperature
    if t is None:
        t = json.load(open(run_dir / "temperature.json"))["temperature"]
    thr = args.threshold
    if thr is None:
        thr = json.load(open(run_dir / "threshold.json"))["threshold"]

    print(f"run {run}, temperature {t:.2f}, threshold {thr:.3f}")
    print(f"{'split':6s} {'macro-F1':>8s} {'acc':>6s} {'ECE':>6s}   answered          right")
    for split in ["val", "phone"]:
        _, y, logits = load_npz(run_dir / f"{split}.npz")
        probs = softmax(logits, t)
        pred = probs.argmax(1)
        keep = probs.max(1) >= thr
        n, k = len(y), int(keep.sum())
        right = int((pred[keep] == y[keep]).sum())
        answered = f"{k}/{n} ({k / n:.0%})"
        correct = f"{right}/{k} ({right / k:.0%})" if k else "-"
        print(f"{split:6s} {macro_f1(y, pred):8.3f} {accuracy(y, pred):6.3f} {ece(probs, y):6.3f}   {answered:17s} {correct}")


if __name__ == "__main__":
    main()
