"""Run saved models on a split and save their logits to runs/<run_id>/<split>.npz.

The phone test set is evaluated once, at the end, after all choices are fixed on validation.
Each call is written to results/eval_log.csv.

Usage:
    python src/evaluate.py --split phone --tags main strongaug
    python src/evaluate.py --split val --runs resnet18_main_s0
"""
import argparse
import csv
import hashlib
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import ImageList, eval_transform, items_for
from metrics import accuracy, macro_f1, softmax
from models import load_model
from runs import all_groups, runs_in_group
from sources import CLASSES


def check_testset():
    """Stop if any test photo differs from the hash written when the test set was made."""
    bad = []
    for r in csv.DictReader(open("testset/test_labels.csv", encoding="utf-8")):
        if hashlib.sha256(open(f"testset/{r['file']}", "rb").read()).hexdigest() != r["sha256_repo"]:
            bad.append(r["file"])
    if bad:
        raise SystemExit(f"test set changed: {bad[:5]}")
    tags = subprocess.run(["git", "tag", "--list", "testset-v1"], capture_output=True, text=True).stdout
    if "testset-v1" not in tags:
        print("warning: git tag testset-v1 not found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "phone"], required=True)
    ap.add_argument("--runs", nargs="*")
    ap.add_argument("--tags", nargs="+", help="all finished runs with these tags, like main")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    run_ids = args.runs or [r for g in all_groups("best.pt") for r in runs_in_group(g, "best.pt")
                            if g.split("_", 1)[1] in (args.tags or [])]
    if not run_ids:
        raise SystemExit("no runs found")
    if args.split == "phone":
        check_testset()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    items = items_for(args.split)
    y = np.array([lab for _, lab, _ in items])
    files = np.array([name for _, _, name in items])
    Path("results").mkdir(exist_ok=True)
    log_path = Path("results/eval_log.csv")
    new = not log_path.exists()
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                         stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        commit = ""
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "run_id", "split", "n", "macro_f1", "accuracy", "git_commit"])
        for run_id in run_ids:
            model, cfg = load_model(f"runs/{run_id}", device)
            loader = DataLoader(ImageList(items, eval_transform(cfg["img_size"])), batch_size=64,
                                num_workers=args.workers)
            out = []
            with torch.no_grad():
                for x, _ in loader:
                    out.append(model(x.to(device)).float().cpu())
            logits = torch.cat(out).numpy()
            np.savez(f"runs/{run_id}/{args.split}.npz", files=files, y_true=y, logits=logits)
            pred = logits.argmax(1)
            conf = softmax(logits).max(1)
            with open(f"runs/{run_id}/{args.split}_predictions.csv", "w", newline="", encoding="utf-8") as pf:
                pw = csv.writer(pf)
                pw.writerow(["file", "true", "pred", "confidence"])
                for name, t, p, c in zip(files, y, pred, conf):
                    pw.writerow([name, CLASSES[t], CLASSES[p], round(float(c), 4)])
            f1, acc = macro_f1(y, pred), accuracy(y, pred)
            w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), run_id, args.split, len(y),
                        round(f1, 4), round(acc, 4), commit])
            print(f"{run_id:28s} {args.split}: macro-F1 {f1:.3f}  accuracy {acc:.3f}")


if __name__ == "__main__":
    main()
