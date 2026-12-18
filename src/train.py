"""Train one model and keep the epoch with the best validation macro-F1.

Saves runs/<run_id>/: config.json, epochs.csv, best.pt, val.npz.
Adds one row to experiments.csv, also when the run fails.
The phone test set is not touched here (see evaluate.py).

Usage:
    python src/train.py --model resnet18 --seed 0
    python src/train.py --model scratch --seed 0
"""
import argparse
import csv
import json
import platform
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import ImageList, eval_transform, train_transform, web_items
from metrics import accuracy, macro_f1, nll, softmax
from models import build_model
from sources import CLASSES

DEFAULTS = {
    "scratch": {"epochs": 60, "lr": 1e-3, "lr_backbone": None, "patience": 15},
    "resnet18": {"epochs": 20, "lr": 1e-3, "lr_backbone": 1e-4, "patience": 7},
}

LOG_FIELDS = ["run_id", "date", "git_commit", "system", "python", "torch", "gpu", "model", "pretrained", "seed", "tag",
              "epochs_max", "epochs_run", "best_epoch", "lr", "lr_backbone", "batch", "augment", "img_size",
              "n_train", "n_val", "val_macro_f1", "val_acc", "val_nll", "minutes", "status", "notes", "command"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return ""


def predict(model, loader, device):
    model.eval()
    out = []
    with torch.no_grad():
        for x, _ in loader:
            out.append(model(x.to(device)).float().cpu())
    return torch.cat(out).numpy()


def append_log(row, path="experiments.csv"):
    new = not Path(path).exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["scratch", "resnet18"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--lr-backbone", type=float)
    ap.add_argument("--patience", type=int)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--strong-aug", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="overwrite an existing run folder")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()
    for k, v in DEFAULTS[args.model].items():
        if getattr(args, k) is None:
            setattr(args, k, v)

    run_id = f"{args.model}_{args.tag}_s{args.seed}"
    run_dir = Path("runs") / run_id
    if (run_dir / "best.pt").exists() and not args.force:
        raise SystemExit(f"{run_dir} already exists. Use another --tag, or --force.")
    run_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pretrained = args.model == "resnet18" and not args.no_pretrained
    log = {
        "run_id": run_id, "date": datetime.now().strftime("%Y-%m-%d %H:%M"), "git_commit": git_commit(),
        "system": f"{platform.system()} {platform.release()}", "python": platform.python_version(),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "model": args.model, "pretrained": pretrained, "seed": args.seed, "tag": args.tag,
        "epochs_max": args.epochs, "lr": args.lr, "lr_backbone": args.lr_backbone or "",
        "batch": args.batch_size, "augment": "strong" if args.strong_aug else "basic",
        "img_size": args.img_size, "notes": args.notes,
        "command": "python src/train.py " + " ".join(sys.argv[1:]), "status": "failed",
    }
    print(f"run {run_id} on {log['gpu']}")
    start = time.time()
    try:
        set_seed(args.seed)
        train_items, val_items = web_items("train"), web_items("val")
        log.update(n_train=len(train_items), n_val=len(val_items))
        g = torch.Generator()
        g.manual_seed(args.seed)
        common = {"num_workers": args.workers, "pin_memory": device == "cuda",
                  "persistent_workers": args.workers > 0, "worker_init_fn": seed_worker}
        train_loader = DataLoader(ImageList(train_items, train_transform(args.img_size, args.strong_aug)),
                                  batch_size=args.batch_size, shuffle=True, drop_last=True, generator=g, **common)
        val_loader = DataLoader(ImageList(val_items, eval_transform(args.img_size)),
                                batch_size=64, shuffle=False, **common)
        y_val = np.array([lab for _, lab, _ in val_items])

        model = build_model(args.model, len(CLASSES), pretrained=pretrained).to(device)
        if args.model == "resnet18":
            head = list(model.fc.parameters())
            head_ids = {id(p) for p in head}
            body = [p for p in model.parameters() if id(p) not in head_ids]
            groups = [{"params": body, "lr": args.lr_backbone}, {"params": head, "lr": args.lr}]
        else:
            groups = [{"params": model.parameters(), "lr": args.lr}]
        opt = torch.optim.AdamW(groups, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        # class weights: classes with fewer web images count more, so every class counts the same
        counts = np.bincount([lab for _, lab, _ in train_items], minlength=len(CLASSES))
        weights = len(train_items) / (len(CLASSES) * np.maximum(counts, 1))
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

        json.dump({**vars(args), "run_id": run_id, "n_classes": len(CLASSES), "classes": CLASSES,
                   "pretrained": pretrained, "train_counts": counts.tolist(),
                   "class_weights": [round(float(w), 4) for w in weights]},
                  open(run_dir / "config.json", "w"), indent=2)
        best_f1, best_epoch, epoch = -1.0, 0, 0
        with open(run_dir / "epochs.csv", "w", newline="") as ef:
            ew = csv.writer(ef)
            ew.writerow(["epoch", "train_loss", "val_macro_f1", "val_acc", "val_nll"])
            for epoch in range(1, args.epochs + 1):
                model.train()
                total, count = 0.0, 0
                if len(train_loader) == 0:
                    raise ValueError("no training batches: batch size is larger than the training set")
                for x, y in train_loader:
                    x, y = x.to(device), y.to(device)
                    opt.zero_grad()
                    loss = loss_fn(model(x), y)
                    loss.backward()
                    opt.step()
                    total += loss.item() * len(y)
                    count += len(y)
                sched.step()
                logits = predict(model, val_loader, device)
                pred = logits.argmax(1)
                f1 = macro_f1(y_val, pred)
                val_nll = nll(softmax(logits), y_val)
                ew.writerow([epoch, round(total / count, 4), round(f1, 4), round(accuracy(y_val, pred), 4),
                             round(val_nll, 4)])
                ef.flush()
                print(f"epoch {epoch:3d}  loss {total / count:.3f}  val macro-F1 {f1:.3f}")
                if f1 > best_f1:
                    best_f1, best_epoch = f1, epoch
                    torch.save(model.state_dict(), run_dir / "best.pt")
                elif epoch - best_epoch >= args.patience:
                    print(f"no gain for {args.patience} epochs, stopping")
                    break

        model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
        logits = predict(model, val_loader, device)
        files = np.array([name for _, _, name in val_items])
        np.savez(run_dir / "val.npz", files=files, y_true=y_val, logits=logits)
        pred = logits.argmax(1)
        log.update(status="ok", epochs_run=epoch, best_epoch=best_epoch,
                   val_macro_f1=round(macro_f1(y_val, pred), 4), val_acc=round(accuracy(y_val, pred), 4),
                   val_nll=round(nll(softmax(logits), y_val), 4))
        print(f"best epoch {best_epoch}: val macro-F1 {log['val_macro_f1']}")
    except BaseException as e:
        log["notes"] = (log["notes"] + f" | error: {type(e).__name__}: {e}").strip(" |")[:300]
        raise
    finally:
        log["minutes"] = round((time.time() - start) / 60, 1)
        append_log(log)


if __name__ == "__main__":
    main()
