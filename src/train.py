"""Phase 2-4: train one configuration.

Run:  python -m src.train --arch cnn --condition partial --seed 0

  --arch        cnn | gru
  --condition   complete : every training example is the finished drawing
                partial  : each time a drawing is used, pick 25/50/75/100%
                           uniformly at random
  --seed        random seed (we use 0, 1, 2)

Matched budget: both conditions see the same number of training examples
(one version of every training drawing per epoch, same number of epochs).

Checkpoint selection: after each epoch we measure validation accuracy at all
four stages and keep the epoch with the best MEAN of the four.
"""
import argparse
import json
import random
import time

import numpy as np
import torch
from torch import nn

from .config import BATCH_SIZE, EPOCHS, LR, RUNS_DIR, STAGES
from .data import SplitData
from .models import build, count_params


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_name(arch, condition, seed):
    return f"{arch}_{condition}_seed{seed}"


@torch.no_grad()
def accuracy_per_stage(model, data: SplitData, arch: str, device, bs=512):
    """Top-1 accuracy at each of the 4 stages."""
    model.eval()
    accs = []
    n = len(data)
    for s in range(len(STAGES)):
        correct = 0
        for start in range(0, n, bs):
            idx = np.arange(start, min(n, start + bs))
            x, y = data.batch(arch, idx, np.full(len(idx), s))
            logits = model(*[t.to(device) for t in x])
            correct += (logits.argmax(1).cpu() == y).sum().item()
        accs.append(correct / n)
    return accs


def train(arch: str, condition: str, seed: int, epochs: int = None, device=None,
          train_data=None, val_data=None):
    epochs = epochs or EPOCHS[arch]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    train_data = train_data or SplitData("train")
    val_data = val_data or SplitData("val")

    model = build(arch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR[arch])
    steps_per_epoch = int(np.ceil(len(train_data) / BATCH_SIZE))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR[arch], total_steps=epochs * steps_per_epoch)
    loss_fn = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)

    out_dir = RUNS_DIR / run_name(arch, condition, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    history, best = [], -1.0
    print(f"{out_dir.name}: {count_params(model):,} params on {device}")

    for epoch in range(1, epochs + 1):
        model.train()
        t0, total_loss = time.time(), 0.0
        order = rng.permutation(len(train_data))
        if condition == "complete":
            stages = np.full(len(order), len(STAGES) - 1)       # always 100%
        else:
            stages = rng.integers(0, len(STAGES), len(order))   # 25/50/75/100%
        for start in range(0, len(order), BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            x, y = train_data.batch(arch, idx, stages[start:start + BATCH_SIZE])
            logits = model(*[t.to(device) for t in x])
            loss = loss_fn(logits, y.to(device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total_loss += loss.item() * len(idx)

        val_accs = accuracy_per_stage(model, val_data, arch, device)
        mean_val = float(np.mean(val_accs))
        history.append({"epoch": epoch, "train_loss": total_loss / len(order),
                        "val_acc": val_accs, "val_mean": mean_val,
                        "seconds": time.time() - t0})
        flag = ""
        if mean_val > best:
            best = mean_val
            torch.save(model.state_dict(), out_dir / "best.pt")
            flag = " *"
        print(f"  epoch {epoch:2d} loss {history[-1]['train_loss']:.3f} val "
              + " ".join(f"{a:.3f}" for a in val_accs)
              + f" mean {mean_val:.3f} ({history[-1]['seconds']:.0f}s){flag}", flush=True)

    best_epoch = max(history, key=lambda h: h["val_mean"])["epoch"]
    with open(out_dir / "history.json", "w") as f:
        json.dump({"arch": arch, "condition": condition, "seed": seed,
                   "epochs": epochs, "best_epoch": best_epoch,
                   "best_val_mean": best, "history": history}, f, indent=1)
    return out_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["cnn", "gru"], required=True)
    p.add_argument("--condition", choices=["complete", "partial"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--force", action="store_true",
                   help="retrain even if this run is finished or being trained by another worker")
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    out_dir = RUNS_DIR / run_name(a.arch, a.condition, a.seed)
    if not a.force and ((out_dir / "history.json").exists() or (out_dir / "RUNNING").exists()):
        print(f"skipping {out_dir.name}: already done or in progress")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "RUNNING").touch()
    try:
        train(a.arch, a.condition, a.seed, a.epochs)
    finally:
        (out_dir / "RUNNING").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
