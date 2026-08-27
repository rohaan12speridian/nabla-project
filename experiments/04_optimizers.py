"""Experiment 4 -- do the optimizers behave the way the papers say?

Every optimizer starts from an identical copy of the same initial weights and
sees the same batches in the same order, so the curves differ only by update
rule. Two claims are being checked:

* momentum should reach a given loss in fewer epochs than plain SGD;
* the adaptive methods should be far less sensitive to the learning rate
  than SGD, which is the practical reason people reach for Adam first.

    python experiments/04_optimizers.py
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nabla import Tensor, no_grad, nn, optim
from nabla import functional as F
from nabla.data import DataLoader, standardize, train_test_split
from nabla.utils import set_seed

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def load_split(rng):
    from sklearn.datasets import load_digits

    digits = load_digits()
    x_tr, x_te, y_tr, y_te = train_test_split(
        digits.data.astype(np.float64), digits.target.astype(np.int64), test_size=0.2, rng=rng
    )
    x_tr, x_te = standardize(x_tr, x_te)
    return x_tr, y_tr, x_te, y_te


def evaluate(model, x, y):
    model.eval()
    with no_grad():
        logits = model(Tensor(x))
        loss = F.cross_entropy(logits, y).item()
        acc = float((logits.data.argmax(-1) == y).mean())
    model.train()
    return loss, acc


def train(make_optimizer, initial_weights, data, epochs, batch_size, seed):
    x_tr, y_tr, x_te, y_te = data
    rng = set_seed(seed)
    model = nn.MLP([64, 128, 64, 10], rng=rng)
    # Identical starting point for every optimizer -- otherwise the comparison
    # measures initialisation luck as much as the update rule.
    for p, w in zip(model.parameters(), initial_weights):
        p.data = w.copy()
    opt = make_optimizer(model.parameters())
    loader = DataLoader(x_tr, y_tr, batch_size=batch_size, rng=set_seed(seed))

    curve = {"epoch": [], "test_loss": [], "test_acc": []}
    for epoch in range(1, epochs + 1):
        for xb, yb in loader:
            opt.zero_grad()
            F.cross_entropy(model(Tensor(xb)), yb).backward()
            opt.step()
        loss, acc = evaluate(model, x_te, y_te)
        curve["epoch"].append(epoch)
        curve["test_loss"].append(loss)
        curve["test_acc"].append(acc)
    return curve


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    os.makedirs(RESULTS, exist_ok=True)

    rng = set_seed(args.seed)
    data = load_split(rng)
    reference = nn.MLP([64, 128, 64, 10], rng=set_seed(args.seed))
    initial_weights = [p.data.copy() for p in reference.parameters()]

    setups = {
        "SGD (lr 0.05)":            lambda p: optim.SGD(p, lr=0.05),
        "SGD + momentum 0.9":       lambda p: optim.SGD(p, lr=0.05, momentum=0.9),
        "SGD + Nesterov 0.9":       lambda p: optim.SGD(p, lr=0.05, momentum=0.9, nesterov=True),
        "Adam (lr 3e-3)":           lambda p: optim.Adam(p, lr=3e-3),
        "AdamW (lr 3e-3, wd 0.01)": lambda p: optim.AdamW(p, lr=3e-3, weight_decay=0.01),
    }

    print(f"{args.epochs} epochs, identical initialisation and batch order for every run.\n")
    results = {}
    start = time.time()
    for name, factory in setups.items():
        curve = train(factory, initial_weights, data, args.epochs, args.batch_size, args.seed)
        best = max(curve["test_acc"])
        # First epoch at which the run passes 90% test accuracy, if ever.
        reached = next((e for e, a in zip(curve["epoch"], curve["test_acc"]) if a >= 0.90), None)
        results[name] = {"curve": curve, "final_acc": curve["test_acc"][-1],
                         "best_acc": best, "epochs_to_90pct": reached}
        print(f"  {name:26s} final {curve['test_acc'][-1]:.4f}  best {best:.4f}  "
              f"epochs to 90%: {reached if reached else '>' + str(args.epochs)}")

    print(f"\ntotal {time.time() - start:.0f}s")
    with open(os.path.join(RESULTS, "04_optimizers.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
        for name, r in results.items():
            ax1.plot(r["curve"]["epoch"], r["curve"]["test_loss"], label=name)
            ax2.plot(r["curve"]["epoch"], r["curve"]["test_acc"], label=name)
        ax1.set_xlabel("epoch"); ax1.set_ylabel("test cross-entropy"); ax1.set_title("Loss")
        ax2.set_xlabel("epoch"); ax2.set_ylabel("test accuracy"); ax2.set_title("Accuracy")
        ax2.legend(fontsize=8)
        fig.suptitle("Optimizers, same initialisation and batch order")
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS, "04_optimizers.png"), dpi=130)
        print("wrote results/04_optimizers.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
