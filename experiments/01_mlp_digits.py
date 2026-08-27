"""Experiment 1 -- image classification, with an external reference.

Trains an MLP written entirely in this library on the scikit-learn digits
set (1797 handwritten 8x8 digits, 10 classes), then trains scikit-learn's
own `MLPClassifier` on an identical split.

The point of the second model is falsification. A from-scratch autodiff
engine can be subtly wrong -- a mis-scaled gradient, a broadcast summed over
the wrong axis -- and still train to a plausible-looking accuracy, because
gradient descent is forgiving. Matching an independent, widely-used
implementation on the same data is evidence that the engine is not merely
convergent but correct.

    python experiments/01_mlp_digits.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nabla import Tensor, no_grad, nn, optim
from nabla import functional as F
from nabla.data import DataLoader, standardize, train_test_split
from nabla.utils import count_parameters, set_seed

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def evaluate(model, x, y, batch_size=256):
    model.eval()
    losses, correct = [], 0
    with no_grad():
        for start in range(0, len(x), batch_size):
            xb, yb = x[start : start + batch_size], y[start : start + batch_size]
            logits = model(Tensor(xb))
            losses.append(F.cross_entropy(logits, yb).item() * len(xb))
            correct += int((logits.data.argmax(-1) == yb).sum())
    model.train()
    return sum(losses) / len(x), correct / len(x)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = set_seed(args.seed)
    os.makedirs(RESULTS, exist_ok=True)

    from sklearn.datasets import load_digits

    digits = load_digits()
    x_all = digits.data.astype(np.float64)
    y_all = digits.target.astype(np.int64)

    x_train, x_test, y_train, y_test = train_test_split(x_all, y_all, test_size=0.2, rng=rng)
    x_train, x_test = standardize(x_train, x_test)

    model = nn.MLP([64, 128, 64, 10], dropout=args.dropout, rng=rng)
    opt = optim.Adam(model.parameters(), lr=args.lr)
    loader = DataLoader(x_train, y_train, batch_size=args.batch_size, rng=rng)

    print(f"train {len(x_train)}  test {len(x_test)}  parameters {count_parameters(model):,}")
    print(f"loss at initialisation should be ln(10) = {np.log(10):.4f}")

    history = {"epoch": [], "train_loss": [], "test_loss": [], "test_acc": []}
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        epoch_loss = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(Tensor(xb)), yb)
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * len(xb)
        train_loss = epoch_loss / len(x_train)
        test_loss, test_acc = evaluate(model, x_test, y_test)
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)
        if epoch % 10 == 0 or epoch == 1:
            print(f"  epoch {epoch:3d}  train {train_loss:.4f}  test {test_loss:.4f}  acc {test_acc:.4f}")

    elapsed = time.time() - start
    _, final_acc = evaluate(model, x_test, y_test)
    _, train_acc = evaluate(model, x_train, y_train)
    print(f"\nnabla    test accuracy {final_acc:.4f}   ({elapsed:.1f}s, {args.epochs} epochs)")

    # ---- independent reference implementation ---------------------------- #
    from sklearn.neural_network import MLPClassifier

    reference = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        learning_rate_init=args.lr,
        batch_size=args.batch_size,
        max_iter=args.epochs,
        random_state=args.seed,
    )
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference.fit(x_train, y_train)
    ref_acc = float(reference.score(x_test, y_test))
    print(f"sklearn  test accuracy {ref_acc:.4f}   (same architecture, same split)")
    print(f"gap      {abs(final_acc - ref_acc) * 100:.2f} percentage points")

    summary = {
        "parameters": count_parameters(model),
        "epochs": args.epochs,
        "train_seconds": round(elapsed, 2),
        "train_accuracy": round(train_acc, 4),
        "nabla_test_accuracy": round(final_acc, 4),
        "sklearn_test_accuracy": round(ref_acc, 4),
        "gap_pp": round(abs(final_acc - ref_acc) * 100, 2),
        "history": history,
    }
    with open(os.path.join(RESULTS, "01_mlp_digits.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
        ax1.plot(history["epoch"], history["train_loss"], label="train")
        ax1.plot(history["epoch"], history["test_loss"], label="test")
        ax1.axhline(np.log(10), ls=":", c="grey", lw=1, label="ln(10), random")
        ax1.set_xlabel("epoch"); ax1.set_ylabel("cross-entropy"); ax1.legend()
        ax1.set_title("Loss")
        ax2.plot(history["epoch"], history["test_acc"], c="tab:green")
        ax2.axhline(ref_acc, ls="--", c="tab:red", lw=1, label="scikit-learn reference")
        ax2.set_xlabel("epoch"); ax2.set_ylabel("test accuracy"); ax2.legend()
        ax2.set_title("Accuracy")
        fig.suptitle("MLP on digits, trained with nabla")
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS, "01_mlp_digits.png"), dpi=130)
        print(f"\nwrote results/01_mlp_digits.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
