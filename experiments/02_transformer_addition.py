"""Experiment 2 -- a decoder-only transformer learns to add.

The model sees `457+829=` one character at a time and must emit the digits
of the sum. It is graded on *exact match* over held-out problems: every
digit right, or the problem is wrong. Partial credit would let a model that
has memorised digit frequencies look competent.

Why this task rather than text
------------------------------
A character language model trained on a small corpus produces output that
can only be judged by eye. Addition has a ground truth, so the result is a
number rather than an impression, and the held-out set is guaranteed unseen
because the split hashes the problem itself (see `nabla/data.py`).

It is also a genuine test of the architecture. Addition requires carrying,
which is a sequential dependency between output positions: the model has to
learn to attend to the digit it just produced. A bag-of-digits model cannot
do it, so accuracy above chance is evidence that attention is working, not
just that the optimizer is.

    python experiments/02_transformer_addition.py --steps 4000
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
from nabla.data import AdditionTask
from nabla.utils import count_parameters, set_seed

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def generate(model, task, prompts: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Greedy autoregressive decode of the answer digits.

    Evaluated in chunks. A forward pass keeps every intermediate activation
    alive at once, so a 2000-row batch through a 2-layer model materialises
    well over a gigabyte of float64 -- enough to be killed on a modest
    machine. Chunking bounds peak memory without changing the result.
    """
    outputs = []
    with no_grad():
        for start in range(0, len(prompts), chunk):
            sequence = prompts[start : start + chunk].copy()
            for _ in range(task.answer_len):
                logits = model(sequence)
                next_token = logits.data[:, -1, :].argmax(-1)[:, None]
                sequence = np.concatenate([sequence, next_token], axis=1)
            outputs.append(sequence[:, task.prompt_len :])
    return np.concatenate(outputs, axis=0)


def exact_match(model, task, rng, n=1000, split="test"):
    """Returns (exact-match rate, per-position digit accuracy)."""
    model.eval()
    full = task.sample_raw(n, split, rng)
    prompts = full[:, : task.prompt_len]
    truth = full[:, task.prompt_len :]
    predicted = generate(model, task, prompts)
    model.train()
    per_digit = (predicted == truth).mean(axis=0)
    return float((predicted == truth).all(axis=1).mean()), per_digit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--digits", type=int, default=3)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = set_seed(args.seed)
    os.makedirs(RESULTS, exist_ok=True)

    task = AdditionTask(args.digits)
    model = nn.GPT(
        vocab_size=task.vocab_size,
        block_size=task.block_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        rng=rng,
    )
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = optim.CosineSchedule(
        opt, base_lr=args.lr, total_steps=args.steps, warmup_steps=args.steps // 20
    )

    print(f"task       {args.digits}-digit addition, answer written in reverse")
    print(f"sequence   {task.decode(task.encode_problem(457, 829))}  (context {task.block_size})")
    print(f"model      {args.n_layers} layers, {args.n_heads} heads, d_model {args.d_model}")
    print(f"parameters {count_parameters(model):,}")
    print(f"chance     exact match 1/10^{task.answer_len} = {10.0 ** -task.answer_len:.0e}\n")

    history = {"step": [], "train_loss": [], "test_loss": [], "exact_match": [], "lr": []}
    start = time.time()

    for step in range(1, args.steps + 1):
        x, y, mask = task.sample(args.batch_size, "train", rng)
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y, mask=mask)
        loss.backward()
        optim.clip_grad_norm(model.parameters(), 1.0)
        lr = schedule.step()
        opt.step()

        if step % args.eval_every == 0 or step == 1:
            model.eval()
            with no_grad():
                chunks = []
                xt, yt, mt = task.sample(512, "test", rng)
                for s0 in range(0, len(xt), 256):
                    sl = slice(s0, s0 + 256)
                    chunks.append(F.cross_entropy(model(xt[sl]), yt[sl], mask=mt[sl]).item())
                test_loss = float(np.mean(chunks))
            model.train()
            em, per_digit = exact_match(model, task, rng, n=500)
            history["step"].append(step)
            history["train_loss"].append(loss.item())
            history["test_loss"].append(test_loss)
            history["exact_match"].append(em)
            history["lr"].append(lr)
            rate = (time.time() - start) / step
            print(
                f"  step {step:5d}  train {loss.item():.4f}  test {test_loss:.4f}  "
                f"exact {em:6.2%}  lr {lr:.2e}  {rate*1000:.0f} ms/step"
            )

    elapsed = time.time() - start
    final_em, per_digit = exact_match(model, task, rng, n=2000)
    train_em, _ = exact_match(model, task, rng, n=1000, split="train")

    print(f"\ntrained in {elapsed/60:.1f} min ({elapsed/args.steps*1000:.0f} ms/step)")
    print(f"held-out exact match  {final_em:.2%}   (2000 unseen problems)")
    print(f"training exact match  {train_em:.2%}")
    print("per-position digit accuracy (least significant first):")
    for i, acc in enumerate(per_digit):
        print(f"  digit {i} (10^{i}): {acc:.2%}")

    print("\nsample predictions:")
    full = task.sample_raw(8, "test", rng)
    prompts = full[:, : task.prompt_len]
    truth = full[:, task.prompt_len :]
    predicted = generate(model, task, prompts)
    for p, t, g in zip(prompts, truth, predicted):
        question = task.decode(p)
        got = task.decode(g)[::-1].lstrip("0") or "0"
        want = task.decode(t)[::-1].lstrip("0") or "0"
        print(f"  {question}{got:>5}   {'correct' if got == want else 'wrong, expected ' + want}")

    summary = {
        "task": f"{args.digits}-digit addition",
        "parameters": count_parameters(model),
        "steps": args.steps,
        "train_minutes": round(elapsed / 60, 2),
        "ms_per_step": round(elapsed / args.steps * 1000, 1),
        "heldout_exact_match": round(final_em, 4),
        "train_exact_match": round(train_em, 4),
        "chance_exact_match": 10.0 ** -task.answer_len,
        "per_position_accuracy": [round(float(a), 4) for a in per_digit],
        "history": history,
    }
    with open(os.path.join(RESULTS, "02_transformer_addition.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
        ax1.plot(history["step"], history["train_loss"], label="train")
        ax1.plot(history["step"], history["test_loss"], label="held-out")
        ax1.set_xlabel("step"); ax1.set_ylabel("cross-entropy on answer digits")
        ax1.legend(); ax1.set_title("Loss")
        ax2.plot(history["step"], history["exact_match"], c="tab:purple")
        ax2.set_xlabel("step"); ax2.set_ylabel("exact-match accuracy")
        ax2.set_ylim(0, 1.02); ax2.set_title("Held-out exact match")
        fig.suptitle(f"{args.n_layers}-layer transformer learning {args.digits}-digit addition")
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS, "02_transformer_addition.png"), dpi=130)
        print("\nwrote results/02_transformer_addition.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
