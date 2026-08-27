"""Experiment 3 -- ablations on the addition task.

Experiment 2 shows the model works. It does not show *why*, and a design
document full of confident claims about why something works is worth very
little if none of the claims were tested. Each run below removes exactly one
thing from the working configuration and re-trains from the same seed, so
the difference in held-out accuracy is attributable to that one change.

The questions
-------------
1. Does writing the answer least-significant-digit-first actually matter, or
   is that just folklore? Prediction: it matters a lot. Addition carries
   right to left, so under the natural ordering the very first digit the
   model must emit depends on every carry in the problem.
2. Is one transformer layer enough? Prediction: no. A single block can
   attend to the input digits but has no second round of mixing in which to
   propagate a carry.
3. How much do positional embeddings contribute? Prediction: the task
   collapses. Without them the model sees a bag of characters, and
   `457+829=` and `754+928=` are indistinguishable inputs.

Every configuration is run across several seeds. That is not decoration. On
a fixed budget this task has a sharp phase transition -- a run sits near 0%
for hundreds of steps and then snaps to 100% within a few dozen -- so a
single seed mostly measures whether that transition happened to land inside
the budget. One seed here would have produced a confident and wrong answer;
the multi-seed spread is reported below alongside the mean.

The budget is deliberately short (1200 steps), because at 6000 steps every
configuration except one reaches 100% and the comparison measures nothing.
What is being measured is therefore sample efficiency: how reliably a
configuration reaches the solution within a fixed budget.

    python experiments/03_ablations.py --seeds 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nabla import no_grad, nn, optim
from nabla import functional as F
from nabla.data import AdditionTask
from nabla.utils import count_parameters, set_seed

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def greedy_exact_match(model, task, rng, n=500, chunk=250) -> float:
    model.eval()
    full = task.sample_raw(n, "test", rng)
    prompts, truth = full[:, : task.prompt_len], full[:, task.prompt_len :]
    predicted = []
    with no_grad():
        for start in range(0, len(prompts), chunk):
            seq = prompts[start : start + chunk].copy()
            for _ in range(task.answer_len):
                nxt = model(seq).data[:, -1, :].argmax(-1)[:, None]
                seq = np.concatenate([seq, nxt], axis=1)
            predicted.append(seq[:, task.prompt_len :])
    model.train()
    return float((np.concatenate(predicted) == truth).all(axis=1).mean())


def run(name, steps, seed, reverse_answer=True, n_layers=2, learn_positions=True,
        d_model=64, n_heads=4, batch_size=64, lr=3e-3):
    rng = set_seed(seed)
    task = AdditionTask(3, reverse_answer=reverse_answer)
    model = nn.GPT(
        task.vocab_size, task.block_size, d_model=d_model, n_heads=n_heads,
        n_layers=n_layers, rng=rng, learn_positions=learn_positions,
    )
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = optim.CosineSchedule(opt, base_lr=lr, total_steps=steps, warmup_steps=steps // 20)

    curve = {"step": [], "exact_match": []}
    start = time.time()
    for step in range(1, steps + 1):
        x, y, mask = task.sample(batch_size, "train", rng)
        opt.zero_grad()
        F.cross_entropy(model(x), y, mask=mask).backward()
        optim.clip_grad_norm(model.parameters(), 1.0)
        sched.step()
        opt.step()
        if step % 200 == 0:
            em = greedy_exact_match(model, task, rng, n=300)
            curve["step"].append(step)
            curve["exact_match"].append(em)

    final = greedy_exact_match(model, task, rng, n=1000)
    elapsed = time.time() - start
    print(f"  {name:34s} exact match {final:7.2%}   params {count_parameters(model):7,}   {elapsed/60:.1f} min")
    return {"name": name, "exact_match": round(final, 4),
            "parameters": count_parameters(model),
            "minutes": round(elapsed / 60, 2), "curve": curve}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    os.makedirs(RESULTS, exist_ok=True)

    configs = [
        ("baseline (2 layers, reversed)", {}),
        ("natural digit order", {"reverse_answer": False}),
        ("1 layer instead of 2", {"n_layers": 1}),
        ("no positional embeddings", {"learn_positions": False}),
    ]
    # Stated before running, so the table below can be read as a result
    # rather than as a story fitted to the numbers afterwards.
    predictions = {
        "baseline (2 layers, reversed)": "reference point",
        "natural digit order": "much worse -- carries run right to left",
        "1 layer instead of 2": "worse -- no second round of mixing for a carry",
        "no positional embeddings": "collapses -- the input becomes a bag of characters",
    }

    # Runs are checkpointed to disk as they finish. A full sweep is ~25
    # minutes; resuming means an interrupted sweep costs one run, not all of
    # them, and lets the sweep be split across sessions.
    checkpoint = os.path.join(RESULTS, "03_ablations_runs.json")
    done = {}
    if os.path.exists(checkpoint):
        with open(checkpoint) as fh:
            done = json.load(fh)
        print(f"resuming: {len(done)} run(s) already on disk")

    print(f"{args.seeds} seeds x {args.steps} steps per configuration.\n")
    for name, kwargs in configs:
        for seed in range(args.seeds):
            key = f"{name}|seed{seed}|{args.steps}"
            if key in done:
                print(f"  {name + f' [seed {seed}]':34s} exact match {done[key]['exact_match']:7.2%}   (cached)")
                continue
            r = run(f"{name} [seed {seed}]", args.steps, seed, **kwargs)
            done[key] = r
            with open(checkpoint, "w") as fh:
                json.dump(done, fh, indent=2)
        print()

    table = {}
    for name, _ in configs:
        runs_for_name = [done[f"{name}|seed{s}|{args.steps}"] for s in range(args.seeds)]
        scores = [r["exact_match"] for r in runs_for_name]
        table[name] = {
            "runs": runs_for_name, "scores": scores,
            "params": runs_for_name[0]["parameters"],
            "mean": float(np.mean(scores)),
            "min": float(np.min(scores)), "max": float(np.max(scores)),
        }

    base_mean = table[configs[0][0]]["mean"]
    print(f"{'configuration':32s}{'mean':>8s}{'range':>16s}{'vs baseline':>13s}")
    print("-" * 69)
    for name, _ in configs:
        t = table[name]
        rng_txt = f"{t['min']:.0%} - {t['max']:.0%}"
        delta = "--" if name == configs[0][0] else f"{(t['mean'] - base_mean) * 100:+.1f} pp"
        print(f"{name:32s}{t['mean']:8.1%}{rng_txt:>16s}{delta:>13s}")

    print("\nprediction vs outcome:")
    for name, _ in configs:
        print(f"  {name:32s} predicted: {predictions[name]}")
        print(f"  {'':32s} measured:  {table[name]['mean']:.1%} mean")

    with open(os.path.join(RESULTS, "03_ablations.json"), "w") as fh:
        json.dump({"steps": args.steps, "seeds": args.seeds,
                   "predictions": predictions, "table": table}, fh, indent=2)
    runs = [table[n]["runs"][0] for n, _ in configs]

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        colours = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
        for (name, _), colour in zip(configs, colours):
            for i, r in enumerate(table[name]["runs"]):
                ax.plot(r["curve"]["step"], r["curve"]["exact_match"], color=colour,
                        alpha=0.75, lw=1.4, label=name if i == 0 else None)
        ax.set_xlabel("training step"); ax.set_ylabel("held-out exact match")
        ax.set_ylim(-0.02, 1.02); ax.legend(fontsize=8); ax.set_title(f"Ablations on 3-digit addition ({args.seeds} seeds each)")
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS, "03_ablations.png"), dpi=130)
        print("\nwrote results/03_ablations.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
