# nabla

A reverse-mode automatic differentiation engine and neural network library,
written from scratch in NumPy — then used to train a transformer that learns
multi-digit addition to **99.9% exact match on held-out problems**.

No PyTorch, no TensorFlow, no JAX. NumPy provides array arithmetic; every
derivative, every layer, every optimizer in this repository is implemented
here and verified against finite differences.

```python
import nabla
from nabla import nn, optim, functional as F

model = nn.GPT(vocab_size=12, block_size=11, d_model=64, n_heads=4, n_layers=2)
opt = optim.AdamW(model.parameters(), lr=3e-3)

loss = F.cross_entropy(model(batch_x), batch_y)
loss.backward()          # reverse-mode autodiff, implemented in nabla/tensor.py
opt.step()
```

---

## Results

Every number below was produced by a script in `experiments/`, on CPU, and can
be reproduced with `make experiments`. Raw metrics land in `results/*.json`.

| Experiment | Result | Reference |
|---|---|---|
| **Transformer learns 3-digit addition** | **99.90%** exact match on 2,000 unseen problems | chance = 0.01% |
| **MLP on scikit-learn digits** | **98.61%** test accuracy | scikit-learn `MLPClassifier`, same architecture and split: **98.61%** |
| **Gradient correctness** | max absolute error **5.4e-09** vs central finite differences | across every operator and layer |
| **Test suite** | **104 tests**, all passing | `pytest tests` |

### 1. A transformer that can actually add

`experiments/02_transformer_addition.py`

The model is shown `457+829=` one character at a time and must emit the digits
of the sum. It is graded on **exact match** — every digit correct, or the
problem is wrong. Partial credit would let a model that has only learned digit
frequencies look competent.

```
task       3-digit addition, answer written in reverse
model      2 layers, 4 heads, d_model 64
parameters 102,336
chance     exact match 1/10^4 = 1e-04

  step   500  train 0.0984  test 0.1899  exact  70.00%
  step  1000  train 0.0003  test 0.0011  exact 100.00%
  step  6000  train 0.0000  test 0.0007  exact 100.00%

trained in 9.6 min (96 ms/step)
held-out exact match  99.90%   (2000 unseen problems)
per-position digit accuracy: 100.00% / 99.90% / 100.00% / 100.00%

  057+171=  228   correct
  533+669= 1202   correct
  618+554= 1172   correct
  986+528= 1514   correct
```

**The held-out set is genuinely held out.** The train/test split hashes the
*problem*, not the sample index, so a sum seen in training can never appear at
evaluation time. A generator sampling uniformly from 10^6 problems otherwise
leaks a large fraction of the test set into training and the reported number
means nothing.

**Why this task and not text.** A character language model trained on a small
corpus produces output that can only be judged by eye. Addition has a ground
truth, so the result is a number rather than an impression. It also genuinely
exercises the architecture: carrying is a sequential dependency between output
positions, so the model must learn to attend to the digit it just produced. A
bag-of-digits model cannot do it.

### 2. Cross-checked against scikit-learn

`experiments/01_mlp_digits.py`

```
nabla    test accuracy 0.9861   (1.1s, 60 epochs)
sklearn  test accuracy 0.9861   (same architecture, same split)
gap      0.00 percentage points
```

This experiment exists to try to *falsify* the engine. A subtly wrong autodiff
implementation — a mis-scaled gradient, a broadcast summed over the wrong axis —
will still train to a plausible-looking accuracy, because gradient descent is
forgiving. Matching an independent, widely-used implementation on identical
data is evidence that the engine is not merely convergent but correct.

### 3. Ablations

`experiments/03_ablations.py`

Each run removes exactly one thing from the working configuration and retrains,
across 3 seeds on a fixed 1,200-step budget. Predictions were written down
before the runs, so the table can be read as a result rather than a story
fitted to the numbers afterwards.

| Configuration | Mean exact match | Range across 3 seeds | vs baseline |
|---|---|---|---|
| baseline (2 layers, reversed answer) | 86.6% | 79% – 91% | — |
| natural digit order | 88.4% | 83% – 97% | +1.8 pp |
| 1 layer instead of 2 | 70.0% | **10% – 100%** | −16.6 pp |
| no positional embeddings | 0.1% | 0% – 0% | **−86.5 pp** |

**Two of the three predictions were wrong, and the seeds are the reason.**

*Positional embeddings were the one confirmed prediction, emphatically.* Every
seed lands at 0%. Attention is permutation-equivariant, so without a position
signal `457+829=` and `754+928=` are literally the same input. The model cannot
do better than guessing, and does not.

*The digit-order claim did not survive.* The reversed encoding is standard
folklore and the mechanism is real — addition carries right to left — but at 3
digits the measured gap is +1.8 pp with ranges that overlap almost entirely.
On this evidence the effect is indistinguishable from seed noise. The honest
reading is that 3 digits is short enough that the model learns the carry chain
in either direction within the budget; the encoding would be expected to matter
at larger digit counts, but that is a hypothesis this experiment does not test.

*Depth is about reliability, not capability.* One layer scored 100%, 100%, and
10%. The mean of 70% describes no individual run — two seeds solved the task
outright and one never left the ground. The second layer does not make the task
solvable; it makes it *reliably* solvable. A single-seed experiment here would
have reported either "depth is unnecessary" or "one layer cannot add", and both
conclusions would have been confidently wrong.

This is why the sweep runs multiple seeds. On a fixed budget this task has a
sharp phase transition — a run sits near 0% for hundreds of steps, then snaps
to 100% within a few dozen — so a single seed largely measures whether that
transition happened to land inside the budget.

### 4. Optimizers

`experiments/04_optimizers.py`

Every optimizer starts from an identical copy of the same initial weights and
sees the same batches in the same order, so the curves differ only by update
rule.

| Optimizer | Final test accuracy | Epochs to reach 90% |
|---|---|---|
| SGD (lr 0.05) | 97.78% | 7 |
| SGD + momentum 0.9 | 98.33% | 2 |
| SGD + Nesterov 0.9 | 98.06% | 2 |
| Adam (lr 3e-3) | 98.61% | **1** |
| AdamW (lr 3e-3, wd 0.01) | 98.61% | **1** |

Momentum reaching 90% in 2 epochs against plain SGD's 7 is the textbook claim,
measured rather than repeated.

---

## Correctness

The engine is verified three independent ways.

**Finite differences.** Every operator and every layer is checked against a
central-difference estimate of its own derivative, at `h = 1e-6` in float64.
Max absolute error observed:

| Component | Max absolute error |
|---|---|
| Linear | 2.1e-10 |
| LayerNorm | 4.7e-10 |
| MLP | 1.1e-10 |
| CausalSelfAttention | 1.7e-09 |
| TransformerBlock | 5.4e-09 |

**Analytic identities.** Where finite differences go blind — saturated
sigmoids, exactly-zero gradients — the analytic result is compared to a closed
form instead. `sigmoid` matches `s(1-s)` to 1e-15.

**Behavioural contracts.** Causal masking is tested by perturbing a later
token and asserting earlier predictions do not move. LayerNorm is tested for
unit output statistics. AdamW is tested to shrink a weight whose gradient is
exactly zero, which Adam's coupled decay cannot do.

### One finding worth reading

**The gradient of the key bias in attention is exactly zero.**

Scores are `q · k / sqrt(d)`. Add a constant vector `c` to every key: each
score in a row changes by `q · c` — the *same* amount for every key in that
row. Softmax is invariant to a constant shift along its axis, so the output
does not move at all, and `dL/db_k = 0` identically, for every input.

This first appeared as a gradcheck *failure*. The analytic gradient came back
at 1e-17; finite differences returned 1e-9 truncation noise; the relative error
between two near-zero numbers is O(1). The gradient was not just correct but
exactly correct — the test criterion was wrong. `gradcheck` now uses the mixed
`atol + rtol * |numeric|` form, and
`test_key_bias_gradient_is_exactly_zero` pins the property down directly,
asserting the *query* bias gradient is non-zero so the test cannot pass by the
whole thing being broken.

Full derivation in [`docs/DESIGN.md`](docs/DESIGN.md).

---

## What is implemented

**Engine** (`nabla/tensor.py`) — dynamic computation graph, iterative
reverse-topological sort, correct gradient un-broadcasting, `no_grad()` context.

Operators: `+ - * / @ **`, `sum`, `mean`, `var`, `max`, `exp`, `log`, `sqrt`,
`reshape`, `transpose`, `swapaxes`, indexing and gather, `relu`, `tanh`,
`sigmoid`, `gelu`, `softmax`, `log_softmax`.

**Layers** (`nabla/nn.py`) — `Linear`, `Embedding`, `LayerNorm`, `Dropout`,
`Sequential`, `MLP`, `CausalSelfAttention`, `TransformerBlock`, `GPT`.

**Optimizers** (`nabla/optim.py`) — `SGD` with momentum and Nesterov, `Adam`
with bias correction, `AdamW` with decoupled decay, gradient-norm clipping,
cosine schedule with linear warmup.

**Losses** (`nabla/functional.py`) — fused numerically-stable cross-entropy
with optional position masking, MSE.

---

## Quick start

```bash
git clone <this-repo> && cd nabla
pip install -e ".[dev]"

make test           # 104 tests, ~7 seconds
make experiments    # reproduces every number above, ~25 minutes on CPU
```

Individual runs:

```bash
python experiments/01_mlp_digits.py
python experiments/02_transformer_addition.py --steps 6000
python experiments/03_ablations.py --seeds 3
python experiments/04_optimizers.py
```

Everything is seeded; reruns reproduce the reported figures.

### The engine in 20 lines

```python
from nabla import Tensor

x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
w = Tensor([[0.5], [-1.0]], requires_grad=True)

y = (x @ w).relu().sum()
y.backward()

print(x.grad)   # d y / d x
print(w.grad)   # d y / d w
```

---

## Layout

```
nabla/
  tensor.py       autodiff engine: graph, operators, backward()
  nn.py           layers, from Linear up to a GPT-style transformer
  optim.py        SGD / Adam / AdamW, clipping, LR schedule
  functional.py   fused cross-entropy, MSE, metrics
  data.py         batching, splits, the arithmetic task
  utils.py        gradcheck, seeding
tests/            104 tests: gradients, stability, layers, optimizers, data
experiments/      the four scripts that produce every number in this README
docs/DESIGN.md    the mathematics and the engineering decisions
results/          generated metrics and figures
```

---

## Known limits

* **CPU and float64 only.** No GPU backend, no mixed precision. Correctness and
  legibility were the goals; a `d_model=768` model would be impractical here.
* **No graph-level fusion or buffer reuse.** Every operation allocates.
* **Dense attention**, `O(T²)` in sequence length. Fine at `T = 11`.
* **No serialisation.** Models live for the length of a process.

Each is a deliberate trade, not an oversight. This repository is meant to be
read.

---

## Author

**Roohan Tariq** — [github.com/rohaan12speridian](https://github.com/rohaan12speridian)

Built as a study of automatic differentiation and transformer internals: the
goal was to be able to derive, implement and verify every gradient in the
stack rather than call one.

## License

MIT — see [`LICENSE`](LICENSE).
