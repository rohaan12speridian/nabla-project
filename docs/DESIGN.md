# Design notes

Why the engine is built the way it is. Read `nabla/tensor.py` alongside this.

---

## 1. Why reverse mode

A neural network is a function `f: R^n -> R`, where `n` is the parameter count
and the single output is the loss. Both modes of automatic differentiation
compute exact derivatives; they differ in what a single pass costs.

| | one pass gives you | passes for a full gradient |
|---|---|---|
| Forward mode | the derivative w.r.t. **one input** | `n` |
| Reverse mode | the derivative w.r.t. **all inputs** | `1` |

With `n = 102,336` (the transformer in experiment 2), forward mode needs a
hundred thousand passes per training step and reverse mode needs one. Reverse
mode is not a preference; at this scale it is the only option.

The cost is memory: reverse mode must keep every intermediate value alive
until the backward pass consumes it, which is why `generate()` in experiment 2
runs under `no_grad()` and in chunks.

## 2. The graph

Every operation returns a new `Tensor` carrying two extra fields:

```python
out._prev     = (self, other)     # who produced me
out._backward = closure           # how to push gradient to them
```

The closure captures exactly the values its own derivative needs, and nothing
else. `mul` captures both operands; `exp` captures its *output* rather than
its input, because `d/dx e^x = e^x` and the result is already computed.

`backward()` then runs:

1. reverse-topological sort of everything reachable from the loss,
2. seed `loss.grad = 1`,
3. call each node's closure once, in that order.

The ordering guarantee is what makes it correct: a node's closure runs only
after every consumer of that node has contributed its share, so `.grad` is
complete before it is read.

### The sort is iterative, deliberately

The textbook implementation is a recursive DFS. It works on toy examples and
fails on real ones -- a two-layer transformer builds a graph a few thousand
nodes deep, and Python's recursion limit is 1000. `_topological_order` uses an
explicit stack with a "children already expanded" flag instead.
`test_deep_graph_does_not_overflow_the_stack` chains 5000 operations to keep
this honest.

## 3. Broadcasting is the part that bites

NumPy will happily compute `(64, 128) + (128,)`. Shapes disagree, so the
gradient flowing back to the bias has shape `(64, 128)` and the bias has shape
`(128,)`.

The rule: **the adjoint of a copy is a sum.** Forward broadcasting copies the
bias across 64 rows, so backward must sum the incoming gradient over those 64
rows. `_unbroadcast` handles both ways an array can be stretched -- axes
prepended, and axes expanded from length 1 -- and every accumulation goes
through it.

Get this wrong and nothing crashes. The gradient is simply 64x too large, the
model trains a bit worse, and you spend a week blaming the learning rate.

## 4. Numerical stability

Three places where the mathematically obvious expression is the wrong code.

**Softmax.** `exp(1000)` overflows to `inf` and `inf/inf` is `nan`. Subtracting
the row max first is exactly equivalent algebraically (the constant cancels)
and always finite.

**log-softmax.** Even a stable softmax underflows to `0` for a logit ~750
below the max, and `log(0) = -inf`. Computing `x - max - log(sum(exp(x - max)))`
never forms the small probability at all.
`test_log_softmax_does_not_underflow_where_log_of_softmax_would` asserts the
naive route dies and this one does not, on the same input.

**Sigmoid.** `1/(1 + exp(-x))` overflows for large negative `x`. The
implementation branches on the sign and uses `e^x/(1 + e^x)` on the negative
half, which is the same function written so nothing large is exponentiated.

**Cross-entropy** fuses all of this. The gradient of mean NLL with respect to
the logits collapses analytically to

```
dL/dz = (softmax(z) - onehot(y)) / N
```

so the fused version is both faster and cannot evaluate `log(0)`.
`tests/test_functional.py` checks it against the naive composition on value
*and* gradient to 1e-12, so the optimisation is verified rather than trusted.

## 5. What gradient checking can and cannot tell you

`gradcheck` compares each analytic gradient to a central finite difference:

```
df/dx ~= (f(x + h) - f(x - h)) / 2h    with error O(h^2)
```

Central rather than forward differences: at `h = 1e-6` in float64 that is
agreement to ~1e-12 instead of ~1e-6, and only the tighter bound catches a
subtly wrong Jacobian.

The pass criterion is `|analytic - numeric| <= atol + rtol * |numeric|`, not
pure relative error, and this repository contains a clean example of why.

**The key-bias gradient is exactly zero.** In attention, scores are
`q . k / sqrt(d)`. Add a constant vector `c` to every key: each score in a row
changes by `q . c`, the *same* amount for every key in that row. Softmax is
invariant to a constant shift along its axis, so the output does not move at
all, and

```
dL/db_k = 0     identically, for every input
```

The analytic gradient returns ~1e-17. Finite differences cannot return 1e-17 --
their own truncation error is ~1e-9 -- so the relative error between the two is
O(1), and a relative-only check reports a failure on a gradient that is not
just correct but exactly correct.
`test_key_bias_gradient_is_exactly_zero` pins the property down directly,
and asserts the query bias gradient is *not* zero, so the test cannot pass by
the whole thing being broken.

Finite differences also go blind wherever the function saturates. For
`sigmoid(-30)`, both value and derivative are ~1e-13; adding that to a sum of
order 1 loses it entirely to floating-point cancellation. Those cases are
covered by comparing against the closed form instead
(`test_sigmoid_gradient_matches_closed_form`, agreement to 1e-15).

## 6. Architecture choices in the transformer

**Pre-norm blocks.** `x + attn(ln(x))` rather than `ln(x + attn(x))`. Pre-norm
leaves an unobstructed identity path from the loss back to the embeddings, so
the model trains without the learning-rate warmup that post-norm transformers
need. The cosine schedule here uses a short warmup anyway, but it is not doing
the heavy lifting.

**Fused QKV projection.** One matmul of width `3 * d_model`, then a slice,
rather than three separate projections. Same arithmetic, one large GEMM
instead of three small ones -- worth roughly 15% of step time in NumPy, where
per-call overhead is significant.

**Masking with -1e9, not -inf.** A fully-masked row would give
`-inf - (-inf) = nan` inside the softmax shift. A large finite penalty is
numerically identical after exponentiation and never produces `nan`.
`test_masked_positions_use_a_large_finite_penalty_not_infinity` guards it.

**Answer digits written in reverse.** Addition carries right to left, so under
the natural ordering the first digit the model must emit depends on every carry
in the problem, whereas reversed each digit depends only on digits already
emitted. That is the standard argument, and experiment 3 was written to confirm
it.

It did not. Across three seeds the reversed encoding scored 86.6% mean and the
natural ordering 88.4%, with ranges that almost entirely overlap — the effect is
indistinguishable from seed noise at 3 digits. The mechanism is real, but three
digits appears to be short enough that the model learns the carry chain in
either direction within the budget. The claim is left in the code as a *tested*
one, with the result reported against it, rather than removed to make the
design look prescient.

The same sweep produced a sharper lesson about single-seed experiments. The
one-layer ablation scored 100%, 100%, and 10%. Its mean of 70% describes no
individual run: two seeds solved the task and one never started. Depth here
buys *reliability*, not capability — and either single seed alone would have
supported a confident, wrong conclusion.

## 7. Known limits

* **CPU and float64 only.** No GPU backend, no mixed precision. Correctness and
  legibility were the goals; a `d_model=768` model would be impractical here.
* **No graph-level fusion or memory reuse.** Every operation allocates. A real
  framework would reuse buffers and fuse elementwise chains.
* **Dense attention.** `O(T^2)` memory in sequence length, fine at `T = 11`.
* **No serialisation.** Models live for the length of a process.

Each of these is a deliberate trade, not an oversight -- the repository is
meant to be read.
