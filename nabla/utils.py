"""Verification and reproducibility helpers.

`gradcheck` is the load-bearing piece of this repository. Every operator and
every layer is validated against a central finite-difference estimate of its
own derivative, so a wrong backward pass fails a test instead of quietly
producing a model that trains slightly worse than it should.
"""

from __future__ import annotations

import random
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from .tensor import DEFAULT_DTYPE, Tensor


def set_seed(seed: int) -> np.random.Generator:
    """Seed every source of randomness this project uses and hand back a
    generator, so experiments are reproducible from the command line."""
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def numerical_gradient(
    fn: Callable[..., Tensor], inputs: Sequence[Tensor], eps: float = 1e-6
) -> List[np.ndarray]:
    """Central-difference estimate of d fn / d input for each input.

    Central differences are used rather than forward differences because the
    error term is O(eps^2) instead of O(eps): at eps=1e-6 in float64 that is
    the difference between ~1e-12 and ~1e-6 agreement, and the latter is not
    tight enough to catch a subtly wrong Jacobian.
    """
    grads: List[np.ndarray] = []
    for target in inputs:
        g = np.zeros_like(target.data)
        flat = target.data.reshape(-1)
        for i in range(flat.size):
            original = flat[i]

            flat[i] = original + eps
            plus = float(fn(*inputs).data.sum())

            flat[i] = original - eps
            minus = float(fn(*inputs).data.sum())

            flat[i] = original
            g.reshape(-1)[i] = (plus - minus) / (2 * eps)
        grads.append(g)
    return grads


def gradcheck(
    fn: Callable[..., Tensor],
    inputs: Sequence[Tensor],
    eps: float = 1e-6,
    atol: float = 1e-7,
    rtol: float = 1e-4,
    raise_on_fail: bool = True,
) -> Dict[str, float]:
    """Compare analytic gradients against central finite differences.

    The pass criterion is `|analytic - numeric| <= atol + rtol * |numeric|`,
    the same mixed absolute/relative form used by `numpy.allclose` and
    `torch.autograd.gradcheck`. A pure relative criterion is wrong here, and
    this library contains a clean example of why.

    In `CausalSelfAttention`, the gradient with respect to the *key* bias is
    identically zero: adding a constant vector to every key shifts every
    score in a softmax row by the same amount, and softmax is invariant to
    a constant shift along its axis. The analytic gradient duly comes back
    at ~1e-17. The finite-difference estimate cannot come back at 1e-17 --
    its own truncation error is ~1e-9 -- so the relative error between the
    two is O(1) and a relative-only check reports a failure on a gradient
    that is not merely correct but exactly correct.
    `tests/test_attention.py::test_key_bias_gradient_is_zero` pins this
    property down directly.

    Returns both error measures so callers can report them.
    """
    for t in inputs:
        t.requires_grad = True
        t.zero_grad()

    out = fn(*inputs)
    out.sum().backward()
    analytic = [t.grad if t.grad is not None else np.zeros_like(t.data) for t in inputs]
    numeric = numerical_gradient(fn, inputs, eps=eps)

    max_abs = 0.0
    max_rel = 0.0
    ok = True
    for a, n in zip(analytic, numeric):
        abs_err = np.abs(a - n)
        max_abs = max(max_abs, float(abs_err.max(initial=0.0)))
        significant = np.abs(n) > 1e-6
        if significant.any():
            rel = abs_err[significant] / np.abs(n[significant])
            max_rel = max(max_rel, float(rel.max()))
        ok = ok and bool(np.all(abs_err <= atol + rtol * np.abs(n)))

    if raise_on_fail and not ok:
        raise AssertionError(
            f"gradcheck failed: max absolute error {max_abs:.3e}, "
            f"max relative error {max_rel:.3e} (atol={atol:.1e}, rtol={rtol:.1e})"
        )
    return {"max_abs_error": max_abs, "max_rel_error": max_rel, "passed": ok}


def count_parameters(module) -> int:
    return int(sum(p.size for p in module.parameters()))


def one_hot(indices: np.ndarray, num_classes: int) -> np.ndarray:
    out = np.zeros((indices.shape[0], num_classes), dtype=DEFAULT_DTYPE)
    out[np.arange(indices.shape[0]), indices] = 1.0
    return out
