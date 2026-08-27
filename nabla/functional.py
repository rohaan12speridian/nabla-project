"""Loss functions and metrics."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .tensor import DEFAULT_DTYPE, Tensor


def cross_entropy(
    logits: Tensor, targets: np.ndarray, mask: Optional[np.ndarray] = None
) -> Tensor:
    """Mean negative log-likelihood over a batch of integer targets.

    `logits` is (N, C) or (N, T, C); `targets` is (N,) or (N, T).

    `mask` optionally weights each position by 0 or 1 and renormalises by the
    number of unmasked positions. The sequence task uses it to score only the
    answer digits: without it, most of the gradient would be spent teaching
    the model to echo back the prompt it was just handed -- a subtask it
    solves in a few hundred steps and which reveals nothing about whether it
    can add.

    This is written as a single fused primitive rather than composed from
    `log_softmax` + gather + mean. Two reasons:

    * the gradient of the composition collapses to `(softmax(x) - onehot)/N`
      analytically, so computing it directly skips three intermediate
      arrays per call -- measurable on the transformer's inner loop;
    * the fused form never evaluates `log(0)`, whereas the composition can
      when a target class is assigned a probability that underflows.

    `tests/test_functional.py` asserts the fused version agrees with the
    naive composition on both value and gradient to 1e-10, so the
    optimisation is verified rather than assumed.
    """
    targets = np.asarray(targets)
    flat_logits = logits.reshape(-1, logits.shape[-1]) if logits.ndim > 2 else logits
    flat_targets = targets.reshape(-1)

    x = flat_logits.data
    n, c = x.shape
    if flat_targets.shape[0] != n:
        raise ValueError(f"expected {n} targets, received {flat_targets.shape[0]}")

    shifted = x - x.max(axis=-1, keepdims=True)
    logsumexp = np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    log_probs = shifted - logsumexp
    picked = log_probs[np.arange(n), flat_targets]
    if mask is None:
        weights = np.ones(n, dtype=DEFAULT_DTYPE)
        denom = float(n)
    else:
        weights = np.asarray(mask, dtype=DEFAULT_DTYPE).reshape(-1)
        if weights.shape[0] != n:
            raise ValueError(f"expected a mask of {n} positions")
        denom = float(weights.sum())
        if denom == 0.0:
            raise ValueError("mask selects no positions")
    loss_value = -(picked * weights).sum() / denom

    out = flat_logits._make(np.asarray(loss_value), (flat_logits,), "cross_entropy")

    def _backward() -> None:
        if not flat_logits.requires_grad:
            return
        probs = np.exp(log_probs)
        probs[np.arange(n), flat_targets] -= 1.0
        flat_logits._accumulate(out.grad * probs * weights[:, None] / denom)

    out._backward = _backward
    return out


def mse_loss(prediction: Tensor, target) -> Tensor:
    diff = prediction - (target if isinstance(target, Tensor) else Tensor(target))
    return (diff * diff).mean()


def accuracy(logits: Tensor, targets: np.ndarray) -> float:
    preds = logits.data.reshape(-1, logits.shape[-1]).argmax(axis=-1)
    return float((preds == np.asarray(targets).reshape(-1)).mean())


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    return x.softmax(axis)


def log_softmax(x: Tensor, axis: int = -1) -> Tensor:
    return x.log_softmax(axis)


def one_hot(indices: np.ndarray, num_classes: int) -> np.ndarray:
    indices = np.asarray(indices).reshape(-1)
    out = np.zeros((indices.shape[0], num_classes), dtype=DEFAULT_DTYPE)
    out[np.arange(indices.shape[0]), indices] = 1.0
    return out
