"""Reverse-mode automatic differentiation over NumPy arrays.

The engine is a dynamic (define-by-run) computation graph. Every `Tensor`
produced by an operation stores:

* `_prev`  -- the tensors it was computed from,
* `_backward` -- a closure that pushes gradient from this node to `_prev`.

`Tensor.backward()` walks the graph once in reverse topological order and
calls each closure exactly once, which is what makes the cost of the whole
backward pass linear in the number of operations rather than exponential.

Design notes worth knowing before reading the code
--------------------------------------------------
1. The topological sort is *iterative*, not recursive. A two-layer
   transformer builds a graph a few thousand nodes deep and Python's
   default recursion limit (1000) is reached almost immediately.
2. Gradients are "un-broadcast" before being accumulated (`_unbroadcast`).
   Forward broadcasting is implicit in NumPy; the reverse of a broadcast is
   a *sum* over the axes that were expanded. Getting this wrong is the most
   common bug in hand-written autodiff, and it stays silent until you use a
   bias vector.
3. The default dtype is float64. Central-difference gradient checking is
   meaningless in float32 -- the truncation error swamps the signal.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Iterable, List, Optional, Set, Tuple, Union

import numpy as np

DEFAULT_DTYPE = np.float64

ArrayLike = Union["Tensor", np.ndarray, float, int, list, tuple]

# Global switch, flipped by `no_grad()`. When off, no graph is recorded, which
# makes evaluation passes both faster and free of memory growth.
_GRAD_ENABLED = True


@contextmanager
def no_grad():
    """Disable graph construction inside the block (used for eval/inference)."""
    global _GRAD_ENABLED
    prev = _GRAD_ENABLED
    _GRAD_ENABLED = False
    try:
        yield
    finally:
        _GRAD_ENABLED = prev


def is_grad_enabled() -> bool:
    return _GRAD_ENABLED


def _unbroadcast(grad: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Reverse of NumPy broadcasting: sum `grad` down to `shape`.

    A forward broadcast copies a value across an axis; the adjoint of a copy
    is a sum. Two cases have to be handled: axes that were prepended
    (grad.ndim > len(shape)) and axes that were stretched from length 1.
    """
    if grad.shape == shape:
        return grad
    # Axes prepended by broadcasting.
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    # Axes stretched from size 1.
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)


class Tensor:
    """An n-dimensional array that remembers how it was computed."""

    __slots__ = ("data", "grad", "requires_grad", "_backward", "_prev", "_op")

    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        _children: Iterable["Tensor"] = (),
        _op: str = "",
    ) -> None:
        if isinstance(data, Tensor):
            data = data.data
        self.data: np.ndarray = np.asarray(data, dtype=DEFAULT_DTYPE)
        self.requires_grad: bool = bool(requires_grad) and _GRAD_ENABLED
        self.grad: Optional[np.ndarray] = None
        self._backward: Callable[[], None] = lambda: None
        self._prev: Tuple["Tensor", ...] = tuple(_children)
        self._op: str = _op

    # ------------------------------------------------------------------ #
    # Construction helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _coerce(other: ArrayLike) -> "Tensor":
        return other if isinstance(other, Tensor) else Tensor(other)

    def _make(
        self, data: np.ndarray, parents: Tuple["Tensor", ...], op: str
    ) -> "Tensor":
        """Build an output node, tracking gradients only when needed."""
        track = _GRAD_ENABLED and any(p.requires_grad for p in parents)
        out = Tensor(data, requires_grad=track, _children=parents if track else (), _op=op)
        return out

    @classmethod
    def zeros(cls, *shape: int, requires_grad: bool = False) -> "Tensor":
        return cls(np.zeros(shape, dtype=DEFAULT_DTYPE), requires_grad=requires_grad)

    @classmethod
    def ones(cls, *shape: int, requires_grad: bool = False) -> "Tensor":
        return cls(np.ones(shape, dtype=DEFAULT_DTYPE), requires_grad=requires_grad)

    @classmethod
    def randn(
        cls, *shape: int, std: float = 1.0, requires_grad: bool = False, rng=None
    ) -> "Tensor":
        gen = rng if rng is not None else np.random
        return cls(gen.standard_normal(shape) * std, requires_grad=requires_grad)

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    @property
    def T(self) -> "Tensor":
        return self.transpose()

    def item(self) -> float:
        return float(self.data.reshape(-1)[0])

    def numpy(self) -> np.ndarray:
        return self.data.copy()

    def detach(self) -> "Tensor":
        """A view of the same values with the history cut off."""
        return Tensor(self.data, requires_grad=False)

    def __repr__(self) -> str:
        op = f", op={self._op}" if self._op else ""
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad}{op})"

    def __len__(self) -> int:
        return self.shape[0]

    # ------------------------------------------------------------------ #
    # Gradient accumulation
    # ------------------------------------------------------------------ #

    def _accumulate(self, g: np.ndarray) -> None:
        g = _unbroadcast(np.asarray(g, dtype=DEFAULT_DTYPE), self.shape)
        self.grad = g.copy() if self.grad is None else self.grad + g

    def zero_grad(self) -> None:
        self.grad = None

    # ------------------------------------------------------------------ #
    # Elementwise arithmetic
    # ------------------------------------------------------------------ #

    def __add__(self, other: ArrayLike) -> "Tensor":
        other = self._coerce(other)
        out = self._make(self.data + other.data, (self, other), "add")

        def _backward() -> None:
            if self.requires_grad:
                self._accumulate(out.grad)
            if other.requires_grad:
                other._accumulate(out.grad)

        out._backward = _backward
        return out

    def __mul__(self, other: ArrayLike) -> "Tensor":
        other = self._coerce(other)
        out = self._make(self.data * other.data, (self, other), "mul")

        def _backward() -> None:
            if self.requires_grad:
                self._accumulate(out.grad * other.data)
            if other.requires_grad:
                other._accumulate(out.grad * self.data)

        out._backward = _backward
        return out

    def __pow__(self, exponent: float) -> "Tensor":
        if not isinstance(exponent, (int, float)):
            raise TypeError("only scalar exponents are supported")
        out = self._make(self.data**exponent, (self,), f"pow{exponent}")

        def _backward() -> None:
            if self.requires_grad:
                self._accumulate(out.grad * exponent * self.data ** (exponent - 1))

        out._backward = _backward
        return out

    def __neg__(self) -> "Tensor":
        return self * -1.0

    def __sub__(self, other: ArrayLike) -> "Tensor":
        return self + (-self._coerce(other))

    def __truediv__(self, other: ArrayLike) -> "Tensor":
        return self * (self._coerce(other) ** -1.0)

    def __radd__(self, other: ArrayLike) -> "Tensor":
        return self + other

    def __rmul__(self, other: ArrayLike) -> "Tensor":
        return self * other

    def __rsub__(self, other: ArrayLike) -> "Tensor":
        return self._coerce(other) + (-self)

    def __rtruediv__(self, other: ArrayLike) -> "Tensor":
        return self._coerce(other) * (self**-1.0)

    def __matmul__(self, other: ArrayLike) -> "Tensor":
        other = self._coerce(other)
        out = self._make(self.data @ other.data, (self, other), "matmul")

        def _backward() -> None:
            g = out.grad
            a, b = self.data, other.data
            if self.requires_grad:
                if b.ndim == 1:
                    ga = np.outer(g, b) if a.ndim > 1 else g * b
                else:
                    ga = g @ np.swapaxes(b, -1, -2)
                self._accumulate(ga)
            if other.requires_grad:
                if a.ndim == 1:
                    gb = np.outer(a, g) if b.ndim > 1 else a * g
                else:
                    gb = np.swapaxes(a, -1, -2) @ g
                other._accumulate(gb)

        out._backward = _backward
        return out

    def __rmatmul__(self, other: ArrayLike) -> "Tensor":
        return self._coerce(other) @ self

    # ------------------------------------------------------------------ #
    # Reductions
    # ------------------------------------------------------------------ #

    def sum(self, axis=None, keepdims: bool = False) -> "Tensor":
        out = self._make(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")
        in_shape = self.shape

        def _backward() -> None:
            if not self.requires_grad:
                return
            g = out.grad
            if axis is not None and not keepdims:
                axes = (axis,) if isinstance(axis, int) else tuple(axis)
                g = np.expand_dims(g, [a % len(in_shape) for a in axes])
            self._accumulate(np.broadcast_to(g, in_shape))

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims: bool = False) -> "Tensor":
        n = self.size if axis is None else int(np.prod(np.array(self.shape)[np.atleast_1d(axis)]))
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    def var(self, axis=None, keepdims: bool = False) -> "Tensor":
        """Biased (population) variance, kept differentiable end to end."""
        mu = self.mean(axis=axis, keepdims=True)
        centred = self - mu
        return (centred * centred).mean(axis=axis, keepdims=keepdims)

    def max(self, axis=None, keepdims: bool = False) -> "Tensor":
        result = self.data.max(axis=axis, keepdims=keepdims)
        out = self._make(result, (self,), "max")
        in_shape = self.shape

        def _backward() -> None:
            if not self.requires_grad:
                return
            g = out.grad
            ref = result
            if axis is not None and not keepdims:
                axes = (axis,) if isinstance(axis, int) else tuple(axis)
                expand = [a % len(in_shape) for a in axes]
                g = np.expand_dims(g, expand)
                ref = np.expand_dims(ref, expand)
            # Ties share the gradient equally, matching the subgradient
            # convention used by PyTorch's `amax`.
            mask = (self.data == ref).astype(DEFAULT_DTYPE)
            mask /= mask.sum(axis=axis, keepdims=True)
            self._accumulate(mask * g)

        out._backward = _backward
        return out

    # ------------------------------------------------------------------ #
    # Shape manipulation
    # ------------------------------------------------------------------ #

    def reshape(self, *shape: int) -> "Tensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        out = self._make(self.data.reshape(shape), (self,), "reshape")
        in_shape = self.shape

        def _backward() -> None:
            if self.requires_grad:
                self._accumulate(out.grad.reshape(in_shape))

        out._backward = _backward
        return out

    def transpose(self, *axes: int) -> "Tensor":
        perm = tuple(axes) if axes else tuple(reversed(range(self.ndim)))
        out = self._make(self.data.transpose(perm), (self,), "transpose")
        inverse = tuple(int(i) for i in np.argsort(perm))

        def _backward() -> None:
            if self.requires_grad:
                self._accumulate(out.grad.transpose(inverse))

        out._backward = _backward
        return out

    def swapaxes(self, a: int, b: int) -> "Tensor":
        perm = list(range(self.ndim))
        perm[a], perm[b] = perm[b], perm[a]
        return self.transpose(*perm)

    def __getitem__(self, idx) -> "Tensor":
        out = self._make(self.data[idx], (self,), "getitem")
        in_shape = self.shape

        def _backward() -> None:
            if not self.requires_grad:
                return
            buf = np.zeros(in_shape, dtype=DEFAULT_DTYPE)
            # `np.add.at` is the unbuffered scatter-add: repeated indices
            # accumulate instead of overwriting, which is exactly what an
            # embedding lookup needs when a token appears twice in a batch.
            np.add.at(buf, idx, out.grad)
            self._accumulate(buf)

        out._backward = _backward
        return out

    # ------------------------------------------------------------------ #
    # Elementwise maths
    # ------------------------------------------------------------------ #

    def exp(self) -> "Tensor":
        result = np.exp(self.data)
        out = self._make(result, (self,), "exp")

        def _backward() -> None:
            if self.requires_grad:
                self._accumulate(out.grad * result)

        out._backward = _backward
        return out

    def log(self) -> "Tensor":
        out = self._make(np.log(self.data), (self,), "log")

        def _backward() -> None:
            if self.requires_grad:
                self._accumulate(out.grad / self.data)

        out._backward = _backward
        return out

    def sqrt(self) -> "Tensor":
        return self**0.5

    def relu(self) -> "Tensor":
        out = self._make(np.maximum(self.data, 0.0), (self,), "relu")

        def _backward() -> None:
            if self.requires_grad:
                self._accumulate(out.grad * (self.data > 0))

        out._backward = _backward
        return out

    def tanh(self) -> "Tensor":
        result = np.tanh(self.data)
        out = self._make(result, (self,), "tanh")

        def _backward() -> None:
            if self.requires_grad:
                self._accumulate(out.grad * (1.0 - result**2))

        out._backward = _backward
        return out

    def sigmoid(self) -> "Tensor":
        # Branch on sign so neither exp() overflows for large |x|.
        x = self.data
        pos = x >= 0
        result = np.empty_like(x)
        result[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
        ex = np.exp(x[~pos])
        result[~pos] = ex / (1.0 + ex)
        out = self._make(result, (self,), "sigmoid")

        def _backward() -> None:
            if self.requires_grad:
                self._accumulate(out.grad * result * (1.0 - result))

        out._backward = _backward
        return out

    def gelu(self) -> "Tensor":
        """Tanh approximation of GELU, as used in GPT-2."""
        c = np.sqrt(2.0 / np.pi)
        x = self.data
        inner = c * (x + 0.044715 * x**3)
        t = np.tanh(inner)
        result = 0.5 * x * (1.0 + t)
        out = self._make(result, (self,), "gelu")

        def _backward() -> None:
            if not self.requires_grad:
                return
            dinner = c * (1.0 + 3 * 0.044715 * x**2)
            local = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t**2) * dinner
            self._accumulate(out.grad * local)

        out._backward = _backward
        return out

    def softmax(self, axis: int = -1) -> "Tensor":
        """Numerically stable softmax with a fused Jacobian-vector product.

        Written as a primitive rather than composed from exp/sum because the
        fused backward -- `p * (g - sum(g * p))` -- avoids materialising the
        full Jacobian and is markedly more stable. `tests/test_ops.py`
        asserts it agrees with the naive composition to 1e-12.
        """
        shifted = self.data - self.data.max(axis=axis, keepdims=True)
        e = np.exp(shifted)
        p = e / e.sum(axis=axis, keepdims=True)
        out = self._make(p, (self,), "softmax")

        def _backward() -> None:
            if self.requires_grad:
                g = out.grad
                self._accumulate(p * (g - (g * p).sum(axis=axis, keepdims=True)))

        out._backward = _backward
        return out

    def log_softmax(self, axis: int = -1) -> "Tensor":
        """log(softmax(x)) computed without ever forming softmax(x).

        Using `log(softmax(x))` directly underflows to -inf as soon as a
        logit is ~750 below the max; the shifted form below never does.
        """
        shifted = self.data - self.data.max(axis=axis, keepdims=True)
        logsumexp = np.log(np.exp(shifted).sum(axis=axis, keepdims=True))
        result = shifted - logsumexp
        out = self._make(result, (self,), "log_softmax")
        p = np.exp(result)

        def _backward() -> None:
            if self.requires_grad:
                g = out.grad
                self._accumulate(g - p * g.sum(axis=axis, keepdims=True))

        out._backward = _backward
        return out

    # ------------------------------------------------------------------ #
    # Backpropagation
    # ------------------------------------------------------------------ #

    def _topological_order(self) -> List["Tensor"]:
        """Reverse-topological node list, built iteratively.

        A recursive DFS is the textbook version and it blows the Python
        stack on any graph deeper than ~1000 ops -- which a two-layer
        transformer exceeds. The explicit stack below carries a "children
        already expanded" flag so each node is emitted exactly once, after
        all of its parents.
        """
        order: List["Tensor"] = []
        visited: Set[int] = set()
        stack: List[Tuple["Tensor", bool]] = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
                continue
            if id(node) in visited:
                continue
            visited.add(id(node))
            stack.append((node, True))
            for parent in node._prev:
                if id(parent) not in visited:
                    stack.append((parent, False))
        return order

    def backward(self, gradient: Optional[np.ndarray] = None) -> None:
        """Populate `.grad` on every leaf that this tensor depends on."""
        if gradient is None:
            if self.size != 1:
                raise RuntimeError(
                    "backward() on a non-scalar needs an explicit gradient; "
                    "reduce with .sum() or .mean() first"
                )
            gradient = np.ones_like(self.data)
        self.grad = np.asarray(gradient, dtype=DEFAULT_DTYPE)
        for node in reversed(self._topological_order()):
            node._backward()


def tensor(data: ArrayLike, requires_grad: bool = False) -> Tensor:
    """Convenience constructor mirroring `torch.tensor`."""
    return Tensor(data, requires_grad=requires_grad)
