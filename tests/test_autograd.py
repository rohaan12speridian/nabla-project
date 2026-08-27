"""The engine itself: operator gradients, broadcasting, graph traversal."""
import numpy as np
import pytest

from nabla import Tensor, no_grad
from nabla.utils import gradcheck

# (name, fn, shapes) -- every core operator is checked against finite differences.
OPS = [
    ("add",            lambda a, b: a + b,                  [(4, 5), (4, 5)]),
    ("add_broadcast",  lambda a, b: a + b,                  [(4, 5), (5,)]),
    ("add_bidirectional", lambda a, b: a + b,               [(4, 1), (1, 5)]),
    ("sub",            lambda a, b: a - b,                  [(3, 3), (3, 3)]),
    ("mul",            lambda a, b: a * b,                  [(3, 4), (3, 4)]),
    ("mul_broadcast",  lambda a, b: a * b,                  [(2, 3, 4), (4,)]),
    ("div",            lambda a, b: a / (b * b + 3.0),      [(3, 3), (3, 3)]),
    ("matmul",         lambda a, b: a @ b,                  [(3, 4), (4, 2)]),
    ("matmul_batched", lambda a, b: a @ b,                  [(2, 3, 4), (2, 4, 5)]),
    ("matmul_4d",      lambda a, b: a @ b,                  [(2, 3, 4, 5), (2, 3, 5, 6)]),
    ("pow",            lambda a: (a * a + 1.0) ** 1.5,      [(3, 3)]),
    ("neg",            lambda a: -a,                        [(3, 3)]),
    ("exp",            lambda a: (a * 0.5).exp(),           [(3, 4)]),
    ("log",            lambda a: (a * a + 2.0).log(),       [(3, 4)]),
    ("sqrt",           lambda a: (a * a + 1.0).sqrt(),      [(3, 4)]),
    ("relu",           lambda a: a.relu(),                  [(4, 5)]),
    ("tanh",           lambda a: a.tanh(),                  [(4, 5)]),
    ("sigmoid",        lambda a: a.sigmoid(),               [(4, 5)]),
    ("gelu",           lambda a: a.gelu(),                  [(4, 5)]),
    ("sum_all",        lambda a: a.sum(),                   [(3, 4)]),
    ("sum_axis",       lambda a: a.sum(axis=1),             [(3, 4)]),
    ("sum_keepdims",   lambda a: a.sum(axis=0, keepdims=True), [(3, 4)]),
    ("mean_axis",      lambda a: a.mean(axis=-1),           [(3, 4)]),
    ("var",            lambda a: a.var(axis=-1),            [(4, 6)]),
    ("max_axis",       lambda a: a.max(axis=1),             [(4, 6)]),
    ("reshape",        lambda a: a.reshape(6, 4) * 2.0,     [(2, 3, 4)]),
    ("transpose",      lambda a: a.transpose(1, 0, 2),      [(2, 3, 4)]),
    ("swapaxes",       lambda a: a.swapaxes(0, 2),          [(2, 3, 4)]),
    ("softmax",        lambda a: a.softmax(-1) * 3.0,       [(4, 6)]),
    ("log_softmax",    lambda a: a.log_softmax(-1),         [(4, 6)]),
    ("getitem_slice",  lambda a: a[1:3, :2],                [(4, 5)]),
    ("getitem_gather", lambda a: a[np.array([0, 2, 2, 1])], [(4, 3)]),
]


@pytest.mark.parametrize("name,fn,shapes", OPS, ids=[o[0] for o in OPS])
def test_operator_gradient(name, fn, shapes, rng):
    inputs = [Tensor(rng.standard_normal(s), requires_grad=True) for s in shapes]
    result = gradcheck(fn, inputs)
    assert result["passed"], f"{name}: {result}"


def test_repeated_use_accumulates_gradient():
    """A node used twice must receive the sum of both paths (d/dx x*x = 2x)."""
    x = Tensor([3.0], requires_grad=True)
    (x * x).backward()
    assert np.allclose(x.grad, 6.0)


def test_diamond_graph_visits_each_node_once():
    """y = (x+1)*(x+2) has two paths back to x; both must be counted, once."""
    x = Tensor([5.0], requires_grad=True)
    a, b = x + 1.0, x + 2.0
    (a * b).backward()
    assert np.allclose(x.grad, 2 * 5.0 + 3.0)


def test_deep_graph_does_not_overflow_the_stack():
    """The topological sort is iterative; 5000 chained ops must not recurse."""
    x = Tensor([1.0], requires_grad=True)
    y = x
    for _ in range(5000):
        y = y * 1.0001
    y.backward()
    assert np.isfinite(x.grad).all()


def test_backward_on_non_scalar_is_rejected():
    x = Tensor([[1.0, 2.0]], requires_grad=True)
    with pytest.raises(RuntimeError, match="non-scalar"):
        (x * 2).backward()


def test_no_grad_stops_graph_construction():
    x = Tensor([1.0, 2.0], requires_grad=True)
    with no_grad():
        y = x * 3.0
    assert not y.requires_grad and y._prev == ()


def test_detach_cuts_history():
    x = Tensor([2.0], requires_grad=True)
    y = (x * 4.0).detach()
    assert not y.requires_grad
    (x * 1.0).backward()
    assert np.allclose(x.grad, 1.0)


def test_requires_grad_false_leaves_receive_no_gradient():
    x = Tensor([1.0, 2.0], requires_grad=False)
    w = Tensor([3.0, 4.0], requires_grad=True)
    (x * w).sum().backward()
    assert x.grad is None and w.grad is not None


def test_zero_grad_clears_state():
    x = Tensor([1.0], requires_grad=True)
    (x * 2.0).backward()
    x.zero_grad()
    assert x.grad is None
