"""Numerical-stability properties that a naive implementation would fail."""
import numpy as np

from nabla import Tensor


def test_softmax_matches_naive_composition(rng):
    """The fused primitive must equal exp/sum to floating-point precision."""
    x = Tensor(rng.standard_normal((5, 7)))
    shifted = x - Tensor(x.data.max(-1, keepdims=True))
    e = shifted.exp()
    naive = e / e.sum(axis=-1, keepdims=True)
    assert np.abs(x.softmax(-1).data - naive.data).max() < 1e-12


def test_softmax_survives_extreme_logits():
    x = Tensor([[1000.0, 1001.0, -1000.0]])
    p = x.softmax(-1)
    assert np.isfinite(p.data).all()
    assert np.isclose(p.data.sum(), 1.0)


def test_log_softmax_does_not_underflow_where_log_of_softmax_would():
    """log(softmax(x)) is -inf once a logit is ~750 below the max."""
    x = Tensor([[0.0, -800.0]])
    with np.errstate(divide="ignore"):
        assert np.isneginf(np.log(x.softmax(-1).data)).any()  # the naive route dies
    assert np.isfinite(x.log_softmax(-1).data).all()          # the stable one does not


def test_sigmoid_does_not_overflow_on_large_negative_input():
    x = Tensor([-800.0, 800.0], requires_grad=True)
    y = x.sigmoid()
    assert np.isfinite(y.data).all()
    assert np.allclose(y.data, [0.0, 1.0])


def test_sigmoid_gradient_matches_closed_form(rng):
    x = Tensor(rng.standard_normal(64) * 6, requires_grad=True)
    x.sigmoid().sum().backward()
    s = 1.0 / (1.0 + np.exp(-x.data))
    assert np.abs(x.grad - s * (1 - s)).max() < 1e-15


def test_max_splits_gradient_evenly_across_ties():
    x = Tensor([[2.0, 2.0, 1.0]], requires_grad=True)
    x.max(axis=1).sum().backward()
    assert np.allclose(x.grad, [[0.5, 0.5, 0.0]])
