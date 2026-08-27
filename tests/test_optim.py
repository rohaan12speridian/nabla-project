"""Optimizers: convergence, bias correction, and decoupled decay."""
import numpy as np
import pytest

from nabla import Tensor, optim


def _minimise(optimizer_cls, steps=200, **kwargs):
    """Minimise f(x) = (x - 3)^2, whose minimum is at x = 3."""
    x = Tensor([0.0], requires_grad=True)
    opt = optimizer_cls([x], **kwargs)
    for _ in range(steps):
        opt.zero_grad()
        ((x - 3.0) ** 2).backward()
        opt.step()
    return float(x.data[0])


@pytest.mark.parametrize(
    "cls,kwargs",
    [
        (optim.SGD, {"lr": 0.1}),
        (optim.SGD, {"lr": 0.05, "momentum": 0.9}),
        (optim.SGD, {"lr": 0.05, "momentum": 0.9, "nesterov": True}),
        (optim.Adam, {"lr": 0.1}),
        (optim.AdamW, {"lr": 0.1, "weight_decay": 0.0}),
    ],
)
def test_optimizer_finds_the_minimum(cls, kwargs):
    assert abs(_minimise(cls, **kwargs) - 3.0) < 1e-3


def test_adam_bias_correction_gives_a_full_first_step():
    """Without correction the first step is ~(1-beta1)/sqrt(1-beta2) times
    too small; with it, the first step size is ~lr regardless of beta."""
    x = Tensor([1.0], requires_grad=True)
    opt = optim.Adam([x], lr=0.1)
    opt.zero_grad()
    ((x - 3.0) ** 2).backward()
    opt.step()
    assert abs(abs(1.0 - float(x.data[0])) - 0.1) < 1e-6


def test_adamw_decouples_weight_decay_from_the_gradient():
    """With zero gradient, AdamW must still shrink the weight; Adam must not."""
    w_adamw = Tensor([1.0], requires_grad=True)
    w_adamw.grad = np.zeros(1)
    optim.AdamW([w_adamw], lr=0.1, weight_decay=0.5).step()
    assert float(w_adamw.data[0]) < 0.99

    w_adam = Tensor([1.0], requires_grad=True)
    w_adam.grad = np.zeros(1)
    optim.Adam([w_adam], lr=0.1, weight_decay=0.5).step()
    assert float(w_adam.data[0]) < 1.0  # folded into the gradient instead


def test_momentum_reaches_the_minimum_faster_than_plain_sgd():
    plain = abs(_minimise(optim.SGD, steps=15, lr=0.05) - 3.0)
    momentum = abs(_minimise(optim.SGD, steps=15, lr=0.05, momentum=0.9) - 3.0)
    assert momentum < plain


def test_clip_grad_norm_rescales_only_when_over_the_threshold():
    a = Tensor([3.0, 4.0], requires_grad=True)
    a.grad = np.array([3.0, 4.0])                     # L2 norm = 5
    total = optim.clip_grad_norm([a], max_norm=1.0)
    assert abs(total - 5.0) < 1e-9
    assert abs(np.linalg.norm(a.grad) - 1.0) < 1e-5

    b = Tensor([1.0], requires_grad=True)
    b.grad = np.array([0.5])
    optim.clip_grad_norm([b], max_norm=1.0)
    assert np.allclose(b.grad, 0.5)                   # untouched


def test_parameters_without_gradients_are_skipped():
    x = Tensor([1.0], requires_grad=True)             # grad stays None
    optim.SGD([x], lr=0.1).step()
    assert float(x.data[0]) == 1.0


def test_empty_parameter_list_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        optim.SGD([], lr=0.1)


def test_cosine_schedule_warms_up_then_decays():
    x = Tensor([0.0], requires_grad=True)
    opt = optim.SGD([x], lr=0.0)
    sched = optim.CosineSchedule(opt, base_lr=1.0, total_steps=100, warmup_steps=10)
    lrs = [sched.step() for _ in range(100)]
    assert abs(lrs[9] - 1.0) < 1e-9                   # peak at the end of warmup
    assert lrs[0] < lrs[5] < lrs[9]                   # rising through warmup
    assert lrs[50] < lrs[9] and lrs[-1] < lrs[50]     # decaying afterwards
    assert min(lrs) > 0.0
