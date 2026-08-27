"""Optimizers, gradient clipping and learning-rate schedules."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional

import numpy as np

from .tensor import Tensor


class Optimizer:
    def __init__(self, parameters: Iterable[Tensor], lr: float) -> None:
        self.parameters: List[Tensor] = [p for p in parameters]
        if not self.parameters:
            raise ValueError("optimizer received an empty parameter list")
        self.lr = lr
        self.step_count = 0

    def zero_grad(self) -> None:
        for p in self.parameters:
            p.zero_grad()

    def step(self) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastic gradient descent with optional (Nesterov) momentum."""

    def __init__(
        self,
        parameters: Iterable[Tensor],
        lr: float = 0.01,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
    ) -> None:
        super().__init__(parameters, lr)
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.nesterov = nesterov
        self.velocity: Dict[int, np.ndarray] = {}

    def step(self) -> None:
        self.step_count += 1
        for p in self.parameters:
            if p.grad is None:
                continue
            g = p.grad
            if self.weight_decay:
                g = g + self.weight_decay * p.data
            if self.momentum:
                key = id(p)
                buf = self.velocity.get(key)
                buf = g.copy() if buf is None else self.momentum * buf + g
                self.velocity[key] = buf
                g = g + self.momentum * buf if self.nesterov else buf
            p.data -= self.lr * g


class Adam(Optimizer):
    """Adam with bias correction (Kingma & Ba, 2015).

    The bias correction matters most in the first few dozen steps: without
    it the moment estimates start at zero and the effective step size is
    far too small exactly when the model is furthest from a solution.
    """

    def __init__(
        self,
        parameters: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(parameters, lr)
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.m: Dict[int, np.ndarray] = {}
        self.v: Dict[int, np.ndarray] = {}

    def step(self) -> None:
        self.step_count += 1
        t = self.step_count
        for p in self.parameters:
            if p.grad is None:
                continue
            g = p.grad
            if self.weight_decay:
                g = g + self.weight_decay * p.data
            key = id(p)
            m = self.m.get(key)
            v = self.v.get(key)
            m = np.zeros_like(p.data) if m is None else m
            v = np.zeros_like(p.data) if v is None else v
            m = self.beta1 * m + (1 - self.beta1) * g
            v = self.beta2 * v + (1 - self.beta2) * (g * g)
            self.m[key], self.v[key] = m, v
            m_hat = m / (1 - self.beta1**t)
            v_hat = v / (1 - self.beta2**t)
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class AdamW(Adam):
    """Adam with *decoupled* weight decay (Loshchilov & Hutter, 2019).

    In `Adam(weight_decay=...)` the penalty is folded into the gradient, so
    it is then divided by sqrt(v) -- parameters with large gradient variance
    end up barely regularised at all. AdamW applies the decay directly to
    the weights instead, which is why it is the default for transformers.
    """

    def __init__(
        self,
        parameters: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        super().__init__(parameters, lr, betas, eps, weight_decay=0.0)
        self.decoupled_decay = weight_decay

    def step(self) -> None:
        if self.decoupled_decay:
            for p in self.parameters:
                if p.grad is not None:
                    p.data -= self.lr * self.decoupled_decay * p.data
        super().step()


def clip_grad_norm(parameters: Iterable[Tensor], max_norm: float) -> float:
    """Rescale gradients in place so their global L2 norm is <= max_norm."""
    params = [p for p in parameters if p.grad is not None]
    if not params:
        return 0.0
    total = math.sqrt(sum(float((p.grad**2).sum()) for p in params))
    if total > max_norm:
        scale = max_norm / (total + 1e-6)
        for p in params:
            p.grad *= scale
    return total


class CosineSchedule:
    """Linear warmup into cosine decay, the standard transformer schedule."""

    def __init__(
        self,
        optimizer: Optimizer,
        base_lr: float,
        total_steps: int,
        warmup_steps: int = 0,
        min_lr_ratio: float = 0.1,
    ) -> None:
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.total_steps = max(1, total_steps)
        self.warmup_steps = warmup_steps
        self.min_lr = base_lr * min_lr_ratio
        self.step_num = 0

    def step(self) -> float:
        self.step_num += 1
        if self.step_num <= self.warmup_steps and self.warmup_steps > 0:
            lr = self.base_lr * self.step_num / self.warmup_steps
        else:
            progress = (self.step_num - self.warmup_steps) / max(
                1, self.total_steps - self.warmup_steps
            )
            progress = min(1.0, max(0.0, progress))
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (
                1 + math.cos(math.pi * progress)
            )
        self.optimizer.lr = lr
        return lr
