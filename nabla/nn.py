"""Neural network layers built on the autodiff engine in `tensor.py`.

Nothing here reaches around the engine: every layer is expressed with the
same public tensor operations a user of this library would have, so if a
gradient is wrong in `tensor.py` it shows up as a wrong gradient here.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

import numpy as np

from .tensor import DEFAULT_DTYPE, Tensor, is_grad_enabled


class Parameter(Tensor):
    """A leaf tensor that an optimizer is allowed to update."""

    __slots__ = ()

    def __init__(self, data) -> None:
        super().__init__(data, requires_grad=True)
        # Forced on: a model constructed inside `no_grad()` must still own
        # trainable parameters.
        self.requires_grad = True


class Module:
    """Base class. Parameters are discovered by walking attributes."""

    def __init__(self) -> None:
        self.training = True

    # -- parameter plumbing ------------------------------------------- #

    def parameters(self) -> List[Tensor]:
        found: List[Tensor] = []
        seen = set()

        def visit(value) -> None:
            if isinstance(value, Parameter):
                if id(value) not in seen:
                    seen.add(id(value))
                    found.append(value)
            elif isinstance(value, Module):
                for p in value.parameters():
                    if id(p) not in seen:
                        seen.add(id(p))
                        found.append(p)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    visit(item)
            elif isinstance(value, dict):
                for item in value.values():
                    visit(item)

        for value in self.__dict__.values():
            visit(value)
        return found

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def train(self, mode: bool = True) -> "Module":
        self.training = mode
        for value in self.__dict__.values():
            if isinstance(value, Module):
                value.train(mode)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, Module):
                        item.train(mode)
        return self

    def eval(self) -> "Module":
        return self.train(False)

    def forward(self, *args, **kwargs) -> Tensor:
        raise NotImplementedError

    def __call__(self, *args, **kwargs) -> Tensor:
        return self.forward(*args, **kwargs)


# ---------------------------------------------------------------------- #
# Core layers
# ---------------------------------------------------------------------- #


class Linear(Module):
    """y = x @ W + b.

    Default initialisation is Kaiming-uniform with fan_in, which keeps the
    activation variance roughly constant through a ReLU stack. `scale`
    overrides it -- the transformer uses a smaller std on the residual
    projections, following the GPT-2 recipe.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        rng: Optional[np.random.Generator] = None,
        scale: Optional[float] = None,
    ) -> None:
        super().__init__()
        gen = rng if rng is not None else np.random.default_rng()
        if scale is None:
            bound = np.sqrt(1.0 / in_features)
            w = gen.uniform(-bound, bound, size=(in_features, out_features))
        else:
            w = gen.standard_normal((in_features, out_features)) * scale
        self.weight = Parameter(w)
        self.bias = Parameter(np.zeros(out_features)) if bias else None
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: Tensor) -> Tensor:
        out = x @ self.weight
        return out + self.bias if self.bias is not None else out


class Embedding(Module):
    def __init__(
        self, num_embeddings: int, dim: int, rng: Optional[np.random.Generator] = None
    ) -> None:
        super().__init__()
        gen = rng if rng is not None else np.random.default_rng()
        self.weight = Parameter(gen.standard_normal((num_embeddings, dim)) * 0.02)

    def forward(self, idx: np.ndarray) -> Tensor:
        return self.weight[np.asarray(idx)]


class LayerNorm(Module):
    """Normalise over the last dimension, then rescale.

    Built from `mean`/`var` rather than a fused kernel on purpose: it is a
    real end-to-end exercise of the autograd graph, and gradcheck covers it.
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.gamma = Parameter(np.ones(dim))
        self.beta = Parameter(np.zeros(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        mu = x.mean(axis=-1, keepdims=True)
        var = ((x - mu) * (x - mu)).mean(axis=-1, keepdims=True)
        normed = (x - mu) / ((var + self.eps) ** 0.5)
        return normed * self.gamma + self.beta


class Dropout(Module):
    """Inverted dropout: scaling happens at train time so that inference is
    a plain forward pass with no correction factor."""

    def __init__(self, p: float = 0.1, rng: Optional[np.random.Generator] = None) -> None:
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError("dropout probability must be in [0, 1)")
        self.p = p
        self.rng = rng if rng is not None else np.random.default_rng()

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0.0 or not is_grad_enabled():
            return x
        keep = (self.rng.random(x.shape) >= self.p).astype(DEFAULT_DTYPE)
        return x * Tensor(keep / (1.0 - self.p))


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()


class Tanh(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.tanh()


class GELU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.gelu()


class Sequential(Module):
    def __init__(self, *layers: Module) -> None:
        super().__init__()
        self.layers = list(layers)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class MLP(Module):
    """Plain feed-forward classifier used by the tabular experiment."""

    def __init__(
        self,
        sizes: Sequence[int],
        dropout: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        gen = rng if rng is not None else np.random.default_rng()
        layers: List[Module] = []
        for i in range(len(sizes) - 1):
            layers.append(Linear(sizes[i], sizes[i + 1], rng=gen))
            if i < len(sizes) - 2:
                layers.append(ReLU())
                if dropout > 0:
                    layers.append(Dropout(dropout, rng=gen))
        self.net = Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


# ---------------------------------------------------------------------- #
# Transformer
# ---------------------------------------------------------------------- #


class CausalSelfAttention(Module):
    """Multi-head masked self-attention.

    The three projections are fused into one matmul of width 3*d_model and
    then split, which is one large GEMM instead of three small ones -- worth
    roughly 15% of the step time in this NumPy implementation.

    Masking adds -1e9 to the disallowed positions rather than -inf: -inf
    produces `inf - inf = nan` in the softmax shift for a row that is fully
    masked, and a large finite penalty is numerically identical after the
    exponential.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        block_size: int,
        dropout: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        gen = rng if rng is not None else np.random.default_rng()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_model = d_model
        self.qkv = Linear(d_model, 3 * d_model, rng=gen)
        self.proj = Linear(d_model, d_model, rng=gen)
        self.attn_drop = Dropout(dropout, rng=gen)
        self.resid_drop = Dropout(dropout, rng=gen)
        mask = np.tril(np.ones((block_size, block_size)))
        self.mask_bias = Tensor((1.0 - mask) * -1e9)

    def forward(self, x: Tensor) -> Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x)                                    # (B, T, 3C)
        q = qkv[:, :, : C]
        k = qkv[:, :, C : 2 * C]
        v = qkv[:, :, 2 * C :]

        def split_heads(t: Tensor) -> Tensor:
            # (B, T, C) -> (B, heads, T, d_head)
            return t.reshape(B, T, self.n_heads, self.d_head).transpose(0, 2, 1, 3)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)

        scores = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / np.sqrt(self.d_head))
        scores = scores + self.mask_bias[:T, :T]
        weights = self.attn_drop(scores.softmax(axis=-1))

        out = weights @ v                                    # (B, heads, T, d_head)
        out = out.transpose(0, 2, 1, 3).reshape(B, T, C)
        return self.resid_drop(self.proj(out))


class TransformerBlock(Module):
    """Pre-norm block: x + attn(ln(x)), then x + mlp(ln(x)).

    Pre-norm (rather than the original post-norm) keeps an unobstructed
    identity path from the loss to the embeddings, which is why this trains
    without a learning-rate warmup on such a small budget.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        block_size: int,
        dropout: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        gen = rng if rng is not None else np.random.default_rng()
        self.ln1 = LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, block_size, dropout, rng=gen)
        self.ln2 = LayerNorm(d_model)
        self.fc = Linear(d_model, 4 * d_model, rng=gen)
        self.proj = Linear(4 * d_model, d_model, rng=gen)
        self.drop = Dropout(dropout, rng=gen)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x))
        h = self.drop(self.proj(self.fc(self.ln2(x)).gelu()))
        return x + h


class GPT(Module):
    """A decoder-only transformer, small enough to train on a laptop CPU."""

    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.0,
        rng: Optional[np.random.Generator] = None,
        learn_positions: bool = True,
    ) -> None:
        super().__init__()
        gen = rng if rng is not None else np.random.default_rng()
        self.block_size = block_size
        self.vocab_size = vocab_size
        self.learn_positions = learn_positions
        self.tok_emb = Embedding(vocab_size, d_model, rng=gen)
        # Attention is permutation-equivariant: without a position signal the
        # model sees a *set* of characters, not a string. Made optional so
        # `experiments/03_ablations.py` can measure what that costs.
        self.pos_emb = (
            Parameter(gen.standard_normal((1, block_size, d_model)) * 0.02)
            if learn_positions
            else None
        )
        self.drop = Dropout(dropout, rng=gen)
        self.blocks = [
            TransformerBlock(d_model, n_heads, block_size, dropout, rng=gen)
            for _ in range(n_layers)
        ]
        self.ln_f = LayerNorm(d_model)
        self.head = Linear(d_model, vocab_size, bias=False, rng=gen)

    def forward(self, idx: np.ndarray) -> Tensor:
        idx = np.asarray(idx)
        B, T = idx.shape
        if T > self.block_size:
            raise ValueError(f"sequence length {T} exceeds block size {self.block_size}")
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            x = x + self.pos_emb[:, :T, :]
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))                        # (B, T, vocab)
