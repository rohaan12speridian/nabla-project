"""Properties specific to causal self-attention."""
import numpy as np

from nabla import Tensor, nn


def test_future_tokens_cannot_influence_past_predictions(rng):
    """The defining property of a causal model: prediction t sees only <= t."""
    model = nn.GPT(12, 8, d_model=16, n_heads=4, n_layers=2, rng=rng)
    a = rng.integers(0, 12, (2, 8))
    b = a.copy()
    b[:, -1] = (b[:, -1] + 5) % 12                # perturb only the last token
    out_a, out_b = model(a).data, model(b).data
    assert np.allclose(out_a[:, :-1], out_b[:, :-1])   # earlier positions unchanged
    assert not np.allclose(out_a[:, -1], out_b[:, -1]) # the changed position moved


def test_attention_weights_form_a_lower_triangular_distribution(rng):
    attn = nn.CausalSelfAttention(16, 4, 6, rng=rng)
    x = Tensor(rng.standard_normal((1, 6, 16)))
    B, T, C = x.shape
    qkv = attn.qkv(x)
    q = qkv[:, :, :C].reshape(B, T, 4, 4).transpose(0, 2, 1, 3)
    k = qkv[:, :, C:2 * C].reshape(B, T, 4, 4).transpose(0, 2, 1, 3)
    scores = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / np.sqrt(4))
    weights = (scores + attn.mask_bias[:T, :T]).softmax(axis=-1).data
    assert np.allclose(weights.sum(-1), 1.0)                       # valid distribution
    upper = np.triu(np.ones((T, T)), k=1).astype(bool)
    assert np.abs(weights[..., upper]).max() < 1e-12               # nothing leaks forward


def test_key_bias_gradient_is_exactly_zero(rng):
    """A softmax is invariant to a constant shift along its axis.

    Adding a constant vector to every key shifts every score in a row by the
    same amount, so the key bias cannot change the model's output and its
    gradient is identically zero -- not merely small. This is the reason
    `gradcheck` uses a mixed absolute/relative tolerance: finite differences
    return ~1e-9 truncation noise here, and the relative error between 1e-17
    and 1e-9 is O(1).
    """
    attn = nn.CausalSelfAttention(16, 4, 6, rng=rng)
    x = Tensor(rng.standard_normal((2, 6, 16)))
    attn(x).sum().backward()
    C = 16
    key_bias_grad = attn.qkv.bias.grad[C:2 * C]
    query_bias_grad = attn.qkv.bias.grad[:C]
    assert np.abs(key_bias_grad).max() < 1e-12          # exactly zero
    assert np.abs(query_bias_grad).max() > 1e-3         # the others are not


def test_masked_positions_use_a_large_finite_penalty_not_infinity(rng):
    """-inf would make the softmax shift compute inf - inf = nan."""
    attn = nn.CausalSelfAttention(8, 2, 4, rng=rng)
    assert np.isfinite(attn.mask_bias.data).all()
    out = attn(Tensor(rng.standard_normal((1, 4, 8))))
    assert np.isfinite(out.data).all()


def test_output_shape_is_preserved(rng):
    attn = nn.CausalSelfAttention(32, 8, 10, rng=rng)
    assert attn(Tensor(rng.standard_normal((3, 7, 32)))).shape == (3, 7, 32)
