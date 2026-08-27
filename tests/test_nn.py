"""Layer-level gradient checks and behavioural contracts."""
import numpy as np
import pytest

from nabla import Tensor, nn
from nabla.utils import count_parameters, gradcheck


def _layer_gradcheck(module, x):
    return gradcheck(lambda *p: module(x), module.parameters())


def test_linear_gradient(rng):
    layer = nn.Linear(8, 5, rng=rng)
    assert _layer_gradcheck(layer, Tensor(rng.standard_normal((3, 8))))["passed"]


def test_linear_without_bias_has_one_parameter(rng):
    assert len(nn.Linear(4, 4, bias=False, rng=rng).parameters()) == 1


def test_layernorm_gradient(rng):
    assert _layer_gradcheck(nn.LayerNorm(8), Tensor(rng.standard_normal((3, 8))))["passed"]


def test_layernorm_produces_unit_statistics(rng):
    out = nn.LayerNorm(16)(Tensor(rng.standard_normal((4, 16)) * 7 + 3)).data
    assert np.abs(out.mean(-1)).max() < 1e-10
    assert np.abs(out.std(-1) - 1.0).max() < 1e-4


def test_mlp_gradient(rng):
    assert _layer_gradcheck(nn.MLP([8, 16, 4], rng=rng), Tensor(rng.standard_normal((3, 8))))["passed"]


def test_transformer_block_gradient(rng):
    block = nn.TransformerBlock(16, 4, 8, rng=rng)
    assert _layer_gradcheck(block, Tensor(rng.standard_normal((2, 5, 16))))["passed"]


def test_parameters_are_unique_and_complete(rng):
    model = nn.GPT(12, 8, d_model=16, n_heads=4, n_layers=2, rng=rng)
    params = model.parameters()
    assert len({id(p) for p in params}) == len(params)
    model(np.zeros((1, 8), dtype=np.int64)).sum().backward()
    assert all(p.grad is not None for p in params)


def test_parameter_count_matches_architecture(rng):
    # 2 layers x (attn 4d^2+4d + mlp 8d^2+5d + 2 LN 4d) + emb + pos + ln_f + head
    d, v, t, layers = 16, 12, 8, 2
    model = nn.GPT(v, t, d_model=d, n_heads=4, n_layers=layers, rng=rng)
    per_block = (4 * d * d + 4 * d) + (8 * d * d + 5 * d) + 4 * d
    expected = layers * per_block + v * d + t * d + 2 * d + d * v
    assert count_parameters(model) == expected


def test_dropout_is_identity_in_eval_mode(rng):
    layer = nn.Dropout(0.5, rng=rng).eval()
    x = Tensor(rng.standard_normal((10, 10)))
    assert np.allclose(layer(x).data, x.data)


def test_dropout_preserves_expected_value_in_train_mode(rng):
    layer = nn.Dropout(0.5, rng=rng).train()
    x = Tensor(np.ones((400, 400)))
    assert abs(layer(x).data.mean() - 1.0) < 0.02


def test_train_eval_propagates_to_children(rng):
    model = nn.GPT(12, 8, d_model=16, n_heads=4, n_layers=2, dropout=0.1, rng=rng)
    model.eval()
    assert model.blocks[0].attn.attn_drop.training is False
    model.train()
    assert model.blocks[0].attn.attn_drop.training is True


def test_embedding_accumulates_repeated_tokens(rng):
    emb = nn.Embedding(5, 3, rng=rng)
    emb(np.array([2, 2, 2])).sum().backward()
    assert np.allclose(emb.weight.grad[2], 3.0)
    assert np.allclose(emb.weight.grad[0], 0.0)


def test_head_divisibility_is_enforced():
    with pytest.raises(ValueError, match="divisible"):
        nn.CausalSelfAttention(10, 4, 8)


def test_sequence_longer_than_block_size_is_rejected(rng):
    model = nn.GPT(12, 4, d_model=8, n_heads=2, n_layers=1, rng=rng)
    with pytest.raises(ValueError, match="block size"):
        model(np.zeros((1, 9), dtype=np.int64))


def test_positional_embeddings_can_be_disabled(rng):
    model = nn.GPT(12, 8, d_model=16, n_heads=4, n_layers=1, rng=rng, learn_positions=False)
    assert model.pos_emb is None
    assert model(np.zeros((1, 8), dtype=np.int64)).shape == (1, 8, 12)


def test_without_positions_the_model_is_permutation_equivariant(rng):
    """Attention alone cannot tell 'ab' from 'ba'; only position embeddings can.

    With a causal mask the equivariance is not exact for later positions, but
    the *first* position sees a single token either way, so reordering the
    tail must leave it untouched -- and with positions added it still does,
    which is why the ablation in experiments/03 is the honest way to measure
    the difference.
    """
    model = nn.GPT(12, 6, d_model=16, n_heads=4, n_layers=1, rng=rng, learn_positions=False)
    a = np.array([[3, 5, 7, 2, 1, 9]])
    out_first = model(a).data[:, 0]
    b = a.copy(); b[0, 1:] = b[0, 1:][::-1]
    assert np.allclose(out_first, model(b).data[:, 0])
