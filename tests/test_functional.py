"""Losses: the fused cross-entropy must match the naive composition."""
import numpy as np
import pytest

from nabla import Tensor, functional as F


def _composite_cross_entropy(logits, targets):
    """log_softmax + gather + mean, built only from public tensor ops."""
    log_probs = logits.log_softmax(-1)
    picked = log_probs[np.arange(len(targets)), targets]
    return -picked.mean()


def test_fused_cross_entropy_matches_composition_in_value(rng):
    logits = Tensor(rng.standard_normal((16, 10)))
    targets = rng.integers(0, 10, 16)
    assert abs(F.cross_entropy(logits, targets).item()
               - _composite_cross_entropy(logits, targets).item()) < 1e-12


def test_fused_cross_entropy_matches_composition_in_gradient(rng):
    x = rng.standard_normal((16, 10))
    targets = rng.integers(0, 10, 16)

    a = Tensor(x, requires_grad=True)
    F.cross_entropy(a, targets).backward()

    b = Tensor(x, requires_grad=True)
    _composite_cross_entropy(b, targets).backward()

    assert np.abs(a.grad - b.grad).max() < 1e-12


def test_cross_entropy_at_uniform_logits_equals_log_num_classes():
    """A correctly initialised classifier starts at ln(C). Any other value
    at step 0 means the output layer is mis-scaled."""
    logits = Tensor(np.zeros((8, 10)), requires_grad=True)
    assert abs(F.cross_entropy(logits, np.zeros(8, dtype=int)).item() - np.log(10)) < 1e-12


def test_cross_entropy_gradient_is_softmax_minus_onehot(rng):
    logits = Tensor(rng.standard_normal((4, 6)), requires_grad=True)
    targets = rng.integers(0, 6, 4)
    F.cross_entropy(logits, targets).backward()
    expected = (logits.softmax(-1).data - F.one_hot(targets, 6)) / 4
    assert np.abs(logits.grad - expected).max() < 1e-12


def test_cross_entropy_accepts_sequence_shaped_logits(rng):
    logits = Tensor(rng.standard_normal((2, 5, 7)), requires_grad=True)
    targets = rng.integers(0, 7, (2, 5))
    F.cross_entropy(logits, targets).backward()
    assert logits.grad.shape == (2, 5, 7)


def test_cross_entropy_survives_confidently_wrong_predictions():
    """Composing log(softmax(x)) would return inf here."""
    logits = Tensor([[0.0, 900.0]], requires_grad=True)
    loss = F.cross_entropy(logits, np.array([0]))
    assert np.isfinite(loss.item()) and loss.item() > 100


def test_mismatched_target_count_is_rejected(rng):
    with pytest.raises(ValueError, match="targets"):
        F.cross_entropy(Tensor(rng.standard_normal((4, 3))), np.zeros(5, dtype=int))


def test_mse_gradient(rng):
    p = Tensor(rng.standard_normal((5, 2)), requires_grad=True)
    t = rng.standard_normal((5, 2))
    F.mse_loss(p, t).backward()
    assert np.abs(p.grad - 2 * (p.data - t) / p.size).max() < 1e-12


def test_masked_cross_entropy_ignores_masked_positions(rng):
    """Masking a position must give the same loss as deleting it."""
    logits = Tensor(rng.standard_normal((6, 5)))
    targets = rng.integers(0, 5, 6)
    mask = np.array([1, 1, 0, 1, 0, 1], dtype=float)
    kept = mask.astype(bool)
    masked = F.cross_entropy(logits, targets, mask=mask).item()
    subset = F.cross_entropy(Tensor(logits.data[kept]), targets[kept]).item()
    assert abs(masked - subset) < 1e-12


def test_masked_positions_receive_no_gradient(rng):
    logits = Tensor(rng.standard_normal((4, 5)), requires_grad=True)
    mask = np.array([1, 0, 1, 0], dtype=float)
    F.cross_entropy(logits, rng.integers(0, 5, 4), mask=mask).backward()
    assert np.allclose(logits.grad[1], 0.0) and np.allclose(logits.grad[3], 0.0)
    assert np.abs(logits.grad[0]).max() > 0


def test_an_all_zero_mask_is_rejected(rng):
    with pytest.raises(ValueError, match="no positions"):
        F.cross_entropy(Tensor(rng.standard_normal((3, 4))), np.zeros(3, dtype=int),
                        mask=np.zeros(3))
