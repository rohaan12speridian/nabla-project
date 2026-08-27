"""Batching and the arithmetic task's encoding and split."""
import numpy as np
import pytest

from nabla.data import AdditionTask, DataLoader, train_test_split, standardize


def test_dataloader_covers_every_row_exactly_once(rng):
    x = np.arange(97).reshape(97, 1)
    seen = np.concatenate([b[0].reshape(-1) for b in DataLoader(x, batch_size=10, rng=rng)])
    assert sorted(seen.tolist()) == list(range(97))


def test_dataloader_keeps_arrays_aligned(rng):
    x = np.arange(50).reshape(50, 1)
    y = x.reshape(-1) * 10
    for bx, by in DataLoader(x, y, batch_size=7, rng=rng):
        assert np.array_equal(bx.reshape(-1) * 10, by)


def test_dataloader_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="mismatched"):
        DataLoader(np.zeros((5, 1)), np.zeros((4, 1)))


def test_drop_last_discards_the_short_batch(rng):
    loader = DataLoader(np.zeros((25, 1)), batch_size=10, drop_last=True, rng=rng)
    assert len(loader) == 2 and sum(1 for _ in loader) == 2


def test_train_test_split_is_disjoint_and_complete(rng):
    x = np.arange(100).reshape(100, 1)
    tr, te = train_test_split(x, test_size=0.2, rng=rng)
    assert len(tr) == 80 and len(te) == 20
    assert set(tr.reshape(-1)) | set(te.reshape(-1)) == set(range(100))
    assert not set(tr.reshape(-1)) & set(te.reshape(-1))


def test_standardize_uses_training_statistics_only():
    train = np.array([[0.0], [2.0]])
    test = np.array([[4.0]])
    z_train, z_test = standardize(train, test)
    assert np.allclose(z_train.mean(), 0.0) and np.allclose(z_train.std(), 1.0)
    assert np.allclose(z_test, 3.0)          # (4 - 1) / 1, using train stats


def test_addition_encoding_round_trips():
    task = AdditionTask(3)
    tokens = task.encode_problem(457, 829)
    assert task.decode(tokens) == "457+829=6821"      # 1286 reversed


def test_answer_is_written_least_significant_digit_first():
    task = AdditionTask(3)
    assert task.decode(task.encode_problem(1, 2))[-4:] == "3000"   # 0003 reversed


def test_carry_across_all_digits_is_representable():
    task = AdditionTask(3)
    assert task.decode(task.encode_problem(999, 999))[-4:] == "8991"  # 1998 reversed


def test_train_and_test_problems_never_overlap():
    """The split hashes the problem, so a training sum cannot appear in test."""
    task = AdditionTask(3)
    rng = np.random.default_rng(0)
    train, _, _ = task.sample(3000, "train", rng)
    test, _, _ = task.sample(1000, "test", rng)
    train_set = {tuple(row[: task.prompt_len]) for row in train}
    test_set = {tuple(row[: task.prompt_len]) for row in test}
    assert not (train_set & test_set)


def test_loss_mask_covers_answer_positions_only():
    task = AdditionTask(3)
    _, targets, mask = task.sample(4, "train", np.random.default_rng(0))
    assert mask.sum() == 4 * task.answer_len
    assert mask[:, : task.prompt_len - 1].sum() == 0
    assert targets.shape == mask.shape


def test_sample_raw_returns_complete_sequences():
    task = AdditionTask(3)
    seqs = task.sample_raw(16, "test", np.random.default_rng(0))
    assert seqs.shape == (16, task.seq_len)
    for row in seqs:
        text = task.decode(row)
        a, rest = text.split("+")
        b, answer = rest.split("=")
        assert int(a) + int(b) == int(answer[::-1])


def test_greedy_decoding_never_exceeds_the_block_size():
    """The prompt plus every generated digit but the last must fit the context."""
    task = AdditionTask(3)
    assert task.prompt_len + task.answer_len - 1 <= task.block_size


def test_answer_ordering_is_switchable():
    """The reversal is a deliberate encoding choice, not a fixed property."""
    forward = AdditionTask(3, reverse_answer=False)
    assert forward.decode(forward.encode_problem(457, 829)) == "457+829=1286"
    reversed_task = AdditionTask(3, reverse_answer=True)
    assert reversed_task.decode(reversed_task.encode_problem(457, 829)) == "457+829=6821"
