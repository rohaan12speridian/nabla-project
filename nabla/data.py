"""Batching utilities and the synthetic sequence task.

The arithmetic task deserves a word of explanation, because the encoding is
doing real work.

A model is asked to compute `457+829=` and emit the answer. The answer is
written **least-significant digit first** (`6821` for 1286). Addition is
computed right to left: with the natural ordering, the first token the model
must emit depends on every carry in the problem, so the loss on position 0 is
near-random until the whole algorithm is learned. Reversed, each output digit
depends only on the digits to its right, which the model has already emitted
-- the task becomes learnable one carry at a time.

The train/test split hashes the *problem*, not the sample index, so a sum
seen during training can never appear at evaluation time. Without this, a
generator that samples uniformly from 10^6 possible problems leaks a
substantial fraction of the test set into training and the reported accuracy
means nothing.
"""

from __future__ import annotations

from typing import Iterator, List, Optional, Tuple

import numpy as np


class DataLoader:
    """Minimal shuffling batcher over in-memory arrays."""

    def __init__(
        self,
        *arrays: np.ndarray,
        batch_size: int = 32,
        shuffle: bool = True,
        rng: Optional[np.random.Generator] = None,
        drop_last: bool = False,
    ) -> None:
        if not arrays:
            raise ValueError("DataLoader needs at least one array")
        lengths = {len(a) for a in arrays}
        if len(lengths) != 1:
            raise ValueError(f"arrays have mismatched lengths: {lengths}")
        self.arrays = arrays
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.rng = rng if rng is not None else np.random.default_rng()
        self.n = len(arrays[0])

    def __len__(self) -> int:
        if self.drop_last:
            return self.n // self.batch_size
        return int(np.ceil(self.n / self.batch_size))

    def __iter__(self) -> Iterator[Tuple[np.ndarray, ...]]:
        order = self.rng.permutation(self.n) if self.shuffle else np.arange(self.n)
        for start in range(0, self.n, self.batch_size):
            idx = order[start : start + self.batch_size]
            if self.drop_last and len(idx) < self.batch_size:
                return
            yield tuple(a[idx] for a in self.arrays)


def train_test_split(
    *arrays: np.ndarray, test_size: float = 0.2, rng: Optional[np.random.Generator] = None
):
    gen = rng if rng is not None else np.random.default_rng(0)
    n = len(arrays[0])
    order = gen.permutation(n)
    cut = int(n * (1 - test_size))
    train_idx, test_idx = order[:cut], order[cut:]
    out: List[np.ndarray] = []
    for a in arrays:
        out.extend([a[train_idx], a[test_idx]])
    return tuple(out)


def standardize(train: np.ndarray, *others: np.ndarray):
    """Z-score using training statistics only -- never the test set."""
    mu = train.mean(axis=0, keepdims=True)
    sigma = train.std(axis=0, keepdims=True)
    sigma[sigma < 1e-8] = 1.0
    return tuple([(train - mu) / sigma] + [(o - mu) / sigma for o in others])


# ---------------------------------------------------------------------- #
# Synthetic addition task
# ---------------------------------------------------------------------- #

VOCAB = "0123456789+="
STOI = {ch: i for i, ch in enumerate(VOCAB)}
ITOS = {i: ch for ch, i in STOI.items()}


class AdditionTask:
    """`abc+def=` -> the 4-digit sum, written least-significant digit first."""

    def __init__(self, n_digits: int = 3, reverse_answer: bool = True) -> None:
        self.n_digits = n_digits
        self.reverse_answer = reverse_answer
        self.limit = 10**n_digits
        self.prompt_len = 2 * n_digits + 2       # "457+829="
        self.answer_len = n_digits + 1           # 4 digits covers any carry
        self.seq_len = self.prompt_len + self.answer_len
        self.block_size = self.seq_len - 1       # inputs are the sequence minus its last token
        self.vocab_size = len(VOCAB)

    def encode_problem(self, a: int, b: int) -> np.ndarray:
        text = f"{a:0{self.n_digits}d}+{b:0{self.n_digits}d}="
        answer = f"{a + b:0{self.answer_len}d}"
        if self.reverse_answer:
            answer = answer[::-1]
        return np.array([STOI[c] for c in text + answer], dtype=np.int64)

    def decode(self, tokens: np.ndarray) -> str:
        return "".join(ITOS[int(t)] for t in tokens)

    @staticmethod
    def _is_test(a: int, b: int) -> bool:
        """Deterministic hash split -- roughly 10% of all problems held out."""
        return ((a * 1_000_003 + b * 7_919) % 10) == 0

    def sample_raw(self, n: int, split: str, rng: np.random.Generator) -> np.ndarray:
        """`n` complete `abc+def=wxyz` sequences from the requested split."""
        want_test = split == "test"
        rows: List[np.ndarray] = []
        while len(rows) < n:
            a = int(rng.integers(0, self.limit))
            b = int(rng.integers(0, self.limit))
            if self._is_test(a, b) == want_test:
                rows.append(self.encode_problem(a, b))
        return np.stack(rows)

    def sample(
        self, n: int, split: str, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (inputs, targets, loss_mask).

        The mask is 1 only on the positions where an answer digit is being
        predicted. Training on the prompt positions would spend most of the
        gradient teaching the model to copy back digits it was just given,
        which it learns instantly and which tells us nothing.
        """
        seqs = self.sample_raw(n, split, rng)
        inputs, targets = seqs[:, :-1], seqs[:, 1:]
        mask = np.zeros_like(targets, dtype=np.float64)
        mask[:, self.prompt_len - 1 :] = 1.0
        return inputs, targets, mask
