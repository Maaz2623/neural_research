"""Deterministic synthetic sequence datasets."""
import numpy as np

def generate(seed, n, length, vocab_size):
    rng = np.random.default_rng(seed)
    return rng.integers(0, vocab_size, size=(n, length), dtype=np.int64)
