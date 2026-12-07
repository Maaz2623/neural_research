"""Delayed sequence-copy episodes for testing temporal retention."""
import numpy as np

def generate(seed, n, length, vocab_size):
    rng = np.random.default_rng(seed)
    values = rng.integers(0, vocab_size, size=(n, length), dtype=np.int64)
    blank, delimiter = vocab_size, vocab_size + 1
    inputs = np.concatenate((values, np.full((n, 1), delimiter), np.full((n, length), blank)), axis=1)
    return inputs, values
