"""Synthetic random key/value binding episodes."""
import numpy as np

def generate(seed, n_bindings, key_dim, value_dim, noise_std=0.0):
    rng = np.random.default_rng(seed)
    keys = rng.normal(size=(n_bindings, key_dim))
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    labels = rng.integers(0, value_dim, size=n_bindings)
    values = np.eye(value_dim)[labels]
    queries = keys + rng.normal(scale=noise_std, size=keys.shape)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    return keys, values, labels, queries
