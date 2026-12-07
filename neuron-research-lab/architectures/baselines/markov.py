"""Empirical first-order Markov baseline."""
import numpy as np

class MarkovModel:
    def __init__(self, vocab_size, alpha=1.0):
        self.vocab_size = int(vocab_size)
        self.alpha = float(alpha)
        self.counts = np.zeros((self.vocab_size, self.vocab_size), dtype=np.int64)

    def fit(self, sequences):
        for seq in sequences:
            seq = np.asarray(seq, dtype=np.int64)
            if len(seq) > 1:
                np.add.at(self.counts, (seq[:-1], seq[1:]), 1)
        self.probs = (self.counts + self.alpha) / (self.counts.sum(1, keepdims=True) + self.alpha * self.vocab_size)
        return self

    def predict(self, sequences):
        return [np.argmax(self.probs[np.asarray(seq[:-1], dtype=np.int64)], axis=1) for seq in sequences]

    @property
    def parameter_count(self):
        return int(self.counts.size)
