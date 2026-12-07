"""Dense fast-weight associative memory candidates (versions fixed for M01)."""
import numpy as np

class HebbianFastWeightV1:
    """Additive outer-product memory: M <- M + v k^T."""
    version = "FWM-HEBBIAN-V1"
    def __init__(self, key_dim, value_dim):
        self.memory = np.zeros((value_dim, key_dim), dtype=np.float64)
    def fit(self, keys, values):
        for k, v in zip(keys, values): self.memory += np.outer(v, k)
        return self
    def read(self, key): return self.memory @ key
    @property
    def parameter_count(self): return int(self.memory.size)

class DeltaFastWeightV1:
    """Normalized delta update: M <- M + (v-Mk)k^T/(k^Tk+eps)."""
    version = "FWM-DELTA-V1"
    def __init__(self, key_dim, value_dim, epsilon=1e-8):
        self.memory = np.zeros((value_dim, key_dim), dtype=np.float64)
        self.epsilon = float(epsilon)
    def fit(self, keys, values):
        for k, v in zip(keys, values):
            error = v - self.memory @ k
            self.memory += np.outer(error, k) / (np.dot(k, k) + self.epsilon)
        return self
    def read(self, key): return self.memory @ key
    @property
    def parameter_count(self): return int(self.memory.size)

class DeltaFastWeightV2:
    """Damped normalized delta update for measuring overwrite/interference tradeoffs."""
    version = "FWM-DELTA-V2"
    def __init__(self, key_dim, value_dim, eta=0.25, epsilon=1e-8):
        if not 0.0 < eta <= 1.0: raise ValueError("eta must be in (0, 1]")
        self.memory = np.zeros((value_dim, key_dim), dtype=np.float64)
        self.eta, self.epsilon = float(eta), float(epsilon)
    def fit(self, keys, values):
        for k, v in zip(keys, values):
            error = v - self.memory @ k
            self.memory += self.eta * np.outer(error, k) / (np.dot(k, k) + self.epsilon)
        return self
    def read(self, key): return self.memory @ key
    @property
    def parameter_count(self): return int(self.memory.size)
