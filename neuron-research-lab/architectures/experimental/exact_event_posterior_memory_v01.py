"""Exact categorical Bayes filter for revision-plus-corruption event streams."""
from __future__ import annotations
import sys
from array import array


class ExactEventPosteriorMemoryV01:
    """Per-key posterior over latent values with exact transition/emission.

    On each observation, the latent relation first changes with probability r
    to a uniformly selected different value. The emitted value is then
    corrupted with probability n to a uniformly selected different symbol.
    Unlike top-k filters, this stores all V posterior probabilities.
    """
    version = "EXACT-EVENT-POSTERIOR-V0.1"

    def __init__(self, contexts, subjects, relations, values, revision_probability, noise_probability):
        if values < 2 or not 0 <= revision_probability < 1 or not 0 <= noise_probability < 1:
            raise ValueError("invalid dimensions or rates")
        if revision_probability + noise_probability >= 1:
            raise ValueError("revision plus noise probability must be below one")
        self.subjects = subjects
        self.relations = relations
        self.slots = contexts * subjects * relations
        self.values = values
        self.r = float(revision_probability)
        self.n = float(noise_probability)
        self.posterior = array('f', [0.0]) * (self.slots * values)
        self.seen = bytearray(self.slots)
        self.writes = 0

    def _index(self, event):
        return (event['context'] * self.subjects + event['subject']) * self.relations + event['relation']

    def step(self, event, step_index=0):
        slot = self._index(event)
        start = slot * self.values
        if event['kind'] == 'query':
            if not self.seen[slot]:
                return None
            best = max(range(self.values), key=lambda j: self.posterior[start + j])
            return best

        observed = int(event['value'])
        v, r, n = self.values, self.r, self.n
        if not self.seen[slot]:
            # Uniform latent prior followed by the symmetric observation model.
            off = n / (v - 1)
            clean = 1.0 - n
            norm = clean + (v - 1) * off
            for j in range(v):
                self.posterior[start + j] = (clean if j == observed else off) / norm
            self.seen[slot] = 1
            self.writes += 1
            return None

        old = self.posterior[start:start + v]
        residual = sum(old)
        # Transition: q[z] = old[z]*(1-r) + (1-old[z])*r/(V-1).
        # Emission: P(y|z)=1-n if y=z, otherwise n/(V-1).
        rev_mass = r / (v - 1)
        noise_mass = n / (v - 1)
        unnorm = []
        total = 0.0
        for z, pz in enumerate(old):
            predicted = pz * (1.0 - r) + (residual - pz) * rev_mass
            likelihood = (1.0 - n) if z == observed else noise_mass
            p = predicted * likelihood
            unnorm.append(p)
            total += p
        if total <= 0:
            raise FloatingPointError("posterior normalization failed")
        for j, p in enumerate(unnorm):
            self.posterior[start + j] = p / total
        self.writes += 1
        return None

    def state_bytes_estimate(self):
        return sys.getsizeof(self.posterior) + sys.getsizeof(self.seen)
