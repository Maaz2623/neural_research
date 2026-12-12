"""Compose EDRN V1.1 source corroboration with a committed-time stale filter."""
from array import array
from architectures.experimental.edrn_per_fact_evidence_v11 import PerFactEvidenceMemoryV11


class SourceGatedTemporalMemoryV01(PerFactEvidenceMemoryV11):
    version = "SOURCE-GATED-TEMPORAL-MEMORY-V0.1"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.committed_valid_at = array("q", [-(1 << 62)]) * self.nslots
        self.stale_reports = 0

    def step(self, event, step_index):
        i = self._index(event)
        if event["kind"] == "query":
            return super().step(event, step_index)
        t = int(event["valid_at"])
        if t < self.committed_valid_at[i]:
            self.stale_reports += 1
            return None
        before = int(self.stable[i])
        result = super().step(event, step_index)
        after = int(self.stable[i])
        if before != after:
            self.committed_valid_at[i] = max(self.committed_valid_at[i], t)
        return result

    def state_bytes_estimate(self):
        return super().state_bytes_estimate() + __import__("sys").getsizeof(self.committed_valid_at)
