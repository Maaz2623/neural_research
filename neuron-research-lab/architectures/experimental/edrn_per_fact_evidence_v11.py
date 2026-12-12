"""EDRN V1.1: age pending evidence by same-fact observations, not stream events."""
from array import array
from architectures.experimental.edrn_source_reputation_v10_order_invariant import OutcomeGatedSourceMemoryV10


class PerFactEvidenceMemoryV11(OutcomeGatedSourceMemoryV10):
    version = 'EDRN-V1.1-PER-FACT-EVIDENCE-AGE'

    def __init__(self, *args, local_evidence_window=4, **kwargs):
        # Disable the inherited global-event timeout; the per-fact clock below
        # expires candidates only after enough new evidence about that slot.
        kwargs['evidence_window'] = 2_000_000_000
        super().__init__(*args, **kwargs)
        self.local_evidence_window = int(local_evidence_window)
        self.fact_clock = array('I', [0]) * self.nslots
        self.candidate_clock = array('I', [0]) * self.nslots

    def step(self, event, step_index):
        i = self._index(event)
        if event['kind'] == 'query':
            return super().step(event, step_index)

        self.fact_clock[i] += 1
        if self.candidate[i] and self.fact_clock[i] - self.candidate_clock[i] > self.local_evidence_window:
            self.candidate[i] = 0
            self.pending_source[i] = 0

        old_candidate = int(self.candidate[i])
        old_last_step = int(self.last_step[i])
        result = super().step(event, step_index)
        if self.candidate[i] and (not old_candidate or int(self.candidate[i]) != old_candidate or int(self.last_step[i]) != old_last_step):
            self.candidate_clock[i] = self.fact_clock[i]
        return result

    def state_bytes_estimate(self):
        return super().state_bytes_estimate() + sum(__import__('sys').getsizeof(x) for x in (self.fact_clock, self.candidate_clock))
