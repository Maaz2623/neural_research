"""EDRN V1.0: outcome-gated, order-invariant source corroboration."""
from architectures.experimental.edrn_source_reputation_v09_outcome_gated import OutcomeGatedSourceMemoryV09


class OutcomeGatedSourceMemoryV10(OutcomeGatedSourceMemoryV09):
    version = 'EDRN-V1.0-ORDER-INVARIANT-ENDORSEMENT'

    def step(self, event, step_index):
        i = self._index(event)
        if event['kind'] == 'query':
            return self.stable[i] - 1 if self.stable[i] else None
        value = int(event['value'])
        if not 0 <= value < 255:
            raise ValueError('packed state supports values 0..254')
        enc = value + 1
        cur = int(self.stable[i])
        src = int(event.get('source_id', 0))
        t = int(step_index)
        if not cur:
            before = int(self.stable_source[i])
            self.stable[i] = enc
            self.stable_source[i] = src
            self.writes += 1
            self.novelty_events += 1
            self._sync_registry(before, src)
            return None
        if self.candidate[i] and t - int(self.last_step[i]) > self.evidence_window:
            self.candidate[i] = 0
            self.pending_source[i] = 0
        cand = int(self.candidate[i])
        pending = int(self.pending_source[i])
        stable_src = int(self.stable_source[i])
        if enc == cur:
            if cand:
                if src and src != pending:
                    self._update(pending, False, t)
                    self._update(src, True, t)
                    self.rejections += 1
                elif src and src == pending:
                    self._update(pending, False, t)
                    self.rejections += 1
                self.candidate[i] = 0
                self.pending_source[i] = 0
            elif src and (src == stable_src or self._is_stable_source(src)):
                self._update(src, True, t)
            return None
        if cand == enc:
            if src and src != pending:
                pending_trusted = self._trusted(pending, t)
                report_trusted = self._trusted(src, t)
                if pending_trusted or report_trusted:
                    owner = src if report_trusted else pending
                    before = stable_src
                    self.stable[i] = enc
                    self.stable_source[i] = owner
                    self.candidate[i] = 0
                    self.pending_source[i] = 0
                    self.writes += 1
                    self.revision_events += 1
                    self.trusted_commits += 1
                    self._update(pending, True, t)
                    self._update(src, True, t)
                    self._sync_registry(before, owner)
                else:
                    self.untrusted_corroborations += 1
            return None
        self.candidate[i] = enc
        self.pending_source[i] = src
        self.last_step[i] = t
        return None
