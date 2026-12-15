"""Revision-aware sparse BRN V0.12.

V0.12 keeps V0.10's top-two Bayesian posterior and fixed global noise prior.
It adds a bounded per-key candidate register. Repeated evidence for the same
non-dominant value inside an event window commits that value with a calibrated
prior mass; isolated conflicts continue through the ordinary Bayesian update.
This explicitly separates short-burst revision evidence from the shared noise
rate instead of adapting one global rate from every surprising observation.
"""
from __future__ import annotations

import sys
from array import array

from architectures.experimental.event_driven_relational_v02 import SparseBayesianRelationalNeuronV10


class RevisionAwareSparseBRNV12(SparseBayesianRelationalNeuronV10):
    version = "BRN-V0.12-REVISION-AWARE-SPARSE"

    def __init__(self, contexts, subjects, relations, values, revision_probability,
                 noise_probability, support_threshold=2, evidence_window=512,
                 candidate_probability=0.85):
        super().__init__(contexts, subjects, relations, values, revision_probability, noise_probability)
        if support_threshold < 2:
            raise ValueError("support threshold must be at least 2")
        if evidence_window < 1:
            raise ValueError("evidence window must be positive")
        if not 0.5 < candidate_probability < 1.0:
            raise ValueError("candidate probability must be between 0.5 and 1")
        self.support_threshold = int(support_threshold)
        self.evidence_window = int(evidence_window)
        self.candidate_probability = float(candidate_probability)
        self.pending_value = bytearray(self.nslots)
        self.pending_count = bytearray(self.nslots)
        self.pending_last_step = array("I", [0]) * self.nslots
        self.confirmed_revisions = 0
        self.expired_candidates = 0

    def step(self, event, step_index=0):
        if event["kind"] != "observe":
            return super().step(event, step_index)

        idx = self._index(event)
        candidate = int(event["value"]) + 1
        dominant_before = int(self.top1[idx])

        if dominant_before == 0:
            self.pending_value[idx] = 0
            self.pending_count[idx] = 0
            return super().step(event, step_index)

        if candidate == dominant_before:
            self.pending_value[idx] = 0
            self.pending_count[idx] = 0
            self.pending_last_step[idx] = 0
            return super().step(event, step_index)

        same_candidate = self.pending_value[idx] == candidate
        within_window = (
            same_candidate
            and int(step_index) - int(self.pending_last_step[idx]) <= self.evidence_window
        )
        if within_window:
            self.pending_count[idx] = min(255, int(self.pending_count[idx]) + 1)
        else:
            if self.pending_value[idx] and self.pending_count[idx]:
                self.expired_candidates += 1
            self.pending_value[idx] = candidate
            self.pending_count[idx] = 1
        self.pending_last_step[idx] = int(step_index)

        result = super().step(event, step_index)
        if int(self.pending_count[idx]) >= self.support_threshold:
            old_value = dominant_before
            self.top1[idx] = candidate
            self.p1[idx] = self.candidate_probability
            if old_value and old_value != candidate:
                self.top2[idx] = old_value
                self.p2[idx] = (1.0 - self.candidate_probability) * 0.75
                self.residual[idx] = (1.0 - self.candidate_probability) * 0.25
            else:
                self.top2[idx] = 0
                self.p2[idx] = 0.0
                self.residual[idx] = 1.0 - self.candidate_probability
            self.pending_value[idx] = 0
            self.pending_count[idx] = 0
            self.pending_last_step[idx] = 0
            self.confirmed_revisions += 1
        return result

    def state_bytes_estimate(self):
        base = super().state_bytes_estimate()
        pending = sum(sys.getsizeof(x) for x in (self.pending_value, self.pending_count, self.pending_last_step))
        return base + pending
