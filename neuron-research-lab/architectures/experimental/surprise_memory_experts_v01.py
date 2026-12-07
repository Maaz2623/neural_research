"""Surprise-triggered selective memory experts for nonstationary relational memory."""
from __future__ import annotations
import copy
import math
import sys
import numpy as np


class SurpriseMemoryExpertsV01:
    """A routed set of top-2 posterior memories with calibrated branch creation.

    All experts score each event, but only the selected expert updates its
    categorical memory. A calibrated predictive-surprise detector can branch a
    new expert by cloning the active relational state and re-centering its rate
    posterior. Old experts remain available as frozen memory snapshots.
    """
    def __init__(self, cfg, initial_rates, memory_class, max_experts,
                 baseline_nll, trigger_threshold):
        self.cfg = cfg
        self.memory_class = memory_class
        self.max_experts = int(max_experts)
        self.baseline_nll = float(baseline_nll)
        self.trigger_threshold = float(trigger_threshold)
        self.window = int(cfg['trigger_window'])
        self.cooldown = int(cfg['trigger_cooldown'])
        self.min_dwell = int(cfg['expert_min_dwell'])
        self.branch_penalty = float(cfg['branch_log_prior_penalty'])
        self.model_decay = float(cfg['expert_evidence_decay'])
        self.experts = {0: self._new_rate_model(initial_rates)}
        self.log_scores = {0: 0.0}
        self.next_id = 1
        self.active_id = 0
        self.force_active_until = 0
        # Two adjacent windows detect a change in predictive loss rather than
        # a globally high loss that may simply reflect poor fit or key novelty.
        self.loss_block_sum = 0.0
        self.loss_block_count = 0
        self.previous_block_mean = None
        self.last_branch = -self.cooldown
        self.updates = 0
        self.branches = []
        self.switches = 0

    def _new_rate_model(self, rates, decay=None):
        from architectures.experimental.collapsed_event_likelihood_bank_v01 import CollapsedEventLikelihoodBank
        return CollapsedEventLikelihoodBank(
            self.cfg, rates, self.cfg['expert_rate_evidence_decay'] if decay is None else decay, self.memory_class
        )

    @staticmethod
    def _softmax(scores):
        ids = list(scores)
        vals = np.asarray([scores[i] for i in ids], dtype=np.float64)
        vals -= np.max(vals)
        weights = np.exp(vals)
        weights /= weights.sum()
        return dict(zip(ids, weights.tolist()))

    def _event_details(self, model, key, value):
        mem = model.memory
        if not mem.seen[key]:
            py = 1.0 / model.values
        else:
            offset = key * mem.k
            a, b = mem.ids[offset], mem.ids[offset + 1]
            if a == value + 1:
                py = float(mem.probs[offset])
            elif b == value + 1:
                py = float(mem.probs[offset + 1])
            else:
                occupied = int(bool(a)) + int(bool(b))
                py = float(mem.residual[key]) / max(1, model.values - occupied)
        r, n = model.revisions, model.noises
        likelihood = py * (1.0-r-n) + (1.0-py) * (r+n) / (model.values-1)
        weights = model.weights()
        return max(float(weights @ likelihood), 1e-300), likelihood

    @staticmethod
    def _update_model(model, key, value, step, likelihood):
        model.log_weights = (model.log_prior + model.decay * (model.log_weights-model.log_prior)
                             + np.log(np.maximum(likelihood, 1e-300)))
        model.log_weights -= np.max(model.log_weights)
        weights = model.weights()
        revision = float(weights @ model.revisions)
        noise = float(weights @ model.noises)
        mem = model.memory
        mem.p_noise = noise; mem.p_revision = revision; mem.p_repeat = 1.0-revision-noise
        mem.r = revision; mem.n = noise; mem.c = 1.0-revision-noise
        mem.rev = revision/(model.values-1); mem.noise = noise/(model.values-1)
        mem.step({'kind':'observe','context':0,'subject':key,'relation':0,'value':value}, step)
        model.updates += 1

    def observe(self, key, value):
        # Prequentially score all experts before allowing any memory mutation.
        details = {i: self._event_details(m, key, value) for i, m in self.experts.items()}
        event_p = {i: detail[0] for i, detail in details.items()}
        for i, p in event_p.items():
            self.log_scores[i] = self.model_decay * self.log_scores[i] + math.log(p)
        best = self.active_id if self.updates < self.force_active_until else max(self.log_scores, key=self.log_scores.get)
        if best != self.active_id:
            self.switches += 1
            self.active_id = best
        active_before = self.experts[self.active_id]
        surprisal = -math.log(event_p[self.active_id])

        # Only the routed expert performs a relational state transition.
        self._update_model(active_before, key, value, self.updates, details[self.active_id][1])
        self.loss_block_sum += surprisal
        self.loss_block_count += 1
        jump = 0.0
        block_ready = self.loss_block_count == self.window
        if block_ready:
            block_mean = self.loss_block_sum / self.window
            if self.previous_block_mean is not None:
                jump = block_mean - self.previous_block_mean
            self.previous_block_mean = block_mean
            self.loss_block_sum = 0.0
            self.loss_block_count = 0
        self.updates += 1

        triggered = False
        if (self.max_experts > 1 and block_ready and self.previous_block_mean is not None
                and self.updates - self.last_branch >= self.cooldown
                and jump > self.trigger_threshold):
            self._branch(self.active_id)
            self.last_branch = self.updates
            self.previous_block_mean = None
            triggered = True
        return {'surprisal': surprisal, 'surprise_jump': jump, 'active_expert': self.active_id,
                'branch_created': triggered}

    def _branch(self, source_id):
        source = self.experts[source_id]
        rates = source.rates_estimate()
        new = self._new_rate_model(rates, self.cfg['branch_rate_evidence_decay'])
        new.memory = copy.deepcopy(source.memory)
        new.updates = source.updates
        if len(self.experts) >= self.max_experts:
            eligible = [i for i in self.experts if i != source_id]
            victim = min(eligible, key=lambda i: self.log_scores[i])
            del self.experts[victim]
            del self.log_scores[victim]
        new_id = self.next_id
        self.next_id += 1
        self.experts[new_id] = new
        self.log_scores[new_id] = self.log_scores[source_id] - self.branch_penalty
        self.active_id = new_id
        self.force_active_until = self.updates + self.min_dwell
        self.branches.append({'update': self.updates, 'source': source_id,
                              'new': new_id, 'rates_at_branch': rates})

    def rates_estimate(self):
        return self.experts[self.active_id].rates_estimate()

    def query(self, key):
        # Tempered model averaging reduces brittle winner-take-all retrieval
        # while preserving strong evidence-based routing when experts disagree.
        temperature = float(self.cfg['expert_query_temperature'])
        weights = self._softmax({i: score*temperature for i, score in self.log_scores.items()})
        pooled = np.zeros(self.cfg['values'], dtype=np.float64)
        for expert_id, model in self.experts.items():
            mem = model.memory
            if not mem.seen[key]:
                pooled += weights[expert_id] / self.cfg['values']
                continue
            offset = key * mem.k
            a, b = mem.ids[offset], mem.ids[offset+1]
            occupied = int(bool(a)) + int(bool(b))
            residual = float(mem.residual[key]) / max(1, self.cfg['values']-occupied)
            pooled += weights[expert_id] * residual
            if a:
                pooled[int(a)-1] += weights[expert_id] * (float(mem.probs[offset])-residual)
            if b:
                pooled[int(b)-1] += weights[expert_id] * (float(mem.probs[offset+1])-residual)
        return int(np.argmax(pooled))

    def state_bytes_estimate(self):
        return int(sum(m.state_bytes_estimate() for m in self.experts.values())
                   + sys.getsizeof(self.experts) + sys.getsizeof(self.log_scores) + 16)

