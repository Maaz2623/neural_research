"""Temporal validity register: preserve the newest explicitly dated claim."""
from array import array
import sys


class TemporalValidityMemoryV12:
    version = 'TEMPORAL-VALIDITY-MEMORY-V1.2'

    def __init__(self, contexts, subjects, relations):
        self.subjects = int(subjects)
        self.relations = int(relations)
        self.nslots = int(contexts) * self.subjects * self.relations
        self.value = array('H', [0]) * self.nslots
        self.valid_at = array('q', [-(1 << 62)]) * self.nslots
        self.writes = 0
        self.stale_reports = 0

    def _index(self, event):
        return (int(event['context']) * self.subjects + int(event['subject'])) * self.relations + int(event['relation'])

    def step(self, event, step_index=0):
        i = self._index(event)
        if event['kind'] == 'query':
            return self.value[i] - 1 if self.value[i] else None
        timestamp = int(event['valid_at'])
        value = int(event['value'])
        if timestamp > self.valid_at[i]:
            self.value[i] = value + 1
            self.valid_at[i] = timestamp
            self.writes += 1
        elif timestamp < self.valid_at[i]:
            self.stale_reports += 1
        elif value + 1 != self.value[i]:
            # Equal-time conflicts do not overwrite a previously committed claim.
            self.stale_reports += 1
        return None

    def state_bytes_estimate(self):
        return sum(sys.getsizeof(a) for a in (self.value, self.valid_at)) + sys.getsizeof(self)
