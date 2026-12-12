"""Byte payload sidecar for categorical relational memories.

The wrapped EDRN/SGTM retains its categorical state for source/time arbitration.
For each slot, the sidecar mirrors the currently committed value as UTF-8 bytes
so the caller can return the observed spelling without a learned decoder.
"""
from __future__ import annotations

import sys


class BytePayloadMemoryV01:
    """Mirror committed memory values as byte strings while preserving IDs."""

    version = "BYTE-PAYLOAD-MEMORY-V0.1"

    def __init__(self, memory, value_payloads: list[bytes]):
        self.memory = memory
        self.value_payloads = tuple(bytes(x) for x in value_payloads)
        self.payloads: list[bytes | None] = [None] * memory.nslots
        self.last_payload: bytes | None = None
        self.last_value_id: int | None = None

    def step(self, event, step_index):
        slot = self.memory._index(event)
        value_id = self.memory.step(event, step_index)
        if event["kind"] == "query":
            self.last_value_id = None if value_id is None else int(value_id)
            self.last_payload = self.payloads[slot]
            return value_id

        encoded = int(self.memory.stable[slot])
        value_id = encoded - 1 if encoded else None
        if value_id is not None and not 0 <= value_id < len(self.value_payloads):
            raise ValueError(f"committed value id outside payload table: {value_id}")
        # Own a per-slot copy. Sharing the vocabulary table's immutable bytes
        # would test a lookup sidecar, not the memory cost of stored payloads.
        self.payloads[slot] = (
            None if value_id is None else bytes(bytearray(self.value_payloads[value_id]))
        )
        return value_id

    def payload_storage_bytes(self):
        return sys.getsizeof(self.payloads) + sum(
            sys.getsizeof(payload) for payload in self.payloads if payload is not None
        )

    def state_bytes_estimate(self):
        return self.memory.state_bytes_estimate() + self.payload_storage_bytes()

    def __getattr__(self, name):
        return getattr(self.memory, name)
