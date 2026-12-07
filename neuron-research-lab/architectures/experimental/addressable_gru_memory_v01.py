"""Differentiable per-relation state with a shared recurrent write cell."""
from __future__ import annotations

import torch
from torch import nn


class AddressableGRUMemory(nn.Module):
    """A table of recurrent slots updated only at the observed relation address.

    The finite key is supplied by the benchmark. A shared GRUCell updates the
    selected slot from the observed value embedding; a shared linear decoder
    answers queries from the addressed slot. State resets between episodes.
    """
    def __init__(self, contexts: int, subjects: int, relations: int,
                 values: int, value_dim: int = 32, slot_dim: int = 32):
        super().__init__()
        self.subjects = subjects
        self.relations = relations
        self.n_slots = contexts * subjects * relations
        self.value_embedding = nn.Embedding(values, value_dim)
        self.write_cell = nn.GRUCell(value_dim, slot_dim)
        self.decoder = nn.Sequential(
            nn.Linear(slot_dim, slot_dim), nn.Tanh(), nn.Linear(slot_dim, values)
        )
        self.slot_dim = slot_dim

    def key_id(self, key_fields: torch.Tensor) -> torch.Tensor:
        return (key_fields[..., 0] * self.subjects + key_fields[..., 1]) * self.relations + key_fields[..., 2]

    def forward(self, events: torch.Tensor) -> torch.Tensor:
        """Process [batch, time, 4] events and return [batch, slots, dim] state."""
        batch, steps, _ = events.shape
        memory = events.new_zeros((batch, self.n_slots, self.slot_dim), dtype=self.value_embedding.weight.dtype)
        batch_ids = torch.arange(batch, device=events.device)
        for t in range(steps):
            slot = self.key_id(events[:, t, :3])
            old = memory[batch_ids, slot]
            observed = self.value_embedding(events[:, t, 3])
            updated = self.write_cell(observed, old)
            next_memory = memory.clone()
            next_memory[batch_ids, slot] = updated
            memory = next_memory
        return memory

    def answer(self, memory: torch.Tensor, query_keys: torch.Tensor) -> torch.Tensor:
        batch_ids = torch.arange(memory.shape[0], device=memory.device)
        slots = self.key_id(query_keys)
        addressed = memory[batch_ids[:, None], slots]
        return self.decoder(addressed)

    def episode_state_bytes(self) -> int:
        return self.n_slots * self.slot_dim * 4
