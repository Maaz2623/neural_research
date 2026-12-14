"""Causal byte-GRU with an end-to-end learned key/value memory path."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class LearnedAssociativeByteLM(nn.Module):
    """A recurrent LM whose latent address and memory-use gate learn from LM loss.

    At each sequence position the model forms a query and key from the GRU state.
    The memory stores the next byte associated with every earlier key in the
    current training window. A strictly causal mask prevents a query from seeing
    its own or future targets. At evaluation, the same learned key projection can
    address a separate bank built only from the training split.
    """

    def __init__(self, backbone: nn.Module, key_dim: int = 16,
                 top_k: int = 16, logit_scale: float = 10.0,
                 gate_width: int = 16):
        super().__init__()
        self.backbone = backbone
        hidden = backbone.hidden_size
        self.key_dim = key_dim
        self.top_k = top_k
        self.logit_scale = float(logit_scale)
        self.query_projection = nn.Linear(hidden, key_dim, bias=False)
        self.key_projection = nn.Linear(hidden, key_dim, bias=False)
        self.gate = nn.Sequential(
            nn.Linear(hidden + 2, gate_width),
            nn.Tanh(),
            nn.Linear(gate_width, 1),
        )
        nn.init.constant_(self.gate[-1].bias, -1.5)

    def hidden_states(self, tokens: torch.Tensor) -> torch.Tensor:
        embedded = self.backbone.embedding(tokens)
        hidden, _ = self.backbone.recurrent(embedded)
        return hidden

    def _local_memory(self, hidden: torch.Tensor,
                      observed_next_bytes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, length, _ = hidden.shape
        query = F.normalize(self.query_projection(hidden), dim=-1)
        key = F.normalize(self.key_projection(hidden), dim=-1)
        similarity = torch.matmul(query, key.transpose(1, 2)) * self.logit_scale

        # A key at j stores observed_next_bytes[j], so only j < t is available.
        future_or_self = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=hidden.device), diagonal=0
        )
        similarity = similarity.masked_fill(future_or_self[None, :, :], -1.0e4)
        k = min(self.top_k, length)
        scores, indices = similarity.topk(k, dim=-1)
        weights = scores.softmax(dim=-1)
        selected_values = observed_next_bytes[:, None, :].expand(-1, length, -1).gather(2, indices)
        memory_distribution = torch.zeros(
            batch, length, self.backbone.vocab_size, dtype=weights.dtype, device=weights.device
        )
        memory_distribution.scatter_add_(2, selected_values, weights)
        entropy = -(weights * weights.clamp_min(1e-12).log()).sum(-1, keepdim=True)
        entropy = entropy / math.log(max(2, k))
        max_similarity = scores[..., :1] / self.logit_scale
        has_history = (torch.arange(length, device=hidden.device)[None, :] > 0).to(hidden.dtype)
        max_similarity = max_similarity * has_history[..., None]
        entropy = entropy * has_history[..., None]
        gate = self.gate(torch.cat([hidden, max_similarity, entropy], dim=-1)).sigmoid()
        gate = gate * has_history[..., None]
        return memory_distribution, gate, weights

    def forward_local(self, tokens: torch.Tensor,
                      observed_next_bytes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return base probs, local-memory probs, learned gate, and LM logits."""
        hidden = self.hidden_states(tokens)
        logits = self.backbone.output(hidden)
        memory_distribution, gate, _ = self._local_memory(hidden, observed_next_bytes)
        return logits.softmax(-1), memory_distribution, gate, logits

    def address(self, hidden: torch.Tensor, projection: str = "query") -> torch.Tensor:
        layer = self.query_projection if projection == "query" else self.key_projection
        return F.normalize(layer(hidden), dim=-1)

    def gate_from_features(self, hidden: torch.Tensor, max_similarity: torch.Tensor,
                           entropy: torch.Tensor) -> torch.Tensor:
        return self.gate(torch.cat([hidden, max_similarity, entropy], dim=-1)).sigmoid()

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
