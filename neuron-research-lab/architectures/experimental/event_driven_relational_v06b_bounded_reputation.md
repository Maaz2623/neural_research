# EDRN V0.6b — Bounded Quantized Reputation

V0.6b retains V0.6's update rule and replaces its unbounded Python dictionary of floating-point source records with a fixed-capacity LRU table. Each slot stores a 32-bit source ID, 8-bit positive and negative evidence counts at 1/8 resolution, and 32-bit timestamps for decay and least-recently-used eviction. Default capacity is 16 sources. On a miss, it uses an empty slot or evicts the least recently used source and resets that slot to the neutral prior.

The source score remains `p=a/(a+b)` after lazy exponential decay toward the prior. Evidence increments and the three-adjudication / 0.80 threshold are unchanged. The bounded cache trades memory for lost history when the source set exceeds capacity; collisions are avoided because entries retain their full ID, but evicted sources must rebuild reputation.

This implementation is an experimental candidate. Its controlled evaluation includes a two-source collusion attack and a stream with more than 16 source IDs. See the V04 benchmark report before treating it as useful.
