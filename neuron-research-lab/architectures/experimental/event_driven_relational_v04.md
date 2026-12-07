# Event-driven relational neuron v0.4 — packed state

## Motivation

EDRN v0.3's two-map Python representation demonstrated a confidence-state accuracy improvement over v0.2 but used more estimated memory than last-write storage. V0.4 preserves v0.3's transition rule and stores per-slot state in packed arrays.

## State and transition

For a fixed slot universe, flatten `(context, subject, relation)` into an array index. Store stable value, candidate value, support count, and last evidence step in four arrays. Value zero is represented by an offset so zero can mean “unassigned” or “no candidate”. Updates follow the same rules as v0.3: novel fact initializes; candidate evidence accumulates; stable-value evidence cancels the candidate; stale evidence expires; reaching the support threshold commits the candidate. Queries return the stable value.

The implementation is `EventDrivenRelationalNeuronV04` in `architectures/experimental/event_driven_relational_v02.py`. Complexity is O(1) indexed access. Storage is O(S) packed arrays. The current design assumes known finite contexts, subjects, and relations; unbounded entities would need a slot allocator or sparse-to-dense page scheme. Values are limited to 0–254 by the candidate byte encoding.

## Paired held-out result

V08 replayed exactly the five held-out seeds and streams from V07. V0.4 and v0.3 produced identical predictions, write counts, and 0.4729±0.0065 accuracy. Estimated state was 562 B for packed v0.4 vs 9,701 B for dictionary v0.3 (about 94% lower). Processing was 0.000091 s/episode vs 0.000084 s for v0.3 and 0.000050 s for last-write. Last-write remained more accurate at 0.6651±0.0051 and required 4,480 B by the same approximate state method.

This improves the state-size dimension while retaining v0.3 behavior; it does not beat last-write on accuracy or processing time and has not been tested with an open-ended slot universe. The RNN/GRU/LSTM scores are paired from V07 and were near chance under the tested training budget. Full record and comparison chart are in the V08 experiment artifacts.
