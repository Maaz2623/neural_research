# Online byte string interning V0.1

## Definition

An observed byte string is assigned a monotonically increasing integer ID on first encounter. The memory core performs its existing source and temporal arbitration over that ID. Two shared tables maintain `bytes -> ID` and `ID -> bytes`; a successful query returns the stored byte spelling through the reverse table.

For `U` unique strings and `K` fact slots, the intended payload storage is `O(U·L + K·log U)`, plus the dictionary and existing arbitration state, where `L` is mean spelling length. A per-slot byte copy instead costs `O(K·L)` in addition to the arbitration state.

## Learning and update behavior

Interning is deterministic bookkeeping, not a learned representation. The existing EDRN V1.1 or SGTM V0.2 core decides whether an ID is committed. IDs are assigned from the observed stream, so no finite global value vocabulary is required. Unknown byte strings can be retained and returned exactly after successful retrieval.

## Expected strengths

- Exact preservation of arbitrary spellings without a neural decoder.
- Shared storage can reduce repeated payload copies when many slots use a small number of values.
- Existing memory arbitration behavior remains unchanged under a one-to-one mapping between strings and IDs.

## Weaknesses and complexity

- The intern table has Python dictionary/list overhead and may exceed per-slot copies for small stores.
- The wrapper still retains categorical arbitration state; it is not a byte-native neuron.
- It cannot compose, paraphrase, or generate unseen spellings. It only returns bytes seen before.
- Query adds a reverse-table lookup. Python object-size estimates exclude allocator fragmentation and are not portable hardware measurements.
- A collision-free online table grows with the number of unique strings; eviction and consolidation are not implemented.

## Evidence

Initial V11/V12 reports were superseded after an estimator audit: aliased byte objects were double-counted, and the original per-slot comparator unnecessarily retained a reverse table. Corrected state estimates count each payload object once and compare against a per-slot implementation with only its required input map.

Corrected V11 on a five-seed synthetic stress stream exactly matched the categorical ID route; SGTM exact output was 40% and EDRN 20%, reflecting their policy behavior on that schedule. The corrected full-table state estimates were 4,713 B SGTM and 4,313 B EDRN, above the bare ID cores (2,833 B and 2,433 B).

Corrected V12 clean repeated-fact scaling achieved 100% exact output at 40/160/640 slots with 16 spellings. At 640 slots the estimate was 23,313 B vs 52,925 B for SGTM and 18,113 B vs 47,725 B for EDRN, compared with per-slot copies. Corrected V13 added stale conflicts and 56/120/200 observed strings at 160 slots. Interned and per-slot routes matched policy decisions. SGTM retained 100% revised/stable accuracy; EDRN kept 100% stable accuracy but scored 0% on revised slots in this schedule because it does not use validity timestamps. SGTM state savings narrowed from about 40% at 56 unique strings to 18% at 200; EDRN from 42% to 19%. These are approximate Python object estimates, not runtime or LM improvements.

## Implementation

`../scripts/run_m03_dynamic_byte_intern_v11.py` and `../scripts/run_m03_dynamic_byte_intern_scaling_v12.py` are reproducible diagnostics. Configurations are under `../experiment_configs/` and raw per-seed records under `../results/raw/`.
