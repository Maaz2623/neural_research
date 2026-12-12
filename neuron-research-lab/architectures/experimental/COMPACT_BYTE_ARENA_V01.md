# Compact byte arena representations V0.1

## Goal

Store arbitrary observed byte strings without one Python bytes object and dictionary entry per occurrence. Preserve exact spelling and provide dynamic integer IDs to existing evidence/arbitration memories.

## Representations tested

1. **Digest bucket arena (V14):** append UTF-8 bytes to one `bytearray`; store 32-bit offsets/lengths; index 64-bit BLAKE2b digests in a Python `dict[int, list[id]]`; verify candidate IDs with exact byte comparisons.
2. **Packed linear arena (V15):** the same byte arena and offsets/lengths, plus an `array('Q')` of hashes. Search hashes linearly; on a hash match, compare the exact byte span. This trades O(U) lookup for low metadata overhead.
3. **Packed open-address arena (V16):** byte arena, offset/length arrays, plus parallel arrays for 64-bit hash and ID in a power-of-two, linearly probed table. It resizes at a 0.7 load factor. Equal hashes are disambiguated by exact comparison against arena bytes; only an empty slot ends lookup.

Here `U` is the number of unique strings. The arena data cost is O(total unique bytes). V15 metadata is O(U); V16 metadata is O(C), where C is hash-table capacity and C ≥ U/0.7. Expected V16 lookup is O(1) with a well-distributed hash. Linear probing degrades under adversarial collisions; correctness remains exact because hash equality alone never merges values.

## Learning and memory behavior

These are deterministic storage/index layers, not learned neurons. They assign IDs online and pass those IDs to EDRN V1.1 or SGTM V0.2. Representation comparisons should therefore leave temporal-policy accuracy unchanged. A query resolves the selected ID to a byte slice for exact output.

## Measured evidence

V14's Python dictionary-of-buckets arena was larger and slower than the corrected intern table in the tested 56–200 unique-string range. V15 reduced estimated state substantially but linear updates slowed as U grew; forced collisions remained exact but increased update cost further.

V16 used five paired seeds at 160 slots, 16/80/160 initial unique strings, 25% revisions plus stale reports, and both BLAKE2b64 and constant-hash modes. Intern/per-slot/arena variants matched outputs seedwise. At the high-cardinality point (200 observed spellings), SGTM state estimates were 31,208 B for intern, 38,088 B per-slot, 12,379 B for V15 linear, and 16,995 B for V16 open addressing. V16 normal-hash update cost was 9.50 μs/event vs 6.58 for intern and 18.11 for linear scan; query cost was 2.75 μs vs 2.29 and 4.38. Forced collisions preserved exact output but raised V16 update cost to 83.26 μs/event. Small CPU timings do not establish general speed.

EDRN revision accuracy was 0% in this schedule for every representation because that memory policy ignores validity timestamps. SGTM retained 100%. This is policy behavior, not an arena effect.

## Decision and next step

Keep V16 as the best balanced storage candidate in this small prototype: much lower estimated state than Python interning, with less update overhead than linear scan. Do not call it a language-model or general efficiency breakthrough. Next integrate it into a byte-level language-generation experiment with entity/name recurrence; evaluate held-out text loss, exact entity copying, throughput, and memory against the same GRU without retrieval.

## Reproduction

Configs and runners: `../experiment_configs/m03_compact_byte_arena_v14.json`, `../scripts/run_m03_compact_byte_arena_v14.py`; corresponding `v15` and `v16` files. Timestamped raw results and reports are stored under `../results/raw/` and `../../experiments/milestone_03/`.
