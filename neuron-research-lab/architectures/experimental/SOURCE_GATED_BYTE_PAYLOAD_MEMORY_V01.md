# Source-Gated Byte-Payload Memory V0.1

## Purpose

Provide exact byte-string output for a value selected by an existing categorical memory, including spellings unseen by a neural decoder. The V0.1 implementation is a sidecar around EDRN V1.1 or SGTM V0.2. It does not change source, revision, or temporal arbitration.

## State and update

The wrapped memory stores its usual categorical committed value per relation slot. The sidecar stores one independently owned UTF-8 `bytes` object per slot. After each observation, it mirrors the payload associated with the wrapped memory's committed value. A query returns the wrapped categorical ID and exposes the corresponding payload bytes.

Let `N` be the number of relation slots and `L_i` the current value spelling length for slot `i`:

- Arbitration state stays equal to the wrapped memory's state.
- Additional payload state is O(N + sum L_i) bytes, plus Python object/list overhead.
- Query readout is O(L_i) to copy the selected payload.
- No learned decoder is used; the byte output is an exact memory copy.

## Learning mechanism

None in V0.1. The wrapped EDRN/SGTM receives value IDs. In the benchmark, a fixed value lexicon supplies the corresponding payload when a committed ID changes. This isolates output readout from lexical parsing.

## Expected advantage

Exact copying can return any spelling that the input extractor has stored, without requiring the byte decoder to learn a categorical-ID-to-spelling mapping.

## Weaknesses and limits

- The underlying relational memory remains categorical and retains its original limits.
- Source/date metadata and lexical-value extraction are rule-based in the experiment.
- Payload bytes are duplicated per slot, increasing memory. The measured V0.1 state estimate is Python-specific.
- Exact copy is retrieval, not language generation, spelling composition, or open-domain language understanding.
- Dynamic interning and a memory core that stores byte values without a fixed lexicon remain future work.

## Evidence

M03-SGTM-BYTE-PAYLOAD-MEMORY-V10R1 tested five fresh seeds and 800 seen/800 held-out queries. Payload-copy exact accuracy matched retrieval accuracy exactly; SGTM held-out value retrieval/copy was 39.4% ± 2.4%. The sidecar increased measured state from about 2.83 KB to 4.82 KB on the 40-slot setup. See `experiments/milestone_03/M03-SGTM-BYTE-PAYLOAD-MEMORY-V10R1_20261212_205600.md` and the runner `scripts/run_m03_sgtm_byte_payload_memory_v10r1.py`.
