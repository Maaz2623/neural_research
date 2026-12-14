# M13-BRN-BYTE-PAYLOAD-V02R2-BOUNDARY-AUGMENT

- Date/time: 20261214_111118; seeds: [73201, 73207, 73213]; CPU PyTorch 2.15.0+cpu.
- Question: can a small learned byte parser recover entity keys and exact unseen value spans, allowing raw-byte relation memory to answer held-out queries without a value lexicon?
- Training: 18 seen lexical combinations; 18 held-out recombinations; 48 keys; 2,000 fact/query examples per seed; 7 epochs; byte embedding + bidirectional GRU with key/value span start/end heads. Training uses six fact forms; test uses a distinct form built from familiar boundary markers.
- Evaluation memory: one parsed UTF-8 payload per predicted key; query keys are predicted by the same parser. No categorical value lookup or target-side lexicon is used.
- Limitation: generated templatic text only; this is a screening experiment, not general natural-language parsing or prose generation.

## Results (seed-level rates, mean ± SD)

| Measure | Mean ± SD | Per-seed |
|---|---:|---|
| Training fact key accuracy | 100.0 ± 0.0% | [100, 100, 100] |
| Training span accuracy | 100.0 ± 0.0% | [100, 100, 100] |
| Fact entity-key accuracy | 100.0 ± 0.0% | [100, 100, 100] |
| Query entity-key accuracy | 100.0 ± 0.0% | [100, 100, 100] |
| Exact unseen span extraction | 21.5 ± 37.3% | [0, 64.6, 0] |
| End-to-end exact answer | 0.0 ± 0.0% | [0, 0, 0] |

## Decision

This is a targeted parser screen. Training key/span extraction and held-out fact/query key parsing were perfect, but value-span transfer was unstable (0%, 64.6%, 0% by seed; 21.5% ± 37.3% mean ± SD). Boundary compositionality is not solved. **Protocol caveat:** the runner wrote seen training values into memory but did not write each held-out test fact before querying it. Therefore the reported 0% end-to-end exact answer is invalid as a retrieval measure; it must not be used as evidence for or against payload memory. Preserve this run as a span-parser diagnostic only. A corrected follow-up must parse and write the held-out fact before querying and report parser span exactness separately from retrieval/output exactness. No general LM or BRN superiority claim follows.

## Artifacts

Raw per-seed/query results: `results/raw/M13-BRN-BYTE-PAYLOAD-V02R2-BOUNDARY-AUGMENT_20261214_111118.json`. Runner: `scripts/run_m13_brn_byte_payload_v02r2.py`.
