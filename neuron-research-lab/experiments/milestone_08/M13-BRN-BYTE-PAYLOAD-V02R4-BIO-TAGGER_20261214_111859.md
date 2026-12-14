# M13-BRN-BYTE-PAYLOAD-V02R4-BIO-TAGGER

- Date/time: 20261214_111859; seeds: [73201, 73207, 73213]; CPU PyTorch 2.15.0+cpu.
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
| Exact unseen span extraction | 0.0 ± 0.0% | [0, 0, 0] |
| End-to-end exact answer | 0.0 ± 0.0% | [0, 0, 0] |

## Decision

BIO tagging fit training spans perfectly but extracted 0% of held-out value spans in all three seeds; end-to-end exact answers were therefore 0%. Payload retrieval exactness against the parser-produced payload averaged 20.1% � 1.2%, reflecting query-to-memory consistency, not gold accuracy. This representation did not improve boundary transfer. The causal fact-write/query order is correct in this run.

This is a targeted test of boundary-form augmentation. If training-span accuracy is low, optimization is insufficient; if train is high but held-out span is low, boundary compositionality failed. A failure does not justify adding a larger decoder. No general LM or BRN superiority claim follows.

## Artifacts

Plot: `results/plots/M13-BRN-BYTE-PAYLOAD-V02R4-BIO-TAGGER_20261214_111859.svg`. Raw per-seed/query results: `results/raw/M13-BRN-BYTE-PAYLOAD-V02R4-BIO-TAGGER_20261214_111859.json`. Runner: `scripts/run_m13_brn_byte_payload_v02r2.py`.
