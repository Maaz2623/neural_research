# M13-BRN-BYTE-PAYLOAD-V02-LEARNED-PARSER

- Date/time: 20261214_003916; seeds: [73201, 73207, 73213]; CPU PyTorch 2.15.0+cpu.
- Question: can a small learned byte parser recover entity keys and exact unseen value spans, allowing raw-byte relation memory to answer held-out queries without a value lexicon?
- Training: 18 seen lexical combinations; 18 held-out recombinations; 48 keys; 2,000 fact/query examples per seed; 7 epochs; byte embedding + bidirectional GRU with key-classification and span-boundary heads. Fact and query surface forms are held out separately.
- Evaluation memory: one parsed UTF-8 payload per predicted key; query keys are predicted by the same parser. No categorical value lookup or target-side lexicon is used.
- Limitation: generated templatic text only; this is a screening experiment, not general natural-language parsing or prose generation.

## Results (seed-level rates, mean ± SD)

| Measure | Mean ± SD | Per-seed |
|---|---:|---|
| Fact entity-key accuracy | 20.1 ± 4.8% | [22.9, 14.6, 22.9] |
| Query entity-key accuracy | 28.5 ± 16.7% | [45.8, 12.5, 27.1] |
| Exact unseen span extraction | 0.0 ± 0.0% | [0, 0, 0] |
| End-to-end exact answer | 0.0 ± 0.0% | [0, 0, 0] |

## Decision

End-to-end accuracy is bounded by the learned fact/query parser and memory's overwrite rule. A failure does not justify adding a larger decoder; inspect key versus span errors. This task uses fixed sentence structures and repeated seen morphemes, so a pass would establish compositional span extraction in this small grammar only. No general LM or BRN superiority claim follows.

## Artifacts

Raw per-seed/query results: `results/raw/M13-BRN-BYTE-PAYLOAD-V02-LEARNED-PARSER_20261214_003916.json`. Runner: `scripts/run_m13_brn_byte_payload_v02.py`.
