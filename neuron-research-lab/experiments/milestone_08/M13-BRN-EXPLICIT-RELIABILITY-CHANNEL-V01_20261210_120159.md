# M13-BRN-EXPLICIT-RELIABILITY-CHANNEL-V01

- Date/time: 20261210_120159; seeds: [70701, 70707, 70713]; CPU-only PyTorch 2.15.0+cpu; hardware/platform are recorded in raw JSON.
- Research question: Can an explicit learned reliability channel improve a confidence-scaled relational byte decoder when training uses actual BRN retrievals plus matched synthetic corruption without oracle-clean values?
- Architecture change: BRN remains the external memory. The scalar route scales the relation-value embedding by confidence. The experimental route adds a learned projection of [confidence, confidence^2, has_value] to the memory context, keeping the existing value pathway intact.
- Training conditions: brn_confidence, brn_corrupt_actual_25_unmarked, brn_corrupt_actual_25_marked, brn_corrupt_actual_25_marked_explicit.
- Evaluation firewall: all routes are evaluated on held-out queries with actual memory retrieval and no answer characters/bytes or candidate lists supplied at evaluation. Corrupted-data routes use actual retrieved value IDs on 75% of training rows and inject an incorrect value ID on the same 25% of rows. Marked and unmarked arms share exact values; only confidence differs on corrupted rows. No oracle target ID replaces the actual retrieval.
- Shared task: Domain F dispatch facts and held-out `dispatch_v05` queries, parser-predicted memory events, same Tiny Shakespeare prose batches and training budget across routes. Seeds are paired.

## Results (mean Â± sample SD, 3 seeds)

| Training/evaluation route | Exact free generation | Character similarity | BRN retrieval | Shakespeare PPL | Decoder train s/seed | Generation queries/s | Peak RSS MB | Decoder params | State B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| brn_confidence | 6.60 Â± 3.43% | 0.439 | 58.1% | 11.31 Â± 0.15 | 37.1 | 232.1 | 366.1 | 77568 | 2370 |
| brn_corrupt_actual_25_unmarked | 1.27 Â± 0.72% | 0.348 | 58.1% | 11.36 Â± 0.18 | 33.4 | 246.0 | 366.7 | 77568 | 2370 |
| brn_corrupt_actual_25_marked | 2.43 Â± 0.35% | 0.400 | 58.1% | 11.66 Â± 0.16 | 32.3 | 248.0 | 367.0 | 77568 | 2370 |
| brn_corrupt_actual_25_marked_explicit | 0.62 Â± 0.64% | 0.368 | 58.1% | 10.80 Â± 0.09 | 34.6 | 249.5 | 362.0 | 77824 | 2370 |

![BRN-centered generation comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M13-BRN-EXPLICIT-RELIABILITY-CHANNEL-V01_20261210_120159.svg)

## Paired differences

- brn_corrupt_actual_25_marked_minus_brn_corrupt_actual_25_unmarked: +1.16 Â± 0.87 pp; per-seed [0.35, 1.04, 2.08]
- brn_corrupt_actual_25_marked_explicit_minus_brn_corrupt_actual_25_marked: -1.81 Â± 0.29 pp; per-seed [-1.85, -2.08, -1.5]
- brn_corrupt_actual_25_marked_explicit_minus_brn_corrupt_actual_25_unmarked: -0.66 Â± 1.09 pp; per-seed [-1.5, -1.04, 0.58]
- brn_corrupt_actual_25_marked_minus_brn_confidence: -4.17 Â± 3.30 pp; per-seed [-7.75, -1.27, -3.47]

## Interpretation

The primary contrast, explicit reliability channel minus scalar marked route, was −1.81 ± 0.29 pp and negative on all three seeds. The explicit channel did not meet its criterion. The low-confidence marker over scalar routing gained only +1.16 ± 0.87 pp versus unmarked corruption and also missed its 2 pp criterion. Injected-corruption routes used actual retrieval on unmodified rows; no oracle clean value IDs were supplied. The explicit channel’s Shakespeare PPL improved (10.80 vs 11.66 for scalar marked) while factual answers dropped (0.62% vs 2.43%), a tradeoff that fails the task objective. This is synthetic QA and not a language-model result. Report retrieval, generation, prose perplexity, compute, and state separately. The parameter count is 77568 decoder parameters plus 40195 parser parameters. Peak RSS includes Python/the ML stack and does not equal per-model allocation. The predeclared screening gate was **False**. The architecture change should be rejected for this task unless a future dynamic or query-aware gate recovers factual performance.

## Reproduction

- Config: `experiment_configs\m13_brn_explicit_reliability_channel_v01.json`
- Runner: `scripts/run_m13_brn_supervised_relational_byte_generation_v01.py`
- Raw per-seed: `results/raw/M13-BRN-EXPLICIT-RELIABILITY-CHANNEL-V01_20261210_120159.json`
- Plot: `results/plots/M13-BRN-EXPLICIT-RELIABILITY-CHANNEL-V01_20261210_120159.svg`


## Relation to conventional byte-LM baselines

M09 measured pure-prose byte-model validation cross-entropy of 3.028 nats/byte for Transformer, 3.105 for RNN, 3.183 for GRU, and 3.305 for LSTM. Those models have about 12–14k parameters and used 250 prose-only optimizer updates. M13 uses a 77,568-parameter relational byte-GRU and alternates 250 QA updates with 250 prose updates. Its Shakespeare values are within-M13 side metrics, not a parameter- or total-compute-matched comparison against M09; M13 does not claim to beat those language models.
