# M13-BRN-CALIBRATED-CONFIDENCE-GATE-V01

- Date/time: 20261210_112701; seeds: [70501, 70507, 70513]; CPU-only PyTorch 2.15.0+cpu; hardware/platform are recorded in raw JSON.
- Research question: does calibrating BRN confidence from retrieval correctness on disjoint training episodes improve free answer generation?
- Architecture change: BRN remains the external memory; a ten-bin, Beta-smoothed empirical correctness map transforms its confidence input to the decoder. A hard threshold control maps calibrated probabilities to binary confidence. No answer spelling is supplied.
- Training conditions: brn_confidence, brn_uncertainty_25, brn_calibrated_confidence, brn_hard_confidence_gate.
- Evaluation firewall: every BRN decoder is tested on held-out queries using BRN-global's actual retrieved categorical IDs. Clean IDs are a training-only supervised ablation; no clean IDs, answer characters/bytes, or candidate lists reach evaluation.
- Shared task: Domain D fact statements and ledger-style queries, parser-predicted memory events, same Tiny Shakespeare prose batches and training budget across routes. Seeds are paired.

## Results (mean Â± sample SD, 3 seeds)

| Training/evaluation route | Exact free generation | Character similarity | BRN retrieval | Shakespeare PPL | Decoder train s/seed | Generation queries/s | Peak RSS MB | Decoder params | State B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| brn_confidence | 14.70 Â± 2.62% | 0.519 | 62.8% | 11.48 Â± 0.07 | 34.6 | 201.3 | 360.4 | 77568 | 2370 |
| brn_uncertainty_25 | 31.98 Â± 2.04% | 0.615 | 62.8% | 11.60 Â± 0.08 | 35.1 | 222.7 | 360.7 | 77568 | 2370 |
| brn_calibrated_confidence | 12.65 Â± 0.82% | 0.514 | 62.8% | 11.49 Â± 0.07 | 35.9 | 232.0 | 360.7 | 77568 | 2370 |
| brn_hard_confidence_gate | 7.45 Â± 4.08% | 0.422 | 62.8% | 11.98 Â± 0.05 | 36.9 | 205.3 | 360.7 | 77568 | 2370 |

![BRN-centered generation comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M13-BRN-CALIBRATED-CONFIDENCE-GATE-V01_20261210_112701.svg)

## Paired differences

- brn_calibrated_confidence_minus_brn_confidence: -2.04 Â± 1.80 pp; per-seed [-0.58, -4.05, -1.5]
- brn_hard_confidence_gate_minus_brn_confidence: -7.25 Â± 6.21 pp; per-seed [-0.35, -12.38, -9.03]
- brn_uncertainty_25_minus_brn_confidence: +17.28 Â± 0.64 pp; per-seed [17.59, 16.55, 17.71]
- brn_calibrated_confidence_minus_brn_uncertainty_25: -19.33 Â± 1.22 pp; per-seed [-18.17, -20.6, -19.21]

## Interpretation

The primary contrast is `brn_calibrated_confidence_minus_brn_confidence` (candidate vs baseline). The calibrated route scored 12.65% ± 0.82% exact answers vs 14.70% ± 2.62% for raw confidence, a paired change of −2.04 ± 1.80 pp (negative on all 3 seeds); it did not meet the criterion. The uncertainty-marked condition reached 31.98% ± 2.04%, but 75% of its training rows replaced the retrieved ID with the correct target ID; this is privileged clean-value supervision. Its +17.28 pp over raw confidence is therefore confounded. The fairer earlier comparison, marked versus unmarked 25% corruption at identical clean-target proportions, was +6.25 pp with high variance (32.37% ± 8.69% vs 26.12% ± 9.49%). Treat that as an inconclusive signal requiring replication, not an uncertainty-augmentation win. The hard gate scored 7.45% ± 4.08% and PPL 11.98. Calibration bins had sparse/empty regions and noisy per-seed reliability, which limits this ten-bin mapping. The prior pilot and initial runner failure are archived separately and excluded from results. Confidence calibration uses only reserved training episodes; the decoder is trained on the remaining training episodes, and evaluation uses held-out episodes with actual BRN retrieval. Report retrieval, generation, prose perplexity, compute, and state separately. The parameter count is 77568 decoder parameters plus 40195 parser parameters. Peak RSS includes Python/the ML stack and does not equal per-model allocation. The predeclared screening gate was **False**. Fresh-domain/template replication is required before treating the uncertainty-augmentation gain as stable.

## Reproduction

- Config: `experiment_configs\m13_brn_calibrated_confidence_gate_v01.json`
- Runner: `scripts/run_m13_brn_supervised_relational_byte_generation_v01.py`
- Raw per-seed: `results/raw/M13-BRN-CALIBRATED-CONFIDENCE-GATE-V01_20261210_112701.json`
- Plot: `results/plots/M13-BRN-CALIBRATED-CONFIDENCE-GATE-V01_20261210_112701.svg`


## Relation to conventional byte-LM baselines

M09 measured pure-prose byte-model validation cross-entropy of 3.028 nats/byte for Transformer, 3.105 for RNN, 3.183 for GRU, and 3.305 for LSTM. Those models have about 12–14k parameters and used 250 prose-only optimizer updates. M13 uses a 77,568-parameter relational byte-GRU and alternates 250 QA updates with 250 prose updates. Its Shakespeare values are within-M13 side metrics, not a parameter- or total-compute-matched comparison against M09; M13 does not claim to beat those language models.
