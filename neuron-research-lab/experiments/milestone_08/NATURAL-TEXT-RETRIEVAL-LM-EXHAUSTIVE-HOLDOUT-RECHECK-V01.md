# NATURAL-TEXT-RETRIEVAL-LM-EXHAUSTIVE-HOLDOUT-RECHECK-V01

Evaluation-only recheck using the original five-seed Alice and Frankenstein checkpoints. No model weights were retrained.

The prior reports scored only complete, nonoverlapping 96-input windows and skipped validation bytes between windows. This evaluator advances by 95 positions for each 95-target window, so every target after the first validation byte is scored once. The index remains restricted to training bytes; validation prefixes are causal.

NLL is aggregated per evaluated byte. Values are mean ± sample standard deviation across five seeds.

## NATURAL-TEXT-RETRIEVAL-LM-ALICE-TRANSFER-V01

| Route | NLL | PPL | Bytes/seed | Throughput B/s |
|---|---:|---:|---:|---:|
| gru_fixed_retrieval_mix_020 | 2.3135 ± 0.0012 | 10.11 ± 0.01 | 15,447 | 5592.8 ± 263.1 |
| gru_fixed_retrieval_mix_093 | 1.6467 ± 0.0021 | 5.19 ± 0.01 | 15,447 | 5580.1 ± 358.1 |
| gru_learned_quality_gate | 1.6280 ± 0.0058 | 5.09 ± 0.03 | 15,447 | 5938.8 ± 166.5 |
| gru_no_retrieval | 3.2602 ± 0.0185 | 26.06 ± 0.48 | 15,447 | 15863.1 ± 2372.1 |

- Paired gru_fixed_retrieval_mix_093 minus gru_no_retrieval: -1.61348 ± 0.02004 nats/byte; per-seed [-1.63171, -1.61749, -1.58147, -1.60872, -1.628].
- Paired gru_learned_quality_gate minus gru_fixed_retrieval_mix_093: -0.01876 ± 0.00654 nats/byte; per-seed [-0.01716, -0.02142, -0.02817, -0.01649, -0.01053].

## NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-TRANSFER-V01

| Route | NLL | PPL | Bytes/seed | Throughput B/s |
|---|---:|---:|---:|---:|
| gru_fixed_retrieval_mix_020 | 2.2760 ± 0.0117 | 9.74 ± 0.11 | 42,889 | 4982.1 ± 334.2 |
| gru_fixed_retrieval_mix_093 | 1.5351 ± 0.0007 | 4.64 ± 0.00 | 42,889 | 4930.9 ± 449.4 |
| gru_learned_quality_gate | 1.5384 ± 0.0023 | 4.66 ± 0.01 | 42,889 | 4922.5 ± 685.3 |
| gru_no_retrieval | 3.1536 ± 0.0257 | 23.43 ± 0.60 | 42,889 | 21316.8 ± 2029.3 |

- Paired gru_fixed_retrieval_mix_093 minus gru_no_retrieval: -1.61851 ± 0.02621 nats/byte; per-seed [-1.63766, -1.63737, -1.62186, -1.57376, -1.6219].
- Paired gru_learned_quality_gate minus gru_fixed_retrieval_mix_093: +0.00323 ± 0.00245 nats/byte; per-seed [0.007, 0.00221, 0.00239, 0.00052, 0.00405].

## Limits

This corrects validation coverage for two existing corpus runs and reuses their checkpoints; it is not a fresh-seed replication. Timing is a single evaluation pass per route and remains subject to CPU noise. This experiment does not test variable-order retrieval or establish an efficiency improvement.

Raw results: `results/raw/NATURAL-TEXT-RETRIEVAL-LM-EXHAUSTIVE-HOLDOUT-RECHECK-V01.json`.
