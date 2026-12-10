# M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01R1-FRESH-SEEDS

- Date/time: 20261208_214000; seeds: [70101, 70107, 70113, 70119, 70129]; CPU-only PyTorch 2.15.0+cpu; hardware/platform are recorded in raw JSON.
- Research question: can BRN support language-facing answer generation if the decoder learns a clean relational-value-to-byte mapping before it is tested against actual BRN retrieval?
- Architecture change: BRN remains the external memory. Decoder consumes one learned 48-way relation-value embedding throughout recurrent byte decoding; no answer spelling is supplied.
- Training conditions: direct/no memory; last-write; standard BRN-global training on actual retrieved IDs; BRN confidence routing; EDRN stability-confidence; a BRN decoder trained with clean target value IDs; and a 50/50 mixture of clean and actual BRN retrieved IDs.
- Evaluation firewall: BRN decoders are tested on held-out queries using actual BRN-retrieved categorical IDs; clean/mixed warmstarts use BRN-global retrieval, while the confidence baseline retains its confidence-conditioned BRN route. Clean IDs are a training-only supervised ablation; no clean IDs, answer characters/bytes, or candidate lists reach evaluation.
- Shared task: Domain D fact statements and ledger-style queries, parser-predicted memory events, same Tiny Shakespeare prose batches and training budget across routes. Seeds are paired.

## Results (mean Â± sample SD, 5 seeds)

| Training/evaluation route | Exact free generation | Character similarity | BRN retrieval | Shakespeare PPL | Decoder train s/seed | Generation queries/s | Peak RSS MB | Decoder params | State B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| direct | 0.00 Â± 0.00% | 0.234 | â€” | 12.27 Â± 0.23 | 32.3 | 256.0 | 356.7 | 77568 | 0 |
| last_write | 15.44 Â± 3.27% | 0.497 | 60.9% | 11.29 Â± 0.02 | 34.9 | 239.5 | 356.8 | 77568 | 17832 |
| brn_global_retrieved | 19.14 Â± 1.58% | 0.536 | 63.6% | 11.26 Â± 0.06 | 35.3 | 214.5 | 355.9 | 77568 | 2370 |
| brn_confidence | 14.98 Â± 1.48% | 0.520 | 63.6% | 11.39 Â± 0.05 | 37.1 | 233.3 | 355.9 | 77568 | 2370 |
| edrn_stability_confidence | 7.20 Â± 1.20% | 0.439 | 53.8% | 11.39 Â± 0.05 | 37.2 | 225.9 | 355.9 | 77568 | 1426 |
| brn_clean_value_warmstart | 52.36 Â± 5.85% | 0.697 | 63.6% | 10.99 Â± 0.07 | 42.6 | 218.9 | 356.0 | 77568 | 2370 |
| brn_half_clean_half_retrieved | 36.23 Â± 4.88% | 0.637 | 63.6% | 11.21 Â± 0.01 | 41.7 | 227.6 | 356.2 | 77568 | 2370 |

![BRN-centered generation comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01R1-FRESH-SEEDS_20261208_214000.svg)

## Paired differences

- brn_clean_minus_retrieved: +33.22 Â± 4.97 pp; per-seed [34.26, 33.68, 38.77, 34.26, 25.12]
- brn_mixed_minus_retrieved: +17.08 Â± 4.24 pp; per-seed [15.16, 19.68, 18.63, 21.3, 10.65]
- brn_retrieved_minus_direct: +19.14 Â± 1.58 pp; per-seed [21.41, 19.91, 18.52, 18.63, 17.25]
- brn_retrieved_minus_edrn: +11.94 Â± 0.95 pp; per-seed [12.27, 13.43, 11.11, 11.69, 11.23]

## Interpretation

The primary contrast is BRN clean-value warmstart and mixed training versus BRN-global trained on retrieved IDs; every variant is evaluated with actual BRN retrieval. This isolates a decoder-training limitation from a memory lookup limitation while placing BRN at the center of the language-facing system. Clean-value training is supervised synthetic-task assistance and is not assumed deployable in an unsupervised LM. Report retrieval, generation, prose perplexity, compute, and state separately. The decoder has 77568 parameters and the shared parser has 40195, for 117763 learned parameters combined. Peak RSS includes Python/the ML stack and does not equal per-model allocation. The predeclared screening gate was **True**. Fresh-domain/template replication remains required.

## Reproduction

- Config: `experiment_configs\m13_brn_supervised_relational_byte_generation_v01r1.json`
- Runner: `scripts/run_m13_brn_supervised_relational_byte_generation_v01.py`
- Raw per-seed: `results/raw/M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01R1-FRESH-SEEDS_20261208_214000.json`
- Plot: `results/plots/M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01R1-FRESH-SEEDS_20261208_214000.svg`


## Relation to conventional byte-LM baselines

M09 previously measured pure prose byte-model validation cross-entropy of 3.028 nats/byte for Transformer, 3.105 for RNN, 3.183 for GRU, and 3.305 for LSTM. Those models have about 12–14k parameters and used 250 prose-only optimizer updates. M13 uses a 77,568-parameter relational byte-GRU and alternates 250 QA updates with 250 prose updates. Its Shakespeare values are useful paired side metrics within M13, but they are not a parameter- or total-compute-matched comparison against the M09 model-family baseline; this M13 experiment does not claim to beat those language models. The actual M13 primary comparison is memory-conditioned synthetic answer generation among direct, last-write, BRN, and EDRN routes.
