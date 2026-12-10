# M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01

- Date/time: 20261208_210708; seeds: [70001, 70007, 70013, 70019, 70029]; CPU-only PyTorch 2.15.0+cpu; hardware/platform are recorded in raw JSON.
- Research question: can BRN support language-facing answer generation if the decoder learns a clean relational-value-to-byte mapping before it is tested against actual BRN retrieval?
- Architecture change: BRN remains the external memory. Decoder consumes one learned 48-way relation-value embedding throughout recurrent byte decoding; no answer spelling is supplied.
- Training conditions: direct/no memory; last-write; standard BRN-global training on actual retrieved IDs; BRN confidence routing; EDRN stability-confidence; a BRN decoder trained with clean target value IDs; and a 50/50 mixture of clean and actual BRN retrieved IDs.
- Evaluation firewall: BRN decoders are tested on held-out queries using actual BRN-retrieved categorical IDs; clean/mixed warmstarts use BRN-global retrieval, while the confidence baseline retains its confidence-conditioned BRN route. Clean IDs are a training-only supervised ablation; no clean IDs, answer characters/bytes, or candidate lists reach evaluation.
- Shared task: Domain D fact statements and ledger-style queries, parser-predicted memory events, same Tiny Shakespeare prose batches and training budget across routes. Seeds are paired.

## Results (mean Â± sample SD, 5 seeds)

| Training/evaluation route | Exact free generation | Character similarity | BRN retrieval | Shakespeare PPL | Decoder train s/seed | Generation queries/s | Peak RSS MB | Decoder params | State B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| direct | 0.09 Â± 0.21% | 0.243 | â€” | 12.39 Â± 0.17 | 32.5 | 245.9 | 355.9 | 77,568 | 0 |
| last_write | 14.77 Â± 3.52% | 0.488 | 59.1% | 11.55 Â± 0.20 | 34.5 | 239.3 | 356.6 | 77,568 | 17,838 |
| brn_global_retrieved | 19.21 Â± 4.44% | 0.528 | 62.3% | 11.47 Â± 0.21 | 33.0 | 250.1 | 356.1 | 77,568 | 2,370 |
| brn_confidence | 15.21 Â± 4.68% | 0.513 | 62.3% | 11.61 Â± 0.18 | 32.9 | 251.0 | 356.0 | 77,568 | 2,370 |
| edrn_stability_confidence | 7.01 Â± 3.20% | 0.433 | 52.4% | 11.63 Â± 0.19 | 33.0 | 238.6 | 356.1 | 77,568 | 1,426 |
| brn_clean_value_warmstart | 53.47 Â± 5.13% | 0.697 | 62.3% | 11.24 Â± 0.17 | 35.7 | 233.1 | 356.1 | 77,568 | 2,370 |
| brn_half_clean_half_retrieved | 39.05 Â± 6.59% | 0.643 | 62.3% | 11.43 Â± 0.20 | 35.3 | 230.2 | 356.2 | 77,568 | 2,370 |

![BRN-centered generation comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01_20261208_210708.svg)

## Paired differences

- brn_clean_minus_retrieved: +34.26 Â± 7.07 pp; per-seed [37.15, 29.17, 24.88, 37.73, 42.36]
- brn_mixed_minus_retrieved: +19.84 Â± 4.18 pp; per-seed [18.17, 23.26, 13.89, 24.31, 19.56]
- brn_retrieved_minus_direct: +19.12 Â± 4.41 pp; per-seed [15.86, 26.5, 19.91, 16.55, 16.78]
- brn_retrieved_minus_edrn: +12.20 Â± 2.81 pp; per-seed [9.61, 16.44, 9.72, 12.15, 13.08]

## Interpretation

The primary contrast is BRN clean-value warmstart and mixed training versus BRN-global trained on retrieved IDs; every variant is evaluated with actual BRN retrieval. This isolates a decoder-training limitation from a memory lookup limitation while placing BRN at the center of the language-facing system. Clean-value training is supervised synthetic-task assistance and is not assumed deployable in an unsupervised LM. Report retrieval, generation, prose perplexity, compute, and state separately. A successful screening result requires fresh-seed replication before any superiority claim.

The decoder has 77,568 parameters and the shared parser has 40,195, for 117,763 learned parameters total. Peak RSS includes the Python process and loaded ML stack; the near-identical ~356 MB readings are not a precise per-model memory allocation. The clean warmstart screening gate passed: +34.26 pp, positive on 5/5 seeds, with improved rather than degraded prose PPL. Independent reproduction is still required.

## Reproduction

- Config: `experiment_configs\m13_brn_supervised_relational_byte_generation_v01.json`
- Runner: `scripts/run_m13_brn_supervised_relational_byte_generation_v01.py`
- Raw per-seed: `results/raw/M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01_20261208_210708.json`
- Plot: `results/plots/M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01_20261208_210708.svg`


## Relation to conventional byte-LM baselines

M09 previously measured pure prose byte-model validation cross-entropy of 3.028 nats/byte for Transformer, 3.105 for RNN, 3.183 for GRU, and 3.305 for LSTM. Those models have about 12–14k parameters and used 250 prose-only optimizer updates. M13 uses a 77,568-parameter relational byte-GRU and alternates 250 QA updates with 250 prose updates. Its Shakespeare values are useful paired side metrics within M13, but they are not a parameter- or total-compute-matched comparison against the M09 model-family baseline; this M13 experiment does not claim to beat those language models. The actual M13 primary comparison is memory-conditioned synthetic answer generation among direct, last-write, BRN, and EDRN routes.
