# NATURAL-TEXT-CROSS-CORPUS-RELIABILITY-GATE-FRANKENSTEIN-V23

- Date/time: 20261212_235122; seeds [27301, 27307, 27311, 27317, 27329]; Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0; CPU-only, 2 threads.
- **Question:** Does an out-of-time Shakespeare-calibrated memory reliability predictor improve retrieval fusion on Frankenstein?
- **Data:** `datasets/generated/frankenstein_byte/frankenstein.txt` UTF-8 bytes, chronological 90%/10% train/validation. Index uses training split only. At training positions, the current target occurrence is subtracted; validation prefixes use only causal history and training-index entries.
- **Models:** same GRU backbone (hidden 24) and optimizer/update schedule (120 steps, batch 16, context 96, lr 0.001). Routes: gru_no_retrieval, gru_backoff_retrieval_mix_093, gru_transferred_reliability_gate.
- **Index:** order-4 byte context; 385,997 training observations, 25,658 exact-order contexts and 8,450 additional shorter-order contexts; measured process RSS increased 6.18 MB during index build; build 1.45s. RSS delta includes allocator effects.

## Results (mean ± sample SD, 5 seeds)

| Route | Validation NLL nats/byte | Perplexity | Byte accuracy | Retrieval coverage | Backoff usage | Memory top-1 accuracy | Mean gate on hits | Parameters | Train s | Validation bytes/s | Index RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gru_no_retrieval | 3.1475 ± 0.0145 | 23.28 ± 0.34 | 16.26% | 0.0% | 0.00% | 0.0% | 0.000 | 16192 | 4.69 | 20266.1 | 0.00 |
| gru_backoff_retrieval_mix_093 | 1.5034 ± 0.0008 | 4.50 ± 0.00 | 56.65% | 100.0% | 2.05% | 56.6% | 0.930 | 16192 | 7.91 | 13842.5 | 6.18 |
| gru_transferred_reliability_gate | 1.7074 ± 0.0041 | 5.51 ± 0.02 | 55.77% | 100.0% | 2.05% | 56.6% | 0.544 | 16192 | 8.20 | 13967.1 | 6.18 |

![Validation NLL comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/NATURAL-TEXT-CROSS-CORPUS-RELIABILITY-GATE-FRANKENSTEIN-V23_20261212_235122.svg)

## Paired NLL effects

- gru_transferred_reliability_gate_minus_gru_backoff_retrieval_mix_093_nll: +0.20399 ± 0.00441 nats/byte; per-seed [0.20703, 0.19748, 0.20702, 0.20713, 0.20131]
- gru_transferred_reliability_gate_minus_gru_no_retrieval_nll: -1.44003 ± 0.01289 nats/byte; per-seed [-1.43409, -1.43588, -1.46148, -1.42773, -1.44097]

Primary paired NLL contrast `gru_transferred_reliability_gate_minus_gru_backoff_retrieval_mix_093_nll`: +0.20399 ± 0.00441; lower is better. Predeclared criterion met: **False**. This is a small-scale language-model screen; no claim of general language ability is made.

## Interpretation and limitations

The learned gate consumes `h_t` and retrieval statistics; it does not see the validation target. Training lookups exclude the current target observation to prevent a trivial copy. Validation uses a training-only index, so it cannot retrieve later validation bytes. Report retrieval coverage, memory top-1 accuracy, and learned gate strength on matches. Index RSS delta and inference lookup costs are reported separately from neural parameter count. The exact 4-byte context is brittle under spelling/context changes and the corpus is small. Compare all measured routes and account for external index construction, RAM, and lookup time before considering the result an efficiency improvement.

## Reproduction

Config `experiment_configs\natural_text_cross_corpus_reliability_gate_frankenstein_v23.json`; runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; raw `results/raw/NATURAL-TEXT-CROSS-CORPUS-RELIABILITY-GATE-FRANKENSTEIN-V23_20261212_235122.json`.
