# NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-BACKOFF-ORDER3-FRESH-V01

- Date/time: 20261211_121353; seeds [2601, 2603, 2607, 2611, 2617]; Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6; CPU-only, 2 threads.
- **Question:** Does order-3-only fallback retain the full-backoff NLL benefit with smaller index and lower build cost?
- **Data:** `datasets/generated/frankenstein_byte/frankenstein.txt` UTF-8 bytes, chronological 90%/10% train/validation. Index uses training split only. At training positions, the current target occurrence is subtracted; validation prefixes use only causal history and training-index entries.
- **Models:** same GRU backbone (hidden 24) and optimizer/update schedule (120 steps, batch 16, context 96, lr 0.001). Routes: gru_no_retrieval, gru_fixed_retrieval_mix_093, gru_backoff_retrieval_mix_093.
- **Index:** order-4 byte context; 385,997 training observations, 25,658 exact-order contexts and 7,173 additional shorter-order contexts; measured process RSS increased 12.48 MB during index build; build 1.06s. RSS delta includes allocator effects.

## Results (mean ± sample SD, 5 seeds)

| Route | Validation NLL nats/byte | Perplexity | Byte accuracy | Retrieval coverage | Backoff usage | Memory top-1 accuracy | Mean gate on hits | Parameters | Train s | Validation bytes/s | Index RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gru_no_retrieval | 3.1488 ± 0.0227 | 23.31 ± 0.53 | 16.29% | 0.0% | 0.00% | 0.0% | 0.000 | 16192 | 6.40 | 19089.6 | 0.00 |
| gru_fixed_retrieval_mix_093 | 1.5353 ± 0.0006 | 4.64 ± 0.00 | 55.92% | 98.0% | 0.00% | 56.8% | 0.930 | 16192 | 8.80 | 14893.5 | 12.48 |
| gru_backoff_retrieval_mix_093 | 1.5089 ± 0.0003 | 4.52 ± 0.00 | 56.59% | 99.7% | 1.75% | 56.6% | 0.930 | 16192 | 9.45 | 15217.5 | 12.48 |

![Validation NLL comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-BACKOFF-ORDER3-FRESH-V01_20261211_121353.svg)

## Paired NLL effects

- gru_fixed_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.61352 ± 0.02252 nats/byte; per-seed [-1.6433, -1.61799, -1.61322, -1.58002, -1.61305]
- gru_backoff_retrieval_mix_093_minus_gru_fixed_retrieval_mix_093_nll: -0.02631 ± 0.00048 nats/byte; per-seed [-0.02649, -0.02637, -0.02609, -0.02565, -0.02695]
- gru_backoff_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.63983 ± 0.02283 nats/byte; per-seed [-1.66979, -1.64436, -1.63932, -1.60568, -1.64]

Primary paired NLL contrast `gru_backoff_retrieval_mix_093_minus_gru_fixed_retrieval_mix_093_nll`: -0.02631 ± 0.00048; lower is better. Predeclared criterion met: **True**. This is a small-scale language-model screen; no claim of general language ability is made.

## Interpretation and limitations

The learned gate consumes `h_t` and retrieval statistics; it does not see the validation target. Training lookups exclude the current target observation to prevent a trivial copy. Validation uses a training-only index, so it cannot retrieve later validation bytes. Report retrieval coverage, memory top-1 accuracy, and learned gate strength on matches. Index RSS delta and inference lookup costs are reported separately from neural parameter count. The exact 4-byte context is brittle under spelling/context changes and the corpus is small. Compare all measured routes and account for external index construction, RAM, and lookup time before considering the result an efficiency improvement.

## Reproduction

Config `experiment_configs\natural_text_retrieval_lm_frankenstein_backoff_order3_fresh_v01.json`; runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; raw `results/raw/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-BACKOFF-ORDER3-FRESH-V01_20261211_121353.json`.
