# NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-FLAT-BACKOFF-PAIRED-V01

- Date/time: 20261211_123307; seeds [2601, 2603, 2607, 2611, 2617]; Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6; CPU-only, 2 threads.
- **Question:** Matched comparison of the flat sparse full backoff representation against the Counter-backed full backoff reference.
- **Data:** `datasets/generated/frankenstein_byte/frankenstein.txt` UTF-8 bytes, chronological 90%/10% train/validation. Index uses training split only. At training positions, the current target occurrence is subtracted; validation prefixes use only causal history and training-index entries.
- **Models:** same GRU backbone (hidden 24) and optimizer/update schedule (120 steps, batch 16, context 96, lr 0.001). Routes: gru_no_retrieval, gru_fixed_retrieval_mix_093, gru_backoff_retrieval_mix_093.
- **Index:** order-4 byte context; 385,997 training observations, 25,658 exact-order contexts and 8,450 additional shorter-order contexts; measured process RSS increased 18.08 MB during index build; build 1.60s. RSS delta includes allocator effects.

## Results (mean ± sample SD, 5 seeds)

| Route | Validation NLL nats/byte | Perplexity | Byte accuracy | Retrieval coverage | Backoff usage | Memory top-1 accuracy | Mean gate on hits | Parameters | Train s | Validation bytes/s | Index RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gru_no_retrieval | 3.1488 ± 0.0227 | 23.31 ± 0.53 | 16.29% | 0.0% | 0.00% | 0.0% | 0.000 | 16192 | 5.72 | 21717.7 | 0.00 |
| gru_fixed_retrieval_mix_093 | 1.5353 ± 0.0006 | 4.64 ± 0.00 | 55.92% | 98.0% | 0.00% | 56.8% | 0.930 | 16192 | 9.28 | 15383.4 | 18.08 |
| gru_backoff_retrieval_mix_093 | 1.5040 ± 0.0006 | 4.50 ± 0.00 | 56.67% | 100.0% | 2.05% | 56.6% | 0.930 | 16192 | 8.54 | 15079.8 | 18.08 |

![Validation NLL comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-FLAT-BACKOFF-PAIRED-V01_20261211_123307.svg)

## Paired NLL effects

- gru_fixed_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.61352 ± 0.02252 nats/byte; per-seed [-1.6433, -1.61799, -1.61322, -1.58002, -1.61305]
- gru_backoff_retrieval_mix_093_minus_gru_fixed_retrieval_mix_093_nll: -0.03128 ± 0.00068 nats/byte; per-seed [-0.03191, -0.0314, -0.03115, -0.03018, -0.03176]
- gru_backoff_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.64480 ± 0.02315 nats/byte; per-seed [-1.67521, -1.64939, -1.64437, -1.6102, -1.6448]

Primary paired NLL contrast `gru_backoff_retrieval_mix_093_minus_gru_fixed_retrieval_mix_093_nll`: -0.03128 ± 0.00068; lower is better. Predeclared criterion met: **True**. This is a small-scale language-model screen; no claim of general language ability is made.

## Interpretation and limitations

The learned gate consumes `h_t` and retrieval statistics; it does not see the validation target. Training lookups exclude the current target observation to prevent a trivial copy. Validation uses a training-only index, so it cannot retrieve later validation bytes. Report retrieval coverage, memory top-1 accuracy, and learned gate strength on matches. Index RSS delta and inference lookup costs are reported separately from neural parameter count. The exact 4-byte context is brittle under spelling/context changes and the corpus is small. Compare all measured routes and account for external index construction, RAM, and lookup time before considering the result an efficiency improvement.

## Reproduction

Config `experiment_configs\flat_frankenstein_v01.json`; runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; raw `results/raw/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-FLAT-BACKOFF-PAIRED-V01_20261211_123307.json`.
