# NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-PACKED-BACKOFF-V01

- Date/time: 20261211_114932; seeds [2201, 2203, 2207, 2213, 2221]; Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6; CPU-only, 2 threads.
- **Question:** Does exact-order fallback to shorter byte contexts improve full-holdout NLL without erasing packed-index efficiency?
- **Data:** `datasets/generated/frankenstein_byte/frankenstein.txt` UTF-8 bytes, chronological 90%/10% train/validation. Index uses training split only. At training positions, the current target occurrence is subtracted; validation prefixes use only causal history and training-index entries.
- **Models:** same GRU backbone (hidden 24) and optimizer/update schedule (120 steps, batch 16, context 96, lr 0.001). Routes: gru_no_retrieval, gru_fixed_retrieval_mix_093, gru_backoff_retrieval_mix_093.
- **Index:** order-4 byte context; 385,997 training observations, 25,658 unique contexts; measured process RSS increased 13.28 MB during index build; build 1.56s. RSS delta includes allocator effects.

## Results (mean ± sample SD, 5 seeds)

| Route | Validation NLL nats/byte | Perplexity | Byte accuracy | Retrieval coverage | Backoff usage | Memory top-1 accuracy | Mean gate on hits | Parameters | Train s | Validation bytes/s | Index RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gru_no_retrieval | 3.1528 ± 0.0180 | 23.40 ± 0.42 | 16.70% | 0.0% | 0.0% | 0.0% | 0.000 | 16192 | 6.46 | 18752.7 | 0.00 |
| gru_fixed_retrieval_mix_093 | 1.5350 ± 0.0009 | 4.64 ± 0.00 | 55.93% | 98.0% | 0.0% | 56.8% | 0.930 | 16192 | 9.59 | 14986.2 | 13.28 |
| gru_backoff_retrieval_mix_093 | 1.5038 ± 0.0004 | 4.50 ± 0.00 | 56.67% | 100.0% | 2.05% | 56.6% | 0.930 | 16192 | 8.67 | 15898.9 | 13.28 |

![Validation NLL comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-PACKED-BACKOFF-V01_20261211_114932.svg)

## Paired NLL effects

- gru_fixed_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.61780 ± 0.01842 nats/byte; per-seed [-1.60708, -1.63763, -1.63605, -1.59569, -1.61255]
- gru_backoff_retrieval_mix_093_minus_gru_fixed_retrieval_mix_093_nll: -0.03121 ± 0.00061 nats/byte; per-seed [-0.03167, -0.03026, -0.03167, -0.03092, -0.03151]
- gru_backoff_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.64901 ± 0.01829 nats/byte; per-seed [-1.63875, -1.66789, -1.66772, -1.62662, -1.64406]

Primary paired NLL contrast `gru_fixed_retrieval_mix_093_minus_gru_no_retrieval_nll`: -1.61780 ± 0.01842; lower is better. Predeclared criterion met: **True**. This is a small-scale language-model screen; no claim of general language ability is made.

## Interpretation and limitations

The fallback route consults shorter (1–3 byte) contexts only when no order-4 count remains; during training, this also includes contexts whose current target occurrence was subtracted. On validation, 2.05% of targets used fallback. The shorter-context tables increase estimated index payload and measured RSS. Training lookups exclude the current target occurrence, and validation uses a training-only index. The corpus is small and the result needs fresh-seed, separate-corpus replication before keeping backoff as a general quality improvement.

## Reproduction

Config `experiment_configs\natural_text_retrieval_lm_frankenstein_packed_backoff_v01.json`; runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; raw `results/raw/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-PACKED-BACKOFF-V01_20261211_114932.json`.
