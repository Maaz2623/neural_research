# NATURAL-TEXT-COMPACT-NGRAM-LM-FRANKENSTEIN-V19

- Date/time: 20261212_220509; seeds [2201, 2203, 2207, 2213, 2221]; Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0; CPU-only, 2 threads.
- **Question:** Does the compact open-address byte-context index preserve the retrieval and backoff results on a second natural-text corpus?
- **Data:** `datasets/generated/frankenstein_byte/frankenstein.txt` UTF-8 bytes, chronological 90%/10% train/validation. Index uses training split only. At training positions, the current target occurrence is subtracted; validation prefixes use only causal history and training-index entries.
- **Models:** same GRU backbone (hidden 24) and optimizer/update schedule (120 steps, batch 16, context 96, lr 0.001). Routes: gru_no_retrieval, gru_fixed_retrieval_mix_093, gru_backoff_retrieval_mix_093.
- **Index:** order-4 byte context; 385,997 training observations, 25,658 exact-order contexts and 8,450 additional shorter-order contexts; measured process RSS increased 7.39 MB during index build; build 2.24s. RSS delta includes allocator effects.

## Results (mean ± sample SD, 5 seeds)

| Route | Validation NLL nats/byte | Perplexity | Byte accuracy | Retrieval coverage | Backoff usage | Memory top-1 accuracy | Mean gate on hits | Parameters | Train s | Validation bytes/s | Index RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gru_no_retrieval | 3.1528 ± 0.0180 | 23.40 ± 0.42 | 16.70% | 0.0% | 0.00% | 0.0% | 0.000 | 16192 | 5.69 | 18923.2 | 0.00 |
| gru_fixed_retrieval_mix_093 | 1.5350 ± 0.0009 | 4.64 ± 0.00 | 55.93% | 98.0% | 0.00% | 56.8% | 0.930 | 16192 | 13.76 | 12291.5 | 7.39 |
| gru_backoff_retrieval_mix_093 | 1.5038 ± 0.0004 | 4.50 ± 0.00 | 56.67% | 100.0% | 2.05% | 56.6% | 0.930 | 16192 | 9.57 | 13696.6 | 7.39 |

![Validation NLL comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/NATURAL-TEXT-COMPACT-NGRAM-LM-FRANKENSTEIN-V19_20261212_220509.svg)

## Paired NLL effects

- gru_fixed_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.61780 ± 0.01842 nats/byte; per-seed [-1.60708, -1.63763, -1.63605, -1.59569, -1.61255]
- gru_backoff_retrieval_mix_093_minus_gru_fixed_retrieval_mix_093_nll: -0.03121 ± 0.00061 nats/byte; per-seed [-0.03167, -0.03026, -0.03167, -0.03092, -0.03151]
- gru_backoff_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.64901 ± 0.01829 nats/byte; per-seed [-1.63875, -1.66789, -1.66772, -1.62662, -1.64406]

Primary paired NLL contrast `gru_fixed_retrieval_mix_093_minus_gru_no_retrieval_nll`: -1.61780 ± 0.01842; lower is better. Predeclared criterion met: **True**. This is a small-scale language-model screen; no claim of general language ability is made.

## Interpretation and limitations

The learned gate consumes `h_t` and retrieval statistics; it does not see the validation target. Training lookups exclude the current target observation to prevent a trivial copy. Validation uses a training-only index, so it cannot retrieve later validation bytes. Report retrieval coverage, memory top-1 accuracy, and learned gate strength on matches. Index RSS delta and inference lookup costs are reported separately from neural parameter count. The exact 4-byte context is brittle under spelling/context changes and the corpus is small. Compare all measured routes and account for external index construction, RAM, and lookup time before considering the result an efficiency improvement.

## Reproduction

Config `experiment_configs\natural_text_compact_ngram_lm_frankenstein_v19.json`; runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; raw `results/raw/NATURAL-TEXT-COMPACT-NGRAM-LM-FRANKENSTEIN-V19_20261212_220509.json`.
