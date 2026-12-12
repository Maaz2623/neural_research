# NATURAL-TEXT-LEARNED-BACKOFF-FUSION-FRANKENSTEIN-V21

- Date/time: 20261212_230935; seeds [27201, 27203, 27211, 27217, 27221]; Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0; CPU-only, 2 threads.
- **Question:** Can a learned fusion gate use the compact index fallback statistics to improve on fixed-weight variable-order retrieval?
- **Data:** `datasets/generated/frankenstein_byte/frankenstein.txt` UTF-8 bytes, chronological 90%/10% train/validation. Index uses training split only. At training positions, the current target occurrence is subtracted; validation prefixes use only causal history and training-index entries.
- **Models:** same GRU backbone (hidden 24) and optimizer/update schedule (120 steps, batch 16, context 96, lr 0.001). Routes: gru_no_retrieval, gru_backoff_retrieval_mix_093, gru_learned_backoff_quality_gate.
- **Index:** order-4 byte context; 385,997 training observations, 25,658 exact-order contexts and 8,450 additional shorter-order contexts; measured process RSS increased 6.36 MB during index build; build 1.92s. RSS delta includes allocator effects.

## Results (mean ± sample SD, 5 seeds)

| Route | Validation NLL nats/byte | Perplexity | Byte accuracy | Retrieval coverage | Backoff usage | Memory top-1 accuracy | Mean gate on hits | Parameters | Train s | Validation bytes/s | Index RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gru_no_retrieval | 3.1589 ± 0.0141 | 23.55 ± 0.33 | 16.67% | 0.0% | 0.00% | 0.0% | 0.000 | 16192 | 4.28 | 21725.3 | 0.00 |
| gru_backoff_retrieval_mix_093 | 1.5041 ± 0.0007 | 4.50 ± 0.00 | 56.67% | 100.0% | 2.05% | 56.6% | 0.930 | 16192 | 7.78 | 14394.9 | 6.36 |
| gru_learned_backoff_quality_gate | 1.5050 ± 0.0027 | 4.50 ± 0.01 | 56.65% | 100.0% | 2.05% | 56.6% | 0.926 | 16673 | 7.94 | 14219.8 | 6.36 |

![Validation NLL comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/NATURAL-TEXT-LEARNED-BACKOFF-FUSION-FRANKENSTEIN-V21_20261212_230935.svg)

## Paired NLL effects

- gru_learned_backoff_quality_gate_minus_gru_backoff_retrieval_mix_093_nll: +0.00084 ± 0.00219 nats/byte; per-seed [0.00224, 0.00302, -0.00264, 0.00032, 0.00127]
- gru_learned_backoff_quality_gate_minus_gru_no_retrieval_nll: -1.65395 ± 0.01398 nats/byte; per-seed [-1.63687, -1.6728, -1.66275, -1.64942, -1.6479]

Primary paired NLL contrast `gru_learned_backoff_quality_gate_minus_gru_backoff_retrieval_mix_093_nll`: +0.00084 ± 0.00219; lower is better. Predeclared criterion met: **False**. This is a small-scale language-model screen; no claim of general language ability is made.

## Interpretation and limitations

The learned gate consumes `h_t` and retrieval statistics; it does not see the validation target. Training lookups exclude the current target observation to prevent a trivial copy. Validation uses a training-only index, so it cannot retrieve later validation bytes. Report retrieval coverage, memory top-1 accuracy, and learned gate strength on matches. Index RSS delta and inference lookup costs are reported separately from neural parameter count. The exact 4-byte context is brittle under spelling/context changes and the corpus is small. Compare all measured routes and account for external index construction, RAM, and lookup time before considering the result an efficiency improvement.

## Reproduction

Config `experiment_configs\natural_text_learned_backoff_fusion_frankenstein_v21.json`; runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; raw `results/raw/NATURAL-TEXT-LEARNED-BACKOFF-FUSION-FRANKENSTEIN-V21_20261212_230935.json`.
