# NATURAL-TEXT-COMPACT-LEARNED-FUSION-FRANKENSTEIN-V20

- Date/time: 20261212_230523; seeds [27101, 27107, 27113, 27119, 27127]; Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0; CPU-only, 2 threads.
- **Question:** Can a trainable retrieval gate adapt to unreliable byte-context memories on Frankenstein when the compact open-address index is used?
- **Data:** `datasets/generated/frankenstein_byte/frankenstein.txt` UTF-8 bytes, chronological 90%/10% train/validation. Index uses training split only. At training positions, the current target occurrence is subtracted; validation prefixes use only causal history and training-index entries.
- **Models:** same GRU backbone (hidden 24) and optimizer/update schedule (120 steps, batch 16, context 96, lr 0.001). Routes: gru_no_retrieval, gru_fixed_retrieval_mix_093, gru_backoff_retrieval_mix_093, gru_learned_quality_gate.
- **Index:** order-4 byte context; 385,997 training observations, 25,658 exact-order contexts and 8,450 additional shorter-order contexts; measured process RSS increased 7.18 MB during index build; build 2.28s. RSS delta includes allocator effects.

## Results (mean ± sample SD, 5 seeds)

| Route | Validation NLL nats/byte | Perplexity | Byte accuracy | Retrieval coverage | Backoff usage | Memory top-1 accuracy | Mean gate on hits | Parameters | Train s | Validation bytes/s | Index RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gru_no_retrieval | 3.1761 ± 0.0142 | 23.96 ± 0.34 | 16.51% | 0.0% | 0.00% | 0.0% | 0.000 | 16192 | 4.96 | 19329.1 | 0.00 |
| gru_fixed_retrieval_mix_093 | 1.5354 ± 0.0002 | 4.64 ± 0.00 | 55.84% | 98.0% | 0.00% | 56.8% | 0.930 | 16192 | 8.33 | 12828.9 | 7.18 |
| gru_backoff_retrieval_mix_093 | 1.5040 ± 0.0004 | 4.50 ± 0.00 | 56.66% | 100.0% | 2.05% | 56.6% | 0.930 | 16192 | 8.23 | 13004.9 | 7.18 |
| gru_learned_quality_gate | 1.5366 ± 0.0025 | 4.65 ± 0.01 | 55.81% | 98.0% | 0.00% | 56.8% | 0.921 | 16673 | 9.15 | 12209.2 | 7.18 |

![Validation NLL comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/NATURAL-TEXT-COMPACT-LEARNED-FUSION-FRANKENSTEIN-V20_20261212_230523.svg)

## Paired NLL effects

- gru_learned_quality_gate_minus_gru_fixed_retrieval_mix_093_nll: +0.00116 ± 0.00260 nats/byte; per-seed [-0.00283, 0.00292, 0.00357, 0.00211, 6e-05]
- gru_learned_quality_gate_minus_gru_backoff_retrieval_mix_093_nll: +0.03260 ± 0.00276 nats/byte; per-seed [0.02834, 0.03433, 0.03529, 0.03355, 0.03148]
- gru_backoff_retrieval_mix_093_minus_gru_fixed_retrieval_mix_093_nll: -0.03143 ± 0.00019 nats/byte; per-seed [-0.03117, -0.03141, -0.03172, -0.03145, -0.03143]
- gru_learned_quality_gate_minus_gru_no_retrieval_nll: -1.63955 ± 0.01212 nats/byte; per-seed [-1.61957, -1.65124, -1.64198, -1.63867, -1.64631]

Primary paired NLL contrast `gru_learned_quality_gate_minus_gru_backoff_retrieval_mix_093_nll`: +0.03260 ± 0.00276; lower is better. Predeclared criterion met: **False**. This is a small-scale language-model screen; no claim of general language ability is made.

## Interpretation and limitations

The learned gate consumes `h_t` and retrieval statistics; it does not see the validation target. Training lookups exclude the current target observation to prevent a trivial copy. Validation uses a training-only index, so it cannot retrieve later validation bytes. Report retrieval coverage, memory top-1 accuracy, and learned gate strength on matches. Index RSS delta and inference lookup costs are reported separately from neural parameter count. The exact 4-byte context is brittle under spelling/context changes and the corpus is small. Compare all measured routes and account for external index construction, RAM, and lookup time before considering the result an efficiency improvement.

## Reproduction

Config `experiment_configs\natural_text_compact_learned_fusion_frankenstein_v20.json`; runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; raw `results/raw/NATURAL-TEXT-COMPACT-LEARNED-FUSION-FRANKENSTEIN-V20_20261212_230523.json`.
