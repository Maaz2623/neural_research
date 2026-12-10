# NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-TRANSFER-V01

- Date/time: 20261210_132508; seeds [1901, 1907, 1913, 1919, 1921]; Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6; CPU-only, 2 threads.
- **Question:** Does causal order-4 byte retrieval and learned interpolation transfer to a third prose corpus when scoring the near-full held-out tail?
- **Data:** `datasets/generated/frankenstein_byte/frankenstein.txt` UTF-8 bytes, chronological 90%/10% train/validation. Index uses training split only. At training positions, the current target occurrence is subtracted; validation prefixes use only causal history and training-index entries.
- **Models:** same GRU backbone (hidden 24) and optimizer/update schedule (120 steps, batch 16, context 96, lr 0.001). Routes: gru_no_retrieval, gru_fixed_retrieval_mix_020, gru_fixed_retrieval_mix_093, gru_learned_quality_gate.
- **Index:** order-4 byte context; 385,997 training observations, 25,658 unique contexts; measured process RSS increased 11.32 MB during index build; build 0.42s. RSS delta includes allocator effects.

## Results (mean ± sample SD, 5 seeds)

| Route | Validation NLL nats/byte | Perplexity | Byte accuracy | Retrieval coverage | Memory top-1 accuracy | Mean gate on hits | Parameters | Train s | Validation bytes/s | Index RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gru_no_retrieval | 3.1535 ± 0.0255 | 23.42 ± 0.59 | 16.65% | 0.0% | 0.0% | 0.000 | 16192 | 6.74 | 19211.0 | 0.00 |
| gru_fixed_retrieval_mix_020 | 2.2762 ± 0.0116 | 9.74 ± 0.11 | 47.60% | 97.9% | 56.8% | 0.200 | 16192 | 36.36 | 3942.3 | 11.32 |
| gru_fixed_retrieval_mix_093 | 1.5358 ± 0.0008 | 4.65 ± 0.00 | 55.93% | 97.9% | 56.8% | 0.930 | 16192 | 41.26 | 4514.2 | 11.32 |
| gru_learned_quality_gate | 1.5390 ± 0.0023 | 4.66 ± 0.01 | 55.91% | 97.9% | 56.8% | 0.924 | 16673 | 50.97 | 3608.3 | 11.32 |

![Validation NLL comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-TRANSFER-V01_20261210_132508.svg)

## Paired NLL effects

- gru_fixed_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.61768 ± 0.02601 nats/byte; per-seed [-1.63696, -1.63687, -1.62074, -1.57352, -1.62032]
- gru_learned_quality_gate_minus_gru_fixed_retrieval_mix_093_nll: +0.00321 ± 0.00247 nats/byte; per-seed [0.00703, 0.00224, 0.00239, 0.00046, 0.00393]
- gru_learned_quality_gate_minus_gru_no_retrieval_nll: -1.61447 ± 0.02438 nats/byte; per-seed [-1.62992, -1.63463, -1.61834, -1.57306, -1.61639]
- gru_fixed_retrieval_mix_093_minus_gru_fixed_retrieval_mix_020_nll: -0.74033 ± 0.01137 nats/byte; per-seed [-0.7471, -0.75314, -0.72338, -0.74188, -0.73614]

Primary paired NLL contrast `gru_fixed_retrieval_mix_093_minus_gru_no_retrieval_nll`: -1.61768 ± 0.02601; lower is better. Predeclared criterion met: **True**. This is a small-scale language-model screen; no claim of general language ability is made.

## Interpretation and limitations

The evaluator scored 42,370 of 42,890 validation bytes per seed (98.8%). It advances windows by 96 bytes while each window emits 95 targets, leaving boundary bytes and a short final remainder unscored; this is near-full, not exhaustive, coverage.

The learned gate consumes `h_t` and retrieval statistics; it does not see the validation target. Training lookups exclude the current target observation to prevent a trivial copy. Validation uses a training-only index, so it cannot retrieve later validation bytes. Report retrieval coverage, memory top-1 accuracy, and learned gate strength on matches. Index RSS delta and inference lookup costs are reported separately from neural parameter count. The exact 4-byte context is brittle under spelling/context changes and the corpus is small. Compare all measured routes and account for external index construction, RAM, and lookup time before considering the result an efficiency improvement.

## Reproduction

Config `experiment_configs\natural_text_retrieval_lm_frankenstein_transfer_v01.json`; runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; raw `results/raw/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-TRANSFER-V01_20261210_132508.json`.
