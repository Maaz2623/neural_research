# NATURAL-TEXT-GATED-RETRIEVAL-LM-V02-ADAPTIVE-VS-FIXED-GATE

- Date/time: 20261210_125119; seeds [1701, 1707, 1713, 1719, 1721]; Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6; CPU-only, 2 threads.
- **Question:** Can a learned gate use training-only causal byte-context retrieval to improve a small recurrent language model while suppressing poor matches?
- **Data:** Tiny Shakespeare UTF-8 bytes, chronological 90%/10% train/validation. Index uses training split only. At training positions, the current target occurrence is subtracted; validation prefixes use only causal history and training-index entries.
- **Models:** same GRU backbone (hidden 24) and optimizer/update schedule (120 steps, batch 16, context 96, lr 0.001). Routes: gru_no_retrieval, gru_fixed_retrieval_mix_020, gru_fixed_retrieval_mix_093, gru_learned_quality_gate.
- **Index:** order-4 byte context; 1,003,850 training observations, 48,539 unique contexts; measured process RSS increased 20.39 MB during index build; build 0.68s. RSS delta includes allocator effects.

## Results (mean ± sample SD, 5 seeds)

| Route | Validation NLL nats/byte | Perplexity | Byte accuracy | Retrieval coverage | Memory top-1 accuracy | Mean gate on hits | Parameters | Train s | Validation bytes/s | Index RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gru_no_retrieval | 3.3570 ± 0.0254 | 28.71 ± 0.72 | 15.40% | 0.0% | 0.0% | 0.000 | 16192 | 6.04 | 20868.5 | 0.00 |
| gru_fixed_retrieval_mix_020 | 2.3486 ± 0.0200 | 10.47 ± 0.21 | 47.80% | 97.9% | 57.2% | 0.200 | 16192 | 36.00 | 4991.9 | 20.39 |
| gru_fixed_retrieval_mix_093 | 1.5307 ± 0.0006 | 4.62 ± 0.00 | 56.11% | 97.9% | 57.2% | 0.930 | 16192 | 37.42 | 4886.6 | 20.39 |
| gru_learned_quality_gate | 1.5337 ± 0.0021 | 4.64 ± 0.01 | 56.07% | 97.9% | 57.2% | 0.928 | 16673 | 34.73 | 4996.4 | 20.39 |

![Validation NLL comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/NATURAL-TEXT-GATED-RETRIEVAL-LM-V02-ADAPTIVE-VS-FIXED-GATE_20261210_125119.svg)

## Paired NLL effects

- gru_learned_quality_gate_minus_gru_fixed_retrieval_mix_093_nll: +0.00306 ± 0.00236 nats/byte; per-seed [0.00473, 0.00621, 0.00055, 0.00241, 0.0014]
- gru_learned_quality_gate_minus_gru_fixed_retrieval_mix_020_nll: -0.81492 ± 0.01816 nats/byte; per-seed [-0.82403, -0.83624, -0.80215, -0.79089, -0.8213]
- gru_fixed_retrieval_mix_093_minus_gru_fixed_retrieval_mix_020_nll: -0.81798 ± 0.01987 nats/byte; per-seed [-0.82876, -0.84245, -0.8027, -0.7933, -0.8227]
- gru_learned_quality_gate_minus_gru_no_retrieval_nll: -1.82325 ± 0.02492 nats/byte; per-seed [-1.83455, -1.82237, -1.82258, -1.7844, -1.85234]

Primary paired NLL contrast `gru_learned_quality_gate_minus_gru_fixed_retrieval_mix_093_nll`: +0.00306 ± 0.00236; lower is better. Predeclared criterion met: **False**. This is a small-scale language-model screen; no claim of general language ability is made.

## Interpretation and limitations

The learned gate consumes `h_t` and retrieval statistics; it does not see the validation target. Training lookups exclude the current target observation to prevent a trivial copy. Validation uses a training-only index, so it cannot retrieve later validation bytes. Report retrieval coverage, memory top-1 accuracy, and learned gate strength on matches. Index RSS delta and inference lookup costs are reported separately from neural parameter count. The exact 4-byte context is brittle under spelling/context changes and the corpus is small. Compare all three measured routes; keep or reject the gate based on held-out NLL and compute, then independently reproduce promising results on fresh seeds or another corpus.

## Reproduction

Config `experiment_configs/natural_text_gated_retrieval_lm_v01.json`; runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; raw `results/raw/NATURAL-TEXT-GATED-RETRIEVAL-LM-V02-ADAPTIVE-VS-FIXED-GATE_20261210_125119.json`.
