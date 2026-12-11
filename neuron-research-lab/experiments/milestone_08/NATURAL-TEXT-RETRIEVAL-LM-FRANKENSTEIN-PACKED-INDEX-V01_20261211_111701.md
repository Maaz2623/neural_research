# NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-PACKED-INDEX-V01

- Date/time: 20261211_111701; seeds [1901, 1907, 1913, 1919, 1921]; Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6; CPU-only, 2 threads.
- **Question:** Can integer-packed exact order-4 keys and NumPy feature writes preserve full-holdout retrieval NLL while reducing lookup time and index memory?
- **Data:** `datasets/generated/frankenstein_byte/frankenstein.txt` UTF-8 bytes, chronological 90%/10% train/validation. Index uses training split only. At training positions, the current target occurrence is subtracted; validation prefixes use only causal history and training-index entries.
- **Models:** same GRU backbone (hidden 24) and optimizer/update schedule (120 steps, batch 16, context 96, lr 0.001). Routes: gru_no_retrieval, gru_fixed_retrieval_mix_020, gru_fixed_retrieval_mix_093, gru_learned_quality_gate.
- **Index:** order-4 byte context; 385,997 training observations, 25,658 unique contexts; measured process RSS increased 10.05 MB during index build; build 0.65s. RSS delta includes allocator effects.

## Results (mean ± sample SD, 5 seeds)

| Route | Validation NLL nats/byte | Perplexity | Byte accuracy | Retrieval coverage | Memory top-1 accuracy | Mean gate on hits | Parameters | Train s | Validation bytes/s | Index RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gru_no_retrieval | 3.1536 ± 0.0257 | 23.43 ± 0.60 | 16.66% | 0.0% | 0.0% | 0.000 | 16192 | 5.86 | 21327.5 | 0.00 |
| gru_fixed_retrieval_mix_020 | 2.2760 ± 0.0117 | 9.74 ± 0.11 | 47.64% | 98.0% | 56.8% | 0.200 | 16192 | 8.06 | 16449.9 | 10.05 |
| gru_fixed_retrieval_mix_093 | 1.5351 ± 0.0007 | 4.64 ± 0.00 | 55.93% | 98.0% | 56.8% | 0.930 | 16192 | 7.94 | 16367.0 | 10.05 |
| gru_learned_quality_gate | 1.5384 ± 0.0023 | 4.66 ± 0.01 | 55.90% | 98.0% | 56.8% | 0.924 | 16673 | 8.63 | 16378.5 | 10.05 |

![Validation NLL comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-PACKED-INDEX-V01_20261211_111701.svg)

## Paired NLL effects

- gru_fixed_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.61851 ± 0.02621 nats/byte; per-seed [-1.63766, -1.63737, -1.62186, -1.57376, -1.6219]
- gru_learned_quality_gate_minus_gru_fixed_retrieval_mix_093_nll: +0.00323 ± 0.00245 nats/byte; per-seed [0.007, 0.00221, 0.00239, 0.00052, 0.00405]
- gru_fixed_retrieval_mix_093_minus_gru_fixed_retrieval_mix_020_nll: -0.74087 ± 0.01144 nats/byte; per-seed [-0.74769, -0.75377, -0.72379, -0.74232, -0.73677]

Primary paired NLL contrast `gru_fixed_retrieval_mix_093_minus_gru_no_retrieval_nll`: -1.61851 ± 0.02621; lower is better. Predeclared criterion met: **True**. This is a small-scale language-model screen; no claim of general language ability is made.

## Interpretation and limitations

The learned gate consumes `h_t` and retrieval statistics; it does not see the validation target. Training lookups exclude the current target observation to prevent a trivial copy. Validation uses a training-only index, so it cannot retrieve later validation bytes. Report retrieval coverage, memory top-1 accuracy, and learned gate strength on matches. Index RSS delta and inference lookup costs are reported separately from neural parameter count. The exact 4-byte context is brittle under spelling/context changes and the corpus is small. Compare all measured routes and account for external index construction, RAM, and lookup time before considering the result an efficiency improvement.

## Reproduction

Config `experiment_configs\natural_text_retrieval_lm_frankenstein_packed_index_v01.json`; runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; raw `results/raw/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-PACKED-INDEX-V01_20261211_111701.json`.
