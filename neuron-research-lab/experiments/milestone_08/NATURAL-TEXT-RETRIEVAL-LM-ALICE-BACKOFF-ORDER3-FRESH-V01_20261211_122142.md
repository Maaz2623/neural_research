# NATURAL-TEXT-RETRIEVAL-LM-ALICE-BACKOFF-ORDER3-FRESH-V01

- Date/time: 20261211_122142; seeds [2701, 2707, 2711, 2713, 2719]; Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6; CPU-only, 2 threads.
- **Question:** Does order-3-only fallback retain full backoff's quality on Alice with lower index build and memory cost?
- **Data:** `datasets/generated/alice_byte/alice.txt` UTF-8 bytes, chronological 90%/10% train/validation. Index uses training split only. At training positions, the current target occurrence is subtracted; validation prefixes use only causal history and training-index entries.
- **Models:** same GRU backbone (hidden 24) and optimizer/update schedule (120 steps, batch 16, context 96, lr 0.001). Routes: gru_no_retrieval, gru_fixed_retrieval_mix_093, gru_backoff_retrieval_mix_093.
- **Index:** order-4 byte context; 139,021 training observations, 17,548 exact-order contexts and 6,064 additional shorter-order contexts; measured process RSS increased 8.20 MB during index build; build 0.38s. RSS delta includes allocator effects.

## Results (mean ± sample SD, 5 seeds)

| Route | Validation NLL nats/byte | Perplexity | Byte accuracy | Retrieval coverage | Backoff usage | Memory top-1 accuracy | Mean gate on hits | Parameters | Train s | Validation bytes/s | Index RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gru_no_retrieval | 3.2511 ± 0.0442 | 25.84 ± 1.14 | 17.74% | 0.0% | 0.00% | 0.0% | 0.000 | 16192 | 6.18 | 19717.3 | 0.00 |
| gru_fixed_retrieval_mix_093 | 1.6459 ± 0.0021 | 5.19 ± 0.01 | 58.14% | 94.1% | 0.00% | 61.1% | 0.930 | 16192 | 8.94 | 15879.9 | 8.20 |
| gru_backoff_retrieval_mix_093 | 1.5914 ± 0.0019 | 4.91 ± 0.01 | 59.75% | 98.6% | 4.42% | 60.6% | 0.930 | 16192 | 10.13 | 14444.1 | 8.20 |

![Validation NLL comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/NATURAL-TEXT-RETRIEVAL-LM-ALICE-BACKOFF-ORDER3-FRESH-V01_20261211_122142.svg)

## Paired NLL effects

- gru_fixed_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.60521 ± 0.04261 nats/byte; per-seed [-1.54686, -1.60126, -1.62934, -1.58873, -1.65987]
- gru_backoff_retrieval_mix_093_minus_gru_fixed_retrieval_mix_093_nll: -0.05450 ± 0.00103 nats/byte; per-seed [-0.05355, -0.05538, -0.05581, -0.05367, -0.05407]
- gru_backoff_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.65971 ± 0.04305 nats/byte; per-seed [-1.60041, -1.65665, -1.68515, -1.6424, -1.71395]

Primary paired NLL contrast `gru_backoff_retrieval_mix_093_minus_gru_fixed_retrieval_mix_093_nll`: -0.05450 ± 0.00103; lower is better. Predeclared criterion met: **True**. This is a small-scale language-model screen; no claim of general language ability is made.

## Interpretation and limitations

The learned gate consumes `h_t` and retrieval statistics; it does not see the validation target. Training lookups exclude the current target observation to prevent a trivial copy. Validation uses a training-only index, so it cannot retrieve later validation bytes. Report retrieval coverage, memory top-1 accuracy, and learned gate strength on matches. Index RSS delta and inference lookup costs are reported separately from neural parameter count. The exact 4-byte context is brittle under spelling/context changes and the corpus is small. Compare all measured routes and account for external index construction, RAM, and lookup time before considering the result an efficiency improvement.

## Reproduction

Config `experiment_configs\natural_text_retrieval_lm_alice_backoff_order3_fresh_v01.json`; runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; raw `results/raw/NATURAL-TEXT-RETRIEVAL-LM-ALICE-BACKOFF-ORDER3-FRESH-V01_20261211_122142.json`.
