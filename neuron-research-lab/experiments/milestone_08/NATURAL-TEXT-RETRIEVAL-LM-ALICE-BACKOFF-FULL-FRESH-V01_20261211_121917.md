# NATURAL-TEXT-RETRIEVAL-LM-ALICE-BACKOFF-FULL-FRESH-V01

- Date/time: 20261211_121917; seeds [2701, 2707, 2711, 2713, 2719]; Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6; CPU-only, 2 threads.
- **Question:** Fresh-seed full 4-to-3-to-2-to-1 fallback reference on Alice for an order-3-only ablation.
- **Data:** `datasets/generated/alice_byte/alice.txt` UTF-8 bytes, chronological 90%/10% train/validation. Index uses training split only. At training positions, the current target occurrence is subtracted; validation prefixes use only causal history and training-index entries.
- **Models:** same GRU backbone (hidden 24) and optimizer/update schedule (120 steps, batch 16, context 96, lr 0.001). Routes: gru_no_retrieval, gru_fixed_retrieval_mix_093, gru_backoff_retrieval_mix_093.
- **Index:** order-4 byte context; 139,021 training observations, 17,548 exact-order contexts and 7,322 additional shorter-order contexts; measured process RSS increased 8.57 MB during index build; build 0.62s. RSS delta includes allocator effects.

## Results (mean ± sample SD, 5 seeds)

| Route | Validation NLL nats/byte | Perplexity | Byte accuracy | Retrieval coverage | Backoff usage | Memory top-1 accuracy | Mean gate on hits | Parameters | Train s | Validation bytes/s | Index RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gru_no_retrieval | 3.2511 ± 0.0442 | 25.84 ± 1.14 | 17.74% | 0.0% | 0.00% | 0.0% | 0.000 | 16192 | 5.94 | 20615.2 | 0.00 |
| gru_fixed_retrieval_mix_093 | 1.6459 ± 0.0021 | 5.19 ± 0.01 | 58.14% | 94.1% | 0.00% | 61.1% | 0.930 | 16192 | 8.45 | 16096.8 | 8.57 |
| gru_backoff_retrieval_mix_093 | 1.5768 ± 0.0014 | 4.84 ± 0.01 | 60.10% | 100.0% | 5.85% | 60.2% | 0.930 | 16192 | 8.86 | 15631.3 | 8.57 |

![Validation NLL comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/NATURAL-TEXT-RETRIEVAL-LM-ALICE-BACKOFF-FULL-FRESH-V01_20261211_121917.svg)

## Paired NLL effects

- gru_fixed_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.60521 ± 0.04261 nats/byte; per-seed [-1.54686, -1.60126, -1.62934, -1.58873, -1.65987]
- gru_backoff_retrieval_mix_093_minus_gru_fixed_retrieval_mix_093_nll: -0.06911 ± 0.00122 nats/byte; per-seed [-0.06761, -0.06929, -0.07073, -0.06825, -0.06968]
- gru_backoff_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.67433 ± 0.04362 nats/byte; per-seed [-1.61448, -1.67055, -1.70007, -1.65698, -1.72955]

Primary paired NLL contrast `gru_backoff_retrieval_mix_093_minus_gru_fixed_retrieval_mix_093_nll`: -0.06911 ± 0.00122; lower is better. Predeclared criterion met: **True**. This is a small-scale language-model screen; no claim of general language ability is made.

## Interpretation and limitations

The learned gate consumes `h_t` and retrieval statistics; it does not see the validation target. Training lookups exclude the current target observation to prevent a trivial copy. Validation uses a training-only index, so it cannot retrieve later validation bytes. Report retrieval coverage, memory top-1 accuracy, and learned gate strength on matches. Index RSS delta and inference lookup costs are reported separately from neural parameter count. The exact 4-byte context is brittle under spelling/context changes and the corpus is small. Compare all measured routes and account for external index construction, RAM, and lookup time before considering the result an efficiency improvement.

## Reproduction

Config `experiment_configs\natural_text_retrieval_lm_alice_backoff_full_fresh_v01.json`; runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; raw `results/raw/NATURAL-TEXT-RETRIEVAL-LM-ALICE-BACKOFF-FULL-FRESH-V01_20261211_121917.json`.
