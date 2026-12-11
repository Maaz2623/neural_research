# NATURAL-TEXT-RETRIEVAL-LM-SHAKESPEARE-PACKED-BACKOFF-V01

- Date/time: 20261211_115659; seeds [2401, 2407, 2411, 2417, 2423]; Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6; CPU-only, 2 threads.
- **Question:** Does packed variable-order fallback improve natural-text byte prediction on a third corpus with fresh seeds?
- **Data:** `datasets/generated/tiny_shakespeare_byte/tiny_shakespeare.txt` UTF-8 bytes, chronological 90%/10% train/validation. Index uses training split only. At training positions, the current target occurrence is subtracted; validation prefixes use only causal history and training-index entries.
- **Models:** same GRU backbone (hidden 24) and optimizer/update schedule (120 steps, batch 16, context 96, lr 0.001). Routes: gru_no_retrieval, gru_fixed_retrieval_mix_093, gru_backoff_retrieval_mix_093.
- **Index:** order-4 byte context; 1,003,850 training observations, 48,539 unique contexts; measured process RSS increased 24.07 MB during index build; build 5.47s. RSS delta includes allocator effects.

## Results (mean ± sample SD, 5 seeds)

| Route | Validation NLL nats/byte | Perplexity | Byte accuracy | Retrieval coverage | Backoff usage | Memory top-1 accuracy | Mean gate on hits | Parameters | Train s | Validation bytes/s | Index RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gru_no_retrieval | 3.3900 ± 0.0220 | 29.67 ± 0.65 | 15.02% | 0.0% | 0.0% | 0.0% | 0.000 | 16192 | 6.63 | 19284.6 | 0.00 |
| gru_fixed_retrieval_mix_093 | 1.7661 ± 0.0020 | 5.85 ± 0.01 | 51.46% | 95.8% | 0.0% | 53.5% | 0.930 | 16192 | 10.15 | 14004.5 | 24.07 |
| gru_backoff_retrieval_mix_093 | 1.7341 ± 0.0015 | 5.66 ± 0.01 | 52.54% | 100.0% | 4.20% | 52.5% | 0.930 | 16192 | 11.85 | 12607.2 | 24.07 |

![Validation NLL comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/NATURAL-TEXT-RETRIEVAL-LM-SHAKESPEARE-PACKED-BACKOFF-V01_20261211_115659.svg)

## Paired NLL effects

- gru_fixed_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.62387 ± 0.02283 nats/byte; per-seed [-1.63058, -1.59654, -1.65541, -1.62936, -1.60749]
- gru_backoff_retrieval_mix_093_minus_gru_fixed_retrieval_mix_093_nll: -0.03201 ± 0.00059 nats/byte; per-seed [-0.03174, -0.03253, -0.03134, -0.03273, -0.03172]
- gru_backoff_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.65589 ± 0.02253 nats/byte; per-seed [-1.66232, -1.62907, -1.68675, -1.66209, -1.63921]

Primary paired NLL contrast `gru_backoff_retrieval_mix_093_minus_gru_fixed_retrieval_mix_093_nll`: -0.03201 ± 0.00059; lower is better. Predeclared criterion met: **True**. This is a small-scale language-model screen; no claim of general language ability is made.

## Interpretation and limitations

The fallback route consults 1–3 byte contexts only when no order-4 count remains; during training, this includes contexts whose current target occurrence was subtracted. On validation, 4.20% of targets used fallback. The shorter-context tables increase index memory and the backoff route was slower than exact-order retrieval in this run. Training lookups exclude the current target occurrence and validation uses a training-only index. The corpus is small; report the quality-cost tradeoff and reproduce on more corpora before adopting this route broadly.

## Reproduction

Config `experiment_configs\natural_text_retrieval_lm_shakespeare_packed_backoff_v01.json`; runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; raw `results/raw/NATURAL-TEXT-RETRIEVAL-LM-SHAKESPEARE-PACKED-BACKOFF-V01_20261211_115659.json`.
