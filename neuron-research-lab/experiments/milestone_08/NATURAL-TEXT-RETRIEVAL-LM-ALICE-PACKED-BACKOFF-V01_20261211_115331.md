# NATURAL-TEXT-RETRIEVAL-LM-ALICE-PACKED-BACKOFF-V01

- Date/time: 20261211_115331; seeds [2301, 2303, 2309, 2311, 2317]; Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6; CPU-only, 2 threads.
- **Question:** Does shorter-context fallback improve exact-order retrieval on an independent prose corpus while retaining packed-index efficiency?
- **Data:** `datasets/generated/alice_byte/alice.txt` UTF-8 bytes, chronological 90%/10% train/validation. Index uses training split only. At training positions, the current target occurrence is subtracted; validation prefixes use only causal history and training-index entries.
- **Models:** same GRU backbone (hidden 24) and optimizer/update schedule (120 steps, batch 16, context 96, lr 0.001). Routes: gru_no_retrieval, gru_fixed_retrieval_mix_093, gru_backoff_retrieval_mix_093.
- **Index:** order-4 byte context; 139,021 training observations, 17,548 unique contexts; measured process RSS increased 8.82 MB during index build; build 0.53s. RSS delta includes allocator effects.

## Results (mean ± sample SD, 5 seeds)

| Route | Validation NLL nats/byte | Perplexity | Byte accuracy | Retrieval coverage | Backoff usage | Memory top-1 accuracy | Mean gate on hits | Parameters | Train s | Validation bytes/s | Index RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gru_no_retrieval | 3.2815 ± 0.0423 | 26.63 ± 1.13 | 17.03% | 0.0% | 0.0% | 0.0% | 0.000 | 16192 | 5.69 | 19711.3 | 0.00 |
| gru_fixed_retrieval_mix_093 | 1.6476 ± 0.0013 | 5.19 ± 0.01 | 58.24% | 94.1% | 0.0% | 61.1% | 0.930 | 16192 | 11.29 | 12415.0 | 8.82 |
| gru_backoff_retrieval_mix_093 | 1.5786 ± 0.0006 | 4.85 ± 0.00 | 60.16% | 100.0% | 5.85% | 60.2% | 0.930 | 16192 | 8.95 | 17121.8 | 8.82 |

![Validation NLL comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/NATURAL-TEXT-RETRIEVAL-LM-ALICE-PACKED-BACKOFF-V01_20261211_115331.svg)

## Paired NLL effects

- gru_fixed_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.63386 ± 0.04162 nats/byte; per-seed [-1.68793, -1.58825, -1.59559, -1.65158, -1.64595]
- gru_backoff_retrieval_mix_093_minus_gru_fixed_retrieval_mix_093_nll: -0.06899 ± 0.00128 nats/byte; per-seed [-0.06987, -0.06881, -0.06847, -0.07056, -0.06724]
- gru_backoff_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.70285 ± 0.04213 nats/byte; per-seed [-1.75781, -1.65706, -1.66406, -1.72213, -1.71319]

Primary paired NLL contrast `gru_backoff_retrieval_mix_093_minus_gru_fixed_retrieval_mix_093_nll`: -0.06899 ± 0.00128; lower is better. Predeclared criterion met: **True**. This is a small-scale language-model screen; no claim of general language ability is made.

## Interpretation and limitations

The fallback route consults 1–3 byte contexts only when no order-4 count remains; during training, this includes contexts whose current target occurrence was subtracted. It used fallback on 5.85% of validation targets. Training lookups exclude the target occurrence and validation uses a training-only index. The shorter-context tables raise index storage. The paired NLL gain is robust here, but the corpus is small and throughput is noisy; independently reproduce before claiming a broad benefit.

## Reproduction

Config `experiment_configs\natural_text_retrieval_lm_alice_packed_backoff_v01.json`; runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; raw `results/raw/NATURAL-TEXT-RETRIEVAL-LM-ALICE-PACKED-BACKOFF-V01_20261211_115331.json`.
