# NATURAL-TEXT-PACKED-NGRAM-LM-SHAKESPEARE-RECHECK-V18

- Date/time: 20261212_215822; seeds [2401, 2407, 2411, 2417, 2423]; Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0; CPU-only, 2 threads.
- **Question:** Rerun the matched packed dictionary n-gram baseline in the V17 software environment to validate compact-index memory and throughput comparisons.
- **Data:** `datasets/generated/tiny_shakespeare_byte/tiny_shakespeare.txt` UTF-8 bytes, chronological 90%/10% train/validation. Index uses training split only. At training positions, the current target occurrence is subtracted; validation prefixes use only causal history and training-index entries.
- **Models:** same GRU backbone (hidden 24) and optimizer/update schedule (120 steps, batch 16, context 96, lr 0.001). Routes: gru_no_retrieval, gru_fixed_retrieval_mix_093, gru_backoff_retrieval_mix_093.
- **Index:** order-4 byte context; 1,003,850 training observations, 48,539 exact-order contexts and 12,673 additional shorter-order contexts; measured process RSS increased 22.72 MB during index build; build 3.55s. RSS delta includes allocator effects.

## Results (mean ± sample SD, 5 seeds)

| Route | Validation NLL nats/byte | Perplexity | Byte accuracy | Retrieval coverage | Backoff usage | Memory top-1 accuracy | Mean gate on hits | Parameters | Train s | Validation bytes/s | Index RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gru_no_retrieval | 3.3900 ± 0.0220 | 29.67 ± 0.65 | 15.02% | 0.0% | 0.00% | 0.0% | 0.000 | 16192 | 5.21 | 23561.6 | 0.00 |
| gru_fixed_retrieval_mix_093 | 1.7661 ± 0.0020 | 5.85 ± 0.01 | 51.46% | 95.8% | 0.00% | 53.5% | 0.930 | 16192 | 7.84 | 17436.6 | 22.72 |
| gru_backoff_retrieval_mix_093 | 1.7341 ± 0.0015 | 5.66 ± 0.01 | 52.54% | 100.0% | 4.20% | 52.5% | 0.930 | 16192 | 7.00 | 17717.6 | 22.72 |

![Validation NLL comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/NATURAL-TEXT-PACKED-NGRAM-LM-SHAKESPEARE-RECHECK-V18_20261212_215822.svg)

## Paired NLL effects

- gru_fixed_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.62387 ± 0.02283 nats/byte; per-seed [-1.63058, -1.59654, -1.65541, -1.62936, -1.60749]
- gru_backoff_retrieval_mix_093_minus_gru_fixed_retrieval_mix_093_nll: -0.03201 ± 0.00059 nats/byte; per-seed [-0.03174, -0.03253, -0.03134, -0.03273, -0.03172]
- gru_backoff_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.65589 ± 0.02253 nats/byte; per-seed [-1.66232, -1.62907, -1.68675, -1.66209, -1.63921]

Primary paired NLL contrast `gru_backoff_retrieval_mix_093_minus_gru_fixed_retrieval_mix_093_nll`: -0.03201 ± 0.00059; lower is better. Predeclared criterion met: **True**. This is a small-scale language-model screen; no claim of general language ability is made.

## Interpretation and limitations

The learned gate consumes `h_t` and retrieval statistics; it does not see the validation target. Training lookups exclude the current target observation to prevent a trivial copy. Validation uses a training-only index, so it cannot retrieve later validation bytes. Report retrieval coverage, memory top-1 accuracy, and learned gate strength on matches. Index RSS delta and inference lookup costs are reported separately from neural parameter count. The exact 4-byte context is brittle under spelling/context changes and the corpus is small. Compare all measured routes and account for external index construction, RAM, and lookup time before considering the result an efficiency improvement.

## Reproduction

Config `experiment_configs\natural_text_packed_ngram_lm_shakespeare_recheck_v18.json`; runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; raw `results/raw/NATURAL-TEXT-PACKED-NGRAM-LM-SHAKESPEARE-RECHECK-V18_20261212_215822.json`.
