# NATURAL-TEXT-RETRIEVAL-LM-ALICE-TUPLE-INDEX-FRESH-V01

- Date/time: 20261211_113933; seeds [2101, 2107, 2111, 2113, 2129]; Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6; CPU-only, 2 threads.
- **Question:** Does the tuple-index baseline retrieval quality and cost reproduce on five fresh Alice seeds?
- **Data:** `datasets/generated/alice_byte/alice.txt` UTF-8 bytes, chronological 90%/10% train/validation. Index uses training split only. At training positions, the current target occurrence is subtracted; validation prefixes use only causal history and training-index entries.
- **Models:** same GRU backbone (hidden 24) and optimizer/update schedule (120 steps, batch 16, context 96, lr 0.001). Routes: gru_no_retrieval, gru_fixed_retrieval_mix_093.
- **Index:** order-4 byte context; 139,021 training observations, 17,548 unique contexts; measured process RSS increased 7.09 MB during index build; build 0.09s. RSS delta includes allocator effects.

## Results (mean ± sample SD, 5 seeds)

| Route | Validation NLL nats/byte | Perplexity | Byte accuracy | Retrieval coverage | Memory top-1 accuracy | Mean gate on hits | Parameters | Train s | Validation bytes/s | Index RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gru_no_retrieval | 3.2888 ± 0.0256 | 26.82 ± 0.68 | 16.31% | 0.0% | 0.0% | 0.000 | 16192 | 6.99 | 16778.0 | 0.00 |
| gru_fixed_retrieval_mix_093 | 1.6487 ± 0.0004 | 5.20 ± 0.00 | 58.07% | 94.1% | 61.1% | 0.930 | 16192 | 31.02 | 5334.0 | 7.09 |

![Validation NLL comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/NATURAL-TEXT-RETRIEVAL-LM-ALICE-TUPLE-INDEX-FRESH-V01_20261211_113933.svg)

## Paired NLL effects

- gru_fixed_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.64007 ± 0.02548 nats/byte; per-seed [-1.66916, -1.62843, -1.60264, -1.65266, -1.64746]

Primary paired NLL contrast `gru_fixed_retrieval_mix_093_minus_gru_no_retrieval_nll`: -1.64007 ± 0.02548; lower is better. Predeclared criterion met: **True**. This is a small-scale language-model screen; no claim of general language ability is made.

## Interpretation and limitations

The learned gate consumes `h_t` and retrieval statistics; it does not see the validation target. Training lookups exclude the current target observation to prevent a trivial copy. Validation uses a training-only index, so it cannot retrieve later validation bytes. Report retrieval coverage, memory top-1 accuracy, and learned gate strength on matches. Index RSS delta and inference lookup costs are reported separately from neural parameter count. The exact 4-byte context is brittle under spelling/context changes and the corpus is small. Compare all measured routes and account for external index construction, RAM, and lookup time before considering the result an efficiency improvement.

## Reproduction

Config `experiment_configs\natural_text_retrieval_lm_alice_tuple_index_fresh_v01.json`; runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; raw `results/raw/NATURAL-TEXT-RETRIEVAL-LM-ALICE-TUPLE-INDEX-FRESH-V01_20261211_113933.json`.
