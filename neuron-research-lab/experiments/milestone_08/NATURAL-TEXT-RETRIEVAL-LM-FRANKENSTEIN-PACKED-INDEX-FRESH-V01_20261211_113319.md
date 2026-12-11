# NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-PACKED-INDEX-FRESH-V01

- Date/time: 20261211_113319; seeds [2003, 2009, 2011, 2017, 2027]; Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6; CPU-only, 2 threads.
- **Question:** Does the packed exact order-4 index retain retrieval quality and improve speed and memory on fresh Frankenstein seeds?
- **Data:** `datasets/generated/frankenstein_byte/frankenstein.txt` UTF-8 bytes, chronological 90%/10% train/validation. Index uses training split only. At training positions, the current target occurrence is subtracted; validation prefixes use only causal history and training-index entries.
- **Models:** same GRU backbone (hidden 24) and optimizer/update schedule (120 steps, batch 16, context 96, lr 0.001). Routes: gru_no_retrieval, gru_fixed_retrieval_mix_020, gru_fixed_retrieval_mix_093, gru_learned_quality_gate.
- **Index:** order-4 byte context; 385,997 training observations, 25,658 unique contexts; measured process RSS increased 10.09 MB during index build; build 0.56s. RSS delta includes allocator effects.

## Results (mean ± sample SD, 5 seeds)

| Route | Validation NLL nats/byte | Perplexity | Byte accuracy | Retrieval coverage | Memory top-1 accuracy | Mean gate on hits | Parameters | Train s | Validation bytes/s | Index RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gru_no_retrieval | 3.1363 ± 0.0155 | 23.02 ± 0.36 | 17.16% | 0.0% | 0.0% | 0.000 | 16192 | 5.97 | 22599.1 | 0.00 |
| gru_fixed_retrieval_mix_020 | 2.2694 ± 0.0170 | 9.67 ± 0.16 | 49.24% | 98.0% | 56.8% | 0.200 | 16192 | 9.84 | 17045.6 | 10.09 |
| gru_fixed_retrieval_mix_093 | 1.5349 ± 0.0007 | 4.64 ± 0.00 | 55.93% | 98.0% | 56.8% | 0.930 | 16192 | 8.14 | 16329.0 | 10.09 |
| gru_learned_quality_gate | 1.5371 ± 0.0032 | 4.65 ± 0.01 | 55.96% | 98.0% | 56.8% | 0.922 | 16673 | 8.57 | 16956.0 | 10.09 |

![Validation NLL comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-PACKED-INDEX-FRESH-V01_20261211_113319.svg)

## Paired NLL effects

- gru_fixed_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.60141 ± 0.01576 nats/byte; per-seed [-1.62309, -1.60368, -1.59731, -1.6038, -1.57915]
- gru_learned_quality_gate_minus_gru_fixed_retrieval_mix_093_nll: +0.00220 ± 0.00285 nats/byte; per-seed [0.00085, 0.00413, -0.00044, 0.00024, 0.00622]
- gru_fixed_retrieval_mix_093_minus_gru_fixed_retrieval_mix_020_nll: -0.73450 ± 0.01740 nats/byte; per-seed [-0.7526, -0.72983, -0.74577, -0.73679, -0.70749]

Primary paired NLL contrast `gru_fixed_retrieval_mix_093_minus_gru_no_retrieval_nll`: -1.60141 ± 0.01576; lower is better. Predeclared criterion met: **True**. This is a small-scale language-model screen; no claim of general language ability is made.

## Interpretation and limitations

The learned gate consumes `h_t` and retrieval statistics; it does not see the validation target. Training lookups exclude the current target observation to prevent a trivial copy. Validation uses a training-only index, so it cannot retrieve later validation bytes. Report retrieval coverage, memory top-1 accuracy, and learned gate strength on matches. Index RSS delta and inference lookup costs are reported separately from neural parameter count. The exact 4-byte context is brittle under spelling/context changes and the corpus is small. Compare all measured routes and account for external index construction, RAM, and lookup time before considering the result an efficiency improvement.

## Reproduction

Config `experiment_configs\natural_text_retrieval_lm_frankenstein_packed_index_fresh_v01.json`; runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; raw `results/raw/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-PACKED-INDEX-FRESH-V01_20261211_113319.json`.
