# NATURAL-TEXT-GATED-RETRIEVAL-LM-V01R1-FRESH-SEEDS

- Date/time: 20261210_124205; seeds [1601, 1607, 1613, 1619, 1621]; Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6; CPU-only, 2 threads.
- **Question:** Can a learned gate use training-only causal byte-context retrieval to improve a small recurrent language model while suppressing poor matches?
- **Data:** Tiny Shakespeare UTF-8 bytes, chronological 90%/10% train/validation. Index uses training split only. At training positions, the current target occurrence is subtracted; validation prefixes use only causal history and training-index entries.
- **Models:** same GRU backbone (hidden 24) and optimizer/update schedule (120 steps, batch 16, context 96, lr 0.001). Routes: no retrieval; fixed probability interpolation (lambda=0.2); learned gate from hidden state plus support/log-count, normalized entropy, top-byte probability, and availability.
- **Index:** order-4 byte context; 1,003,850 training observations, 48,539 unique contexts; measured process RSS increased 20.15 MB during index build; build 0.72s. RSS delta includes allocator effects.

## Results (mean ± sample SD, 5 seeds)

| Route | Validation NLL nats/byte | Perplexity | Byte accuracy | Retrieval coverage | Memory top-1 accuracy | Mean gate on hits | Parameters | Train s | Validation bytes/s | Index RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gru_no_retrieval | 3.3585 ± 0.0208 | 28.75 ± 0.60 | 15.17% | 0.0% | 0.0% | 0.000 | 16192 | 5.46 | 19560.8 | 0.00 |
| gru_fixed_retrieval_mix | 2.3483 ± 0.0070 | 10.47 ± 0.07 | 49.55% | 97.9% | 57.2% | 0.200 | 16192 | 35.45 | 4878.0 | 20.15 |
| gru_learned_quality_gate | 1.5322 ± 0.0039 | 4.63 ± 0.02 | 56.25% | 97.9% | 57.2% | 0.928 | 16673 | 35.38 | 4712.1 | 20.15 |

![Validation NLL comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/NATURAL-TEXT-GATED-RETRIEVAL-LM-V01R1-FRESH-SEEDS_20261210_124205.svg)

## Paired NLL effects

- gru_learned_quality_gate_minus_gru_no_retrieval_nll: -1.82624 ± 0.01901 nats/byte; per-seed [-1.82197, -1.80146, -1.82461, -1.82852, -1.85462]
- gru_fixed_retrieval_mix_minus_gru_no_retrieval_nll: -1.01015 ± 0.02087 nats/byte; per-seed [-0.99965, -0.99319, -1.00127, -1.01093, -1.04572]
- gru_learned_quality_gate_minus_gru_fixed_retrieval_mix_nll: -0.81608 ± 0.00719 nats/byte; per-seed [-0.82232, -0.80827, -0.82334, -0.81759, -0.8089]

Primary learned-gate minus no-retrieval effect: -1.82624 ± 0.01901; lower is better. Screening criterion (mean improvement, at least 2/3 seeds) met: **True**. This is a small-scale language-model screen; no claim of general language ability is made.

## Interpretation and limitations

The learned gate consumes `h_t` and retrieval statistics; it does not see the validation target. Training lookups exclude the current target observation to prevent a trivial copy. Validation uses a training-only index, so it cannot retrieve later validation bytes. Report retrieval coverage, memory top-1 accuracy, and learned gate strength on matches. Index RSS delta and inference lookup costs are reported separately from neural parameter count. The exact 4-byte context is brittle under spelling/context changes and the corpus is small. Compare all three measured routes; keep or reject the gate based on held-out NLL and compute, then independently reproduce promising results on fresh seeds or another corpus.

## Reproduction

Config `experiment_configs/natural_text_gated_retrieval_lm_v01.json`; runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; raw `results/raw/NATURAL-TEXT-GATED-RETRIEVAL-LM-V01R1-FRESH-SEEDS_20261210_124205.json`.
