# NATURAL-TEXT-GATED-RETRIEVAL-LM-V01

- Date/time: 20261210_123348; seeds [1501, 1509, 1517]; Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6; CPU-only, 2 threads.
- **Question:** Can a learned gate use training-only causal byte-context retrieval to improve a small recurrent language model while suppressing poor matches?
- **Data:** Tiny Shakespeare UTF-8 bytes, chronological 90%/10% train/validation. Index uses training split only. At training positions, the current target occurrence is subtracted; validation prefixes use only causal history and training-index entries.
- **Models:** same GRU backbone (hidden 24) and optimizer/update schedule (120 steps, batch 16, context 96, lr 0.001). Routes: no retrieval; fixed probability interpolation (lambda=0.2); learned gate from hidden state plus support/log-count, normalized entropy, top-byte probability, and availability.
- **Index:** order-4 byte context; 1,003,850 entries, estimated 8.93 MB; build 1.11s. The byte count is an estimate, not measured allocated memory.

## Results (mean ± sample SD, 3 seeds)

| Route | Validation NLL nats/byte | Perplexity | Byte accuracy | Parameters | Train s | Validation bytes/s | Estimated index MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| gru_no_retrieval | 3.3660 ± 0.0334 | 28.97 ± 0.96 | 15.37% | 16192 | 5.38 | 18352.8 | 0.00 |
| gru_fixed_retrieval_mix | 2.3564 ± 0.0155 | 10.55 ± 0.16 | 52.47% | 16192 | 35.26 | 4736.6 | 8.93 |
| gru_learned_quality_gate | 1.5359 ± 0.0031 | 4.65 ± 0.01 | 56.11% | 16673 | 34.97 | 4919.2 | 8.93 |

![Validation NLL comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/NATURAL-TEXT-GATED-RETRIEVAL-LM-V01_20261210_123348.svg)

## Paired NLL effects

- gru_learned_quality_gate_minus_gru_no_retrieval_nll: -1.83003 ± 0.03332 nats/byte; per-seed [-1.84166, -1.79246, -1.85598]
- gru_fixed_retrieval_mix_minus_gru_no_retrieval_nll: -1.00959 ± 0.02813 nats/byte; per-seed [-1.0304, -0.97759, -1.02077]
- gru_learned_quality_gate_minus_gru_fixed_retrieval_mix_nll: -0.82044 ± 0.01291 nats/byte; per-seed [-0.81126, -0.81487, -0.8352]

Primary learned-gate minus no-retrieval effect: -1.83003 ± 0.03332; lower is better. Screening criterion (mean improvement, at least 2/3 seeds) met: **True**. This is a small-scale language-model screen; no claim of general language ability is made.

## Interpretation and limitations

The learned gate consumes `h_t` and retrieval statistics; it does not see the validation target. Training lookups exclude the current target observation to prevent a trivial copy. Validation uses a training-only index, so it cannot retrieve later validation bytes. Retrieval index construction and inference lookup costs are reported separately from neural parameter count. The exact 4-byte context is brittle under spelling/context changes and the corpus is small. Compare all three measured routes; keep or reject the gate based on held-out NLL and compute, then independently reproduce promising results on fresh seeds or another corpus.

## Reproduction

Config `experiment_configs/natural_text_gated_retrieval_lm_v01.json`; runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; raw `results/raw/NATURAL-TEXT-GATED-RETRIEVAL-LM-V01_20261210_123348.json`.
