# Compact n-gram index comparison V17/V18

**Question:** Can a packed open-address byte-context index preserve retrieval-conditioned language-model results while reducing index state? Five seeds, Tiny Shakespeare, chronological 90/10 split, identical 16,192-parameter GRU routes and training schedule. V17 uses compact open-address context tables; V18 reruns the earlier Python dictionary-count index in the same Python/PyTorch/NumPy environment. Both use a training-only index; training lookup subtracts the current target occurrence.

- V17 environment: Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0.
- V18 environment: Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0.

## Language-model results (mean ± sample SD, 5 seeds)

| Route | Packed index NLL | Compact index NLL | Paired Δ NLL (compact − packed) |
|---|---:|---:|---:|
| gru_no_retrieval | 3.390016 ± 0.021963 | 3.390016 ± 0.021963 | +0.00e+00 ± 0.00e+00 |
| gru_fixed_retrieval_mix_093 | 1.766141 ± 0.002019 | 1.766141 ± 0.002019 | +0.00e+00 ± 0.00e+00 |
| gru_backoff_retrieval_mix_093 | 1.734128 ± 0.001503 | 1.734128 ± 0.001503 | +0.00e+00 ± 0.00e+00 |

## Index cost comparison

| Measure | Packed dictionary baseline | Compact open-address | Change |
|---|---:|---:|---:|
| Estimated index payload (bytes) | 10,384,496 | 2,953,827 | -71.6% |
| Measured RSS delta (bytes) | 22,720,512 | 10,608,640 | -53.3% |
| Index build time (seconds) | 4 | 5 | +40.5% |
| gru_fixed_retrieval_mix_093 training time (seconds) | 7.84 | 9.01 | +15.1% |
| gru_fixed_retrieval_mix_093 validation inference time (seconds) | 6.43 | 7.36 | +14.4% |
| gru_backoff_retrieval_mix_093 training time (seconds) | 7.00 | 8.52 | +21.7% |
| gru_backoff_retrieval_mix_093 validation inference time (seconds) | 6.30 | 7.26 | +15.2% |

**Finding:** compact indexing preserved validation NLL exactly across all five seeds and all three routes. For the retrieval routes, estimated index payload fell by 71.6% (10.38 MB→2.95 MB) and measured build RSS delta by 53.3% (22.72 MB→10.61 MB). It built 40.5% slower (3.55→4.98 s), and retrieval-route training/inference also took longer. This is a memory-vs-time tradeoff, not a Pareto win across all resources. Both V17 and V18 use a fixed 0.93 retrieval mixture; neither is an independently trained novel neuron.

**Decision:** retain compact open addressing as a low-memory retrieval-index option. Next optimize lookup/batch feature construction and test on a second natural corpus before considering LM integration beyond this small Shakespeare benchmark. No roadmap credit yet: gains come from a non-neural n-gram memory sidecar, and the quality matches the established retrieval route rather than improving on it.

- V17 full report/raw: `experiments/milestone_08/NATURAL-TEXT-COMPACT-NGRAM-LM-SHAKESPEARE-V17_20261212_215355.md`; `results/raw/NATURAL-TEXT-COMPACT-NGRAM-LM-SHAKESPEARE-V17_20261212_215355.json`.
- V18 same-environment packed recheck: `experiments/milestone_08/NATURAL-TEXT-PACKED-NGRAM-LM-SHAKESPEARE-RECHECK-V18_20261212_215822.md`; `results/raw/NATURAL-TEXT-PACKED-NGRAM-LM-SHAKESPEARE-RECHECK-V18_20261212_215822.json`.
- Runners/configs: `scripts/run_natural_text_gated_retrieval_lm_v01.py`, `architectures/experimental/compact_open_address_byte_ngram_v01.py`, and matching V17/V18 JSON configs.