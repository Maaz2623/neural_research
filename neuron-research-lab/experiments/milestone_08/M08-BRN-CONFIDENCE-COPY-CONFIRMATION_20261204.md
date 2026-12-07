# M08 BRN confidence-copy confirmation block

## Research question
Does routing memory copy strength by BRN posterior confidence improve the decoder compared with a learned global copy strength and last-write memory?

## Protocol
Seeds `[32101, 32107, 32117, 32123, 32129]`. 128 training episodes/seed, 16 validation episodes, 12 held-out test episodes × 24 queries, 96 events per episode, 32 values, eight epochs. The decoder is a one-layer, width-32 causal Transformer. All inputs are synthetic structured relation events; no text parser is used. CPU: Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0.

## Results

| Condition | Exact answer accuracy, mean ± sample SD | Parameters | Training seconds/seed |
|---|---:|---:|---:|
| direct | 3.12% ± 1.01 pp | 19264 | 9.69 |
| last write copy | 48.19% ± 10.56 pp | 19265 | 9.60 |
| brn plain | 29.03% ± 24.77 pp | 19264 | 8.69 |
| brn global copy | 47.22% ± 13.48 pp | 19265 | 9.11 |
| brn confidence copy | 60.07% ± 3.57 pp | 19266 | 10.11 |

Paired differences: `{"brn_conf_minus_brn_global": {"mean": 0.12847222222222224, "sd": 0.09945962213473959, "per_seed": [0.1284722222222222, 0.2465277777777778, -0.01388888888888884, 0.09027777777777779, 0.1909722222222222]}, "brn_conf_minus_last_write": {"mean": 0.11875, "sd": 0.07436556507227335, "per_seed": [0.10069444444444442, 0.2152777777777778, 0.01041666666666663, 0.14583333333333337, 0.12152777777777773]}, "brn_global_minus_brn_plain": {"mean": 0.18194444444444444, "sd": 0.1617772388193098, "per_seed": [0.020833333333333315, 0.27777777777777773, 0.02777777777777779, 0.39583333333333337, 0.1875]}}`.

Fresh confirmation criterion passed after correcting an analysis-only bug: the runner had applied discovery counts (8/10 and 7/10) to this five-seed block. The predeclared fresh-block thresholds were +2 pp mean and 4/5 gains against both controls. The corrected raw record is `results/raw/M08-BRN-CONFIDENCE-COPY-V01-CONFIRM_20261204_121218.json`; the initially emitted criterion flag is preserved in the `_AS_REPORTED_BEFORE_CRITERION_CORRECTION.json` record. Measurements were unchanged.

This is an intermediate synthetic recall result, not a natural-language or language-generation evaluation.

Raw per-seed measurements: `results/raw/M08-BRN-CONFIDENCE-COPY-V01-CONFIRM_20261204_121218.json`; overall report: `docs/reports/2026-12-04_Confidence-Aware-Relational-Memory-Routing.md`; design: `architectures/experimental/brn_confidence_copy_path_v01.md`.
