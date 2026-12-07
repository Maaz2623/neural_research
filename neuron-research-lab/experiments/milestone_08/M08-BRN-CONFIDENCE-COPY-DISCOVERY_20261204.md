# M08 BRN confidence-copy discovery block

## Research question
Does routing memory copy strength by BRN posterior confidence improve the decoder compared with a learned global copy strength and last-write memory?

## Protocol
Seeds `[30103, 30109, 30127, 30133, 30139, 31103, 31109, 31127, 31133, 31139]`. 128 training episodes/seed, 16 validation episodes, 12 held-out test episodes × 24 queries, 96 events per episode, 32 values, eight epochs. The decoder is a one-layer, width-32 causal Transformer. All inputs are synthetic structured relation events; no text parser is used. CPU: Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0.

## Results

| Condition | Exact answer accuracy, mean ± sample SD | Parameters | Training seconds/seed |
|---|---:|---:|---:|
| direct | 3.23% ± 0.90 pp | 19264 | 9.18 |
| last write copy | 50.94% ± 10.26 pp | 19265 | 9.81 |
| brn plain | 33.58% ± 19.86 pp | 19264 | 9.10 |
| brn global copy | 50.00% ± 10.69 pp | 19265 | 9.21 |
| brn confidence copy | 59.41% ± 3.55 pp | 19266 | 9.76 |

Paired differences: `{"brn_conf_minus_brn_global": {"mean": 0.09409722222222223, "sd": 0.09567286731063089, "per_seed": [-0.02430555555555558, 0.11458333333333337, 0.05555555555555558, 0.2951388888888889, 0.03472222222222221, 0.13194444444444448, 0.14236111111111116, 0.006944444444444531, 0.16666666666666663, 0.01736111111111105]}, "brn_conf_minus_last_write": {"mean": 0.08472222222222224, "sd": 0.09541699237998569, "per_seed": [0.01736111111111116, 0.1875, -0.04513888888888884, 0.23958333333333331, -0.01736111111111105, 0.15625000000000006, 0.06250000000000006, 0.04861111111111116, 0.16319444444444442, 0.03472222222222221]}, "brn_global_minus_brn_plain": {"mean": 0.1642361111111111, "sd": 0.12442048880013593, "per_seed": [0.05555555555555558, 0.22916666666666663, 0.10416666666666669, 0.10069444444444442, 0.03472222222222221, 0.3541666666666667, 0.1736111111111111, 0.10416666666666663, 0.39583333333333337, 0.09027777777777779]}}`.

Primary discovery criteria passed: at least +2 pp mean and 8/10 positive gains over global BRN copy, and at least +2 pp with 7/10 wins over last-write copy. This block met both; exact paired seed values are in raw JSON.

This is an intermediate synthetic recall result, not a natural-language or language-generation evaluation.

Raw per-seed measurements: `results/raw/M08-BRN-CONFIDENCE-COPY-V01_20261204_120749.json`; overall report: `docs/reports/2026-12-04_Confidence-Aware-Relational-Memory-Routing.md`; design: `architectures/experimental/brn_confidence_copy_path_v01.md`.
