# M03-SGTM-BYTE-GENERATION-V03

Five paired seeds; trained fact/query parser plus rule-based source/date extraction; byte-GRU answers are generated autoregressively without answer-byte hints. Matched routes use 120 updates and the same prose batches.

| Route | Exact generated answer | Answer byte NLL | Prose PPL | Params | Train seconds |
|---|---:|---:|---:|---:|---:|
| direct | 0.000 ± 0.000 | 1.501 ± 0.044 | 17.79 ± 0.51 | 77568 | 16.1 ± 1.0 |
| last_write | 0.003 ± 0.007 | 1.353 ± 0.023 | 15.48 ± 0.29 | 77568 | 21.2 ± 5.2 |
| edrn_v11 | 0.006 ± 0.013 | 1.342 ± 0.016 | 15.50 ± 0.27 | 77568 | 20.2 ± 1.8 |
| sgtm_v02 | 0.007 ± 0.016 | 1.323 ± 0.018 | 15.50 ± 0.33 | 77568 | 20.9 ± 1.4 |

## Paired SGTM effect

| Seed | SGTM − EDRN exact | SGTM − last-write exact |
|---:|---:|---:|
| 20001 | +0.000 | +0.000 |
| 20011 | +0.000 | +0.000 |
| 20017 | +0.005 | +0.035 |
| 20023 | +0.000 | -0.015 |
| 20029 | +0.000 | +0.000 |

- **Decision:** Treat only replicated exact-generation gains with no material prose-loss regression as evidence for further LM integration. This synthetic task cannot earn an open-domain LM breakthrough by itself.
- **Raw:** `results/raw/M03-SGTM-BYTE-GENERATION-V03_20261212_135309.json`
