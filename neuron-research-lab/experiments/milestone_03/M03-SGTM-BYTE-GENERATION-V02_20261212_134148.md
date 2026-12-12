# M03-SGTM-BYTE-GENERATION-V02

Five paired seeds; trained fact/query parser plus rule-based source/date extraction; byte-GRU answers are generated autoregressively without answer-byte hints. Matched routes use 120 updates and the same prose batches.

| Route | Exact generated answer | Answer byte NLL | Prose PPL | Params | Train seconds |
|---|---:|---:|---:|---:|---:|
| direct | 0.000 ± 0.000 | 1.482 ± 0.105 | 17.65 ± 0.48 | 77568 | 18.7 ± 2.6 |
| last_write | 0.000 ± 0.000 | 1.327 ± 0.061 | 15.44 ± 0.42 | 77568 | 22.7 ± 3.6 |
| edrn_v11 | 0.004 ± 0.009 | 1.316 ± 0.071 | 15.40 ± 0.40 | 77568 | 24.4 ± 4.5 |
| sgtm_v02 | 0.006 ± 0.013 | 1.292 ± 0.075 | 15.40 ± 0.39 | 77568 | 21.6 ± 1.7 |

## Paired SGTM effect

| Seed | SGTM − EDRN exact | SGTM − last-write exact |
|---:|---:|---:|
| 19001 | +0.000 | +0.000 |
| 19013 | +0.000 | +0.000 |
| 19019 | +0.000 | +0.000 |
| 19037 | +0.000 | +0.000 |
| 19051 | +0.010 | +0.030 |

- **Decision:** Treat only replicated exact-generation gains with no material prose-loss regression as evidence for further LM integration. This synthetic task cannot earn an open-domain LM breakthrough by itself.
- **Raw:** `results/raw/M03-SGTM-BYTE-GENERATION-V02_20261212_134148.json`
