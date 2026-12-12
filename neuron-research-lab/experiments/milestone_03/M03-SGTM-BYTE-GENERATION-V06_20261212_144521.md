# M03-SGTM-BYTE-GENERATION-V06

Five paired seeds; trained fact/query parser plus rule-based source/date extraction; byte-GRU answers are generated autoregressively without answer-byte hints. Matched routes use 480 updates and the same prose batches.

| Route | Exact generated answer | Answer byte NLL | Prose PPL | Params | Train seconds |
|---|---:|---:|---:|---:|---:|
| direct | 0.060 ± 0.012 | 0.450 ± 0.013 | 9.46 ± 0.24 | 77568 | 56.1 ± 3.7 |
| edrn_random | 0.174 ± 0.014 | 0.416 ± 0.010 | 9.00 ± 0.14 | 77568 | 66.0 ± 14.9 |
| sgtm_random | 0.286 ± 0.059 | 0.400 ± 0.012 | 9.03 ± 0.15 | 77568 | 63.2 ± 13.4 |

## Paired effects

| Seed | SGTM − EDRN exact | EDRN − SGTM answer NLL | SGTM − direct exact |
|---:|---:|---:|---:|
| 22001 | +0.030 | +0.0172 | +0.125 |
| 22011 | +0.110 | +0.0005 | +0.260 |
| 22017 | +0.125 | +0.0142 | +0.220 |
| 22023 | +0.185 | +0.0256 | +0.300 |
| 22029 | +0.110 | +0.0251 | +0.225 |

- **Decision:** Treat only replicated exact-generation gains with no material prose-loss regression as evidence for further LM integration. This synthetic task cannot earn an open-domain LM breakthrough by itself.
- **Raw:** `results/raw/M03-SGTM-BYTE-GENERATION-V06_20261212_144521.json`
