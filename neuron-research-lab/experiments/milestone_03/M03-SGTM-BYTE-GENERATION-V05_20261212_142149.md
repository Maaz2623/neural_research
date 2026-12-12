# M03-SGTM-BYTE-GENERATION-V05

Five paired seeds; trained fact/query parser plus rule-based source/date extraction; byte-GRU answers are generated autoregressively without answer-byte hints. Matched routes use 480 updates and the same prose batches.

| Route | Exact generated answer | Answer byte NLL | Prose PPL | Params | Train seconds |
|---|---:|---:|---:|---:|---:|
| direct | 0.070 ± 0.015 | 0.449 ± 0.013 | 9.48 ± 0.15 | 77568 | 70.3 ± 6.6 |
| edrn_random | 0.161 ± 0.057 | 0.423 ± 0.013 | 8.99 ± 0.17 | 77568 | 80.3 ± 14.8 |
| sgtm_random | 0.307 ± 0.055 | 0.403 ± 0.019 | 9.04 ± 0.16 | 77568 | 80.5 ± 6.6 |

## Paired effects

| Seed | SGTM − EDRN exact | EDRN − SGTM answer NLL | SGTM − direct exact |
|---:|---:|---:|---:|
| 21001 | +0.220 | +0.0394 | +0.265 |
| 21011 | +0.170 | +0.0100 | +0.195 |
| 21017 | +0.120 | +0.0231 | +0.290 |
| 21023 | +0.165 | +0.0231 | +0.290 |
| 21029 | +0.055 | +0.0044 | +0.145 |

- **Decision:** Treat only replicated exact-generation gains with no material prose-loss regression as evidence for further LM integration. This synthetic task cannot earn an open-domain LM breakthrough by itself.
- **Raw:** `results/raw/M03-SGTM-BYTE-GENERATION-V05_20261212_142149.json`
