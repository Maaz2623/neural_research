# M03-SGTM-BYTE-GENERATION-V04

Five paired seeds; trained fact/query parser plus rule-based source/date extraction; byte-GRU answers are generated autoregressively without answer-byte hints. Matched routes use 120 updates and the same prose batches.

| Route | Exact generated answer | Answer byte NLL | Prose PPL | Params | Train seconds |
|---|---:|---:|---:|---:|---:|
| direct | 0.000 ± 0.000 | 1.506 ± 0.049 | 17.41 ± 0.37 | 77568 | 17.1 ± 0.9 |
| edrn_random | 0.000 ± 0.000 | 1.342 ± 0.063 | 15.29 ± 0.23 | 77568 | 27.6 ± 8.7 |
| sgtm_random | 0.005 ± 0.011 | 1.326 ± 0.062 | 15.34 ± 0.28 | 77568 | 21.4 ± 4.3 |
| edrn_lex | 0.000 ± 0.000 | 1.333 ± 0.071 | 14.98 ± 0.12 | 77568 | 22.1 ± 2.0 |
| sgtm_lex | 0.000 ± 0.000 | 1.326 ± 0.070 | 14.99 ± 0.13 | 77568 | 23.3 ± 4.7 |

## Paired effects

| Seed | SGTM − EDRN exact (random) | SGTM − EDRN exact (lexical) | SGTM lexical-init gain | EDRN lexical-init gain |
|---:|---:|---:|---:|---:|
| 21001 | +0.000 | +0.000 | +0.000 | +0.000 |
| 21011 | +0.000 | +0.000 | +0.000 | +0.000 |
| 21017 | +0.025 | +0.000 | -0.025 | +0.000 |
| 21023 | +0.000 | +0.000 | +0.000 | +0.000 |
| 21029 | +0.000 | +0.000 | +0.000 | +0.000 |

- **Decision:** Treat only replicated exact-generation gains with no material prose-loss regression as evidence for further LM integration. This synthetic task cannot earn an open-domain LM breakthrough by itself.
- **Raw:** `results/raw/M03-SGTM-BYTE-GENERATION-V04_20261212_140749.json`
