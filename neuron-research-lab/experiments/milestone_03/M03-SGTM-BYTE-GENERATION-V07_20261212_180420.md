# M03-SGTM-BYTE-GENERATION-V07

Five paired seeds; trained fact/query parser plus rule-based source/date extraction; byte-GRU answers are generated autoregressively without answer-byte hints. Matched routes use 480 updates and the same prose batches.

| Route | Exact generated answer | Answer byte NLL | Prose PPL | Params | Train seconds |
|---|---:|---:|---:|---:|---:|
| direct | 0.067 ± 0.030 | 0.454 ± 0.008 | 9.64 ± 0.19 | 77568 | 48.7 ± 0.9 |
| edrn_random | 0.206 ± 0.045 | 0.417 ± 0.008 | 9.19 ± 0.08 | 77568 | 49.0 ± 0.8 |
| sgtm_random | 0.328 ± 0.082 | 0.394 ± 0.015 | 9.19 ± 0.11 | 77568 | 48.3 ± 0.8 |

## Paired effects

| Seed | SGTM − EDRN exact | EDRN − SGTM answer NLL | SGTM − direct exact |
|---:|---:|---:|---:|
| 23001 | +0.053 | +0.0145 | +0.235 |
| 23011 | +0.145 | +0.0203 | +0.188 |
| 23017 | +0.072 | +0.0107 | +0.185 |
| 23023 | +0.173 | +0.0366 | +0.353 |
| 23029 | +0.167 | +0.0308 | +0.345 |

- **Decision:** Treat only replicated exact-generation gains with no material prose-loss regression as evidence for further LM integration. This synthetic task cannot earn an open-domain LM breakthrough by itself.
- **Raw:** `results/raw/M03-SGTM-BYTE-GENERATION-V07_20261212_180420.json`


## Held-out query wording diagnostics

| Route | Query type | Parser subject accuracy | Memory retrieval accuracy | Exact generated answer |
|---|---|---:|---:|---:|
| direct | in_distribution | 0.917 ± 0.093 | n/a | 0.068 ± 0.029 |
| direct | heldout_query | 0.920 ± 0.079 | n/a | 0.066 ± 0.031 |
| edrn_random | in_distribution | 0.917 ± 0.093 | 0.300 ± 0.032 | 0.211 ± 0.041 |
| edrn_random | heldout_query | 0.920 ± 0.079 | 0.308 ± 0.027 | 0.201 ± 0.050 |
| sgtm_random | in_distribution | 0.917 ± 0.093 | 0.384 ± 0.051 | 0.332 ± 0.074 |
| sgtm_random | heldout_query | 0.920 ± 0.079 | 0.395 ± 0.044 | 0.324 ± 0.090 |

- **Interpretation:** held-out-query results must be read alongside parser subject accuracy. The parser sees no held-out query templates during training; decoder training also sees only in-distribution query wording. This is a joint query-transfer challenge.
- **Limitations:** source/date extraction remains rule-based and values remain a fixed vocabulary.