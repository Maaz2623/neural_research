# M03-SGTM-BYTE-GENERATION-V08

Five paired seeds; trained fact/query parser plus rule-based source/date extraction; byte-GRU answers are generated autoregressively without answer-byte hints. Matched routes use 480 updates and the same prose batches.

| Route | Exact generated answer | Answer byte NLL | Prose PPL | Params | Train seconds |
|---|---:|---:|---:|---:|---:|
| direct | 0.047 ± 0.014 | 1.558 ± 0.127 | 9.50 ± 0.11 | 118976 | 49.9 ± 5.5 |
| edrn_id | 0.102 ± 0.023 | 1.647 ± 0.062 | 9.07 ± 0.09 | 118976 | 52.0 ± 7.4 |
| sgtm_id | 0.175 ± 0.017 | 1.656 ± 0.082 | 9.09 ± 0.11 | 118976 | 52.0 ± 9.4 |
| edrn_byte | 0.039 ± 0.010 | 1.926 ± 0.105 | 8.93 ± 0.08 | 118976 | 53.4 ± 6.8 |
| sgtm_byte | 0.070 ± 0.014 | 1.925 ± 0.065 | 8.94 ± 0.07 | 118976 | 52.6 ± 6.0 |

## Paired held-out spelling effects

| Seed | SGTM-byte − EDRN-byte | SGTM-byte − SGTM-ID | EDRN-byte − EDRN-ID |
|---:|---:|---:|---:|
| 24001 | +0.000 | +0.000 | +0.000 |
| 24011 | +0.000 | +0.000 | +0.000 |
| 24017 | +0.000 | +0.000 | +0.000 |
| 24023 | +0.000 | +0.000 | +0.000 |
| 24029 | +0.000 | +0.000 | +0.000 |

- **Decision:** Treat only replicated exact-generation gains with no material prose-loss regression as evidence for further LM integration. This synthetic task cannot earn an open-domain LM breakthrough by itself.
- **Raw:** `results/raw/M03-SGTM-BYTE-GENERATION-V08_20261212_195342.json`


## Seen versus unseen spelling diagnostics

| Route | Value split | Parser subject accuracy | Memory retrieval accuracy | Exact generated answer |
|---|---|---:|---:|---:|
| direct | seen_values | 0.941 ± 0.080 | n/a | 0.094 ± 0.027 |
| direct | heldout_values | 0.941 ± 0.089 | n/a | 0.000 ± 0.000 |
| edrn_id | seen_values | 0.941 ± 0.080 | 0.276 ± 0.049 | 0.204 ± 0.046 |
| edrn_id | heldout_values | 0.941 ± 0.089 | 0.271 ± 0.022 | 0.000 ± 0.000 |
| sgtm_id | seen_values | 0.941 ± 0.080 | 0.372 ± 0.051 | 0.350 ± 0.035 |
| sgtm_id | heldout_values | 0.941 ± 0.089 | 0.388 ± 0.018 | 0.000 ± 0.000 |
| edrn_byte | seen_values | 0.941 ± 0.080 | 0.276 ± 0.049 | 0.077 ± 0.020 |
| edrn_byte | heldout_values | 0.941 ± 0.089 | 0.271 ± 0.022 | 0.000 ± 0.000 |
| sgtm_byte | seen_values | 0.941 ± 0.080 | 0.372 ± 0.051 | 0.140 ± 0.035 |
| sgtm_byte | heldout_values | 0.941 ± 0.089 | 0.388 ± 0.018 | 0.000 ± 0.000 |

- The byte-compositional route encodes the spelling of the value retrieved by memory with a character GRU; the ID route uses a categorical value embedding. All conditions have the same parameter count, with the spelling encoder present but unused in ID controls. Decoder training uses only 12 spellings; four spellings are reserved for held-out test episodes.
- A fixed lexicon extracts value strings from synthetic facts to isolate the memory-value representation and decoder. The experiment does not measure learned parsing of unseen spellings.