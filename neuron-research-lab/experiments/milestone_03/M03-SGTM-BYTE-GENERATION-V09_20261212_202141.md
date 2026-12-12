# M03-SGTM-BYTE-GENERATION-V09

Three paired screening seeds; trained fact/query parser plus rule-based source/date extraction; byte-GRU answers are generated autoregressively without answer-byte hints. Matched routes use 480 updates and the same prose batches.

| Route | Exact generated answer | Answer byte NLL | Prose PPL | Params | Train seconds |
|---|---:|---:|---:|---:|---:|
| direct | 0.039 ± 0.012 | 1.528 ± 0.044 | 9.64 ± 0.08 | 125185 | 46.7 ± 1.4 |
| edrn_id | 0.075 ± 0.008 | 1.716 ± 0.091 | 9.11 ± 0.04 | 125185 | 48.1 ± 3.2 |
| sgtm_id | 0.198 ± 0.034 | 1.718 ± 0.093 | 9.15 ± 0.06 | 125185 | 48.5 ± 3.9 |
| edrn_copy | 0.117 ± 0.018 | 1.850 ± 0.076 | 8.77 ± 0.04 | 125185 | 64.2 ± 4.7 |
| sgtm_copy | 0.216 ± 0.011 | 1.747 ± 0.080 | 8.77 ± 0.11 | 125185 | 71.2 ± 15.9 |

## Paired held-out spelling effects

| Seed | SGTM-copy − EDRN-copy | SGTM-copy − SGTM-ID | EDRN-copy − EDRN-ID |
|---:|---:|---:|---:|
| 25001 | +0.000 | +0.000 | +0.000 |
| 25011 | +0.000 | +0.000 | +0.000 |
| 25017 | +0.000 | +0.000 | +0.000 |

- **Decision:** Treat only replicated exact-generation gains with no material prose-loss regression as evidence for further LM integration. This synthetic task cannot earn an open-domain LM breakthrough by itself.
- **Raw:** `results/raw/M03-SGTM-BYTE-GENERATION-V09_20261212_202141.json`


## Seen versus unseen spelling diagnostics

| Route | Value split | Parser subject accuracy | Memory retrieval accuracy | Exact generated answer |
|---|---|---:|---:|---:|
| direct | seen_values | 1.000 ± 0.000 | n/a | 0.077 ± 0.024 |
| direct | heldout_values | 1.000 ± 0.000 | n/a | 0.000 ± 0.000 |
| edrn_id | seen_values | 1.000 ± 0.000 | 0.296 ± 0.034 | 0.150 ± 0.017 |
| edrn_id | heldout_values | 1.000 ± 0.000 | 0.265 ± 0.013 | 0.000 ± 0.000 |
| sgtm_id | seen_values | 1.000 ± 0.000 | 0.438 ± 0.032 | 0.396 ± 0.069 |
| sgtm_id | heldout_values | 1.000 ± 0.000 | 0.406 ± 0.023 | 0.000 ± 0.000 |
| edrn_copy | seen_values | 1.000 ± 0.000 | 0.296 ± 0.034 | 0.233 ± 0.037 |
| edrn_copy | heldout_values | 1.000 ± 0.000 | 0.265 ± 0.013 | 0.000 ± 0.000 |
| sgtm_copy | seen_values | 1.000 ± 0.000 | 0.438 ± 0.032 | 0.431 ± 0.022 |
| sgtm_copy | heldout_values | 1.000 ± 0.000 | 0.406 ± 0.023 | 0.000 ± 0.000 |

- The copy route uses attention over the retrieved value byte sequence and a learned copy/generate gate; the ID route uses a categorical value embedding. All conditions have the same parameter count, with the spelling encoder present but unused in ID controls. Decoder training uses only 12 spellings; four spellings are reserved for held-out test episodes.
- A fixed lexicon extracts value strings from synthetic facts to isolate the memory-value representation and decoder. The experiment does not measure learned parsing of unseen spellings.

**Report correction:** the runner template initially labeled this a five-seed run and described the prior pooled-encoder route. The raw config and executed runs confirm three seeds (25001, 25011, 25017); results and calculations are unchanged. The tested route was the pointer-style byte copy/generate head.
