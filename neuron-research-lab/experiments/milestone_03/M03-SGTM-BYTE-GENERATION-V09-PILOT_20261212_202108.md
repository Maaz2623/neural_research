# M03-SGTM-BYTE-GENERATION-V09-PILOT

Five paired seeds; trained fact/query parser plus rule-based source/date extraction; byte-GRU answers are generated autoregressively without answer-byte hints. Matched routes use 2 updates and the same prose batches.

| Route | Exact generated answer | Answer byte NLL | Prose PPL | Params | Train seconds |
|---|---:|---:|---:|---:|---:|
| sgtm_copy | 0.000 ± 0.000 | 3.883 ± 0.000 | 245.06 ± 0.00 | 125185 | 0.1 ± 0.0 |

## Paired held-out spelling effects

| Seed | SGTM-copy − EDRN-copy | SGTM-copy − SGTM-ID | EDRN-copy − EDRN-ID |
|---:|---:|---:|---:|

- **Decision:** Treat only replicated exact-generation gains with no material prose-loss regression as evidence for further LM integration. This synthetic task cannot earn an open-domain LM breakthrough by itself.
- **Raw:** `results/raw/M03-SGTM-BYTE-GENERATION-V09-PILOT_20261212_202108.json`


## Seen versus unseen spelling diagnostics

| Route | Value split | Parser subject accuracy | Memory retrieval accuracy | Exact generated answer |
|---|---|---:|---:|---:|
| sgtm_copy | seen_values | 1.000 ± 0.000 | 0.419 ± 0.000 | 0.000 ± 0.000 |
| sgtm_copy | heldout_values | 1.000 ± 0.000 | 0.381 ± 0.000 | 0.000 ± 0.000 |

- The byte-compositional route encodes the spelling of the value retrieved by memory with a character GRU; the ID route uses a categorical value embedding. All conditions have the same parameter count, with the spelling encoder present but unused in ID controls. Decoder training uses only 12 spellings; four spellings are reserved for held-out test episodes.
- A fixed lexicon extracts value strings from synthetic facts to isolate the memory-value representation and decoder. The experiment does not measure learned parsing of unseen spellings.