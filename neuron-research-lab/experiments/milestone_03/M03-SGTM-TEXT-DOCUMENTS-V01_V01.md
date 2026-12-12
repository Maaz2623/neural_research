# M03 SGTM text documents V01

- **Question:** Can lexical extraction of claims and dates from held-out generated document wording preserve SGTM’s mixed-stream memory gain?
- **Method:** Five seeds; 40 fact slots; five document groups; five held-out-style fact forms, three query forms, four date formats. A lexicon matcher extracts entity/value, date parser extracts supported dates, and source ID is read from the document.
- **Document extraction coverage:** 1.000 ± 0.000.
- **Query extraction accuracy:** 1.000 ± 0.000.

| Model | Supported-scope exact answer | State (B) | Memory time (ms) |
|---|---:|---:|---:|
| last_write | 0.200 ± 0.000 | 1496 | 0.290 |
| temporal_v12_skip_missing | 0.500 ± 0.000 | 616 | 0.955 |
| edrn_v11 | 0.200 ± 0.000 | 2441 | 3.812 |
| sgtm_v02 | 0.400 ± 0.000 | 2841 | 3.704 |

## Slice accuracy

| Model | stale dated | unknown collusion | trusted collusion | stale undated | source churn |
|---|---:|---:|---:|---:|---:|
| last_write | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| temporal_v12_skip_missing | 1.00 | 0.00 | 0.00 | n/a | 1.00 |
| edrn_v11 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| sgtm_v02 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 |

- **Interpretation:** Text is routed through a vocabulary and date extractor, then memory returns the exact value string. This is text-mediated retrieval, not learned language generation.
- **Limitations:** Controlled generated text and known lexicon; extractor is dictionary-based, not learned or open-domain.; Source ID is explicitly named in documents; date parser supports four fixed formats.; No neural byte-answer decoder or byte-GRU comparison; answer operation is exact value retrieval.; TVM missing-time aggregate excludes missing-date questions.
- **Decision:** If document extraction coverage is high and SGTM retains gains over EDRN, proceed to a neural byte-answer decoder; otherwise improve/reject the extractor-memory path.
- **Raw:** `results/raw/M03-SGTM-TEXT-DOCUMENTS-V01_V01.json`
