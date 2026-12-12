# M03 SGTM neural text interface V01 — superseded parser seed control

- **Status:** Superseded by V02. This pilot reused the same fixed parser initialization seed for all five data seeds, so its parser seed variance is not independent. Preserve it as a pilot only; do not use its mean as confirmatory evidence.
- **Question:** Can a trained text parser plus explicit source/date extraction preserve SGTM benefits on held-out fact and query templates?
- **Method:** five freshly trained bidirectional-GRU parsers; 10000 examples, 8 epochs; generated fact and query strings use held-out wording. Source IDs and dates are parsed separately by explicit rules.
- **Fact-field parser accuracy:** 0.977 ± 0.001.
- **Date/source extraction accuracy:** 1.000 ± 0.000; coverage 1.000 ± 0.000.
- **Query field accuracy:** 1.000 ± 0.000.

| Memory | Exact answer from parser+routed memory | Supported-scope exact | State B | Memory ms |
|---|---:|---:|---:|---:|
| last_write | 0.200 ± 0.018 | 0.200 ± 0.018 | 1496 | 0.38 |
| temporal_v12_skip_missing | 0.555 ± 0.033 | 0.456 ± 0.036 | 616 | 1.23 |
| edrn_v11 | 0.250 ± 0.040 | 0.250 ± 0.040 | 2441 | 5.15 |
| sgtm_v02 | 0.370 ± 0.057 | 0.370 ± 0.057 | 2841 | 5.96 |

## Slice accuracy

| Memory | stale dated | unknown collusion | trusted collusion | stale undated | source churn |
|---|---:|---:|---:|---:|---:|
| last_write | 0.00 | 0.00 | 0.03 | 0.03 | 0.95 |
| temporal_v12_skip_missing | 0.93 | 0.00 | 0.05 | n/a | 0.85 |
| edrn_v11 | 0.12 | 0.93 | 0.17 | 0.03 | 0.00 |
| sgtm_v02 | 0.72 | 0.93 | 0.17 | 0.03 | 0.00 |

- **Interpretation:** The value answer is retrieved exactly after the learned parser maps text to a finite fact slot. This tests a trained front end and memory, not an autoregressive answer decoder.
- **Limitations:** Controlled finite-vocabulary text; relation and entity labels are known.; Source ID and date use hand-coded extraction, not the learned GRU; dates use four formats.; Exact answer metric is symbolic value retrieval; no byte decoder or language-model baseline.; The parser is trained from generated canonical templates; this is not open-domain text understanding.
- **Decision:** Continue to a byte decoder only if parser and metadata extraction gates are met and SGTM improves on EDRN in the stale-dated slice without excessive overall harm.
- **Raw:** `results/raw/M03-SGTM-NEURAL-TEXT-INTERFACE-V01_V01.json`
