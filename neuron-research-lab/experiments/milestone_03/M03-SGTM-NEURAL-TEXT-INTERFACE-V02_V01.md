# M03 SGTM neural text interface V01

- **Question:** Can a trained text parser plus explicit source/date extraction preserve SGTM benefits on held-out fact and query templates?
- **Method:** five freshly trained bidirectional-GRU parsers; 10000 examples, 8 epochs; generated fact and query strings use held-out wording. Source IDs and dates are parsed separately by explicit rules.
- **Fact-field parser accuracy:** 0.961 ± 0.015.
- **Date/source extraction accuracy:** 1.000 ± 0.000; coverage 1.000 ± 0.000.
- **Query field accuracy:** 0.960 ± 0.038.

| Memory | Exact answer from parser+routed memory | Supported-scope exact | State B | Memory ms |
|---|---:|---:|---:|---:|
| last_write | 0.175 ± 0.035 | 0.175 ± 0.035 | 1496 | 0.52 |
| temporal_v12_skip_missing | 0.480 ± 0.033 | 0.381 ± 0.041 | 616 | 2.37 |
| edrn_v11 | 0.300 ± 0.047 | 0.300 ± 0.047 | 2441 | 8.35 |
| sgtm_v02 | 0.385 ± 0.052 | 0.385 ± 0.052 | 2841 | 8.21 |

## Slice accuracy

| Memory | stale dated | unknown collusion | trusted collusion | stale undated | source churn |
|---|---:|---:|---:|---:|---:|
| last_write | 0.03 | 0.00 | 0.03 | 0.03 | 0.80 |
| temporal_v12_skip_missing | 0.78 | 0.00 | 0.00 | n/a | 0.75 |
| edrn_v11 | 0.10 | 0.95 | 0.25 | 0.17 | 0.03 |
| sgtm_v02 | 0.53 | 0.95 | 0.25 | 0.17 | 0.03 |

- **Interpretation:** The value answer is retrieved exactly after the learned parser maps text to a finite fact slot. This tests a trained front end and memory, not an autoregressive answer decoder.
- **Limitations:** Controlled finite-vocabulary text; relation and entity labels are known.; Source ID and date use hand-coded extraction, not the learned GRU; dates use four formats.; Exact answer metric is symbolic value retrieval; no byte decoder or language-model baseline.; The parser is trained from generated canonical templates; this is not open-domain text understanding.
- **Decision:** Continue to a byte decoder only if parser and metadata extraction gates are met and SGTM improves on EDRN in the stale-dated slice without excessive overall harm.
- **Raw:** `results/raw/M03-SGTM-NEURAL-TEXT-INTERFACE-V02_V01.json`
