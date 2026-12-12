# M03 SGTM neural text interface V02

- **Question:** Can a trained fact/query parser feed SGTM on held-out generated wording while preserving its stale-evidence advantage?
- **Protocol:** Five independent parser/data seeds [17011, 17021, 17027, 17029, 17033]; each parser trained on 10,000 examples for 8 epochs (batch 128, AdamW LR 0.002); bidirectional GRU with 48-dimensional embedding/hidden state and four classification heads, **39,082 parameters**. Evaluation uses five held-out fact forms and three query forms; dates/source IDs are extracted separately by a fixed rule parser supporting four date formats. Forty keys split across five eight-key stress slices.
- **Fact-field accuracy:** 0.961 ± 0.015; query-field accuracy 0.960 ± 0.038. Date/source extraction accuracy and coverage were each 1.000 ± 0.000.

| Memory | Exact value-answer accuracy | Date-supported exact | State B | Memory time ms |
|---|---:|---:|---:|---:|
| last_write | 0.175 ± 0.035 | 0.175 ± 0.035 | 1496 | 0.52 |
| temporal_v12_skip_missing | 0.480 ± 0.033 | 0.381 ± 0.041 | 616 | 2.37 |
| edrn_v11 | 0.300 ± 0.047 | 0.300 ± 0.047 | 2441 | 8.35 |
| sgtm_v02 | 0.385 ± 0.052 | 0.385 ± 0.052 | 2841 | 8.21 |

| Memory | stale dated | unknown collusion | trusted collusion | stale undated | source churn |
|---|---:|---:|---:|---:|---:|
| last_write | 0.03 | 0.00 | 0.03 | 0.03 | 0.80 |
| temporal_v12_skip_missing | 0.78 | 0.00 | 0.00 | n/a | 0.75 |
| edrn_v11 | 0.10 | 0.95 | 0.25 | 0.17 | 0.03 |
| sgtm_v02 | 0.53 | 0.95 | 0.25 | 0.17 | 0.03 |

- **Paired SGTM minus EDRN gain:** +8.50 ± 1.37 percentage points; positive on 5/5 seeds.
- **Interpretation:** This is a text-mediated retrieval gain, not answer generation: the memory returns a categorical value and exact string scoring is applied. Source/date extraction is hand-coded; the learned GRU handles fact/query fields only. On the stale-dated slice SGTM gains, while trusted collusion, missing dates, and source churn remain failure modes.
- **Limitations:** Finite generated vocabulary, rule-based date/source extraction, no autoregressive byte decoder, and no natural-corpus language-loss comparison. Five seeds; V02/V03 are separate seed blocks.
- **Decision:** Keep SGTM as a candidate for byte-answer integration; do not award language-model progress credit until byte generation and matched GRU/replay controls show gains.
- **Corrected raw (adds environment and explicit parser seeds; measurements unchanged):** `results/raw/M03-SGTM-NEURAL-TEXT-INTERFACE-V02_V02.json`; original: `...V01.json`.
