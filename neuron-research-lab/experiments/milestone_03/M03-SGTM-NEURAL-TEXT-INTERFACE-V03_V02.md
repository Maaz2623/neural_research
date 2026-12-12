# M03 SGTM neural text interface V03

- **Question:** Can a trained fact/query parser feed SGTM on held-out generated wording while preserving its stale-evidence advantage?
- **Protocol:** Five independent parser/data seeds [18013, 18023, 18041, 18043, 18047]; each parser trained on 10,000 examples for 8 epochs (batch 128, AdamW LR 0.002); bidirectional GRU with 48-dimensional embedding/hidden state and four classification heads, **39,082 parameters**. Evaluation uses five held-out fact forms and three query forms; dates/source IDs are extracted separately by a fixed rule parser supporting four date formats. Forty keys split across five eight-key stress slices.
- **Fact-field accuracy:** 0.956 ± 0.013; query-field accuracy 0.905 ± 0.110. Date/source extraction accuracy and coverage were each 1.000 ± 0.000.

| Memory | Exact value-answer accuracy | Date-supported exact | State B | Memory time ms |
|---|---:|---:|---:|---:|
| last_write | 0.190 ± 0.052 | 0.190 ± 0.052 | 1496 | 0.37 |
| temporal_v12_skip_missing | 0.480 ± 0.093 | 0.419 ± 0.090 | 616 | 1.23 |
| edrn_v11 | 0.265 ± 0.022 | 0.265 ± 0.022 | 2441 | 4.54 |
| sgtm_v02 | 0.355 ± 0.060 | 0.355 ± 0.060 | 2841 | 4.69 |

| Memory | stale dated | unknown collusion | trusted collusion | stale undated | source churn |
|---|---:|---:|---:|---:|---:|
| last_write | 0.00 | 0.10 | 0.10 | 0.03 | 0.72 |
| temporal_v12_skip_missing | 0.72 | 0.12 | 0.10 | n/a | 0.72 |
| edrn_v11 | 0.05 | 0.88 | 0.38 | 0.03 | 0.00 |
| sgtm_v02 | 0.50 | 0.88 | 0.38 | 0.03 | 0.00 |

- **Paired SGTM minus EDRN gain:** +9.00 ± 6.02 percentage points; positive on 5/5 seeds.
**Ten-seed combined comparison plot:** `results/plots/M03-SGTM-NEURAL-TEXT-INTERFACE-V02_V02.svg`.

- **Interpretation:** This is a text-mediated retrieval gain, not answer generation: the memory returns a categorical value and exact string scoring is applied. Source/date extraction is hand-coded; the learned GRU handles fact/query fields only. On the stale-dated slice SGTM gains, while trusted collusion, missing dates, and source churn remain failure modes.
- **Limitations:** Finite generated vocabulary, rule-based date/source extraction, no autoregressive byte decoder, and no natural-corpus language-loss comparison. Five seeds; V02/V03 are separate seed blocks.
- **Decision:** Keep SGTM as a candidate for byte-answer integration; do not award language-model progress credit until byte generation and matched GRU/replay controls show gains.
- **Corrected raw (adds environment and explicit parser seeds; measurements unchanged):** `results/raw/M03-SGTM-NEURAL-TEXT-INTERFACE-V03_V02.json`; original: `...V01.json`.
