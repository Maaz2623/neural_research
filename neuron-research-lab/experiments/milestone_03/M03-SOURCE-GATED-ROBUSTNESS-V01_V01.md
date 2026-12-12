# M03 source-gated temporal robustness V01

| Model | Supported-scope accuracy mean ± SD | State (B) | Time (ms) |
|---|---:|---:|---:|
| last_write | 0.200 ± 0.000 | 1496 | 0.246 |
| temporal_v12_skip_missing | 0.500 ± 0.000 | 616 | 0.736 |
| edrn_v11 | 0.200 ± 0.000 | 2441 | 3.043 |
| sgtm_v02_missing_fallback | 0.400 ± 0.000 | 2841 | 3.832 |

**Plot:** `results/plots/M03-SOURCE-GATED-ROBUSTNESS-V01_V01.svg`

## Slice accuracy

| Model | stale trusted pair | unknown collusion | trusted collusion | missing-time stale pair | new-source churn |
|---|---:|---:|---:|---:|---:|
| last_write | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| temporal_v12_skip_missing | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 |
| edrn_v11 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| sgtm_v02_missing_fallback | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 |

- **Interpretation:** This is a boundary test of the synthetic composite. Trusted collusion and missing dates should expose irreducible or fallback weaknesses; new source IDs test whether trust can transfer. Timestamp-only missing-date aggregate excludes its unsupported slice.
- **Limitations:** Explicit structured metadata, five seeds, no natural-text answer evaluation.
- **Raw results:** `results/raw/M03-SOURCE-GATED-ROBUSTNESS-V01_V01.json`
