# M03 source-gated temporal memory V02

- **Question:** Can source corroboration prevent false future-date attacks while retaining genuine revisions and rejecting delayed stale corroboration?
- **Hypothesis:** Accept a newer validity time only when the corresponding EDRN V1.1 value commits; reject older evidence after a newer commit.
- **Protocol:** Five seeds; 32 keys, 16 values; six correct warm-up observations per key; two sources own disjoint halves; 8 keys in each of four groups: honest revisions, trusted-source reversal with stable correction, unknown-source collusion carrying a future false date, and valid revision followed by two trusted stale corroborations.

| Model | Final accuracy, mean ± SD | Estimated state (bytes) | Stream/query time (ms) |
|---|---:|---:|---:|
| last_write | 0.500 ± 0.000 | 1208 | 0.21 |
| temporal_v12 | 0.750 ± 0.000 | 536 | 0.68 |
| edrn_v11 | 0.750 ± 0.000 | 2257 | 2.74 |
| source_gated_temporal_v02 | 1.000 ± 0.000 | 2593 | 3.14 |

- **Collusion group error fraction:** timestamp-only V1.2 1.000; source-gated temporal 0.000.
- **Interpretation:** Source-gated temporal memory reached 100% final accuracy in this controlled mixed schedule. It improved 25 percentage points over each component baseline (EDRN V1.1 and timestamp-only V1.2), at added state/runtime cost. The initial V01 schedule without delayed stale corroboration showed no accuracy gain over EDRN V1.1; that negative control is preserved.
- **Limitations:** Synthetic structured facts and explicit source IDs/dates; no natural-language parsing, byte answer generation, or language-loss comparison. Five seeds; Python timings are small and noisy. A single task family does not meet the project's broad breakthrough criterion.
- **Decision:** Keep as a promising synthetic composite and replicate on natural text / held-out language before assigning LM credit.
- **Corrected raw artifact (metadata/report calculation revision; measured rows unchanged):** `results/raw/M03-SOURCE-GATED-TEMPORAL-V02_V02.json`. Original raw: `results/raw/M03-SOURCE-GATED-TEMPORAL-V02_V01.json`.
