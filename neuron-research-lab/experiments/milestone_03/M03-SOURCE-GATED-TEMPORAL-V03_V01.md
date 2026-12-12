# M03 source-gated temporal memory V01

- **Question:** Can source corroboration prevent false future-date attacks while retaining genuine revisions?
- **Hypothesis:** Accept a newer validity time only when the corresponding EDRN V1.1 value commits.
- **Protocol:** Five seeds; 32 keys and 16 values; two trusted source owners with disjoint warm-up facts; twelve honest revisions; twelve trusted-source reversals with stable corrections; twelve unknown-source colluding false claims carrying future dates; twelve keys with a true update followed by two trusted but stale corroborations. All methods receive the same structured stream.

| Model | Final accuracy, mean ± SD | Estimated state (bytes) | Stream/query time (ms) |
|---|---:|---:|---:|
| last_write | 0.500 ± 0.000 | 1784 | 0.30 |
| temporal_v12 | 0.750 ± 0.000 | 696 | 0.95 |
| edrn_v11 | 0.750 ± 0.000 | 2625 | 4.00 |
| source_gated_temporal_v03 | 1.000 ± 0.000 | 3089 | 4.18 |

- **Collusion slice:** TVM V1.2 made 1.500 error fraction; source-gated V0.1 made 0.000.
- **Interpretation:** See raw results by seed. This evaluates a hand-composed source gate on synthetic structured facts only.
- **Limitations:** No natural-language parser, byte answer generation, or broad compute match; five seeds and Python microtimings.
- **Decision:** Retain only if the hybrid improves accuracy over both component baselines without unacceptable latency/state costs; no language-model credit from this synthetic gate.
- **Raw:** `results/raw/M03-SOURCE-GATED-TEMPORAL-V03_V01.json`
