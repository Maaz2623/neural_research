# M10-LEARNED-ADDRESS-COMPARISON-V09

Three paired fresh seeds; 274 closed-set memory keys; 26 held-out prompts from 13 identities; 600 matched optimizer updates and batch size 16. Chance is 1/274 = 0.0036. The classifier predicts one of the fixed keys; cross-attention scores each prompt against candidate key strings.

| Architecture | Train accuracy | Held-out accuracy | Train seconds | Peak RSS | Parameters |
|---|---:|---:|---:|---:|---:|
| classifier | 0.0216 ± 0.0050 | 0.0000 ± 0.0000 | 1.7410 ± 0.4573 | 316151125.3333 ± 14739409.9481 | 17,266 |
| cross_attention | 0.3869 ± 0.4560 | 0.2179 ± 0.3109 | 218.8214 ± 4.1440 | 665458005.3333 ± 3569222.3739 | 33,249 |

Cross-attention shuffled-key control: 0.0256 ± 0.0444. Lexical oracle ceiling: 26/26 (100%); deterministic, not learned. Classifier has no meaningful shuffled-key control because it directly predicts closed-set IDs, so it is not a dynamically extensible memory retriever.

Decision/next: no reliable lightweight advantage; inspect seed-level scores and query encoding before another language integration attempt.

Raw: `results\raw\M10-LEARNED-ADDRESS-COMPARISON-V09_20261214_222250.json`
Runner/config: `scripts/run_m10_learned_address_comparison_v09.py`, `experiment_configs/m10_learned_address_comparison_v09.json`
