# Unknown-rate top-2 memory with corrected event semantics

**Completed:** 2026-12-04  
**Milestone:** 3 — Continuous learning / changing relationships  
**Result:** Corrected calibration and compressed memory passed predeclared criteria.

## Important model correction

The M08 stream generator chooses one of three mutually exclusive event types: revision with probability r (latent value changes and is observed cleanly), corruption with probability n (latent value stays fixed and a different symbol is observed), or unchanged clean observation with probability 1-r-n.

The earlier V0.1 full posterior and top-2 V0.3 instead applied a latent transition and observation corruption as independent sequential channels. They were exact/approximate for that alternate process, not for the M08 generator. The V01 unlabeled-calibration run used a lag formula derived for the independent-channel model and failed its rate-error criterion; its raw result is preserved at results/raw/M08-UNKNOWN-RATE-TOP2-V01_20261204_132507.json.

The corrected filter treats each event as a single joint transition-observation. For previous latent value u, new latent value z and observed symbol y:

- If z=y=u, probability is 1-r-n.
- If z=y and z differs from u, probability is r/(V-1).
- If z=u and y differs from z, probability is n/(V-1).
- Otherwise probability is zero.

The previous V01 benchmark measurements remain empirical measurements on shared streams, so the paired top-2 versus BRN score differences remain measurements. Their “exact posterior” interpretation is invalid; V0.2 below is the correctly specified full-posterior reference.

## Unlabeled calibration

Calibration used separate streams (5 calibration seeds × 8 episodes per access/profile condition). No true-state labels or evaluation data were used by the estimator. For each key it counted matching observations at lags one and two, then fit r and n by grid search against the exclusive-event model’s predicted match probabilities. The closed-form lag probabilities were checked against explicit transition/emission matrix multiplication; maximum discrepancy was below 1e-10.

| Access / profile | True r,n (for evaluation audit) | Estimated r,n |
|---|---:|---:|
| Uniform / slow revision | 0.10, 0.40 | 0.110, 0.388 |
| Uniform / balanced revision | 0.25, 0.40 | 0.268, 0.380 |
| Zipf α=1.1 / slow revision | 0.10, 0.40 | 0.110, 0.394 |
| Zipf α=1.1 / balanced revision | 0.25, 0.40 | 0.248, 0.396 |

Maximum absolute rate error was 0.020. Evaluation used a separate 10-seed block, 20 episodes per seed and condition, with two interleaved timing passes.

## Fresh evaluation comparison

| Access / profile | Last-write | Sparse BRN (oracle rates) | Joint top-2 (oracle rates) | Joint top-2 (estimated rates) | Joint exact (oracle rates) |
|---|---:|---:|---:|---:|---:|
| Uniform / slow | 60.42% ± 1.81 pp | 75.30% ± 0.81 pp | 76.52% ± 0.77 pp | **76.45% ± 0.95 pp** | 79.26% ± 0.66 pp |
| Uniform / balanced | 59.66% ± 1.03 pp | 63.20% ± 1.51 pp | 63.48% ± 1.55 pp | **63.48% ± 1.56 pp** | 63.43% ± 1.41 pp |
| Zipf / slow | 55.74% ± 1.62 pp | 60.68% ± 1.56 pp | 63.61% ± 1.46 pp | **63.68% ± 1.53 pp** | 64.63% ± 1.55 pp |
| Zipf / balanced | 54.31% ± 1.34 pp | 54.09% ± 0.76 pp | 56.34% ± 1.09 pp | **56.34% ± 1.09 pp** | 56.48% ± 1.23 pp |

![Unknown-rate results under uniform and Zipf access](../../results/plots/M08-UNKNOWN-RATE-TOP2-V02-JOINT_20261204.svg)

The estimated-rate top-2 filter was never more than **0.063 pp below** the oracle-rate joint top-2; the largest absolute difference was 0.071 pp. Its rate inputs were learned only from calibration streams. It used 1,234 B and stayed within 1.2× the oracle BRN median update time in all four conditions. All predeclared checks passed after explicitly auditing the state-budget field.

On slow revisions, estimated joint top-2 exceeded known-rate BRN by +1.15 pp under uniform access and +3.00 pp under Zipf access. On balanced revisions, its differences were +0.28 and +2.25 pp. These are task-specific synthetic memory comparisons; this experiment includes no RNN/GRU/Transformer or language modeling.

## Decision

Keep the joint-event posterior as the correctly specified reference and estimated-rate top-2 as the compact online candidate. Preserve the failed V01 estimator as a negative result: it shows that assuming independent event channels biases rates. The new calibration method currently depends on stationary, symmetric transitions and enough per-key observations; it is not a general rate learner.

Next test calibration robustness with fewer calibration events, a second Zipf exponent, and changing rates after calibration. Do not let the estimator see evaluation truths. Only after this holds should rate adaptation be tested online.

## Reproduction

- Config: experiment_configs/m08_unknown_rate_top2_v02.json
- Runner: scripts/run_m08_unknown_rate_top2_v02.py
- Corrected raw: results/raw/M08-UNKNOWN-RATE-TOP2-V02-JOINT_20261204_133246.json
- V01 failed attempt raw: results/raw/M08-UNKNOWN-RATE-TOP2-V01_20261204_132507.json
- Correct dense/compressed event models: architectures/experimental/exclusive_event_posterior_memory_v02.py
- Graph: results/plots/M08-UNKNOWN-RATE-TOP2-V02-JOINT_20261204.svg
