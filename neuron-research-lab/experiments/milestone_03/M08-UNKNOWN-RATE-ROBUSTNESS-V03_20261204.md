# Unknown-rate calibration robustness: sample size and key skew

**Completed:** 2026-12-04  
**Milestone:** 3 — Continuous learning / changing relationships  
**Result:** Two calibration episodes per seed were sufficient for every tested access/profile condition.

## Question and setup

How much unlabeled calibration data does the corrected exclusive-event estimator need, and does it remain useful under stronger key-access skew?

We used calibration sizes of 1, 2, 4, and 8 episodes per calibration seed (five disjoint calibration seeds), then froze the estimates. The access patterns were uniform, Zipf α=1.1, and Zipf α=1.5. Each was tested under high-noise/slow-revision and high-noise/balanced-revision rates. Evaluation used a separate 10-seed block with 20 episodes per seed/condition; exactly the same held-out episodes were reused across calibration sizes.

Comparators: last-write, known-rate sparse BRN, known-rate dense joint posterior, oracle-rate joint top-2, and estimated-rate joint top-2 at each calibration size. Timing is descriptive (one interleaved pass), not part of the calibration-size success rule.

## Predeclared rule

For a calibration size to pass, every condition must have:

- Maximum absolute error ≤0.05 for both revision and corruption rates.
- No more than 2 percentage points of accuracy loss versus oracle-rate joint top-2.
- Estimated state ≤1,500 B.

## Calibration estimates

Rates below are estimated from two calibration episodes per seed (10 calibration streams per condition):

| Access / profile | True revision/noise | Estimated revision/noise |
|---|---:|---:|
| Uniform / slow revision | 0.10 / 0.40 | 0.116 / 0.396 |
| Uniform / balanced revision | 0.25 / 0.40 | 0.232 / 0.428 |
| Zipf α=1.1 / slow revision | 0.10 / 0.40 | 0.116 / 0.392 |
| Zipf α=1.1 / balanced revision | 0.25 / 0.40 | 0.268 / 0.392 |
| Zipf α=1.5 / slow revision | 0.10 / 0.40 | 0.080 / 0.408 |
| Zipf α=1.5 / balanced revision | 0.25 / 0.40 | 0.244 / 0.404 |

## Held-out results

| Access / profile | Last-write | BRN known rates | Top-2 oracle rates | Top-2, 2 calibration episodes/seed | Top-2, 8 episodes/seed |
|---|---:|---:|---:|---:|---:|
| Uniform / slow | 59.88% ± 0.91 pp | 75.78% ± 0.72 pp | 76.56% ± 0.57 pp | 76.38% ± 0.60 pp | 76.54% ± 0.60 pp |
| Uniform / balanced | 59.82% ± 1.04 pp | 63.29% ± 1.13 pp | 63.65% ± 1.18 pp | 63.65% ± 1.08 pp | 63.65% ± 1.18 pp |
| Zipf α=1.1 / slow | 54.17% ± 0.92 pp | 60.30% ± 1.21 pp | 62.58% ± 1.33 pp | 62.62% ± 1.32 pp | 62.59% ± 1.31 pp |
| Zipf α=1.1 / balanced | 55.05% ± 1.14 pp | 54.94% ± 1.30 pp | 56.91% ± 1.06 pp | 56.95% ± 1.07 pp | 56.95% ± 1.07 pp |
| Zipf α=1.5 / slow | 41.67% ± 0.81 pp | 45.33% ± 0.80 pp | 46.57% ± 0.77 pp | 46.60% ± 0.71 pp | 46.54% ± 0.77 pp |
| Zipf α=1.5 / balanced | 41.50% ± 1.24 pp | 41.46% ± 1.51 pp | 43.07% ± 1.20 pp | 42.97% ± 1.22 pp | 42.97% ± 1.22 pp |

![Calibration-size accuracy by access and event profile](../../results/plots/M08-UNKNOWN-RATE-ROBUSTNESS-V03_20261204.svg)

Two episodes per seed passed all six conditions. Across conditions, its worst rate error was 0.028 and its maximum one-sided accuracy loss versus oracle top-2 was 0.18 pp. One episode per seed passed five of six; it failed only uniform/balanced revision, where rate error was 0.066. Four and eight episodes also passed.

Top-2 estimated state was 1,234 B at every calibration size, versus 1,250 B for sparse BRN. With two calibration episodes per seed, median update time ranged from 2.248–3.263 ms for top-2 and 2.246–3.224 ms for BRN across the six conditions. This was one timing pass and is descriptive, not a selection criterion. Zipf α=1.5 exposed a coverage effect: only about 69.4–69.8% of keys appeared in an episode, versus 100% for uniform access. Lower all-key accuracy there reflects many unseen keys as well as retrieval quality; the raw file also contains all-key/seen-key data.

## Decision

For this stationary synthetic generator, the rate estimator is calibration-efficient: 10 independent calibration streams of 512 events each were enough for the tested profiles/access patterns. One calibration episode per seed was not reliable in every condition. The two-lag estimator is now supported across uniform, Zipf 1.1, and Zipf 1.5 access; it is not yet tested under rate changes after calibration.

Next introduce a rate shift after the calibration set is frozen. Compare frozen estimated rates, oracle phase rates, and an online estimator; report performance separately before and after the shift. Keep the current known-rate results as controls.

## Reproduction

- Config: experiment_configs/m08_unknown_rate_robustness_v03.json
- Runner: scripts/run_m08_unknown_rate_robustness_v03.py
- Raw: results/raw/M08-UNKNOWN-RATE-ROBUSTNESS-V03_20261204_134337.json
- Graph: results/plots/M08-UNKNOWN-RATE-ROBUSTNESS-V03_20261204.svg
- Joint-event architecture/calibrator foundations: architectures/experimental/exclusive_event_posterior_memory_v02.py
