# Exact event posterior: fresh confirmation and compression

**Completed:** 2026-12-04  
**Milestone:** 3 — Continuous learning / changing relationships  
**Decision:** Fresh-seed accuracy gain confirmed; compression reduces state, but Python update time remains higher.

## Goal

Confirm the exact event-posterior gain on an untouched seed block in the high-noise, slow-revision profile. Then test top-K posterior storage with uniform residual mass against the dense exact filter and memory baselines.

## Independent update validation

The exact filter was compared at every step of a seven-observation sequence with a separately written matrix-form recurrence. Maximum absolute posterior error stayed below 2×10⁻⁶. Top-2 and top-4 compressed states were checked on eleven observations each; total retained-plus-residual probability mass error was below 3×10⁻⁸. These checks ran outside the measured benchmark loop.

## Fresh-seed confirmation

Five new seeds × 40 episodes were used for each of two profiles. On high noise with slow revision, exact posterior reached **78.60% ± 2.06 pp**; known-rate sparse BRN reached **75.91% ± 1.79 pp**. The paired gain was **+2.70 pp**, positive on all 5 seeds, passing the predeclared +2 pp / 4-of-5 criterion.

Across the initial and fresh blocks (10 paired seeds total), exact posterior gained **+2.90 ± 0.57 pp** over known-rate BRN, positive on all 10 seeds.

## Compression comparison

| Method | Accuracy ± SD | State estimate | Update time/episode |
|---|---:|---:|---:|
| Last-write | 59.49% ± 1.37 pp | 8,151 B | 0.46 ms |
| Sparse BRN V10 | 75.91% ± 1.79 pp | 1,250 B | 3.71 ms |
| Online BRN V11 | 75.84% ± 1.86 pp | 1,250 B | 4.98 ms |
| Two-hit memory | 71.05% ± 1.45 pp | 786 B | 0.75 ms |
| Exact posterior | **78.60% ± 2.06 pp** | 4,297 B | 5.52 ms |
| Compressed top-2 | 76.88% ± 1.80 pp | 1,234 B | 5.58 ms |
| Compressed top-4 | 78.55% ± 2.04 pp | 1,874 B | 7.13 ms |

![Fresh-seed accuracy comparison](../../results/plots/M08-EXACT-POSTERIOR-CONFIRM-COMPRESS-V02_20261204.svg)

Top-2 used BRN-level state and scored 76.88% ± 1.80 pp: +0.19 pp over known-rate BRN, but −1.72 pp relative to exact. It failed the predeclared requirement of staying within 1 pp of exact. Top-4 used 1,874 B (56% less state than exact) and scored 78.55% ± 2.04 pp, only 0.02 pp below exact. Its update time was 7.13 ms/episode, slower than exact at 5.52 ms and sparse BRN at 3.71 ms.

These are Python CPU timings. A normalization diagnostic initially ran inside the timed loop; that run is preserved in raw history but not used for runtime conclusions. The corrected run below removes that overhead and runs mass checks separately.

The top-K approximation therefore preserves nearly all accuracy at K=4 while reducing storage, but it does not improve runtime. Top-2 reaches BRN-sized storage and remains slightly above BRN in mean accuracy on this block, though the difference is small and not positive on every seed.

## Scope and next

This is a synthetic associative-memory benchmark, not language modeling. It does not compare RNN, GRU, LSTM, or Transformer sequence learning. Bayesian methods receive the generator’s true revision/noise rates.

Keep exact posterior as the accuracy reference and top-2/top-4 as compressed candidates. Next optimize compressed updates and measure them again with equal-state and equal-time comparisons. Then vary value-space size and test unknown-rate settings before moving toward text.

## Reproduction

- Config: experiment_configs/m08_exact_event_posterior_compression_v02.json
- Runner: scripts/run_m08_exact_event_posterior_compression_v02.py
- Corrected raw results: results/raw/M08-EXACT-POSTERIOR-CONFIRM-COMPRESS-V02_20261204_125954.json
- Exact architecture: architectures/experimental/exact_event_posterior_memory_v01.py
- Compressed architecture: architectures/experimental/compressed_event_posterior_memory_v02.py
- Plot: results/plots/M08-EXACT-POSTERIOR-CONFIRM-COMPRESS-V02_20261204.svg


## Retrospective model-specification correction — 2026-12-04

The M08 event generator makes revision, corruption, and clean repetition mutually exclusive branches. The full posterior V0.1 and compressed V0.3 filters used here assume independent sequential transition and emission channels. Their models were therefore misspecified for these streams. Historical accuracy, timing, and paired comparisons remain the measurements from the recorded methods on identical streams; however, V0.1 must not be called the exact posterior for this generator or an accuracy ceiling. The corrected exclusive-event filter and calibration are documented in `M08-UNKNOWN-RATE-TOP2-V02-JOINT_20261204.md` and `architectures/experimental/exclusive_event_posterior_memory_v02.py`. Reproduce prior top-2 wins with the corrected joint-event model before attributing them to likelihood-model quality.
