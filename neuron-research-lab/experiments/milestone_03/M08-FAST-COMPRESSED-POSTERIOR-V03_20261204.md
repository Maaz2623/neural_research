# Fast compressed event posterior V0.3

**Completed:** 2026-12-04  
**Milestone:** 3 — Continuous learning / changing relationships  
**Result:** Optimization target passed; predictions and accuracy preserved exactly.

## Hypothesis

V0.2 used dictionaries, sets, and value-space scans even though the uniform-residual representation makes only the previous top-K values and current observation distinct after an update. Computing only those candidates should reduce per-event overhead without changing the algorithm.

## Method

V0.3 keeps the same top-K probabilities and residual mass as V0.2. It applies the same affine transition and observation emission, updates the K retained values plus the current observation if new, then retains the K largest candidates. All other values remain tied and their combined probability is residual mass.

Paired benchmark: five fresh seeds × 40 episodes, 64 keys, 16 values, 512 events, high-noise/slow-revision profile. V0.2 and V0.3 saw identical events. Before timing, exact replay on 300 events / 8 keys gave zero query mismatches for both K=2 and K=4.

## Results

| Method | Accuracy ± SD | State estimate | Update time/episode |
|---|---:|---:|---:|
| Last-write | 60.47% ± 1.47 pp | 8,151 B | 0.44 ms |
| Sparse BRN V10 | 75.55% ± 0.94 pp | 1,250 B | 3.34 ms |
| Exact posterior | 78.13% ± 0.51 pp | 4,297 B | 4.99 ms |
| V0.2 top-2 | 76.27% ± 0.54 pp | 1,234 B | 5.31 ms |
| V0.3 top-2 | 76.27% ± 0.54 pp | 1,234 B | 3.66 ms |
| V0.2 top-4 | 78.04% ± 0.52 pp | 1,874 B | 6.72 ms |
| V0.3 top-4 | 78.04% ± 0.52 pp | 1,874 B | 4.81 ms |

![Fast compressed posterior comparison](../../results/plots/M08-FAST-COMPRESSED-POSTERIOR-V03_20261204.svg)

V0.3 preserved accuracy exactly on every seed. Mean update time fell by **31.1% for top-2** and **28.4% for top-4**, both above the predeclared 25% target. Top-2 is now close to BRN's update time, uses similar state, and averaged +0.72 pp over BRN (4/5 seed wins). Top-4 averaged +2.49 pp over BRN (5/5 seeds) and remains near exact-posterior accuracy, but takes more time than BRN.

This is a successful implementation optimization on this CPU/runtime. It does not make the new memory representation faster than simple last-write storage, and it is not a language-model result.

## Decision

Keep V0.3 and preserve V0.2. Next apply profiling and algebraic/vectorized optimization to the remaining K-candidate update, then compare under equal update-time and equal-state budgets across more than one profile. Keep exact posterior, BRN, last-write, and fixed event memory as controls.

## Reproduction

- Config: experiment_configs/m08_fast_compressed_posterior_v03.json
- Runner: scripts/run_m08_fast_compressed_posterior_v03.py
- Raw: results/raw/M08-FAST-COMPRESSED-POSTERIOR-V03_20261204_130629.json
- Architecture: architectures/experimental/compressed_event_posterior_memory_v03.py
- Graph: results/plots/M08-FAST-COMPRESSED-POSTERIOR-V03_20261204.svg


## Retrospective model-specification correction — 2026-12-04

The M08 event generator makes revision, corruption, and clean repetition mutually exclusive branches. The full posterior V0.1 and compressed V0.3 filters used here assume independent sequential transition and emission channels. Their models were therefore misspecified for these streams. Historical accuracy, timing, and paired comparisons remain the measurements from the recorded methods on identical streams; however, V0.1 must not be called the exact posterior for this generator or an accuracy ceiling. The corrected exclusive-event filter and calibration are documented in `M08-UNKNOWN-RATE-TOP2-V02-JOINT_20261204.md` and `architectures/experimental/exclusive_event_posterior_memory_v02.py`. Reproduce prior top-2 wins with the corrected joint-event model before attributing them to likelihood-model quality.
