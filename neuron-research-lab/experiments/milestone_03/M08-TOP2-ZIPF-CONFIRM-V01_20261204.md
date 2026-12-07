# Top-2 V0.3 under Zipf-skewed key access

**Completed:** 2026-12-04  
**Milestone:** 3 — Continuous learning / changing relationships  
**Predeclared matched-budget criterion:** Passed.

## Question and protocol

Does the top-2 V0.3 advantage survive when some keys are accessed much more often than others? Key access followed a Zipf distribution with α=1.1 over 64 keys. We used two revision/noise profiles, 10 fresh seeds × 30 episodes/profile, 16 values, and 512 updates per episode. Methods saw identical generated streams. Timing used three interleaved passes with event creation outside the timed loop.

The predeclared criteria were unchanged from the uniform-access comparison: on slow revisions top-2 must gain ≥1 pp over known-rate sparse BRN and be positive on ≥8/10 seeds; balanced-revision loss must be ≤1 pp; estimated state ≤1,500 B; median update time ≤1.15× BRN.

## Results

| Method | Slow revision accuracy ± SD | Balanced revision accuracy ± SD | State | Slow median update |
|---|---:|---:|---:|---:|
| Last-write | 54.08% ± 1.17 pp | 54.91% ± 0.96 pp | 7,624 B | 0.221 ms |
| Sparse BRN V10 | 60.07% ± 0.97 pp | 53.87% ± 1.33 pp | 1,250 B | 2.708 ms |
| Online BRN V11 | 60.06% ± 0.94 pp | 52.44% ± 1.10 pp | 1,250 B | 3.764 ms |
| Two-hit memory | 58.22% ± 0.93 pp | 44.67% ± 1.13 pp | 786 B | 0.454 ms |
| Exact posterior | 63.39% ± 1.01 pp | 56.52% ± 1.11 pp | 4,297 B | 4.070 ms |
| **Top-2 V0.3** | **62.59% ± 0.87 pp** | **56.49% ± 1.08 pp** | **1,234 B** | 2.820 ms |
| Top-4 V0.3 | 63.38% ± 1.01 pp | 56.52% ± 1.11 pp | 1,874 B | 3.890 ms |

![Zipf-skewed comparison](../../results/plots/M08-TOP2-ZIPF-CONFIRM-V01_20261204.svg)

## Outcome

Top-2 passed all predeclared conditions:

- Slow-revision gain over BRN: **+2.53 pp**, paired SD 1.14 pp, positive on **10/10 seeds**.
- Balanced-revision guard: **+2.62 pp**, paired SD 0.75 pp.
- State: **1,234 B** versus BRN’s 1,250 B.
- Slow-revision median update time: **2.820 ms** versus 2.708 ms for BRN (**1.041×**, under the 1.15× limit).

Top-2 also exceeded last-write by 8.51 pp on slow revisions. On balanced revisions, last-write was 54.91%, sparse BRN 53.87%, and top-2 56.49%. Top-4 nearly matched the exact posterior but exceeded the top-2 state budget.

Every method saw the same key-access coverage: about 91% of keys were observed within an episode. Overall accuracy includes all 64 queried keys; seen-key accuracy is also logged separately to distinguish retrieval from missing-key coverage. For top-2, seen-key accuracy was 68.76% (slow) and 61.88% (balanced), compared with BRN’s 66.01% and 59.00%.

## Decision and scope

The top-2 matched-budget result now holds across uniform access and Zipf-skewed access, each on fresh seed blocks with the same criteria. This is a strengthened result for the specified synthetic relational-memory task. It does not establish superiority on arbitrary memory distributions, neural sequence modeling, or language generation. Revision and noise rates are still supplied to the Bayesian methods.

Next investigate unknown revision/noise rates with training-only calibration, while keeping the known-rate results as a separate track. Then test a second access skew and value-space size. Preserve these stream definitions and all baseline results unchanged.

## Reproduction

- Config: experiment_configs/m08_top2_zipf_confirm_v01.json
- Runner: scripts/run_m08_top2_zipf_confirm_v01.py
- Raw: results/raw/M08-TOP2-ZIPF-CONFIRM-V01_20261204_131800.json
- Plot: results/plots/M08-TOP2-ZIPF-CONFIRM-V01_20261204.svg
- Architecture: architectures/experimental/compressed_event_posterior_memory_v03.py


## Retrospective model-specification correction — 2026-12-04

The M08 event generator makes revision, corruption, and clean repetition mutually exclusive branches. The full posterior V0.1 and compressed V0.3 filters used here assume independent sequential transition and emission channels. Their models were therefore misspecified for these streams. Historical accuracy, timing, and paired comparisons remain the measurements from the recorded methods on identical streams; however, V0.1 must not be called the exact posterior for this generator or an accuracy ceiling. The corrected exclusive-event filter and calibration are documented in `M08-UNKNOWN-RATE-TOP2-V02-JOINT_20261204.md` and `architectures/experimental/exclusive_event_posterior_memory_v02.py`. Reproduce prior top-2 wins with the corrected joint-event model before attributing them to likelihood-model quality.
