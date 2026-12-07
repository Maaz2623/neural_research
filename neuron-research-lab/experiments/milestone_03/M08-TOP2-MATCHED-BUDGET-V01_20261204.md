# Top-2 posterior under matched state and runtime budgets

**Completed:** 2026-12-04  
**Milestone:** 3 — Continuous learning / changing relationships  
**Predeclared criterion:** Passed.

## Research question

Does fast compressed event-posterior memory V0.3 deliver a reliable accuracy gain over known-rate sparse BRN while staying within a similar storage and update-time budget?

## Protocol

Fresh paired benchmark: 10 seeds × 30 episodes for each of two profiles, 64 keys, 16 values, 512 events per episode. Methods: last-write, known-rate BRN V10, online-rate BRN V11, two-hit event memory, exact posterior, top-2 V0.3, and top-4 V0.3.

Update time was measured over three passes per paired episode. Methods were interleaved in shuffled order; event dictionaries and datasets were prepared outside the timed section. Each implementation was warmed up before measurement. We compare medians of per-episode update times.

## Predeclared success rule

Top-2 must beat known-rate BRN by at least 1 percentage point on high-noise/slow-revision streams, win on at least 8/10 seed means, lose no more than 1 point on the high-noise/balanced guard, use at most 1,500 B, and take at most 1.15× BRN's median update time.

## Results

| Profile | Method | Accuracy ± SD | State estimate | Median update time |
|---|---|---:|---:|---:|
| High noise, slow revisions | Last-write | 59.62% ± 0.87 pp | 8,150 B | 0.263 ms |
|  | Sparse BRN V10 | 75.12% ± 1.01 pp | 1,250 B | 3.014 ms |
|  | Online BRN V11 | 74.97% ± 1.02 pp | 1,250 B | 4.277 ms |
|  | Two-hit memory | 70.52% ± 1.17 pp | 786 B | 0.512 ms |
|  | Exact posterior | 78.04% ± 0.91 pp | 4,297 B | 4.752 ms |
|  | **Top-2 V0.3** | **76.13% ± 0.79 pp** | **1,234 B** | 3.185 ms |
|  | Top-4 V0.3 | 77.86% ± 0.87 pp | 1,874 B | 4.411 ms |
| High noise, balanced revisions | Last-write | 59.97% ± 0.83 pp | 8,151 B | 0.280 ms |
|  | Sparse BRN V10 | 63.23% ± 1.11 pp | 1,250 B | 3.252 ms |
|  | Online BRN V11 | 62.73% ± 1.01 pp | 1,250 B | 4.511 ms |
|  | Two-hit memory | 47.21% ± 0.96 pp | 786 B | 0.546 ms |
|  | Exact posterior | 63.53% ± 1.33 pp | 4,297 B | 4.931 ms |
|  | **Top-2 V0.3** | **63.36% ± 1.23 pp** | **1,234 B** | 3.407 ms |
|  | Top-4 V0.3 | 63.53% ± 1.33 pp | 1,874 B | 4.680 ms |

![Matched-budget comparison across both profiles](../../results/plots/M08-TOP2-MATCHED-BUDGET-V01_20261204.svg)

## Decision

Top-2 passed every predeclared condition on the slow-revision target:

- **+1.005 pp** versus known-rate BRN (paired SD 0.476 pp), positive on **10/10** seed means.
- Balanced-profile guard was **+0.125 pp** versus BRN.
- State was **1,234 B**, 16 B below BRN.
- Median update time was **1.057×** BRN, within the 1.15× limit.

This is a real, narrowly scoped win for top-2 V0.3 on the specified synthetic associative-memory setting under near-equal storage and runtime. It is not a universal neuron result. The mean balanced-profile difference is small and only positive on 5/10 seeds. Top-4 also improved over BRN on slow revisions (+2.73 pp, 10/10 seeds), but exceeded the state/runtime budget.

Last-write remains dramatically faster and uses more bytes under this Python object-size estimate, while achieving lower accuracy in these noisy profiles. Exact posterior is the accuracy reference but requires more state and time. No recurrent neural or language-model baseline was part of this protocol.

## Reproduction

- Config: experiment_configs/m08_top2_matched_budget_v01.json
- Runner: scripts/run_m08_top2_matched_budget_v01.py
- Raw: results/raw/M08-TOP2-MATCHED-BUDGET-V01_20261204_131259.json
- Plot: results/plots/M08-TOP2-MATCHED-BUDGET-V01_20261204.svg
- Implementation: architectures/experimental/compressed_event_posterior_memory_v03.py

## Next experiment

Independently reproduce this result with a new seed block and a second key-sampling regime. Then test whether top-2 continues to gain when rates are not supplied to the model. Keep the current benchmark and candidate intact; do not change the predeclared criteria after seeing confirmation results.


## Retrospective model-specification correction — 2026-12-04

The M08 event generator makes revision, corruption, and clean repetition mutually exclusive branches. The full posterior V0.1 and compressed V0.3 filters used here assume independent sequential transition and emission channels. Their models were therefore misspecified for these streams. Historical accuracy, timing, and paired comparisons remain the measurements from the recorded methods on identical streams; however, V0.1 must not be called the exact posterior for this generator or an accuracy ceiling. The corrected exclusive-event filter and calibration are documented in `M08-UNKNOWN-RATE-TOP2-V02-JOINT_20261204.md` and `architectures/experimental/exclusive_event_posterior_memory_v02.py`. Reproduce prior top-2 wins with the corrected joint-event model before attributing them to likelihood-model quality.
