# M08 — Exact event-posterior memory V0.1

**Completed:** 2026-12-04T07:21:52Z  
**Milestone:** 3 — Continuous learning / changing relationships  
**Status:** Predeclared balanced-noise criterion failed; exact update retained for further study.

## Question and design

Does exact Bayesian filtering under the synthetic generator improve recall over a sparse top-two BRN approximation? Each key has a latent value. At each observation, that value changes with probability r to a uniformly chosen different value; the emitted symbol is then corrupted with probability n to a uniformly chosen different symbol. The exact candidate keeps the full categorical posterior for each key.

Transition and emission are applied as separate operations:

`q_t(z) = (1-r) p_{t-1}(z) + r/(V-1) * sum_{u != z} p_{t-1}(u)`  
`p_t(z) ∝ q_t(z) * [1-n if z=y_t else n/(V-1)]`

The first observation uses a uniform latent prior and the same noise emission model. This differs from the previous one-candidate likelihood rule: evidence is accumulated over every possible latent value, not only one pending alternative.

We compared on the same generated streams: last-write; sparse BRN V10 with known rates; sparse BRN V11 with online noise-rate adjustment; two-hit event confirmation; and the exact posterior. Five profiles, five fresh seeds, 40 episodes per seed/profile, 64 keys, 16 values, and 512 updates per episode.

## Results

| Profile | Last-write | BRN V10 known rates | BRN V11 online rate | Two-hit event | Exact posterior |
|---|---:|---:|---:|---:|---:|
| low noise balanced revision | 94.91% ± 0.50 pp | 94.91% ± 0.50 pp | 94.91% ± 0.50 pp | 73.44% ± 1.19 pp | 94.91% ± 0.50 pp |
| moderate noise balanced revision | 80.04% ± 0.82 pp | 80.04% ± 0.82 pp | 80.04% ± 0.82 pp | 63.78% ± 0.76 pp | 80.04% ± 0.82 pp |
| high noise balanced revision | 60.42% ± 0.82 pp | 63.69% ± 0.80 pp | 62.68% ± 0.68 pp | 46.91% ± 0.76 pp | 64.09% ± 0.78 pp |
| high noise slow revision | 59.48% ± 0.40 pp | 74.79% ± 1.12 pp | 74.72% ± 1.09 pp | 70.26% ± 0.75 pp | 77.90% ± 0.83 pp |
| low noise frequent revision | 95.01% ± 0.58 pp | 95.01% ± 0.58 pp | 95.01% ± 0.58 pp | 57.66% ± 0.94 pp | 95.01% ± 0.58 pp |

![Accuracy comparison across five profiles](../../results/plots/M08-EXACT-EVENT-POSTERIOR-MEMORY-V01_20261204.svg)

## Predeclared criterion

The criterion required at least +2 pp over known-rate sparse BRN on high-noise/balanced-revision streams, positive paired gains on 4/5 seeds, and no more than a 1 pp regression on low-noise/balanced streams. **It failed.** High-noise/balanced gain was 0.40 pp, positive on 5/5 seeds. Low-noise guard gain was 0.00 pp.

A useful secondary signal appeared on high-noise/slow-revision streams: exact posterior gained 3.11 pp over known-rate BRN, positive on 5/5 seeds. That profile was not the primary success criterion, so treat it as a hypothesis for follow-up rather than a confirmed general advantage.

## Cost and interpretation

The exact posterior uses 4,297 B estimated state, compared with 1,250 B for sparse BRN and 8,150 B for last-write. Its update time was about 3.0 ms/episode, versus about 2.0 ms for known-rate sparse BRN and 0.26 ms for last-write. Exact full-state filtering therefore costs more memory and time than BRN here. It is not a win on all dimensions.

The modest balanced-profile gain and larger slow-revision signal suggest the top-two posterior is not uniformly losing information, but approximate transition/emission handling may matter when revisions are less frequent. This experiment evaluates a synthetic key-value memory task only. It does not compare RNN/GRU/LSTM/Transformer sequence learning and provides no language-generation evidence. The rates are supplied from the generator, so this is an oracle-parameter filter.

## Research decision and next experiment

Keep exact event posterior as a reference implementation and do not replace sparse BRN yet. Next test the slow-revision/high-noise result on a fresh seed block and independently validate predictions against a small exact dynamic-programming reference. Then sweep value count and key revisit frequency to locate where full posterior accuracy justifies its O(V) state and update cost. If the slow-revision gain fails fresh confirmation, preserve it as a task-specific negative result. Do not move to text until the memory finding is reproducible and the compute tradeoff is clear.

## Reproduction

- Config: `experiment_configs/m08_exact_event_posterior_memory_v01.json`
- Runner: `scripts/run_m08_exact_event_posterior_memory_v01.py`
- Raw results: `results/raw/M08-EXACT-EVENT-POSTERIOR-MEMORY-V01_20261204_125152.json`
- Architecture: `architectures/experimental/exact_event_posterior_memory_v01.py`
- Plot: `results/plots/M08-EXACT-EVENT-POSTERIOR-MEMORY-V01_20261204.svg`


## Retrospective model-specification correction — 2026-12-04

The M08 event generator makes revision, corruption, and clean repetition mutually exclusive branches. The full posterior V0.1 and compressed V0.3 filters used here assume independent sequential transition and emission channels. Their models were therefore misspecified for these streams. Historical accuracy, timing, and paired comparisons remain the measurements from the recorded methods on identical streams; however, V0.1 must not be called the exact posterior for this generator or an accuracy ceiling. The corrected exclusive-event filter and calibration are documented in `M08-UNKNOWN-RATE-TOP2-V02-JOINT_20261204.md` and `architectures/experimental/exclusive_event_posterior_memory_v02.py`. Reproduce prior top-2 wins with the corrected joint-event model before attributing them to likelihood-model quality.
