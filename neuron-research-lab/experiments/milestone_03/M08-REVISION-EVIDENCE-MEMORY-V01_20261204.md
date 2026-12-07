# M08 — Per-key revision evidence memory V0.1

**Completed:** 2026-12-04T07:14:45Z  
**Milestone:** 3 — Continuous learning / changing relationships  
**Status:** Predeclared criterion failed; retain as a negative result.

## Research question

Can per-key likelihood evidence distinguish a persistent relationship revision from transient corruption more effectively than fixed support counting, while approaching sparse BRN accuracy?

## Hypothesis and method

The candidate stores a stable value and a provisional alternative. A candidate starts with prior log odds `log(p_revision / p_noise)`. Repeated observations matching that alternative add a log likelihood ratio; observations returning to the stable value subtract evidence. The stable value changes when posterior odds cross a configurable threshold (1, 3, or 10). Evidence expires after the configured window.

The stream generator, keys, values, and episode splits were shared across methods. Five profiles varied revision/noise rates; each used 5 seeds × 40 episodes per seed/profile, 64 keys, 16 values, and 512 updates per episode. Methods: last-write, sparse BRN V11, fixed event confirmation at 2, adaptive event V09, and this rule at three odds thresholds. Exact config and environment metadata are in the raw JSON.

## Results

| Profile | Last-write | Sparse BRN | Fixed confirm 2 | Adaptive V09 | Odds 1 | Odds 3 | Odds 10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| low noise balanced revision | 94.80% ± 0.53 pp | 94.80% ± 0.53 pp | 73.28% ± 1.01 pp | 94.80% ± 0.53 pp | 94.80% ± 0.53 pp | 94.80% ± 0.53 pp | 73.28% ± 1.01 pp |
| moderate noise balanced revision | 79.84% ± 0.97 pp | 79.86% ± 0.95 pp | 63.85% ± 0.55 pp | 79.84% ± 0.97 pp | 79.84% ± 0.97 pp | 63.85% ± 0.55 pp | 63.85% ± 0.55 pp |
| high noise balanced revision | 60.87% ± 1.43 pp | 63.65% ± 0.36 pp | 47.53% ± 0.82 pp | 59.84% ± 1.70 pp | 47.53% ± 0.82 pp | 47.53% ± 0.82 pp | 26.26% ± 0.86 pp |
| high noise slow revision | 59.76% ± 1.03 pp | 75.56% ± 0.76 pp | 70.34% ± 0.81 pp | 69.33% ± 0.89 pp | 70.34% ± 0.81 pp | 70.34% ± 0.81 pp | 52.09% ± 0.66 pp |
| low noise frequent revision | 94.83% ± 0.31 pp | 94.83% ± 0.31 pp | 57.34% ± 0.69 pp | 94.83% ± 0.31 pp | 94.83% ± 0.31 pp | 94.83% ± 0.31 pp | 57.34% ± 0.69 pp |

![Per-profile accuracy comparison](../../results/plots/M08-REVISION-EVIDENCE-MEMORY-V01_20261204.svg)

## Predeclared decision

Criterion: at `high_noise_slow_revision`, odds-3 must beat fixed confirmation by at least 5 pp, be within 5 pp of sparse BRN, and show positive paired gain in at least 4/5 seeds. **Failed.** Odds-3 was 70.34% ± 0.81 pp; fixed confirmation was 70.34% ± 0.81 pp; sparse BRN was 75.56% ± 0.76 pp. Paired mean gain over fixed confirmation was 0.00 pp, with 0/5 positive seeds. Odds-3 trailed BRN by 5.22 pp.

## What happened

Odds 1 and 3 matched the fixed two-observation rule across all five profile means. Raising the threshold to 10 delayed acceptance and reduced accuracy in four profiles, sharply in frequent-revision conditions. In high-noise balanced revision, odds-3 scored 47.53%, below last-write at 60.87% and sparse BRN at 63.65%. In high-noise slow revision, odds-3 scored 70.34%, above last-write at 59.76% but below sparse BRN at 75.56%.

## Interpretation and limitations

The threshold sweep did not show that a likelihood ratio improves the stable/provisional representation: low thresholds collapse to the existing confirmation behavior, while a high threshold increases stale-memory errors. The model receives the profile’s true revision and noise rates; this is an oracle-prior experiment, not an online rate-estimation result. The task is synthetic, has one relation type, and evaluates final recall. State estimates are Python-side estimates; measured update timings are microbenchmarks and may include interpreter overhead.

No established neural baseline was trained in this experiment, so there is no RNN/GRU/LSTM comparison and no evidence of beating neural sequence models. This experiment measures associative memory rules only.

## Reproducibility

- Config: `experiment_configs/m08_revision_evidence_memory_v01.json`
- Runner: `scripts/run_m08_revision_evidence_memory_v01.py`
- Raw result: `results/raw/M08-REVISION-EVIDENCE-MEMORY-V01_20261204_124445.json`
- Architecture: `architectures/experimental/revision_evidence_memory_v01.py`
- SVG: `results/plots/M08-REVISION-EVIDENCE-MEMORY-V01_20261204.svg`

## Decision and next experiment

Keep the implementation and preserve this negative result. The result suggests the prior likelihood formulation is not yet using evidence efficiently: repeated candidate evidence effectively implements the same two-hit gate, while reversion evidence is too weak to repair the delay. Next isolate an event-history diagnostic by candidate age and revisit gap, verify the likelihood terms against the generator analytically, then evaluate a calibrated sequential probability ratio with priors estimated only from training streams. Preserve fixed confirmation, last-write, and sparse BRN as controls. Do not tune and confirm on the same seeds.
