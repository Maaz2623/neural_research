# M08 — Collapsed shared-memory likelihood bank (V01)

**Date:** 2026-12-04  |  **Raw:** `results/raw/M08-COLLAPSED-LIKELIHOOD-BANK-V01_20261204_165413.json`  |  **Config:** `experiment_configs/m08_collapsed_likelihood_bank_v01.json`

## Question and hypothesis

Can candidate event-rate hypotheses share one compressed top-2 memory, retaining enough adaptation accuracy while avoiding the state and compute cost of one memory per hypothesis? The predeclared primary was decay ρ=.995. It had to be within 3 percentage points (pp) of the full exact bank in at least 5/6 conditions, gain at least 1 pp over 512/128 rolling-window refitting in at least 4/6, use no more than 5× frozen top-2 state, and run no slower than the window method.

## Method

For the currently shared per-key posterior's probability `p_y` on an observed value `y`, a candidate with revision rate `r` and observation-noise rate `n` assigns:

`P(y | state,r,n) = p_y(1-r-n) + (1-p_y)(r+n)/(V-1)`.

The bank discounts log evidence relative to its prior, updates candidate weights from that predictive likelihood, averages candidate rates, and applies those rates to the **single shared** top-2 posterior. This reduces state, but approximates a mixture of models: each candidate does not retain its own latent memory trajectory. The predictive expression was checked against explicit enumeration for a seven-value case; absolute error was `2.78e-17`.

Evaluation reused the three-phase repeated-shift schedules from the preceding bank experiment, with off-grid changes: noise `.15→.42→.15`, revision `.10→.32→.10`, and joint revision/noise `.10/.15→.27/.42→.10/.15`. It crossed these with uniform and Zipf α=1.5 key access (6 conditions). Calibration used 5 seeds × 2 independent episodes per condition; evaluation used 10 fresh seeds × 3 episodes/condition. Every method saw the same generated events and checkpoints. The candidate-rate bank had 49 grid pairs before validity filtering (candidate rates as in config); rates and initial estimates are retained in raw JSON. CPU-only, Python 3.13.4, NumPy 2.3.0, Windows 11, 8 logical CPUs. Times are direct elapsed episode measurements; no GPU.

Compared controls: last-write, BRN V11 online noise, frozen and phase-oracle top-2, 512/128 top-2 window fitting, moment BOCPD, full exact event bank, pruned M6 bank, and collapsed bank decays `.995/.999/.9995`.

## First-shift recovery results

Checkpoint 1536 is 512 events after the first shift. Accuracy below is the unweighted mean across the six conditions; “seed SD” is the average within-condition SD across the 10 evaluation seeds, shown to convey seed variability without treating six task conditions as random seeds.

| Method | Accuracy | Seed SD | ms/3,072-event episode | State bytes |
|---|---:|---:|---:|---:|
| Phase-oracle top-2 | 71.61% | 3.27 pp | 18.13 | 1,234 |
| Full exact bank (.995) | 71.61% | 3.42 pp | 120.57 | 190,009 |
| Pruned bank (M6) | 70.86% | 3.03 pp | 423.46 | 9,437 |
| Window refit (512/128) | 69.74% | 3.48 pp | 150.54 | 2,444 |
| Moment BOCPD | 68.40% | 3.46 pp | 142.82 | 5,301 |
| Collapsed bank (.995) | 68.13% | 3.46 pp | 150.58 | 2,386 |
| Collapsed bank (.999) | 67.98% | 3.19 pp | 150.06 | 2,386 |
| Collapsed bank (.9995) | 68.33% | 3.31 pp | 151.63 | 2,386 |
| BRN V11 online noise | 67.21% | 3.13 pp | 24.77 | 1,250 |
| Last-write | 64.33% | 3.03 pp | 3.59 | 8,109 |

The primary collapsed bank was `1.61 pp` below window refitting on the six-condition mean. Paired by evaluation seed, averaging each seed's six conditions, the difference was `−1.61 ± 1.00 pp`; only 1/10 seeds favored the collapsed bank. Against the full bank it was `−3.48 ± 1.18 pp` (0/10 seeds favored collapsed). M6 pruning was `+1.12 ± 1.37 pp` vs window (8/10 seeds nonnegative, one tie), though its 423 ms episode runtime is much worse.

| Condition | Window | Full bank | Pruned M6 | Collapsed .995 | .999 | .9995 |
|---|---:|---:|---:|---:|---:|---:|
| Uniform, noise shift | 74.74 | 80.26 | 76.41 | 69.64 | 70.73 | 70.52 |
| Uniform, revision shift | 77.86 | 79.74 | 79.90 | 75.57 | 75.57 | 75.57 |
| Uniform, joint shift | 61.15 | 62.55 | 60.68 | 62.92 | 60.52 | 62.86 |
| Zipf 1.5, noise shift | 70.26 | 71.77 | 71.61 | 67.60 | 68.12 | 68.02 |
| Zipf 1.5, revision shift | 72.81 | 73.54 | 74.06 | 71.51 | 71.25 | 71.20 |
| Zipf 1.5, joint shift | 61.61 | 61.82 | 62.50 | 61.56 | 61.67 | 61.82 |

![First-shift accuracy by condition and resource comparison](../../results/plots/M08-COLLAPSED-LIKELIHOOD-BANK-V01_20261204.svg)

## Decision

**The predeclared composite criterion failed.** The primary was within 3 pp of full bank in 3/6 conditions (required 5), gained at least 1 pp over window in 1/6 (required 4), used 1.93× top-2 state (passed ≤5×), and the slowest condition's time ratio was 1.018× window (failed ≤1×). Mean state was 2,386 B, about 98% of window-refitter state and 1.93× frozen top-2. Thus the memory collapse worked, but did not preserve the rate bank's recovery accuracy; it also did not reduce runtime compared with window refitting.

The likely architectural weakness is the shared latent posterior. Candidate rates are scored against and then averaged into one changing memory. Under an abrupt shift, candidates cannot explain the sequence using separate latent-state histories; an early shared-state error can distort all candidate likelihoods. The full bank's high accuracy is consistent with the value of maintaining separate memory histories, while M6 pruning gives a better accuracy/runtime frontier than this collapsed model, despite substantial Python overhead.

This is a controlled synthetic associative-memory experiment only. It does not compare against RNN, GRU, LSTM, Transformer, text prediction, or continuous-learning benchmarks, and does not establish superiority as a general neuron or language model.

## Next experiment

Do not continue sweeping decay for this shared-memory form; all three settings are similarly below window on mean accuracy. Next investigate **shared base memory plus a small number of change-triggered memory snapshots/experts**. That targets the identified missing latent histories while keeping state below the full bank. Compare 1, 2, and 4 retained experts against collapsed .995, pruned M6, full bank, window refit, and phase-oracle controls. Keep the off-grid conditions/seeds split, predeclare state and accuracy criteria, and profile without Python-per-candidate overhead before making runtime claims.

## Reproduction

Run `python scripts/run_m08_collapsed_likelihood_bank_v01.py`. The exact seeds, schedules, candidate grid, methods, thresholds, raw per-seed results, environment and timing are in the config and raw JSON.

## Execution audit

The first complete pass evaluated the models but failed while serializing a NumPy boolean in the formula-validation metadata; it wrote no raw result and is not used here. The value was converted to a native boolean and the full experiment was rerun with the unchanged configuration and seeds. Only the saved rerun is reported.
