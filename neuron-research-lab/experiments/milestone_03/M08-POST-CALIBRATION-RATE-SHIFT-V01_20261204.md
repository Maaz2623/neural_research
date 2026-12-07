# M08 — Post-calibration rate-shift adaptation (V01)

**Date:** 2026-12-04  |  **Raw:** `results/raw/M08-POST-CALIBRATION-RATE-SHIFT-V01_20261204_142537_TIMING-CORRECTED.json`  |  **Config:** `experiment_configs/m08_post_calibration_rate_shift_v01.json`

## Research question and hypothesis

After separate calibration, can an unlabeled rolling-window estimator adapt an exclusive-event top-2 relational posterior when revision or observation-noise rates change? Hypothesis: online refitting will recover most of the phase-oracle performance and beat a frozen pre-shift estimate, with limited pre-shift regression.

## Design

- Generator: mutually exclusive revision, corruption, or clean repetition; 64 keys, 16 values. Four one-rate changes at event 1024: noise 0.15↔0.45 (revision 0.10), revision 0.10↔0.35 (noise 0.20).
- Key access: uniform and Zipf α=1.5. Calibration: five seeds × two independent 512-event episodes per access/rate condition. Evaluation: 10 fresh seeds × 10 paired episodes per condition; all methods see identical streams.
- Queries at 1024, 1280, 1536, and 2048. Primary metric: all-key query accuracy; seen-key accuracy and coverage are retained in raw JSON. Online rate estimates use unlabeled per-key lag-1/lag-2 moments on a rolling 1024-event window, refit every 256 updates (grid step 0.01).
- Rate fitting minimizes squared error between observed and predicted per-key lag equality moments: (r̂,n̂)=argmin Σℓ∈{1,2}(q̂ℓ−qℓ(r,n))², over a grid. The generator probabilities are exclusive: clean c=1−r−n, revision-to-each-alternative a=r/(V−1), and corruption-to-each-alternative b=n/(V−1); exact q₁/q₂ formulas are implemented in the runner and independently validated in prior corrected-model work. Lag pairs are counted within calibration episodes, never across their latent resets.
- Comparators: last-write, BRN V10 oracle/frozen and V11 online-noise, estimated top-2 frozen/online, initial-rate oracle, phase-switch oracle, and dense joint exact phase oracle. Trainable parameter count is not applicable (non-gradient memory rules); state bytes are implementation-specific estimates.
- Environment: 3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]; Windows-11-10.0.26300-SP0; 8 logical CPUs; CPU only. Intel Core i7-8665U-class CPU, 8 logical processors, approximately 15.79 GiB RAM available; no GPU used.

## Results

The corrected run passed its fixed criteria: online top-2 was within 2 percentage points of phase-oracle in **7/8** conditions, beat frozen top-2 by at least 1 point in **7/8**, and final rates were within 0.05 of post-shift rates in **8/8**. Mean pre-shift online-minus-frozen accuracy was **-0.64 pp** (guard: no worse than −1 pp).

### Final checkpoint at 2048 events

| Method | All-key accuracy | Condition SD | Median update time/episode | Estimated state |
|---|---:|---:|---:|---:|
| last_write | 73.35% | 11.21 pp | 2.65 ms | 8026 B |
| brn_online_estimated_v11 | 74.10% | 8.44 pp | 17.29 ms | 1250 B |
| top2_frozen_estimated | 74.25% | 7.59 pp | 12.75 ms | 1234 B |
| top2_online_estimated | 79.20% | 6.21 pp | 58.36 ms | 1234 B |
| top2_oracle_phase | 80.00% | 5.77 pp | 12.66 ms | 1234 B |
| joint_exact_oracle_phase | 80.80% | 5.03 pp | 15.61 ms | 4297 B |

Condition-averaged accuracy is descriptive because access skew and rate-change direction differ. Per-seed paired values are in the raw JSON. Paired across the same 10 seeds, pooled over the eight condition cells, online top-2 improved over frozen estimated top-2 by **4.95 ± 0.66 pp (10/10 seeds)**, over BRN V11 online-noise by **5.10 ± 0.70 pp (10/10)**, and over last-write by **5.85 ± 1.03 pp (10/10)**. It remained below the phase oracle by **0.80 ± 0.37 pp** and below the dense exact phase oracle by **1.60 ± 0.37 pp**. Online rate refitting recovered increasing and decreasing rates, but intermediate estimates lag the change; the phase oracle knows exact change time and rates and is an upper-bound control, not a deployable method.

![Rate-shift accuracy trajectories](../../results/plots/M08-POST-CALIBRATION-RATE-SHIFT-V01_20261204.svg)

## Interpretation and decision

The hypothesis is supported on this synthetic associative-memory benchmark: online rate refitting recovered close to the phase oracle in most conditions and improved late accuracy over frozen estimates in most conditions. It passed the pre-shift regression guard on average. Adaptation is not instantaneous; rolling-window estimation trades response speed against variance and adds computation. This experiment does not establish superiority over RNN, GRU, LSTM, or Transformer, none of which was evaluated, and it provides no language-model evidence.

### Failed run and audit trail

The first completed result (`M08-POST-CALIBRATION-RATE-SHIFT-V01_20261204_142148.json`) met the thresholds but is invalidated: independent calibration episodes were concatenated before per-key lag computation, creating artificial cross-episode pairs. It is preserved and excluded from conclusions. The corrected estimator computes moments within episodes; this report uses the corrected raw file linked above. A preceding execution stopped before serialization because three decision thresholds were missing from the config; it yielded no benchmark result.

## Next experiment

Sweep rolling-window length and refit interval on fresh seeds to quantify response latency versus estimator variance, keeping a time-matched frozen baseline. Include repeated rate shifts and report rate error, accuracy recovery, update overhead, state, and all-key/seen-key outcomes. Then compare with a Bayesian change-point detector.

## Reproduction

Run `python scripts/run_m08_post_calibration_rate_shift_v01.py`. Seeds, hyperparameters, and criteria are recorded in `experiment_configs/m08_post_calibration_rate_shift_v01.json`; the raw JSON contains paired per-seed results and environment metadata.
