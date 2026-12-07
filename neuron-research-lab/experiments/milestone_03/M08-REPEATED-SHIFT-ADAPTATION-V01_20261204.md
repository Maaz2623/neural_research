# M08 — Repeated rate-shift adaptation (V01)

**Date:** 2026-12-04  |  **Raw results:** `results/raw/M08-REPEATED-SHIFT-ADAPTATION-V01_20261204_154948.json`  |  **Config:** `experiment_configs/m08_repeated_shift_adaptation_v01.json`

## Question and hypotheses

How should online event memory adapt when relationship statistics change repeatedly? Hypotheses: (1) shorter windows and more frequent refits reduce recovery lag but increase estimator noise and cost; (2) Bayesian online change-point detection (BOCPD) can track repeated shifts with less memory than retaining a long event window. The predeclared primary detector did not meet its accuracy criterion.

## Experimental design

- Exclusive-event generator, 64 keys and 16 values. Two three-phase schedules, each phase 1,024 updates: noise cycle (revision 0.10; noise 0.15 → 0.45 → 0.15), and revision cycle (noise 0.20; revision 0.10 → 0.35 → 0.10).
- Uniform and Zipf α=1.5 key access; four conditions. Calibration used 5 seeds × 2 separate 512-event episodes per condition. Evaluation used 10 fresh seeds × 4 episodes per condition; all methods received identical streams. Queries at 1024, 1152, 1280, 1536, 2048, 2176, 2304, 2560, and 3072.
- Compared last-write, BRN V11 online-noise, frozen top-2, phase-oracle top-2, five window/refresh pairs (256/128, 512/64, 512/128, 512/256, 1024/128), and top-2 BOCPD. Primary score is all-key accuracy; seen-key and coverage are also in raw data.
- Window state includes its packed key/value ring buffer. BOCPD state includes run-length posterior, per-run sufficient statistics, and last two observations per key. State sizes are implementation estimates, not process peak RAM. These non-gradient memory rules have no trainable parameter count.
- Environment: Python 3.13.4, Windows 11, 8 logical CPUs, CPU only. Timings are directly measured seconds per 3,072-event episode.

## Results

### First changed phase +512 events — checkpoint 1536

| Method | Mean accuracy across conditions | Seed SD | Update time / episode | State |
|---|---:|---:|---:|---:|
| top2_phase_oracle | 75.20% | 1.47 pp | 15.20 ms | 1234 B |
| top2_window_512_64 | 73.27% | 1.41 pp | 233.71 ms | 2444 B |
| top2_window_512_128 | 73.10% | 1.22 pp | 125.78 ms | 2444 B |
| top2_bocpd | 73.00% | 1.52 pp | 121.28 ms | 5301 B |
| top2_window_256_128 | 72.31% | 1.86 pp | 123.37 ms | 1932 B |
| top2_window_512_256 | 72.00% | 1.34 pp | 71.69 ms | 2444 B |
| top2_window_1024_128 | 71.03% | 1.63 pp | 131.83 ms | 3468 B |
| top2_frozen | 67.46% | 2.01 pp | 14.74 ms | 1234 B |
| brn_online_noise | 67.32% | 2.32 pp | 20.75 ms | 1250 B |
| last_write | 66.84% | 1.77 pp | 3.03 ms | 8119 B |

### Return phase +512 events — checkpoint 2560

| Method | Mean accuracy across conditions | Seed SD | Update time / episode | State |
|---|---:|---:|---:|---:|
| top2_phase_oracle | 85.38% | 2.07 pp | 15.20 ms | 1234 B |
| top2_window_512_64 | 84.47% | 1.45 pp | 233.71 ms | 2444 B |
| top2_window_512_128 | 84.08% | 1.62 pp | 125.78 ms | 2444 B |
| top2_bocpd | 83.49% | 1.21 pp | 121.28 ms | 5301 B |
| top2_window_256_128 | 83.63% | 1.58 pp | 123.37 ms | 1932 B |
| top2_window_512_256 | 83.08% | 1.58 pp | 71.69 ms | 2444 B |
| top2_window_1024_128 | 82.18% | 1.19 pp | 131.83 ms | 3468 B |
| top2_frozen | 84.37% | 2.30 pp | 14.74 ms | 1234 B |
| brn_online_noise | 83.05% | 2.43 pp | 20.75 ms | 1250 B |
| last_write | 79.48% | 1.69 pp | 3.03 ms | 8119 B |

Refreshing a 512-event window every 64 events scored 73.27% at the first recovery point versus 73.10% for every 128 events, while taking 233.71 ms/episode versus 125.78 ms. Every 256 events took 71.69 ms but scored 72.00%. A 256/128 window scored 72.31%; a 1,024/128 window scored 71.03%. In this sweep, 512/128 looks like a practical balance, not a universally optimal setting.

![Repeated rate-shift accuracy trajectories](../../results/plots/M08-REPEATED-SHIFT-ADAPTATION-V01_20261204.svg)

### BOCPD rate estimates

| Condition | Target rates at first +512 (r/n) | BOCPD estimate at first +512 (r/n, mean ± seed SD) | BOCPD estimate at return +512 (r/n) |
|---|---:|---:|---:|
| uniform__noise_cycle | 0.10/0.45 | 0.075 ± 0.045 / 0.451 ± 0.033 | 0.128/0.143 |
| uniform__revision_cycle | 0.35/0.20 | 0.334 ± 0.023 / 0.210 ± 0.018 | 0.134/0.176 |
| zipf_alpha_1_5__noise_cycle | 0.10/0.45 | 0.072 ± 0.030 / 0.459 ± 0.023 | 0.112/0.152 |
| zipf_alpha_1_5__revision_cycle | 0.35/0.20 | 0.331 ± 0.024 / 0.216 ± 0.017 | 0.118/0.191 |

### BOCPD diagnosis

At +512 after the first shift, BOCPD mean rates were within 0.05 of truth in 4/4 conditions, but its accuracy was within 2 pp of phase oracle in only 2/4. The predeclared accuracy criterion failed. BOCPD state was 5,301 B, 4.30× frozen top-2 (1,234 B), under the 10× memory ceiling; median episode time was about 121 ms, close to 512/128. The run-length posterior follows Adams and MacKay’s [Bayesian Online Changepoint Detection (2007)](https://arxiv.org/abs/0710.3742). This implementation uses a composite Beta-Binomial likelihood over overlapping per-key lag-1/lag-2 equality counts. Their dependence is a limitation and may help explain why fitted rate means do not guarantee matching memory accuracy.

## Interpretation and decision

The window hypothesis was partly supported: shorter refit intervals raised cost substantially for small accuracy gains; longer windows adapted more slowly. The 512/128 setting balanced those effects in this sweep. The BOCPD hypothesis was not supported as an accuracy/efficiency win: it tracked rate means but missed its accuracy threshold and used more state than the rolling-window model.

At the return shift, rates return to the original calibration. The frozen model therefore catches up by +512, as expected. The key test is performance while the current regime differs from calibration.

### Timing and audit trail

The first completed raw pass (`M08-REPEATED-SHIFT-ADAPTATION-V01_20261204_154102.json`) stored per-event time in a field labeled per-episode; its accuracy is valid, its timing is superseded. A later pass measured episode time but did not retain seed-level spread for rate traces. A summary attempt failed on empty early-window buckets and wrote no raw file. The final raw linked above records elapsed episode times and rate mean/SD over available evaluation seeds.

The previous single-shift report had the same timing-label error. Its source raw remains preserved; corrected derived raw: `results/raw/M08-POST-CALIBRATION-RATE-SHIFT-V01_20261204_142537_TIMING-CORRECTED.json`. Correct times are approximately 58.36 ms for online top-2 and 12.75 ms frozen per 2,048-event episode. Accuracy conclusions did not change.

## Next experiment

Retain 512/128 as the strongest practical sweep point. Improve change detection using the actual per-key event likelihood instead of independent composite lag counts. Compare with 512/128 on fresh seeds and repeated shifts, measuring rate error, accuracy recovery, detection latency, update time, and state. Do not tune thresholds on evaluation streams.

## Reproduction

Run `python scripts/run_m08_repeated_shift_adaptation_v01.py`. Config and seeds are in the JSON; raw output stores per-seed paired scores, rate traces, environment details, timing, and state estimates.
