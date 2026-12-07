# M08 — Exact event-likelihood adaptation (V01)

**Date:** 2026-12-04  |  **Raw:** `results/raw/M08-EXACT-LIKELIHOOD-ADAPTATION-V01_20261204_160520.json`  |  **Config:** `experiment_configs/m08_exact_likelihood_adaptation_v01.json`

## Research question and hypothesis

Does maintaining exact per-key posterior filters for candidate event rates, with discounted Bayesian predictive evidence, improve repeated-shift adaptation over lag-moment window fitting and the previous moment-based BOCPD? The primary method was decay 0.999. A single-candidate filter should reproduce the dense exact posterior; multi-candidate adaptation should track rate shifts while preserving each candidate’s latent-state history.

## Design

- Same two three-phase schedules as the preceding repeated-shift experiment: noise 0.15→0.45→0.15 at revision 0.10; revision 0.10→0.35→0.10 at noise 0.20. Each phase is 1,024 events. Uniform and Zipf α=1.5 key access; four conditions.
- Calibration: 5 seeds × 2 independent 512-event episodes/condition. Evaluation: 10 fresh seeds × 4 episodes/condition, identical streams across all methods. Queries at 1024, 1152, 1280, 1536, 2048, 2176, 2304, 2560, 3072. Candidate grid: 27 valid (r,n) pairs from the configured rates; prior centered on separately estimated initial rates with SD 0.15.
- Compared exact-likelihood bank at ρ=.995/.999/.9995 with frozen top-2, 512/128 window refitting, previous moment BOCPD, BRN V11 online-noise, last-write, and phase-oracle top-2.
- Validation: one-candidate filter compared with dense exact posterior over 10 observations; observed maximum posterior discrepancy was exactly 0.0 in float32 for the tested sequence (acceptance tolerance 2×10⁻⁶).
- Hardware/software: 3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)], NumPy 2.3.0, Windows-11-10.0.26300-SP0, 8 logical CPUs, CPU only. Times are direct elapsed time per 3,072-event episode.

## Results

### First shift +512 events (checkpoint 1536)

| Method | Mean all-key accuracy | Seed SD | Time / episode | State estimate |
|---|---:|---:|---:|---:|
| top2_phase_oracle | 75.21% | 1.41 pp | 13.68 ms | 1234 B |
| top2_exactbank_995 | 75.66% | 1.25 pp | 85.55 ms | 111577 B |
| top2_exactbank_999 | 75.68% | 1.28 pp | 85.38 ms | 111577 B |
| top2_exactbank_9995 | 74.76% | 1.37 pp | 85.42 ms | 111577 B |
| top2_window_512_128 | 72.92% | 1.62 pp | 114.44 ms | 2444 B |
| top2_bocpd | 73.09% | 2.04 pp | 109.72 ms | 5301 B |
| top2_frozen | 67.56% | 2.12 pp | 13.29 ms | 1234 B |
| brn_online_noise | 68.49% | 1.47 pp | 18.71 ms | 1250 B |
| last_write | 66.55% | 2.07 pp | 2.53 ms | 8114 B |

Primary exact bank (.999) was within 2 points of phase oracle in **4/4 conditions**. It gained **2.60 ± 1.67 pp** over moment BOCPD (positive on 10/10 paired seeds) and **2.76 ± 1.18 pp** over 512/128 window refitting (positive 10/10). Its paired difference from phase oracle was **+0.48 ± 0.89 pp** (7/10 positive); this small sample does not establish an oracle win. It used **111,577 B**, about **90×** top-2 state, and took **85.38 ms/episode** vs 114.44 ms for 512/128, 109.72 ms for moment BOCPD, and 13.29 ms frozen top-2.

![Exact event-likelihood adaptation trajectories](../../results/plots/M08-EXACT-LIKELIHOOD-ADAPTATION-V01_20261204.svg)

### Decay and return-shift sensitivity

At the first recovery point, .995 and .999 were effectively tied (75.66% and 75.68%); .9995 was lower at 74.76%. After the return shift +512, .995 reached 85.05%, compared with 82.68% for .999 and 82.69% for .9995, while frozen top-2 was 84.81% and phase oracle 85.59%. Faster evidence decay adapted back sooner in this schedule. At the final checkpoint .995 reached 86.90%, close to frozen 86.77% and phase oracle 87.04%; .999 reached 85.48%.

## Criteria and decision

The predeclared composite criterion **did not pass**: the primary .999 bank was within 2 pp of oracle in 4/4 conditions and stayed below the 150,000 B cap (111,577 B), but beat moment BOCPD by at least 1 pp in only 2/4 conditions (required 3/4). The aggregate paired gain is real in this block, yet the strict per-condition requirement failed. The bank’s main demonstrated advantage is better query accuracy than moment BOCPD/window refitting at the first shift, plus lower runtime than those two adapters. It is much slower and larger than a single frozen top-2 or BRN state.

## Interpretation, limitations, next step

The candidate’s per-observation filter is exact for the specified exclusive event generator, and the implementation-level validation passed. The bank preserves rate-specific memories; this likely explains why it can recover from rate switches better than changing rates on one compressed posterior. Its cost is large: 27 dense belief tables require ~112 kB for 64×16 state slots. The candidate grid includes the tested shift rates, so generalization to rates outside the bank remains untested. The raw validation metadata was corrected after audit: its first field recorded the tolerance as the maximum error; the original raw is preserved as `M08-EXACT-LIKELIHOOD-ADAPTATION-V01_20261204_160520_PRE-VALIDATION-METADATA-CORRECTION.json`. This is synthetic associative memory, not language modeling.

Next, test candidate-bank compression: prune low-weight rate hypotheses and store sparse/top-K latent beliefs, with fresh seeds and an expanded rate grid that includes off-grid changes. Predeclare an accuracy guard plus a state target (≤10× top-2) and keep a full exact-bank control.

## Reproduction

Run `python scripts/run_m08_exact_likelihood_adaptation_v01.py`. The config contains seeds, candidate grid, evidence-decay values, and criteria; raw JSON retains paired per-seed scores, estimates, timing, state, environment, and filter validation.
