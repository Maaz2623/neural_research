# M08 confirmed-relation memory V01 — confirmation-gated writes

- **Experiment ID:** M08-CONFIRMED-RELATION-MEMORY-V01
- **Completed:** 2026-12-04T12:52:03Z
- **Question:** Does delaying an out-of-support key/value write until local recurrence reject one-off noise without blocking real relation revisions?
- **Hypothesis:** A recurrence gate of two would improve accuracy by at least 1 percentage point in both noise-shift conditions while losing no more than 1 point in revision-shift conditions; state ≤3× frozen top-2 and runtime ≤1.25× collapsed memory.
- **Version:** `ConfirmedRelationMemoryV01`, preserved in `architectures/experimental/confirmed_relation_memory_v01.py`.

## Design and reproducibility

The candidate shares the collapsed event-likelihood bank's online revision/noise-rate posterior. Each key stores at most one pending value outside its retained top-2 support. The first observation is held; a matching recurrence commits the pending evidence and current event to the categorical posterior. Pending candidates expire after 8 key-local observations. Thresholds 2 and 3 are compared. Rate evidence updates on every event. Calibration uses five separate seeds; evaluation uses ten fresh seeds, three streams per seed and condition, two access patterns, and three off-grid change profiles. Checkpoints include the first-shift +512 point (1,536 updates) and final point (3,072 updates). All methods receive identical generated streams.

Stationary equivalence validation used 256 repeated events: rate error 0; query mismatches 0; passed = **True**. The runner is `scripts/run_m08_confirmed_relation_memory_v01.py`; configuration is `experiment_configs/m08_confirmed_relation_memory_v01.json`.

## Results

Across six condition cells at the primary 1,536-update checkpoint, threshold 2 averaged **60.44%**, versus collapsed bank **66.85%**, rolling-window refit **68.89%**, dense exact bank **71.19%**, and phase oracle **71.23%**. Threshold 3 averaged **45.10%**. At the final 3,072-update checkpoint, threshold 2 averaged 83.45% vs collapsed 86.45%.

Paired seed-level difference for threshold 2 vs collapsed at the primary point: **-6.41 ± 1.75 percentage points**, positive in 0/10 seeds. Threshold 3: -21.75 ± 1.97 pp, positive in 0/10.

The two noise-shift condition differences for threshold 2 vs collapsed were uniform__noise_off_grid: +3.70 pp, zipf_alpha_1_5__noise_off_grid: +3.49 pp. The two revision-shift differences were uniform__revision_off_grid: -14.90 pp, zipf_alpha_1_5__revision_off_grid: -9.32 pp. Thus noise protection was observed, but the revision hit was large: worst regression 14.90 pp.

Mean measured runtime / estimated state across conditions:

| Method | Shift +512 accuracy | Final accuracy | ms/episode | State bytes |
|---|---:|---:|---:|---:|
| last_write | 63.83% | 82.45% | 3.12 | 8105 |
| brn_online_noise | 65.82% | 85.59% | 21.34 | 1250 |
| top2_frozen | 66.69% | 86.45% | 15.40 | 1234 |
| top2_window_512_128 | 68.89% | 85.83% | 137.66 | 2444 |
| full_exact_bank_995 | 71.19% | 86.65% | 103.35 | 190009 |
| collapsed_bank_995 | 66.85% | 86.45% | 132.03 | 2386 |
| confirmation_gate_2 | 60.44% | 83.45% | 131.66 | 3469 |
| confirmation_gate_3 | 45.10% | 70.39% | 129.03 | 3469 |

![Per-condition accuracy comparison](D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M08-CONFIRMED-RELATION-MEMORY-V01_20261204_182203.svg)

## Decision

**The proposed fix failed its predeclared composite criterion.** Threshold 2 met the two noise-condition gain checks, stayed within the state budget (2.81× frozen top-2), and stayed within the runtime budget (1.006× collapsed), but failed revision tolerance by 14.90 pp. Threshold 3 is worse at detecting revisions. We do not claim a baseline win or a superior neuron.

The mechanism exposes the core weakness: local recurrence is not a reliable discriminator between noise and a true change when both can repeat, and a strict gate incurs adaptation delay. The next candidate should use **confidence-weighted provisional evidence**: update a bounded per-key posterior immediately, but let evidence accumulate across separated events and decay with time; query from stable+provisional belief rather than freezing the stable relation. Calibrate its threshold on separate validation seeds, then compare on fresh seeds using the same criteria. Preserve this gate as a negative-result baseline.

## Environment and artifacts

Python 3.13.4, NumPy 2.3.0, Intel64 Family 6 Model 142 Stepping 12, GenuineIntel, CPU-only. Software package versions and full per-seed measurements are retained in the raw JSON. Runtime is a single-machine descriptive measurement; state bytes are the architecture's estimate, not process peak RSS. Synthetic key/value streams only; this is not language-model evidence.

- Raw: `results/raw/M08-CONFIRMED-RELATION-MEMORY-V01_20261204_182203.json`
- Graph: `results/plots/M08-CONFIRMED-RELATION-MEMORY-V01_20261204_182203.svg`
- Leaderboard: `results/leaderboard/confirmed_relation_memory.csv`
- Runner/config: `scripts/run_m08_confirmed_relation_memory_v01.py`, `experiment_configs/m08_confirmed_relation_memory_v01.json`
