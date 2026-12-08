# M12-EDRN-SUPPORT-THRESHOLD-RETRIEVAL-V01

- Date/time: 20261208_183235; seeds: [69901, 69907, 69913, 69919, 69929]; CPU: Intel64 Family 6 Model 142 Stepping 12, GenuineIntel, PyTorch 2.15.0+cpu.
- Question: is the EDRN support threshold responsible for retrieval loss relative to BRN?
- Change: retrieval-only test of packed EDRN thresholds 1, 2, and 3, with BRN-global and last-write controls. All use a shared trained parser and identical held-out Domain D episodes per seed; the memories consume parser predictions, never gold fields.
- Episodes: 6 per seed, 720 updates each, 144 queries/episode, noise schedule [0.15, 0.4], revision probability 0.25, evidence window 512.
- Parser field accuracy (EDRN shared): 99.89 ± 0.22%.

## Results (mean ± sample SD across 5 seeds)

| Condition | Exact retrieval accuracy | State estimate (B) | Memory pass ms/episode |
|---|---:|---:|---:|
| last_write | 60.93 ± 0.73% | 17838 | 1.60 |
| brn_global | 64.88 ± 2.21% | 2370 | 8.70 |
| edrn_t1 | 60.93 ± 0.73% | 1426 | 1.97 |
| edrn_t2 | 55.25 ± 2.25% | 1426 | 2.00 |
| edrn_t3 | 40.16 ± 1.93% | 1426 | 1.95 |

![Retrieval comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M12-EDRN-SUPPORT-THRESHOLD-RETRIEVAL-V01_20261208_183235.svg)

## Paired deltas vs BRN-global (percentage points)

- last_write: −3.96 ± 1.93 pp vs BRN-global; below BRN in 5/5 seeds.
- EDRN threshold 1 vs last-write: exactly 0.00 pp in all five seeds.
- edrn_t1_minus_brn_global: -3.96 ± 1.93 pp; per-seed deltas [-5.09, -4.4, -0.58, -5.32, -4.4]
- edrn_t2_minus_brn_global: -9.63 ± 0.75 pp; per-seed deltas [-9.49, -10.88, -8.91, -9.26, -9.61]
- edrn_t3_minus_brn_global: -24.72 ± 0.63 pp; per-seed deltas [-25.0, -24.19, -24.42, -25.69, -24.31]

## Interpretation and decision

This screening identifies whether support threshold changes retrieval under the same parser and episode stream. It is not a decoder or language-model result. The full M11 oracle gap still includes both imperfect memory lookup and output rendering; this experiment isolates lookup. Any selected threshold must be reproduced on fresh seeds and followed by separate revision/noise slices before it can replace the current rule.

## Reproduction

- Config: `experiment_configs\m12_edrn_support_threshold_retrieval_v01.json`
- Runner: `scripts/run_m12_edrn_support_threshold_retrieval_v01.py`
- Raw results: `results/raw/M12-EDRN-SUPPORT-THRESHOLD-RETRIEVAL-V01_20261208_183235.json`
