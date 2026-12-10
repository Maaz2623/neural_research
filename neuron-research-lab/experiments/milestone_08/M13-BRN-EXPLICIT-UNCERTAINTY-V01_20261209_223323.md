# M13 explicit uncertainty V01

Three paired seeds. A confidence-routed decoder trained with clean values and 25% wrong values explicitly marked confidence 0.05. For the remainder confidence was 1.0. Evaluation uses actual BRN confidence retrieval. Correct answer bytes remain the target. Compared against clean, mixture, corruption, ordinary BRN, EDRN, last-write, and direct controls.

| Route | Exact answers | Prose PPL |
|---|---:|---:|
| brn_clean_value_warmstart | 56.91 ± 3.76% | 11.00 |
| brn_80clean_20retrieved | 49.73 ± 4.17% | 11.09 |
| brn_half_clean_half_retrieved | 39.74 ± 1.73% | 11.16 |
| brn_uncertainty_25 | 32.37 ± 8.69% | 11.47 |
| brn_corrupt_25 | 26.12 ± 9.49% | 11.19 |
| brn_corrupt_10 | 43.60 ± 11.21% | 11.14 |
| brn_global_retrieved | 15.90 ± 4.28% | 11.24 |
| brn_confidence | 12.62 ± 5.21% | 11.36 |
| last_write | 11.19 ± 2.40% | 11.25 |
| edrn_stability_confidence | 4.71 ± 1.47% | 11.37 |
| brn_corrupt_40 | 11.23 ± 6.71% | 11.26 |
| direct | 0.00 ± 0.00% | 12.13 |

![Uncertainty route comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M13-BRN-EXPLICIT-UNCERTAINTY-V01_20261209_223323.svg)

The explicit-uncertainty condition scored 32.37% ± 8.69%: above unmarked 25% corruption (26.12% ± 9.49%) but below 50/50 (39.74%), 80/20 (49.73%) and clean-only (56.91%). Its prose PPL was 11.47, higher (worse) than clean-only 11.00. This is a modest, high-variance recovery over raw corruption, not a breakthrough. Three-seed screening warrants additional tuning/replication only if this signal is useful. Next test calibration of confidence values and trainable gating on actual BRN error likelihoods; avoid claiming superiority.

Config `experiment_configs/m13_brn_explicit_uncertainty_v01.json`; code `scripts/run_m13_brn_supervised_relational_byte_generation_v01.py`; raw `results/raw/M13-BRN-EXPLICIT-UNCERTAINTY-V01_20261209_223323.json`.
