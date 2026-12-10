# M13 target-preserving corruption V01

- Three fresh paired seeds; CPU PyTorch; five primary memory/decoder controls plus 10%, 25%, and 40% corruption schedules.
- For corruption conditions, decoder input is clean target value ID except at selected positions, where it receives an actually incorrect BRN retrieval if available or a sampled wrong categorical ID. The answer byte target remains correct. All BRN conditions are evaluated with actual BRN-global retrieval.
- The runner completed and emitted raw report, SVG, and leaderboard.

## Results

| Training route | Exact free answers (mean ± SD) | Train s/seed | Prose PPL |
|---|---:|---:|---:|
| brn_clean_value_warmstart | 50.81 ± 3.87% | 34.5 | 11.23 |
| brn_80clean_20retrieved | 44.06 ± 1.95% | 35.0 | 11.29 |
| brn_corrupt_10 | 42.01 ± 2.31% | 35.8 | 11.38 |
| brn_half_clean_half_retrieved | 33.91 ± 6.21% | 35.3 | 11.39 |
| brn_corrupt_25 | 24.61 ± 5.95% | 34.2 | 11.53 |
| brn_corrupt_40 | 14.85 ± 2.63% | 35.4 | 11.58 |
| brn_global_retrieved | 16.20 ± 1.91% | 75.2 | 11.54 |
| last_write | 11.11 ± 2.55% | 34.3 | 11.55 |
| brn_confidence | 11.42 ± 1.85% | 38.7 | 11.59 |
| edrn_stability_confidence | 9.22 ± 3.31% | 37.5 | 11.64 |
| direct | 0.00 ± 0.00% | 34.1 | 12.40 |

![Exact answer generation by training corruption](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M13-BRN-TARGET-PRESERVING-CORRUPTION-V01_20261209_194128.svg)

## Interpretation

The target-preserving corruption hypothesis was **not supported**. Clean-only remains best. 10% corruption retains some performance but trails clean-only by over 8 pp and does not improve on 80/20 in this screening run. At 25% and 40%, generation degrades sharply. Wrong value inputs conflict with answer-byte targets and teach the decoder associations that cannot be correct without an error-aware mechanism. Three seeds are screening evidence, not a broad conclusion. Next, use confidence-aware abstention or an explicit uncertainty token so the decoder can learn to distrust corrupted memory, then fresh-seed test.

Raw: `results/raw/M13-BRN-TARGET-PRESERVING-CORRUPTION-V01_20261209_194128.json`; config: `experiment_configs/m13_brn_target_preserving_corruption_v01.json`; runner: `scripts/run_m13_brn_supervised_relational_byte_generation_v01.py`.
