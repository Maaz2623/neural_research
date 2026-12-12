# M02-FAST-WEIGHT-INTERFERENCE-V27-PILOT-OVERCAPACITY — online memory interference

Date 20261213_010515; Milestone 2/6. Five seeds `[27701, 27707, 27713, 27727, 27731]` at key correlation levels `[0.0, 0.5, 0.85]`. 64 normalized keys, dimension 16, value dimension 72. Initialize all keys, apply 256 stable updates, revise 8 randomly selected keys through 512 mixed writes, then apply 512 unrelated-key updates before recall.

## Hypothesis and rules

Hypothesis: delta-rule correction reduces overwrite compared with additive fast weights, but writes along the current key can still disturb correlated old keys. A covariance-preconditioned write direction should reduce that interference while preserving the current-key correction.

Methods share the same key/value stream and the same 72×16 fast-weight matrix: additive M←M+βvkᵀ; delta e=v−Mk, M←M+βekᵀ; diagonal preconditioned direction u=D⁻¹k/(kᵀD⁻¹k); full covariance direction u=C⁻¹k/(kᵀC⁻¹k); both covariance rules write M←M+βeuᵀ and update their inverse covariance with Sherman–Morrison. β=1.0 and covariance ridge=1.0. Exact dictionary is an upper-bound control with a 64-byte ID-to-value table, not an equal-memory model.

## Results

Mean ± sample SD over five seeds. Report revision accuracy and unchanged-key retention separately.

### Key correlation 0.00

| Method | Overall | Revised keys | Unchanged retention | State bytes | Update μs/event |
|---|---:|---:|---:|---:|---:|
| additive_fast_weight | 0.234 ± 0.027 | 0.875 ± 0.088 | 0.143 ± 0.031 | 4608 | 6.62 ± 0.24 |
| delta_rule | 0.294 ± 0.023 | 0.000 ± 0.000 | 0.336 ± 0.026 | 4608 | 9.49 ± 0.56 |
| diagonal_preconditioned_delta | 0.284 ± 0.037 | 0.000 ± 0.000 | 0.325 ± 0.043 | 4672 | 14.62 ± 0.26 |
| full_covariance_preconditioned_delta | 0.281 ± 0.019 | 0.000 ± 0.000 | 0.321 ± 0.022 | 5632 | 19.40 ± 0.51 |
| exact_dictionary_upper_bound | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 512 | 0.28 ± 0.05 |

- diagonal_preconditioned_delta vs delta unchanged-retention gain: -0.011 ± 0.027; ≥5% gain 0/5 seeds; revision noninferior within 2% on 5/5.

- full_covariance_preconditioned_delta vs delta unchanged-retention gain: -0.014 ± 0.039; ≥5% gain 0/5 seeds; revision noninferior within 2% on 5/5.

### Key correlation 0.50

| Method | Overall | Revised keys | Unchanged retention | State bytes | Update μs/event |
|---|---:|---:|---:|---:|---:|
| additive_fast_weight | 0.025 ± 0.014 | 0.075 ± 0.112 | 0.018 ± 0.000 | 4608 | 6.74 ± 0.33 |
| delta_rule | 0.259 ± 0.039 | 0.000 ± 0.000 | 0.296 ± 0.045 | 4608 | 9.29 ± 0.42 |
| diagonal_preconditioned_delta | 0.244 ± 0.036 | 0.000 ± 0.000 | 0.279 ± 0.041 | 4672 | 14.59 ± 0.39 |
| full_covariance_preconditioned_delta | 0.250 ± 0.031 | 0.000 ± 0.000 | 0.286 ± 0.036 | 5632 | 18.86 ± 0.68 |
| exact_dictionary_upper_bound | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 512 | 0.27 ± 0.04 |

- diagonal_preconditioned_delta vs delta unchanged-retention gain: -0.018 ± 0.022; ≥5% gain 0/5 seeds; revision noninferior within 2% on 5/5.

- full_covariance_preconditioned_delta vs delta unchanged-retention gain: -0.011 ± 0.020; ≥5% gain 0/5 seeds; revision noninferior within 2% on 5/5.

### Key correlation 0.85

| Method | Overall | Revised keys | Unchanged retention | State bytes | Update μs/event |
|---|---:|---:|---:|---:|---:|
| additive_fast_weight | 0.016 ± 0.000 | 0.000 ± 0.000 | 0.018 ± 0.000 | 4608 | 6.58 ± 0.18 |
| delta_rule | 0.172 ± 0.080 | 0.025 ± 0.056 | 0.193 ± 0.089 | 4608 | 9.27 ± 0.31 |
| diagonal_preconditioned_delta | 0.194 ± 0.048 | 0.000 ± 0.000 | 0.221 ± 0.054 | 4672 | 14.65 ± 0.39 |
| full_covariance_preconditioned_delta | 0.259 ± 0.018 | 0.000 ± 0.000 | 0.296 ± 0.020 | 5632 | 18.96 ± 0.53 |
| exact_dictionary_upper_bound | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 512 | 0.27 ± 0.03 |

- diagonal_preconditioned_delta vs delta unchanged-retention gain: +0.029 ± 0.051; ≥5% gain 3/5 seeds; revision noninferior within 2% on 4/5.

- full_covariance_preconditioned_delta vs delta unchanged-retention gain: +0.104 ± 0.088; ≥5% gain 3/5 seeds; revision noninferior within 2% on 4/5.

![Retention and revision accuracy across key-overlap regimes](../../results/plots/M02-FAST-WEIGHT-INTERFERENCE-V27-PILOT-OVERCAPACITY_20261213_010515.svg)

## Capacity interpretation

The pilot has 64 arbitrary keys in 16 input dimensions. This is an undercomplete regime for a compact linear fast-weight readout, so recall failures may conflate interference and representation capacity; treat it as a stress pilot.

## Efficiency and environment

The matrix state is 72×16 FP32 = 4,608 B. Diagonal covariance adds 64 B; full covariance adds 1,024 B. Update time is measured on the same CPU event stream; exact dictionary time measures lookup-table assignments.
Total runtime 1.27s; CPU Intel64 Family 6 Model 142 Stepping 12, GenuineIntel, 8 logical CPUs, 15.8 GiB RAM; Python 3.13.4, NumPy 2.3.0.

## Decision

Predeclared result: diagonal_preconditioned_delta: 0/3 profiles pass; full_covariance_preconditioned_delta: 0/3 profiles pass. Keep a preconditioned rule only if it gains ≥5 pp in unchanged-key retention on 4/5 seeds across at least 2/3 profiles, without >2 pp revision loss. The exact dictionary is a symbolic upper bound. If a method passes, replicate on fresh seeds and then expose the primitive to a byte-sequence prediction task; otherwise reject the added covariance state.

- Config: `experiment_configs/m02_fast_weight_interference_v27_pilot.json`
- Runner: `scripts/run_m02_fast_weight_interference_v27.py`
- Raw: `results/raw/M02-FAST-WEIGHT-INTERFERENCE-V27-PILOT-OVERCAPACITY_20261213_010515.json`
- Plot: `results/plots/M02-FAST-WEIGHT-INTERFERENCE-V27-PILOT-OVERCAPACITY_20261213_010515.svg`
