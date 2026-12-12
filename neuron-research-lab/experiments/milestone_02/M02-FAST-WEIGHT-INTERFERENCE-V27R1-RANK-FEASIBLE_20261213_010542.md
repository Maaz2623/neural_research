# M02-FAST-WEIGHT-INTERFERENCE-V27R1-RANK-FEASIBLE — online memory interference

Date 20261213_010542; Milestone 2/6. Five seeds `[27801, 27807, 27813, 27817, 27821]` at key correlation levels `[0.0, 0.5, 0.85]`. 16 normalized keys, dimension 16, value dimension 20. Initialize all keys, apply 256 stable updates, revise 4 randomly selected keys through 512 mixed writes, then apply 512 unrelated-key updates before recall.

## Hypothesis and rules

Hypothesis: delta-rule correction reduces overwrite compared with additive fast weights, but writes along the current key can still disturb correlated old keys. A covariance-preconditioned write direction should reduce that interference while preserving the current-key correction.

Methods share the same key/value stream and the same 20×16 fast-weight matrix: additive M←M+βvkᵀ; delta e=v−Mk, M←M+βekᵀ; diagonal preconditioned direction u=D⁻¹k/(kᵀD⁻¹k); full covariance direction u=C⁻¹k/(kᵀC⁻¹k); both covariance rules write M←M+βeuᵀ and update their inverse covariance with Sherman–Morrison. β=1.0 and covariance ridge=1.0. Exact dictionary is an upper-bound control with a 16-byte ID-to-value table, not an equal-memory model.

## Results

Mean ± sample SD over five seeds. Report revision accuracy and unchanged-key retention separately.

### Key correlation 0.00

| Method | Overall | Revised keys | Unchanged retention | State bytes | Update μs/event |
|---|---:|---:|---:|---:|---:|
| additive_fast_weight | 0.688 ± 0.099 | 0.900 ± 0.137 | 0.617 ± 0.139 | 1280 | 5.72 ± 0.24 |
| delta_rule | 0.950 ± 0.028 | 0.800 ± 0.112 | 1.000 ± 0.000 | 1280 | 8.37 ± 0.20 |
| diagonal_preconditioned_delta | 0.963 ± 0.034 | 0.850 ± 0.137 | 1.000 ± 0.000 | 1344 | 13.97 ± 0.58 |
| full_covariance_preconditioned_delta | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2304 | 19.28 ± 0.71 |
| exact_dictionary_upper_bound | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 128 | 0.29 ± 0.01 |

- diagonal_preconditioned_delta vs delta unchanged-retention gain: +0.000 ± 0.000; ≥5% gain 0/5 seeds; revision noninferior within 2% on 5/5.

- full_covariance_preconditioned_delta vs delta unchanged-retention gain: +0.000 ± 0.000; ≥5% gain 0/5 seeds; revision noninferior within 2% on 5/5.

### Key correlation 0.50

| Method | Overall | Revised keys | Unchanged retention | State bytes | Update μs/event |
|---|---:|---:|---:|---:|---:|
| additive_fast_weight | 0.200 ± 0.184 | 0.300 ± 0.326 | 0.167 ± 0.144 | 1280 | 5.95 ± 0.63 |
| delta_rule | 0.938 ± 0.077 | 0.750 ± 0.306 | 1.000 ± 0.000 | 1280 | 8.18 ± 0.28 |
| diagonal_preconditioned_delta | 0.950 ± 0.052 | 0.800 ± 0.209 | 1.000 ± 0.000 | 1344 | 13.77 ± 0.30 |
| full_covariance_preconditioned_delta | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2304 | 19.02 ± 0.41 |
| exact_dictionary_upper_bound | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 128 | 0.28 ± 0.02 |

- diagonal_preconditioned_delta vs delta unchanged-retention gain: +0.000 ± 0.000; ≥5% gain 0/5 seeds; revision noninferior within 2% on 5/5.

- full_covariance_preconditioned_delta vs delta unchanged-retention gain: +0.000 ± 0.000; ≥5% gain 0/5 seeds; revision noninferior within 2% on 5/5.

### Key correlation 0.85

| Method | Overall | Revised keys | Unchanged retention | State bytes | Update μs/event |
|---|---:|---:|---:|---:|---:|
| additive_fast_weight | 0.062 ± 0.000 | 0.000 ± 0.000 | 0.083 ± 0.000 | 1280 | 5.58 ± 0.07 |
| delta_rule | 0.900 ± 0.071 | 0.650 ± 0.224 | 0.983 ± 0.037 | 1280 | 8.11 ± 0.27 |
| diagonal_preconditioned_delta | 0.875 ± 0.044 | 0.500 ± 0.177 | 1.000 ± 0.000 | 1344 | 13.66 ± 0.12 |
| full_covariance_preconditioned_delta | 0.988 ± 0.028 | 0.950 ± 0.112 | 1.000 ± 0.000 | 2304 | 18.03 ± 0.33 |
| exact_dictionary_upper_bound | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 128 | 0.25 ± 0.02 |

- diagonal_preconditioned_delta vs delta unchanged-retention gain: +0.017 ± 0.037; ≥5% gain 1/5 seeds; revision noninferior within 2% on 2/5.

- full_covariance_preconditioned_delta vs delta unchanged-retention gain: +0.017 ± 0.037; ≥5% gain 1/5 seeds; revision noninferior within 2% on 5/5.

![Retention and revision accuracy across key-overlap regimes](../../results/plots/M02-FAST-WEIGHT-INTERFERENCE-V27R1-RANK-FEASIBLE_20261213_010542.svg)

## Capacity interpretation

This uses 16 keys in 16 dimensions, a rank-feasible screening regime. It does not establish performance on learned or language-derived keys.

## Efficiency and environment

The matrix state is 20×16 FP32 = 1,280 B. Diagonal covariance adds 64 B; full covariance adds 1,024 B. Update time is measured on the same CPU event stream; exact dictionary time measures lookup-table assignments.
Total runtime 1.17s; CPU Intel64 Family 6 Model 142 Stepping 12, GenuineIntel, 8 logical CPUs, 15.8 GiB RAM; Python 3.13.4, NumPy 2.3.0.

## Decision

Predeclared result: diagonal_preconditioned_delta: 0/3 profiles pass; full_covariance_preconditioned_delta: 0/3 profiles pass. Keep a preconditioned rule only if it gains ≥5 pp in unchanged-key retention on 4/5 seeds across at least 2/3 profiles, without >2 pp revision loss. The exact dictionary is a symbolic upper bound. If a method passes, replicate on fresh seeds and then expose the primitive to a byte-sequence prediction task; otherwise reject the added covariance state.

- Config: `experiment_configs/m02_fast_weight_interference_v27r1_rank_feasible.json`
- Runner: `scripts/run_m02_fast_weight_interference_v27.py`
- Raw: `results/raw/M02-FAST-WEIGHT-INTERFERENCE-V27R1-RANK-FEASIBLE_20261213_010542.json`
- Plot: `results/plots/M02-FAST-WEIGHT-INTERFERENCE-V27R1-RANK-FEASIBLE_20261213_010542.svg`
