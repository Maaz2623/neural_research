# M02-FAST-WEIGHT-INTERFERENCE-V27R2-FRESH-SEED-REPLICATION — online memory interference

Date 20261213_010749; Milestone 2/6. Five seeds `[27901, 27907, 27913, 27917, 27921]` at key correlation levels `[0.0, 0.5, 0.85]`. 16 normalized keys, dimension 16, value dimension 20. Initialize all keys, apply 256 stable updates, revise 4 randomly selected keys through 512 mixed writes, then apply 512 unrelated-key updates before recall.

## Hypothesis and rules

Hypothesis: delta-rule correction reduces overwrite compared with additive fast weights, but writes along the current key can still disturb correlated old keys. A covariance-preconditioned write direction should reduce that interference while preserving the current-key correction.

Methods share the same key/value stream and the same 20×16 fast-weight matrix: additive M←M+βvkᵀ; delta e=v−Mk, M←M+βekᵀ; diagonal preconditioned direction u=D⁻¹k/(kᵀD⁻¹k); full covariance direction u=C⁻¹k/(kᵀC⁻¹k); both covariance rules write M←M+βeuᵀ and update their inverse covariance with Sherman–Morrison. β=1.0 and covariance ridge=1.0. Exact dictionary is an upper-bound control with a 16-byte ID-to-value table, not an equal-memory model.

## Results

Mean ± sample SD over five seeds. Report revision accuracy and unchanged-key retention separately.

### Key correlation 0.00

| Method | Overall | Revised keys | Unchanged retention | State bytes | Update μs/event |
|---|---:|---:|---:|---:|---:|
| additive_fast_weight | 0.725 ± 0.056 | 0.900 ± 0.137 | 0.667 ± 0.118 | 1280 | 5.13 ± 0.31 |
| delta_rule | 0.975 ± 0.034 | 0.900 ± 0.137 | 1.000 ± 0.000 | 1280 | 7.83 ± 0.32 |
| diagonal_preconditioned_delta | 0.975 ± 0.034 | 0.900 ± 0.137 | 1.000 ± 0.000 | 1344 | 13.07 ± 0.79 |
| full_covariance_preconditioned_delta | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2304 | 17.89 ± 0.57 |
| exact_dictionary_upper_bound | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 128 | 0.25 ± 0.01 |

- diagonal_preconditioned_delta vs delta unchanged-retention gain: +0.000 ± 0.000; ≥5% gain 0/5 seeds; revision noninferior within 2% on 5/5.

- full_covariance_preconditioned_delta vs delta unchanged-retention gain: +0.000 ± 0.000; ≥5% gain 0/5 seeds; revision noninferior within 2% on 5/5.

### Key correlation 0.50

| Method | Overall | Revised keys | Unchanged retention | State bytes | Update μs/event |
|---|---:|---:|---:|---:|---:|
| additive_fast_weight | 0.200 ± 0.081 | 0.400 ± 0.285 | 0.133 ± 0.046 | 1280 | 4.95 ± 0.09 |
| delta_rule | 0.950 ± 0.052 | 0.800 ± 0.209 | 1.000 ± 0.000 | 1280 | 7.86 ± 0.32 |
| diagonal_preconditioned_delta | 0.925 ± 0.052 | 0.700 ± 0.209 | 1.000 ± 0.000 | 1344 | 12.80 ± 0.54 |
| full_covariance_preconditioned_delta | 0.988 ± 0.028 | 0.950 ± 0.112 | 1.000 ± 0.000 | 2304 | 17.53 ± 0.57 |
| exact_dictionary_upper_bound | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 128 | 0.26 ± 0.03 |

- diagonal_preconditioned_delta vs delta unchanged-retention gain: +0.000 ± 0.000; ≥5% gain 0/5 seeds; revision noninferior within 2% on 3/5.

- full_covariance_preconditioned_delta vs delta unchanged-retention gain: +0.000 ± 0.000; ≥5% gain 0/5 seeds; revision noninferior within 2% on 5/5.

### Key correlation 0.85

| Method | Overall | Revised keys | Unchanged retention | State bytes | Update μs/event |
|---|---:|---:|---:|---:|---:|
| additive_fast_weight | 0.062 ± 0.000 | 0.000 ± 0.000 | 0.083 ± 0.000 | 1280 | 5.30 ± 0.30 |
| delta_rule | 0.912 ± 0.034 | 0.650 ± 0.137 | 1.000 ± 0.000 | 1280 | 7.71 ± 0.28 |
| diagonal_preconditioned_delta | 0.912 ± 0.034 | 0.650 ± 0.137 | 1.000 ± 0.000 | 1344 | 12.83 ± 0.77 |
| full_covariance_preconditioned_delta | 0.975 ± 0.034 | 0.900 ± 0.137 | 1.000 ± 0.000 | 2304 | 18.02 ± 0.59 |
| exact_dictionary_upper_bound | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 128 | 0.26 ± 0.03 |

- diagonal_preconditioned_delta vs delta unchanged-retention gain: +0.000 ± 0.000; ≥5% gain 0/5 seeds; revision noninferior within 2% on 4/5.

- full_covariance_preconditioned_delta vs delta unchanged-retention gain: +0.000 ± 0.000; ≥5% gain 0/5 seeds; revision noninferior within 2% on 5/5.

![Retention and revision accuracy across key-overlap regimes](../../results/plots/M02-FAST-WEIGHT-INTERFERENCE-V27R2-FRESH-SEED-REPLICATION_20261213_010749.svg)

## Capacity interpretation

This uses 16 keys in 16 dimensions, a rank-feasible screening regime. It does not establish performance on learned or language-derived keys.

## Efficiency and environment

The matrix state is 20×16 FP32 = 1,280 B. Diagonal covariance adds 64 B; full covariance adds 1,024 B. Update time is measured on the same CPU event stream; exact dictionary time measures lookup-table assignments.
Total runtime 1.16s; CPU Intel64 Family 6 Model 142 Stepping 12, GenuineIntel, 8 logical CPUs, 15.8 GiB RAM; Python 3.13.4, NumPy 2.3.0.

## Decision

Predeclared result: diagonal_preconditioned_delta: 0/3 profiles pass; full_covariance_preconditioned_delta: 0/3 profiles pass. Keep a preconditioned rule only if it gains ≥5 pp in unchanged-key retention on 4/5 seeds across at least 2/3 profiles, without >2 pp revision loss. The exact dictionary is a symbolic upper bound. If a method passes, replicate on fresh seeds and then expose the primitive to a byte-sequence prediction task; otherwise reject the added covariance state.

- Config: `experiment_configs/m02_fast_weight_interference_v27r2_fresh_seed_replication.json`
- Runner: `scripts/run_m02_fast_weight_interference_v27.py`
- Raw: `results/raw/M02-FAST-WEIGHT-INTERFERENCE-V27R2-FRESH-SEED-REPLICATION_20261213_010749.json`
- Plot: `results/plots/M02-FAST-WEIGHT-INTERFERENCE-V27R2-FRESH-SEED-REPLICATION_20261213_010749.svg`


## Fresh-seed confirmation rule

Confirm full-covariance delta only if it gains at least 15% revised-key accuracy on 4/5 fresh seeds in at least 2/3 correlation profiles, while unchanged-key retention is no worse than −2% on that many seeds. Result: 1/3 profiles passed; overall pass=False. This secondary criterion tests the exploratory revision-accuracy signal; the original retention-gain criterion remains reported separately.