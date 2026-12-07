# M08 queryable provisional relation memory V02

- **Experiment ID:** M08-QUERYABLE-PROVISIONAL-RELATION-MEMORY-V02
- **Completed:** 2026-12-04T12:59:33Z
- **Question:** Can a queryable provisional relation avoid V01's revision delay while filtering noise?
- **Hypothesis:** Rate-weighted provisional evidence would improve both noise-shift cells over collapsed memory without harming revision-shift accuracy.
- **Candidate:** one stable top-2 distribution plus one provisional candidate and scalar log odds; evidence decay λ=0.9.

## Method

For the first unsupported value, initialize log odds `L=log(r/n)`. Matching candidate events update `L ← λL + log(1-r-n) − log(n/(V−1))`; stable-support events push odds down using the configured likelihood ratio. The query mixes stable mode and candidate using `σ(L)`. Unsupported values are not written into stable memory; the shared event-rate posterior continues updating. This is an approximate, single-candidate model rather than the exact latent-state posterior. The benchmark used the same six off-grid access/change cells, separate calibration data, ten fresh evaluation seeds and three episodes per seed/cell. Full configuration and raw per-seed metrics are retained.

Stationary equivalence validation passed: rate error 0, stable query mismatches 0 over 256 events.

## Results

At first-shift+512, V02 averaged **52.23%**, versus collapsed memory **66.85%**, rolling-window refit **68.89%**, full exact bank **71.19%**, and BRN online-noise **65.82%**. At final checkpoint V02 averaged 74.93% vs collapsed 86.45%.

Paired V02 differences: collapsed -14.62±1.36 pp (0/10 seeds positive); full exact -18.96±1.16; window -16.66±1.25; BRN -13.59±1.36.

Noise cells vs collapsed: uniform__noise_off_grid -23.59 pp, zipf_alpha_1_5__noise_off_grid -5.00 pp. Revision cells: uniform__revision_off_grid -19.43 pp, zipf_alpha_1_5__revision_off_grid -5.83 pp.

| Method | Shift +512 | Final | ms/episode | State bytes |
|---|---:|---:|---:|---:|
| last_write | 63.83% | 82.45% | 2.82 | 8105 |
| brn_online_noise | 65.82% | 85.59% | 19.84 | 1250 |
| top2_frozen | 66.69% | 86.45% | 14.31 | 1234 |
| top2_phase_oracle | 71.23% | 86.69% | 14.68 | 1234 |
| top2_window_512_128 | 68.89% | 85.83% | 123.60 | 2444 |
| full_exact_bank_995 | 71.19% | 86.65% | 96.52 | 190009 |
| collapsed_bank_995 | 66.85% | 86.45% | 119.50 | 2386 |
| queryable_provisional | 52.23% | 74.93% | 107.25 | 3012 |


![Per-condition baseline comparison](D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M08-QUERYABLE-PROVISIONAL-RELATION-MEMORY-V02_20261204_182933.svg)

## Decision

V02 **failed** the predeclared criteria: 0/2 noise cells gained ≥1 pp, worst revision-cell loss 19.43 pp; state 2.44× frozen top-2 and runtime 0.917× collapsed met their caps. It did not beat any of the selected adaptive-memory baselines at the primary point. The one-candidate score is not a proper posterior over competing relation histories; immediate queryability alone does not fix calibration.

Next: test a proper per-key categorical state posterior with explicit competing relation hypotheses. Use known transition rates as an oracle diagnostic first, then estimated rates. The full exact likelihood bank is currently strongest here; prune/compress its latent history representation rather than adding another heuristic gate. Preserve V01/V02 as negative controls.

## Artifacts and limits

- Raw benchmark: `results/raw/M08-QUERYABLE-PROVISIONAL-RELATION-MEMORY-V02_20261204_182933.json`
- One-seed smoke run (not pooled): `results/raw/M08-QUERYABLE-PROVISIONAL-RELATION-MEMORY-V02_20261204_182748.json`
- Plot: `results/plots/M08-QUERYABLE-PROVISIONAL-RELATION-MEMORY-V02_20261204_182933.svg`
- Leaderboard: `results/leaderboard/queryable_provisional_memory.csv`
- Runner/config: `scripts/run_m08_queryable_provisional_v02.py`, `experiment_configs/m08_queryable_provisional_v02.json`

CPU-only synthetic key/value memory task; results do not establish language-model performance. Estimated state is not process peak RSS; timing is single-machine descriptive data.
