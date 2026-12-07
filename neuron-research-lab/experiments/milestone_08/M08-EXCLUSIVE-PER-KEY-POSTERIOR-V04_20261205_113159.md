# M08 Exclusive Per-Key Relation Posterior V04 — corrected event model

- **Experiment ID:** M08-EXCLUSIVE-PER-KEY-POSTERIOR-V04
- **Completed:** 2026-12-05T06:01:59Z
- **Reason for this rerun:** the previous HMM V01 treated revision and noise as sequential independent channels, but the dataset generator selects mutually exclusive revision, noise, or stable-observation events. V01–V03 HMM results are preserved but superseded for this benchmark.
- **Question:** Does a full categorical posterior over a key's latent relation preserve useful uncertainty better than top-2 under the actual generator?

## Corrected update rule

Let `p_y` be the current probability of the observed value `y`, `r` revision rate, `n` noise rate, and `V` value count. The generator's exclusive event semantics imply:

`w_y = p_y (1-r-n) + (1-p_y) r/(V-1)`

`w_z = p_z n/(V-1), z ≠ y`

Normalize `w` to obtain the posterior over current latent relations. This is the same exclusive-event posterior family implemented in the dense reference memory. Dense implementation equivalence passed over 600 events exactly (max error0; no query mismatch); sparse top-4 matched its top-m reference to 3e-07 with zero query mismatches.

The rerun reused six off-grid shift/access conditions, separate calibration, ten fresh paired seeds, three episodes/seed/condition, and identical query snapshots. Full/sparse posterior versions with `known_schedule` receive true per-phase rates, matching `top2_phase_oracle`; this is a representation diagnostic. `frozen_calibrated` uses separate-stream estimates without online changes.

## Results

At first shift+512, the corrected full posterior averaged **72.39%**, top-4 sparse **72.34%**, phase-oracle top-2 **71.23%**, and online exact rate bank **71.19%**. Full posterior paired differences: +1.15±0.55 pp vs phase-oracle top-2 (10/10 seeds positive), and +1.20±0.17 pp vs exact bank. Sparse top-4 vs top-2: +1.10±0.58 pp (10/10 positive). Frozen full posterior was 66.70% vs frozen top-2 66.69%; paired +0.01±0.72 pp (5/10 positive), not a robust learned-rate gain.

| Method | Shift +512 accuracy | Final accuracy | State bytes | Runtime ms/episode | Rate information |
|---|---:|---:|---:|---:|---|
| last_write | 63.83% | 82.45% | 8105 | 4.65 | None |
| brn_online_noise | 65.82% | 85.59% | 1250 | 35.83 | Online estimate |
| top2_frozen | 66.69% | 86.45% | 1234 | 26.01 | Calibrated, frozen |
| top2_phase_oracle | 71.23% | 86.69% | 1234 | 26.35 | True rates by phase |
| top2_window_512_128 | 68.89% | 85.83% | 2444 | 219.58 | Rolling fit |
| top2_exactbank_995 | 71.19% | 86.65% | 190009 | 184.92 | Online rate hypotheses |
| collapsed_bank_995 | 66.85% | 86.45% | 2386 | 215.53 | Online rate hypotheses |
| exclusive_full_frozen_calibrated | 66.70% | 86.71% | 4265 | 39.24 | Separate calibration, frozen |
| exclusive_full_known_schedule | 72.39% | 86.93% | 4265 | 44.86 | True rates by phase |
| exclusive_sparse_top4_known_schedule | 72.34% | 86.93% | 1817 | 204.73 | True rates by phase |


![Corrected per-condition comparison](D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M08-EXCLUSIVE-PER-KEY-POSTERIOR-V04_20261205_113159.svg)

## Decision

The corrected run retains the state-representation signal under known rate schedules, but the effect is modest and privileged. Dense full state costs 4265 B vs 1234 B top-2 and runs 44.86 ms/episode vs 26.35 ms. Top-4 cuts state to 1817 B but costs 204.73 ms due Python/NumPy sparse work. Frozen calibration shows no consistent accuracy improvement. This is not yet an overall efficiency win, online-learning win, or language-model result.

The prior serial-channel HMM claims in V01, compression V02, and direct-sparse V03 are **superseded**, not erased: their raw files remain intact for audit, but those equations did not match the actual event generator. The corrected V04 is the valid result for this task.

Next: test a batched/compiled implementation of this corrected exclusive-event posterior at larger K and V, while retaining top-2 and exact rate-bank controls. Then learn rates online without phase schedule information. Keep synthetic memory work tied to the ultimate goal—trainable language generation—and do not call this a language result.

## Artifacts

- Raw corrected run: `results/raw/M08-EXCLUSIVE-PER-KEY-POSTERIOR-V04_20261205_113159.json`
- Graph: `results/plots/M08-EXCLUSIVE-PER-KEY-POSTERIOR-V04_20261205_113159.svg`
- Leaderboard: `results/leaderboard/exclusive_per_key_posterior.csv`
- Architecture: `architectures/experimental/per_key_exclusive_relation_posterior_v02.py`
- Runner/config: `scripts/run_m08_exclusive_per_key_posterior_v04.py`, `experiment_configs/m08_exclusive_per_key_posterior_v04.json`

State bytes are model-state estimates, not peak RSS. Runtime is descriptive CPU measurement; known rates are privileged.
