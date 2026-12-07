> **Superseded for this synthetic benchmark:** this version models revision followed by independent observation noise. The dataset generator instead selects mutually exclusive revision/noise/stable events. See corrected V04: `experiments/milestone_08/M08-EXCLUSIVE-PER-KEY-POSTERIOR-V04_20261205_113159.md`. Historical implementation, raw result, and measurements remain preserved for audit.

# M08 Per-Key Relation HMM V01 — Bayesian state representation

- **Experiment ID:** M08-PER-KEY-RELATION-HMM-V01
- **Completed:** 2026-12-04T18:15:52Z
- **Question:** Does a full categorical posterior over each key's latent relation improve state tracking compared with compressed top-2 memory?
- **Hypothesis:** A properly normalized per-key posterior should reduce information loss from top-2 truncation. Known-rate and calibrated-rate variants separate state representation from rate estimation.

## Model

For each key k, the unit stores `b_k(z)=P(z_k=z | observations for k)` over V relation values. On a key event with observed value x and rates revision r and noise n, first predict the latent relation through the revision transition:

`q(z) = (1-r)b(z) + r/(V-1) Σ_{u≠z} b(u)`.

Then apply the observation likelihood and normalize:

`b'(z) ∝ q(z) [(1-n) 1[z=x] + n/(V-1) 1[z≠x]]`.

The transition and observation channels are distinct, unlike a single combined event-count update. Each key posterior is independent conditional on the shared rate process. Float32 state is O(KV); each event updates O(V) entries. The brute-force posterior unit test had maximum error 1.8e-08 and passed.

Two conditions were tested: `hmm_frozen_calibrated` uses rates estimated on separate calibration streams and freezes them; `hmm_known_schedule` receives the true generator rates per phase. The latter has oracle information, matching the schedule available to `top2_phase_oracle`; it diagnoses state representation and is not a deployable online result. Evaluation used the same six off-grid shift/access conditions, ten fresh paired seeds, and three streams per seed/condition as recent M08 studies.

## Results

Known-schedule HMM averaged **72.24%** at first-shift+512, vs phase-oracle top-2 **71.23%** and exact rate-bank **71.19%**. Paired gain over phase-oracle top-2 was **+1.01±0.28 pp**, positive on 10/10 seeds; over full exact bank it was +1.05±0.32 pp. This is a promising controlled result for preserving a full posterior when rates are known.

The calibrated frozen HMM averaged 67.01% vs frozen top-2 66.69%; paired difference +0.31±1.25 pp (5/10 positive), effectively no consistent win. The final checkpoint was 86.74% vs phase oracle 86.69%.

| Model | Shift +512 accuracy | Final accuracy | ms/episode | State bytes | Rate information |
|---|---:|---:|---:|---:|---|
| last_write | 63.83% | 82.45% | 2.73 | 8105 | None |
| brn_online_noise | 65.82% | 85.59% | 20.91 | 1250 | Online estimator |
| top2_frozen | 66.69% | 86.45% | 15.13 | 1234 | Calibrated, frozen |
| top2_phase_oracle | 71.23% | 86.69% | 15.50 | 1234 | True phase rates |
| top2_window_512_128 | 68.89% | 85.83% | 132.78 | 2444 | Online refit |
| top2_exactbank_995 | 71.19% | 86.65% | 103.52 | 190009 | Estimated rate bank |
| collapsed_bank_995 | 66.85% | 86.45% | 127.50 | 2386 | Estimated rate bank |
| hmm_frozen_calibrated | 67.01% | 86.72% | 35.69 | 4265 | Separate calibration, then frozen |
| hmm_known_schedule | 72.24% | 86.74% | 41.77 | 4265 | True rates at every phase |


![Per-condition comparison](D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M08-PER-KEY-RELATION-HMM-V01_20261204_234552.svg)

## Interpretation and decision

**We found a useful representation signal, not yet a new efficient neuron.** With true rate schedules, keeping the full distribution improves on an equally informed compressed top-2 baseline in this benchmark, and the per-key posterior equation passes a direct numerical check. This supports the hypothesis that lossy support truncation can discard useful uncertainty. But frozen estimated rates do not show a robust benefit. HMM state is 4,265 B (3.46× top-2), and updates are 41.77 ms/episode vs 15.50 ms for phase-oracle top-2. At 1.01 pp advantage, it is neither end-to-end online learning nor a resource win. No neural RNN/GRU/Transformer or language task was evaluated in this cycle.

Next: retain multiple rate hypotheses with the HMM state and update their weights online, but compress/prune per-key posterior vectors. Begin from float16 and adaptive sparse/top-mass representations, validate predictive equivalence, then evaluate fresh seeds. Include wall time and peak RSS; do not count oracle schedule performance as the primary deployable score. The immediate practical question is whether most of the HMM gain survives with a compact posterior.

## Artifacts and limits

- Raw benchmark: `results/raw/M08-PER-KEY-RELATION-HMM-V01_20261204_234552.json`
- Smoke run (one seed; not pooled): `results/raw/M08-PER-KEY-RELATION-HMM-V01_20261204_234408.json`
- Plot: `results/plots/M08-PER-KEY-RELATION-HMM-V01_20261204_234552.svg`
- Leaderboard: `results/leaderboard/per_key_relation_hmm.csv`
- Architecture note: `architectures/experimental/per_key_relation_hmm_v01.md`
- Runner/config: `scripts/run_m08_per_key_relation_hmm_v01.py`, `experiment_configs/m08_per_key_relation_hmm_v01.json`

CPU-only synthetic categorical relations. State bytes are estimated object state; timing is descriptive on one system. Known schedule is privileged information.
