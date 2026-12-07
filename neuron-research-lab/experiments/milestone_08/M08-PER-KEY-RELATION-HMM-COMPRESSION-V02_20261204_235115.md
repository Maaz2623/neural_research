> **Superseded for this synthetic benchmark:** this version models revision followed by independent observation noise. The dataset generator instead selects mutually exclusive revision/noise/stable events. See corrected V04: `experiments/milestone_08/M08-EXCLUSIVE-PER-KEY-POSTERIOR-V04_20261205_113159.md`. Historical implementation, raw result, and measurements remain preserved for audit.

# M08 Per-Key Relation HMM Compression V02

- **Experiment ID:** M08-PER-KEY-RELATION-HMM-COMPRESSION-V02
- **Completed:** 2026-12-04T18:21:15Z
- **Research question:** Can the full per-key Bayesian posterior be compressed without losing its representation gain?
- **Hypothesis:** Float16 storage and top-m-plus-residual encoding preserve shift accuracy with materially lower state.

## Changes and validation

Kept the V01 HMM transition/emission update unchanged. Compared float32 dense, float16 dense, and genuine sparse top-8/top-4 storage. Sparse state stores m categorical IDs and probabilities plus one uniform residual mass for all omitted values; on update it reconstructs the 16-way distribution, applies the exact posterior update, retains the m largest entries, and sums the remainder. Every HMM received true phase rates; this is an oracle-rate compression diagnostic. Six conditions, ten fresh paired seeds, three streams per seed/condition. The direct brute-force update check passed at 1.8e-08 maximum posterior error.

## Results

Float32 HMM averaged **72.24%** at shift+512. Float16 averaged **72.24%**; paired difference +0.000±0.000 pp (0/10 positive). Float16 reduced estimated state from 4265 to 2217 bytes (48.0% reduction) with essentially unchanged measured runtime.

True top-8 sparse HMM averaged 72.24% with 2985 B state; paired vs float32 +0.000±0.000 pp (0/10 positive). Top-4 averaged 72.22%, 1705 B state, paired difference -0.017±0.055 pp (1/10 positive). Top-4 retains 40.0% of dense state, but increased runtime from 39.51 to 110.12 ms/episode because sparse updates reconstruct and prune the vector in Python/NumPy. Top-8 is similarly slower.

Float32 HMM vs phase-oracle top-2 was +1.01±0.28 pp (10/10 positive) in this same compression run. This remains an oracle-rate representation result.

| Representation | Accuracy +512 | Final accuracy | State bytes | Runtime ms/episode |
|---|---:|---:|---:|---:|
| top2_phase_oracle | 71.23% | 86.69% | 1234 | 14.28 |
| top2_exactbank_995 | 71.19% | 86.65% | 190009 | 97.39 |
| hmm_fp32_known | 72.24% | 86.74% | 4265 | 39.51 |
| hmm_fp16_known | 72.24% | 86.74% | 2217 | 39.84 |
| hmm_top8_known | 72.24% | 86.74% | 2985 | 110.05 |
| hmm_top4_known | 72.22% | 86.73% | 1705 | 110.12 |


![Compression accuracy comparison](D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M08-PER-KEY-RELATION-HMM-COMPRESSION-V02_20261204_235115.svg)

## Decision

**Useful efficiency result, no overall win.** Float16 preserves measured accuracy while nearly halving state. Top-4 residual compression preserves nearly all accuracy while cutting estimated state by about 60%, but is materially slower on CPU. Neither is smaller than the top-2 baseline (1,234 B); float16 and top-4 remain 2,217 B and 1,705 B. Known rates are privileged, and no online rate learner is present. Do not call these a superior neuron yet.

Next: implement a compiled/vectorized sparse update or use exact low-rank/residual updates that avoid reconstructing every omitted dimension. Then combine compact posterior with online rate hypotheses and evaluate with no known schedule. Include end-to-end CPU timing and process peak memory. The eventual target remains efficient continuous learning that can support language generation; this synthetic memory benchmark is only a building block.

## Artifacts

- Raw results: `results/raw/M08-PER-KEY-RELATION-HMM-COMPRESSION-V02_20261204_235115.json`
- Smoke run, one seed and excluded: `results/raw/M08-PER-KEY-RELATION-HMM-COMPRESSION-V02_20261204_234948.json`
- Plot: `results/plots/M08-PER-KEY-RELATION-HMM-COMPRESSION-V02_20261204_235115.svg`
- Leaderboard: `results/leaderboard/per_key_relation_hmm_compression.csv`
- Runner/config: `scripts/run_m08_per_key_relation_hmm_compression_v02.py`, `experiment_configs/m08_per_key_relation_hmm_compression_v02.json`
- Architecture: `architectures/experimental/per_key_relation_hmm_v01.py`

State values are model estimates, runtime is single-machine CPU timing. HMM known-rate performance is not deployable performance.
