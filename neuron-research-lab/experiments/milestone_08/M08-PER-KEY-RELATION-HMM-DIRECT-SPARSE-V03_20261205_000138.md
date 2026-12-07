> **Superseded for this synthetic benchmark:** this version models revision followed by independent observation noise. The dataset generator instead selects mutually exclusive revision/noise/stable events. See corrected V04: `experiments/milestone_08/M08-EXCLUSIVE-PER-KEY-POSTERIOR-V04_20261205_113159.md`. Historical implementation, raw result, and measurements remain preserved for audit.

# M08 Direct Sparse Relation HMM V03

- **Experiment ID:** M08-PER-KEY-RELATION-HMM-DIRECT-SPARSE-V03
- **Completed:** 2026-12-04T18:31:38Z
- **Question:** Can top-m relation-state updates avoid dense reconstruction and improve CPU runtime without changing the approximation?
- **Hypothesis:** Direct updates over explicit values and residual mass preserve top-4 accuracy/state while reducing update overhead.

## Method

For `m=4`, the state stores four IDs, four probabilities, and residual mass uniformly distributed among omitted values. For explicit state probability pᵢ, relation revision predicts `qᵢ = A pᵢ + B`, with `A=1-r-r/(V−1)` and `B=r/(V−1)`. The omitted tail has per-value mass `R/(V−m)` and the same transition. Apply the observation likelihood `(1−n)` for the observed value and `n/(V−1)` otherwise, select the top four candidates among current explicit IDs and the observed/tail candidates, and normalize the remaining mass into R. This avoids allocating a dense V-vector; current implementation uses NumPy small arrays and Python selection.

Validation against the existing reconstruct-and-prune implementation: 1200 events over changing rates; max posterior difference 8.9e-08; query mismatches 0; passed **True**. Brute-force HMM equation check max error 1.8e-08. Full evaluation is six conditions, ten fresh paired seeds, three episodes/seed/condition. All HMM variants received the known phase schedule, so results diagnose representation/implementation only.

## Results

Top-4 direct and reconstruct/prune versions both averaged **72.22%** at shift+512; paired direct-minus-reference +0.000±0.000 pp (0/10 positive). Direct sparse vs dense float32 was -0.017±0.055 pp. State was 1705 B vs float32 4265 B (60% smaller), and exact-rate top-2 1234 B.

However, direct sparse measured **123.57 ms/episode**, slower than reconstruct/prune top-4 (102.93 ms), float32 dense (37.47 ms), float16 dense (37.72 ms), and phase-oracle top-2 (14.13 ms). It preserves the storage reduction but does not improve actual runtime. Float16 remains the better compact HMM option here: 72.24% accuracy and 2217 B, although still slower/larger than top-2.

| Method | Accuracy +512 | Final accuracy | State bytes | Runtime ms/episode |
|---|---:|---:|---:|---:|
| top2_phase_oracle | 71.23% | 86.69% | 1234 | 14.13 |
| top2_exactbank_995 | 71.19% | 86.65% | 190009 | 93.30 |
| hmm_fp32_known | 72.24% | 86.74% | 4265 | 37.47 |
| hmm_fp16_known | 72.24% | 86.74% | 2217 | 37.72 |
| hmm_top4_known | 72.22% | 86.73% | 1705 | 102.93 |
| hmm_top4_direct_known | 72.22% | 86.73% | 1705 | 123.57 |


![Direct sparse per-condition accuracy comparison](D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M08-PER-KEY-RELATION-HMM-DIRECT-SPARSE-V03_20261205_000138.svg)

## Decision

The direct update is mathematically equivalent to reconstruct-and-prune on the tested stream, but the performance hypothesis failed: scalar Python bookkeeping and small NumPy allocations cost more than dense vector arithmetic at V=16. Top-4 retains the accuracy and memory trade-off, but is neither faster nor smaller than top-2. No overall efficiency win, and no online-rate or language-model evidence.

Also preserve two excluded smoke diagnostics: `...235926.json` failed sparse-filter equivalence (the first draft omitted a new observed candidate from sparse selection); `...000004.json` passed the corrected filter check but the runner instantiated the direct candidate densely. Neither informs the full benchmark.

Next investigate batched updates across keys or a compiled kernel so event updates are fused; benchmark at larger V and key counts where dense O(V) work is costly. Then integrate online rate hypotheses with no oracle schedule and compare fresh seeds. Advance toward language only after this memory primitive has a credible online accuracy/cost profile; the ultimate objective remains a trainable model that generates language.

## Artifacts

- Raw full run: `results/raw/M08-PER-KEY-RELATION-HMM-DIRECT-SPARSE-V03_20261205_000138.json`
- Report: `experiments/milestone_08/M08-PER-KEY-RELATION-HMM-DIRECT-SPARSE-V03_20261205_000138.md`
- Plot: `results/plots/M08-PER-KEY-RELATION-HMM-DIRECT-SPARSE-V03_20261205_000138.svg`
- Leaderboard: `results/leaderboard/per_key_relation_hmm_direct_sparse.csv`
- Runner/config: `scripts/run_m08_per_key_relation_hmm_direct_sparse_v03.py`, `experiment_configs/m08_per_key_relation_hmm_direct_sparse_v03.json`
- Implementation: `architectures/experimental/per_key_relation_hmm_v01.py`

Known phase rates are privileged. State estimate excludes process peak RSS; runtime is single-host CPU measurement.
