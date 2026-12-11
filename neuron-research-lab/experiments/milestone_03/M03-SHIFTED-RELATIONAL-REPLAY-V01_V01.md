# M03-SHIFTED-RELATIONAL-REPLAY-V01 — online relational learning under sequential shifts

- **Date:** 2026-12-11
- **Research question:** Under changing noisy input-output relations, which online learner adapts to revisions while retaining unchanged relations, and at what state/compute cost?
- **Hypothesis:** Packed EDRN will retain stable relations under one-off contradictory observations and revise confirmed relations with less state than replay MLP, while replay MLP will outperform online MLP on late overall accuracy.
- **Seeds:** [8101, 8107, 8111, 8117, 8123]; identical generated streams per seed supplied to all learners.
- **Protocol:** 32 relations and 12 categorical values across 6 stages. Stage 1 introduces all mappings. Later stages revise 25% of keys with repeated observations; 10% of unchanged keys receive one contradictory observation. Observation-label noise is 5%. Evaluate every key after each stage.
- **Conditions:** Packed EDRN V0.4 (support 2), packed Bayesian BRN V0.6 (repeat/revision/noise priors .70/.20/.10), last-write table, online MLP, reservoir-replay MLP (capacity 128). Neural inputs are one-hot key IDs; parser is intentionally excluded.
- **Compute:** Both MLPs take one optimizer step per observation. Replay MLP adds one stored example per update after the buffer fills; examples processed are reported in raw results. Replay has a higher example compute budget.
- **Environment:** Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6, CPU, 2 Torch threads.
- **Baseline rationale:** Experience replay is a standard continual-learning control; the protocol reports current revision accuracy and retention on unchanged relations separately, consistent with evaluating adaptation and forgetting as distinct outcomes ([Experience Replay for Continual Learning](https://proceedings.neurips.cc/paper_files/paper/2019/hash/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Abstract.html)).

## Late-stage results (stages 4–6 averaged within each seed; mean ± sample SD across 5 seeds)

| Model | Overall accuracy | Stable retention | Revision accuracy | Stage 1→6 accuracy change | Estimated state bytes |
|---|---:|---:|---:|---:|---:|
| edrn_v04_packed | 0.952 ± 0.025 | 0.958 ± 0.033 | 0.933 ± 0.037 | -0.056 ± 0.041 | 530 |
| last_write | 0.785 ± 0.043 | 0.733 ± 0.056 | 0.942 ± 0.023 | -0.181 ± 0.041 | 4112 |
| brn_v06 | 0.785 ± 0.043 | 0.733 ± 0.056 | 0.942 ± 0.023 | -0.181 ± 0.041 | 1753 |
| mlp_online | 0.679 ± 0.031 | 0.608 ± 0.043 | 0.892 ± 0.063 | -0.275 ± 0.102 | 11568 |
| mlp_replay | 0.746 ± 0.054 | 0.731 ± 0.075 | 0.792 ± 0.051 | -0.263 ± 0.110 | 19816 |

Paired late-stage contrasts (EDRN minus comparison):

- **edrn_minus_last_write:** accuracy +0.167 ± 0.036, positive 5/5; stable_retention +0.225 ± 0.062, positive 5/5; revision_accuracy -0.008 ± 0.046, positive 1/5
- **edrn_minus_brn_v06:** accuracy +0.167 ± 0.036, positive 5/5; stable_retention +0.225 ± 0.062, positive 5/5; revision_accuracy -0.008 ± 0.046, positive 1/5
- **edrn_minus_mlp_online:** accuracy +0.273 ± 0.029, positive 5/5; stable_retention +0.350 ± 0.037, positive 5/5; revision_accuracy +0.042 ± 0.088, positive 3/5
- **edrn_minus_mlp_replay:** accuracy +0.206 ± 0.039, positive 5/5; stable_retention +0.228 ± 0.051, positive 5/5; revision_accuracy +0.142 ± 0.076, positive 5/5

Stage 1→6 change is an endpoint trend diagnostic; it is not the standard task-wise forgetting metric because this benchmark revises a shared mapping instead of retaining separate task labels. Raw per-stage/per-seed data: `results/raw/M03-SHIFTED-RELATIONAL-REPLAY-V01_V01.json`. Corrected seed-level summary: `results/processed/M03-SHIFTED-RELATIONAL-REPLAY-V01-SEED-AGGREGATION-CORRECTION.json`.

## Interpretation and limits

The synthetic stream isolates update rules from parsing and language generation. EDRN's support threshold matches the two-repeat revision pattern and therefore may favor its mechanism. BRN priors are matched to generated rates. Replay adds one stored sample to each update, so its example compute is higher. EDRN retained more unchanged relations, while replay improved online MLP stable retention at a cost to revision accuracy. These results do not show general continual-learning superiority; the learner/task scale is small, and the memory systems receive symbolic keys directly.

## Reproduction

Run `python scripts/run_m03_shifted_relational_replay_v01.py` from `neuron-research-lab/`; then `python scripts/analyze_m03_shifted_relational_replay_v01.py` to regenerate the seed-level corrected summary. Experiment configuration is embedded in the runner and raw file.
