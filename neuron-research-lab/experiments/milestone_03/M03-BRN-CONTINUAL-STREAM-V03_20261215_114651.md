# M03-BRN-CONTINUAL-STREAM-V03 — BRN online continual relational learning

- **Question:** Does explicit per-key repeated-candidate evidence improve BRN revision handling without the noise-rate overestimation observed in V0.11?
- **Hypothesis:** A sparse revision-aware candidate register will improve late revision accuracy over fixed BRN V0.10 and last-write when revisions are repeated, while leaving isolated stable-key conflicts uncommitted and retaining low online update cost.
- **Seeds:** [93101, 93107, 93111, 93117, 93123]; identical input event stream per seed for every condition.
- **Protocol:** 256 relation keys, 128 values, 12 sequential stages. Initial mappings repeat 3 times. Each later stage revises 20% of keys with either one or three observations, selected independently per key; 10% of currently stable keys receive one wrong observation. Observation noise shifts according to the checked-in config. Only observed key/value events update learners; gold current values are used for stage-end scoring.
- **Conditions:** fixed sparse BRN V0.10; adaptive sparse BRN V0.11; BRN V0.12 revision-aware candidate; last-write; online AdamW MLP; reservoir-replay AdamW MLP. Neural variants share initialization per seed and take one optimizer step per observation. Replay draws up to 8 stored examples in addition to the current example; examples and wall time are reported.
- **Hardware/software:** cpu, 4 Torch threads, Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0, CPU Intel64 Family 6 Model 142 Stepping 12, GenuineIntel.
- **Limit:** this is a parser-free synthetic associative-learning benchmark. It measures the memory/update primitive, not language generation or document extraction.

![Accuracy by stage](../../results/plots/M03-BRN-CONTINUAL-STREAM-V03_20261215_114651.svg)

## Late-stage results (stages 7–12, mean ± sample SD across seeds)

| Model | Overall accuracy | Current stable facts | Current revisions | Never-revised retention | Update sec/stream | Estimated persistent bytes |
|---|---:|---:|---:|---:|---:|---:|
| brn_adaptive_v11 | 0.489 ± 0.032 | 0.507 ± 0.037 | 0.419 ± 0.040 | 0.807 ± 0.035 | 0.046 | 3938 |
| brn_fixed_v10 | 0.536 ± 0.018 | 0.511 ± 0.018 | 0.637 ± 0.022 | 0.846 ± 0.021 | 0.066 | 3938 |
| brn_revision_aware_v12 | 0.536 ± 0.018 | 0.511 ± 0.018 | 0.637 ± 0.022 | 0.846 ± 0.021 | 0.036 | 5668 |
| last_write | 0.518 ± 0.029 | 0.483 ± 0.029 | 0.661 ± 0.027 | 0.547 ± 0.018 | 0.007 | 32856 |
| mlp_online_adamw | 0.400 ± 0.016 | 0.341 ± 0.016 | 0.640 ± 0.023 | 0.283 ± 0.010 | 4.891 | 394752 |
| mlp_reservoir_replay_adamw | 0.314 ± 0.018 | 0.314 ± 0.018 | 0.314 ± 0.020 | 0.770 ± 0.033 | 4.682 | 427640 |

The process peak RSS is measured for the shared multi-condition run per seed and is not attributed to individual models. Optimizer-state and replay-buffer estimates are reported separately in the raw JSON. Timings are CPU-only wall-clock samples; interpretation should be bounded to this machine and implementation.

### Resource detail

| System | Model/state bytes | AdamW optimizer-state bytes | Replay-buffer bytes |
|---|---:|---:|---:|
| BRN V0.10 / V0.11 | 3938 | 0 | 0 |
| BRN V0.12 | 5668 | 0 | 0 |
| Last-write | 32856 | 0 | 0 |
| Online MLP | 394752 | 789520 | 0 |
| Replay MLP | 394752 | 789520 | 32888 |

The model/state column estimates serving state; optimizer state is training-only. Replay adds stored observations for future updates. Peak RSS was **305.0 MB** on average for the shared process and includes Python, PyTorch and all comparison models. Full runner elapsed wall time was not recorded as a separate metric; the per-condition update times above exclude model initialization and query evaluation.

## Decisions

- Paired contrasts and the preregistered gate: see this report's results section below and `results/raw/M03-BRN-CONTINUAL-STREAM-V03_20261215_114651.json`.
- A win on one memory metric is not a language-model breakthrough. Continue to a natural-text/decoder integration only if BRN shows a useful retention/update-cost tradeoff here.

## Reproduction

`python scripts/run_m03_brn_continual_stream_v02.py --config experiment_configs/m03_brn_continual_stream_v03.json`

## Paired contrasts and predeclared gate

- BRN V0.12 revision-aware minus `last_write` late accuracy: **+1.77 ± 1.36 pp**, positive on 4/5 seeds.
- BRN V0.12 revision-aware minus `mlp_online_adamw` late accuracy: **+13.59 ± 0.81 pp**, positive on 5/5 seeds.
- BRN V0.12 revision-aware minus `mlp_reservoir_replay_adamw` late accuracy: **+22.21 ± 1.17 pp**, positive on 5/5 seeds.
- BRN V0.12 revision-aware minus `last_write` late revision accuracy: **-2.42 ± 0.72 pp**, positive on 0/5 seeds.
- BRN V0.12 revision-aware minus `mlp_reservoir_replay_adamw` late revision accuracy: **+32.35 ± 1.46 pp**, positive on 5/5 seeds.
- BRN V0.12 revision-aware / online MLP update wall-time ratio: **0.0074 ± 0.0001**.

Predeclared Pareto gate met: **False**. Gate requires the candidate to be within 5 pp of replay on late accuracy in at least 4/5 seeds, improve late revision accuracy over last-write by at least 2 pp in at least 4/5 seeds, and use no more than half the online MLP's update time on average. Parser was excluded by design; all conditions see identical structured observations.

## Candidate-rule diagnostic and decision

V0.12 had 60–78 candidate commits per seed, but a deterministic replay of each exact input stream found **zero changed stage-end MAP decisions** compared with fixed BRN V0.10 across all five seeds. The base sparse posterior had already selected the same values, so the candidate-register commit was behaviorally redundant for the evaluated readout. It increased estimated state from 3,938 B to 5,668 B (+44%) and did not improve accuracy, retention, or revision score. This post-hoc diagnostic replays only BRN updates; its per-stage counts are preserved at `results/processed/M03-BRN-V12-COMMIT-EFFECTS-V01.json` and its runner is `scripts/analyze_m03_brn_v12_commit_effects_v01.py`.

**Hypothesis failed:** repeated-candidate confirmation did not separate genuine revisions from noise in a way that changed predictions. Reject V0.12 as an accuracy/memory improvement for this benchmark. The V0.11 adaptive estimator also remains rejected due to noise-rate overestimation. Keep V0.10 as the current sparse BRN reference. No language-model or Transformer baseline was beaten.

The measured V0.12 update time is lower than V0.10 in this run (0.036 vs 0.066 s per stream), but query decisions were identical and Python timings are sensitive to execution order; do not claim a speed improvement from this single paired run. The added 1.73 KB of state is a clear cost without measured readout benefit.
