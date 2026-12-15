# M03-BRN-CONTINUAL-STREAM-V02 — BRN online continual relational learning

- **Question:** Can sparse BRN learn changing relations online while retaining stable facts at lower update and serving cost than learned online/replay baselines?
- **Hypothesis:** Adaptive sparse BRN will retain more stable facts per byte than last-write and achieve competitive online revision accuracy, while using less update compute than gradient-based online/replay learners.
- **Seeds:** [92101, 92107, 92111, 92117, 92123]; identical input event stream per seed for every condition.
- **Protocol:** 256 relation keys, 128 values, 12 sequential stages. Initial mappings repeat 3 times. Each later stage revises 20% of keys with either one or three observations, selected independently per key; 10% of currently stable keys receive one wrong observation. Observation noise shifts according to the checked-in config. Only observed key/value events update learners; gold current values are used for stage-end scoring.
- **Conditions:** fixed sparse BRN V0.10; adaptive sparse BRN V0.11; last-write; online AdamW MLP; reservoir-replay AdamW MLP. Neural variants share initialization per seed and take one optimizer step per observation. Replay draws up to 8 stored examples in addition to the current example; examples and wall time are reported.
- **Hardware/software:** cpu, 4 Torch threads, Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0, CPU Intel64 Family 6 Model 142 Stepping 12, GenuineIntel.
- **Limit:** this is a parser-free synthetic associative-learning benchmark. It measures the memory/update primitive, not language generation or document extraction.

![Accuracy by stage](../../results/plots/M03-BRN-CONTINUAL-STREAM-V02_20261215_113543.svg)

## Late-stage results (stages 7–12, mean ± sample SD across seeds)

| Model | Overall accuracy | Current stable facts | Current revisions | Never-revised retention | Update sec/stream | Estimated persistent bytes |
|---|---:|---:|---:|---:|---:|---:|
| brn_adaptive_v11 | 0.513 ± 0.034 | 0.535 ± 0.036 | 0.424 ± 0.031 | 0.836 ± 0.022 | 0.054 | 3938 |
| brn_fixed_v10 | 0.542 ± 0.021 | 0.518 ± 0.022 | 0.642 ± 0.018 | 0.877 ± 0.017 | 0.081 | 3938 |
| last_write | 0.525 ± 0.018 | 0.489 ± 0.019 | 0.668 ± 0.021 | 0.573 ± 0.041 | 0.008 | 32856 |
| mlp_online_adamw | 0.392 ± 0.018 | 0.331 ± 0.017 | 0.637 ± 0.027 | 0.275 ± 0.011 | 5.830 | 394752 |
| mlp_reservoir_replay_adamw | 0.320 ± 0.006 | 0.315 ± 0.012 | 0.339 ± 0.024 | 0.764 ± 0.027 | 5.643 | 427640 |

The process peak RSS is measured for the shared multi-condition run per seed and is not attributed to individual models. Optimizer-state and replay-buffer estimates are reported separately in the raw JSON. Timings are CPU-only wall-clock samples; interpretation should be bounded to this machine and implementation.

### Resource detail

| System | Model/state bytes | AdamW optimizer-state bytes | Replay-buffer bytes |
|---|---:|---:|---:|
| BRN V0.10 / V0.11 | 3938 | 0 | 0 |
| Last-write | 32856 | 0 | 0 |
| Online MLP | 394752 | 789520 | 0 |
| Replay MLP | 394752 | 789520 | 32888 |

The model/state column estimates serving state; optimizer state is training-only. Replay adds stored observations for future updates. Peak RSS was **305.6 MB** on average for the shared process and includes Python, PyTorch and all comparison models. Full runner elapsed wall time was not recorded as a separate metric; the per-condition update times above exclude model initialization and query evaluation.

## Decisions

- Paired contrasts and the preregistered gate: see this report's results section below and `results/raw/M03-BRN-CONTINUAL-STREAM-V02_20261215_113543.json`.
- A win on one memory metric is not a language-model breakthrough. Continue to a natural-text/decoder integration only if BRN shows a useful retention/update-cost tradeoff here.

## Reproduction

`python scripts/run_m03_brn_continual_stream_v02.py --config experiment_configs/m03_brn_continual_stream_v02.json`

## Paired contrasts and predeclared gate

- BRN V0.11 minus `last_write` late accuracy: **-1.16 ± 2.81 pp**, positive on 2/5 seeds.
- BRN V0.11 minus `mlp_online_adamw` late accuracy: **+12.16 ± 3.77 pp**, positive on 5/5 seeds.
- BRN V0.11 minus `mlp_reservoir_replay_adamw` late accuracy: **+19.34 ± 3.09 pp**, positive on 5/5 seeds.
- BRN V0.11 minus `last_write` late revision accuracy: **-24.38 ± 4.43 pp**, positive on 0/5 seeds.
- BRN V0.11 minus `mlp_reservoir_replay_adamw` late revision accuracy: **+8.56 ± 4.27 pp**, positive on 5/5 seeds.
- BRN V0.11 / online MLP update wall-time ratio: **0.0092 ± 0.0003**.

Predeclared Pareto gate met: **False**. Gate requires BRN to be within 5 pp of replay on late accuracy in at least 4/5 seeds, improve late revision accuracy over last-write by at least 2 pp in at least 4/5 seeds, and use no more than half the online MLP's update time on average. Parser was excluded by design; all conditions see identical structured observations.
