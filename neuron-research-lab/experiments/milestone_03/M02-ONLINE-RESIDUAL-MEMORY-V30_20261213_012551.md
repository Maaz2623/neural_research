# M02-ONLINE-RESIDUAL-MEMORY-V30 — prequential residual-memory adaptation

Five seeds `[28201, 28207, 28213, 28217, 28221]` on Tiny Shakespeare. The 13,056-parameter, 20-unit GRU trains on the first 70%; residual memory is initialized from an independent 70–80% block; α is calibrated prequentially on 80–90%; the final 10% is untouched test. For each sampled context, we predict first, then reveal the true next byte and update memory. Calibration and test each restart from the same post-fit memory state. Writes occur every 16 bytes; hidden keys use 128-byte windows.

## Results

Mean ± sample SD over seeds. State/update costs are measured for the memory rules; all routes share the same trained GRU.

| Route | Test NLL (nats/byte) | Accuracy | α | State | Test μs/update |
|---|---:|---:|---:|---:|---:|
| GRU only | 3.2373 ± 0.0327 | 0.169 ± 0.019 | 0 | 0 B | — |
| additive_residual_static | 3.2373 ± 0.0327 | 0.169 ± 0.019 | 0.00 | 20480 B | — |
| additive_residual_online | 3.2373 ± 0.0327 | 0.169 ± 0.019 | 0.00 | 20480 B | 54.55 |
| delta_residual_static | 3.2373 ± 0.0327 | 0.169 ± 0.019 | 0.00 | 20480 B | — |
| delta_residual_online | 3.2373 ± 0.0327 | 0.169 ± 0.019 | 0.00 | 20480 B | 65.78 |
| diagonal_residual_static | 3.2373 ± 0.0327 | 0.169 ± 0.019 | 0.00 | 20560 B | — |
| diagonal_residual_online | 3.2373 ± 0.0327 | 0.169 ± 0.019 | 0.00 | 20560 B | 68.00 |
| full_covariance_residual_static | 3.2373 ± 0.0327 | 0.169 ± 0.019 | 0.00 | 22080 B | — |
| full_covariance_residual_online | 3.2373 ± 0.0327 | 0.169 ± 0.019 | 0.00 | 22080 B | 72.19 |

![Prequential fast-weight results](../../results/plots/M02-ONLINE-RESIDUAL-MEMORY-V30_20261213_012551.svg)

## Paired effects versus GRU

All methods chose α=0 on all five calibration splits, so all static and online test metrics equal the baseline exactly. The predeclared full-covariance online criterion requires at least 0.01 nats/byte gain on 4/5 seeds and mean accuracy loss ≤0.01; it **fails** with 0/5 NLL wins and zero accuracy change.

- additive_residual: online minus GRU +0.00000 ± 0.00000; online minus static +0.00000 ± 0.00000; both exact ties because α=0.
- delta_residual: online minus GRU +0.00000 ± 0.00000; online minus static +0.00000 ± 0.00000; both exact ties because α=0.
- diagonal_residual: online minus GRU +0.00000 ± 0.00000; online minus static +0.00000 ± 0.00000; both exact ties because α=0.
- full_covariance_residual: online minus GRU +0.00000 ± 0.00000; online minus static +0.00000 ± 0.00000; both exact ties because α=0.

Primary full_covariance_residual online test NLL by chronological quartile: `[3.2412, 3.2239, 3.236, 3.2481]`. These are base-GRU metrics because the calibration selected α=0.

## Decision and limits

**Decision: reject post-hoc bounded fast-weight adaptation for this frozen-GRU setting.** This is not evidence against all continuous-learning architectures; it shows these linear hidden-state associations were not useful even after prequential feedback. Teacher-forced online updates consume the true byte after scoring and do not measure free-running generation. The full-covariance rule is established IA-DeltaNet, not a novel update.

**Reporting note:** the first run completed all five seed measurements and wrote the raw JSON, then stopped during report assembly because of a NumPy version-field typo. The renderer was fixed and generated this report, the plot, and leaderboard from the saved raw file; no measurements were rerun or changed.

Total runtime 121.85s; CPU Intel64 Family 6 Model 142 Stepping 12, GenuineIntel, 8 logical CPUs, 15.8 GiB RAM; Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0. Peak process RSS averaged 409.3 MiB.

- Config: `experiment_configs/m02_online_residual_memory_v30.json`
- Runner: `scripts/run_m02_online_residual_memory_v30.py`
- Renderer: `scripts/render_m02_online_residual_memory_v30.py`
- Checkpoints: `checkpoints/M02-ONLINE-RESIDUAL-MEMORY-V30/20261213_012551`
- Raw: `results/raw/M02-ONLINE-RESIDUAL-MEMORY-V30_20261213_012551.json`
- Plot: `results/plots/M02-ONLINE-RESIDUAL-MEMORY-V30_20261213_012551.svg`
