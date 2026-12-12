# M02-FAST-WEIGHT-RESIDUAL-MEMORY-V29 — out-of-sample residual memory

Tiny Shakespeare byte prediction; five seeds `[28101, 28107, 28113, 28117, 28121]`. Chronological split: GRU train 70%, separate memory-fit block 70%–80%, scalar calibration 80%–90%, untouched test tail 90%–100%. The 20-unit GRU is frozen before memory fitting. Label memories store one-hot next bytes; residual memories store one-hot minus the frozen GRU's predicted probability on the separate memory-fit block. A single logit-strength scalar is selected on calibration targets from `[0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]`; keys are normalized hidden states from 128-byte windows and writes are sampled every 8 bytes.

## Results

Mean ± sample SD across five seeds; paired NLL is method minus same-seed GRU-only.

| Route | Test NLL (nats/byte) | Test accuracy | Memory state | Update μs/write | Mean α |
|---|---:|---:|---:|---:|---:|
| GRU only | 3.2063 ± 0.0420 | 0.167 ± 0.015 | 0 B | — | 0 |
| additive_full_target | 3.2063 ± 0.0420 | 0.167 ± 0.015 | 20480 B | 17.29 ± 1.01 | 0.00 ± 0.00 |
| delta_full_target | 3.2063 ± 0.0420 | 0.167 ± 0.015 | 20480 B | 18.38 ± 3.75 | 0.00 ± 0.00 |
| additive_residual_target | 3.2063 ± 0.0420 | 0.167 ± 0.015 | 20480 B | 12.56 ± 2.00 | 0.00 ± 0.00 |
| delta_residual_target | 3.2063 ± 0.0420 | 0.167 ± 0.015 | 20480 B | 17.27 ± 1.97 | 0.00 ± 0.00 |
| diagonal_residual_target | 3.2063 ± 0.0420 | 0.167 ± 0.015 | 20560 B | 23.66 ± 0.76 | 0.00 ± 0.00 |
| full_covariance_residual_target | 3.2063 ± 0.0420 | 0.167 ± 0.015 | 22080 B | 29.10 ± 1.03 | 0.00 ± 0.00 |

![Held-out loss and standalone memory accuracy](../../results/plots/M02-FAST-WEIGHT-RESIDUAL-MEMORY-V29_20261213_011953.svg)

All calibrated routes chose α=0 on all seeds, so their test NLL and accuracy exactly equal the GRU. Standalone memory accuracy was 14.70% ± 0.00% (additive full label), 5.34% ± 0.41% (delta full label), 12.14% ± 5.53% (additive residual), 5.35% ± 0.40% (delta residual), 5.35% ± 0.40% (diagonal residual), and 7.45% ± 0.66% (full-covariance residual), versus GRU 16.71% ± 1.45%.

## Paired effects

- additive_full_target vs GRU: +0.00000 ± 0.00000 nats/byte; 0/5 seeds improve; per-seed `[0.0, 0.0, 0.0, 0.0, 0.0]`.
- delta_full_target vs GRU: +0.00000 ± 0.00000 nats/byte; 0/5 seeds improve; per-seed `[0.0, 0.0, 0.0, 0.0, 0.0]`.
- additive_residual_target vs GRU: +0.00000 ± 0.00000 nats/byte; 0/5 seeds improve; per-seed `[0.0, 0.0, 0.0, 0.0, 0.0]`.
- delta_residual_target vs GRU: +0.00000 ± 0.00000 nats/byte; 0/5 seeds improve; per-seed `[0.0, 0.0, 0.0, 0.0, 0.0]`.
- diagonal_residual_target vs GRU: +0.00000 ± 0.00000 nats/byte; 0/5 seeds improve; per-seed `[0.0, 0.0, 0.0, 0.0, 0.0]`.
- full_covariance_residual_target vs GRU: +0.00000 ± 0.00000 nats/byte; 0/5 seeds improve; per-seed `[0.0, 0.0, 0.0, 0.0, 0.0]`.
- Full covariance residual vs delta residual: +0.00000 ± 0.00000; 0/5 seeds improve.

## Interpretation and limits

This tests whether residual targets help a post-hoc memory encode what a frozen language model misses. **The hypothesis failed:** even with an independent memory-fit block and no calibration/test leakage, every calibrated route chose α=0; no route improved held-out loss. Standalone memory accuracy stayed below the GRU. This points to a representation/addressing mismatch, not a need for a different scalar gate. The full-covariance update is established IA-DeltaNet and brings no new algorithmic novelty. No human generation evaluation was run.

Training duration mean 13.85s; hidden-state extraction mean 3.21s; total wall time 102.41s. Model size 13,056 parameters; 250 AdamW steps, batch 16, context 128, learning rate 0.001, weight decay 0.01. Environment: CPU Intel64 Family 6 Model 142 Stepping 12, GenuineIntel, 8 logical CPUs, Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0; peak RSS about 356 MB. Memory-only inference duration was not separately measured.

Decision: stop static full-label and residual fast-weight retrieval over frozen GRU states. Next test whether sequential post-prediction updates can adapt a bounded state to newly observed text.

- Config: `experiment_configs/m02_fast_weight_residual_memory_v29.json`
- Checkpoints: `checkpoints/M02-FAST-WEIGHT-RESIDUAL-MEMORY-V29/20261213_011953`
- Raw: `results/raw/M02-FAST-WEIGHT-RESIDUAL-MEMORY-V29_20261213_011953.json`
