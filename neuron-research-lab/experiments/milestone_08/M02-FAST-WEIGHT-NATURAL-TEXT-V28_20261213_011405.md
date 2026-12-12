# M02-FAST-WEIGHT-NATURAL-TEXT-V28 — fast-weight memory on byte-GRU states

Tiny Shakespeare byte prediction; five seeds `[28001, 28007, 28013, 28017, 28021]`; chronological 80/10/10 train/calibration/test. The 20-unit GRU is trained only on the first 80%. Its hidden states are frozen, normalized, and subsampled every 32 input bytes to fit four memory rules. A one-scalar logit strength is selected on the middle 10% from `[0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]` and evaluated on the untouched final 10%, sampled every 16 bytes.

## Results

Mean ± sample SD across five seeds; paired NLL is method minus same-seed GRU-only.

| Route | Test NLL (nats/byte) | Test accuracy | Memory state | Update μs/write | Mean α |
|---|---:|---:|---:|---:|---:|
| GRU only | 3.2168 ± 0.0272 | 0.168 ± 0.010 | 0 B | — | 0 |
| additive_fast_weight | 3.2168 ± 0.0272 | 0.168 ± 0.010 | 20480 B | 15.76 ± 0.53 | 0.00 ± 0.00 |
| delta_rule | 3.2168 ± 0.0272 | 0.168 ± 0.010 | 20480 B | 17.32 ± 1.32 | 0.00 ± 0.00 |
| diagonal_preconditioned_delta | 3.2168 ± 0.0272 | 0.168 ± 0.010 | 20560 B | 25.40 ± 1.68 | 0.00 ± 0.00 |
| full_covariance_preconditioned_delta | 3.2168 ± 0.0272 | 0.168 ± 0.010 | 22080 B | 30.92 ± 3.15 | 0.00 ± 0.00 |

![Held-out loss and standalone memory accuracy](../../results/plots/M02-FAST-WEIGHT-NATURAL-TEXT-V28_20261213_011405.svg)

Standalone memory accuracy was 14.70% ± 0.00% for additive fast weights, 5.70% ± 0.37% for delta, 5.73% ± 0.41% for diagonal preconditioning, and 7.97% ± 1.53% for full covariance. The GRU reached 16.80% ± 0.98%. All memory-only NLLs were also worse than the GRU's.

## Paired effects

- additive_fast_weight vs GRU: +0.00000 ± 0.00000 nats/byte; 0/5 seeds improve; per-seed `[0.0, 0.0, 0.0, 0.0, 0.0]`.
- delta_rule vs GRU: +0.00000 ± 0.00000 nats/byte; 0/5 seeds improve; per-seed `[0.0, 0.0, 0.0, 0.0, 0.0]`.
- diagonal_preconditioned_delta vs GRU: +0.00000 ± 0.00000 nats/byte; 0/5 seeds improve; per-seed `[0.0, 0.0, 0.0, 0.0, 0.0]`.
- full_covariance_preconditioned_delta vs GRU: +0.00000 ± 0.00000 nats/byte; 0/5 seeds improve; per-seed `[0.0, 0.0, 0.0, 0.0, 0.0]`.
- Full covariance vs standard delta: +0.00000 ± 0.00000; 0/5 seeds improve.

## Interpretation and limits

This tests whether an existing interference-aware write rule helps when keys are learned recurrent states on real text. A positive result would be a language-task integration result, not a new update algorithm. The fixed GRU and all memory variants use the same learned representations, training stream, calibration, and test positions. Because each memory selected α=0, fusion reproduced the GRU exactly; the memory-only readouts were weaker. **Decision: reject this frozen-state readout for the tested setup.** Preconditioned state adds 80 B (diagonal) or 1.6 KB (full covariance); their writes take 1.5× and 1.8× standard delta, respectively, without improving loss. No generation quality was measured.

Training duration mean 14.20s; hidden-state extraction mean 4.78s; total wall time 113.91s. Model size 13,056 trainable parameters; 250 AdamW steps, batch 16, context 128, learning rate 0.001, weight decay 0.01. Environment: CPU Intel64 Family 6 Model 142 Stepping 12, GenuineIntel, 8 logical CPUs, 15.8 GiB RAM, Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0. Peak RSS averaged about 358 MB. Per-query memory inference time was not separately measured.

Next: test whether sequential post-prediction updates help a bounded state adapt to newly observed text. The next run is prequential, scores before revealing each target, and resets test memory to its pre-test state; it is not a generation-quality test.

- Config: `experiment_configs/m02_fast_weight_natural_text_v28.json`
- Checkpoints: `checkpoints/M02-FAST-WEIGHT-NATURAL-TEXT-V28/20261213_011405`
- Raw: `results/raw/M02-FAST-WEIGHT-NATURAL-TEXT-V28_20261213_011405.json`
