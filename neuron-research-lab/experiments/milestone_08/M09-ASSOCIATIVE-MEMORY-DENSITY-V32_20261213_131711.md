# M09-ASSOCIATIVE-MEMORY-DENSITY-V32 — post-hoc bank-density diagnostic

This experiment reuses the five V31R2 Frankenstein joint-memory checkpoints. No model was retrained. The final 10% was already scored in V31R2 and is reused here; treat all V32 test results as exploratory, not a fresh confirmation.

## Question and protocol

Does thinning the global latent key/value bank reduce distractors enough to improve held-out next-byte NLL while cutting memory and query cost? For each saved seed, build banks with byte write strides 64/128/256/512/1024; choose the retrieval-scale multiplier using only the middle calibration split; then score every fixed stride and the calibration-selected stride on the reused final tail. Baselines use the identical per-seed V31R2 scores.

## Results by bank stride

| Stride bytes | NLL | Accuracy | Top-1 retrieval | Effective gate | Entries | State bytes | Build s | Test query s | Scale | Δ NLL vs no-memory |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 2.57907 ± 0.03880 | 0.2775 ± 0.0068 | 0.1335 ± 0.0335 | 0.0441 | 5360 | 385920 | 0.835 | 0.728 | 2.00 | -0.00517 ± 0.00332 (5/5) |
| 128 | 2.57814 ± 0.03874 | 0.2801 ± 0.0067 | 0.1437 ± 0.0245 | 0.0441 | 2680 | 192960 | 0.432 | 0.420 | 2.00 | -0.00611 ± 0.00243 (5/5) |
| 256 | 2.58001 ± 0.03861 | 0.2784 ± 0.0080 | 0.1459 ± 0.0256 | 0.0381 | 1340 | 96480 | 0.196 | 0.422 | 1.70 | -0.00424 ± 0.00331 (5/5) |
| 512 | 2.58054 ± 0.03835 | 0.2773 ± 0.0084 | 0.1534 ± 0.0290 | 0.0371 | 670 | 48240 | 0.108 | 0.453 | 1.65 | -0.00371 ± 0.00320 (5/5) |
| 1024 | 2.58139 ± 0.03780 | 0.2777 ± 0.0075 | 0.1556 ± 0.0309 | 0.0362 | 335 | 24120 | 0.052 | 0.437 | 1.60 | -0.00286 ± 0.00228 (4/5) |

![NLL by bank density](../../results/plots/M09-ASSOCIATIVE-MEMORY-DENSITY-V32_20261213_131711.svg)

## Calibration-selected density

Per-seed calibration chose strides {'64': 0, '128': 2, '256': 3, '512': 0, '1024': 0}. On the reused test tail, selected-stride NLL was 2.57847 ± 0.03839; paired difference vs joint-no-memory was -0.00577 ± 0.00136, lower on 5/5 seeds.

## Interpretation

V31R2 found only a small external-bank increment and a low learned gate. This diagnostic asks whether the bank contains too many distractor keys. A sparsity win would be an inference/storage tradeoff for this checkpoint, not a new architecture claim. Since the final test block has prior exposure, even a positive result needs a fresh-seed/corpus confirmation before it can earn a roadmap gate.

## Reproduction and artifacts

Run `.venv\Scripts\python.exe scripts\run_m09_associative_memory_density_v32.py`. Config: `experiment_configs/m09_associative_memory_density_v32.json`; source: `results/raw/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01R2-FRANKENSTEIN_20261213_130016.json`; raw: `results/raw/M09-ASSOCIATIVE-MEMORY-DENSITY-V32_20261213_131711.json`; plot: `results/plots/M09-ASSOCIATIVE-MEMORY-DENSITY-V32_20261213_131711.svg`.
