# M08 — Surprise-triggered memory experts (V01)

**Date:** 2026-12-04  |  **Corrected raw:** `results/raw/M08-SURPRISE-MEMORY-EXPERTS-V01_20261204_172646.json`  |  **Config:** `experiment_configs/m08_surprise_memory_experts_v01.json`

## Question and predeclared test

Can event-triggered branches preserve distinct relational memory histories and improve rate-shift recovery over the single shared-memory likelihood bank, while remaining compact and affordable?

Primary: `surprise_experts_2`. The criteria, set before the corrected run, were: at least +1 percentage point over collapsed .995 in ≥4/6 conditions; within 3 pp of full exact bank in ≥4/6; maximum estimated state ≤5× frozen top-2; maximum episode runtime ≤1.5× 512/128 window refitting; and mean pre-first-shift branch count ≤0.25 per episode.

## Architecture and calibration

Each expert owns one top-2 categorical memory and a discounted Bayesian posterior over 46 candidate revision/noise rates. Experts prequentially score every event; only the selected expert changes its categorical memory. A change detector compares adjacent non-overlapping 128-event blocks of negative log predictive probability. Its per-condition threshold is the 95th percentile of block-to-block loss increases measured on separate stationary calibration streams. A trigger branches a copy of the selected memory, recenters candidate rates, applies faster rate evidence decay, and gives the branch a 256-event minimum learning period. Retrieval averages expert top-2 distributions using tempered predictive-evidence weights.

Calibration: 5 seeds ×2 independent 512-event episodes per condition. Evaluation: 10 fresh seeds ×3 paired episodes per condition (180 distinct held-out streams), crossed over uniform/Zipf α=1.5 access and off-grid noise, revision, and joint shifts. All methods used the same evaluation streams and checkpoints. The 46 rate hypotheses came from the configured grid. Software/hardware: Python 3.13.4, NumPy 2.3.0, Windows 11, Intel CPU, 8 logical CPUs; CPU only. Reported times are median elapsed time per 3,072-event episode, averaged over conditions. State is an object-inclusive estimate, not peak process RSS. These are online memory updates; neural parameter counts and optimizer training time do not apply.

The one-expert implementation matched the collapsed method's rate estimates and query predictions exactly over a 256-event deterministic validation sequence. Its large-run accuracy was 0.22 pp above collapsed; an all-key audit on the uniform/noise-shift condition found no prediction mismatches at checkpoint 1536. The small score difference across conditions is not treated as a meaningful gain.

## Results at first-shift +512 (checkpoint 1536)

Accuracy is the unweighted mean of six condition means. Seed SD is the average within-condition SD over 10 fresh seeds.

| Method | Accuracy | Seed SD | ms / episode | Estimated state |
|---|---:|---:|---:|---:|
| Phase-oracle top-2 | 71.01% | 2.99 pp | 17.65 | 1,234 B |
| Full exact bank | 71.02% | 2.89 pp | 121.28 | 190,009 B |
| Pruned bank M6 | 69.58% | 3.04 pp | 426.58 | 9,437 B |
| Window refit 512/128 | 68.88% | 3.32 pp | 150.62 | 2,444 B |
| Collapsed bank .995 | 66.68% | 3.11 pp | 148.64 | 2,386 B |
| Surprise experts (1) | 66.89% | 3.02 pp | 225.86 | 2,850 B |
| **Surprise experts (2)** | **66.35%** | **3.17 pp** | **267.05** | **4,944 B** |
| Surprise experts (4) | 66.35% | 3.17 pp | 270.83 | 5,408 B |
| BRN V11 online noise | 66.05% | 3.16 pp | 24.16 | 1,250 B |
| Last-write | 64.99% | 3.29 pp | 3.41 | 8,118 B |

Paired across each seed's six conditions, the primary two-expert method was `−0.32 ± 0.70 pp` vs collapsed .995 (3/10 seeds positive), `−2.53 ± 1.27 pp` vs window refitting (0/10 positive), and `−4.67 ± 0.80 pp` vs full exact bank (0/10 positive). It averaged `+0.30 pp` over BRN V11 and `+4.40 pp` over last-write, but those simpler comparisons do not overcome its loss to the stronger adaptation methods. At the final checkpoint, two experts averaged 85.76%, versus 86.09% collapsed, 85.60% window, and 86.54% full bank.

| Condition | Collapsed | 2 experts | 4 experts | Window | Full bank |
|---|---:|---:|---:|---:|---:|
| Uniform, noise shift | 69.79 | 68.91 | 68.91 | 72.92 | 78.23 |
| Uniform, revision shift | 73.49 | 73.49 | 73.49 | 77.55 | 80.05 |
| Uniform, joint shift | 61.82 | 60.99 | 60.99 | 59.95 | 60.73 |
| Zipf 1.5, noise shift | 63.80 | 62.19 | 62.19 | 70.78 | 72.03 |
| Zipf 1.5, revision shift | 69.32 | 69.64 | 69.64 | 71.20 | 72.86 |
| Zipf 1.5, joint shift | 61.82 | 62.92 | 62.92 | 60.89 | 62.24 |

![Accuracy and resource comparison for surprise-triggered experts](../../results/plots/M08-SURPRISE-MEMORY-EXPERTS-V01_20261204.svg)

## What happened and decision

The detector produced a mean of about 1.08 branches per episode across the six conditions. Mean false branches before the first scheduled shift were 0.083 per episode, below the 0.25 limit. Two experts used 4,944 B on average, and the worst-condition state ratio was 4.24× frozen top-2 (within the 5× budget). But it beat collapsed by ≥1 pp in only 1/6 conditions and came within 3 pp of the full bank in 2/6. Runtime reached 1.85× the window method, beyond the 1.5× limit. The composite criterion **failed**.

The core hypothesis was not supported: a few globally routed snapshots did not preserve enough of the full bank's accuracy and their event scoring/routing work erased the expected compute savings. The controlled result does not show a win over RNN/GRU/LSTM/Transformer or language tasks.

## Execution audit

An earlier complete pass is preserved at `results/raw/M08-SURPRISE-MEMORY-EXPERTS-V01_20261204_171917.json` but excluded: the one-expert control accidentally used the branch-only rate decay, so it did not match the configured collapsed control (validation error 0.04196). The default decay was corrected, the one-expert check then matched exactly, and the unchanged fresh seed set was rerun. Only the corrected raw file listed above supports the results in this report.

## Next experiment

Do not increase the global expert count. The results suggest that shifts affect only a subset of keys while global snapshots duplicate and repeatedly score broad state. Next test **key-local event snapshots**: branch only the changed key's top-2 posterior, route retrieval per key using local predictive evidence, and keep one shared global rate estimate. Compare a 1/2/4 snapshot cap per key against collapsed, M6, full bank, window, and oracle controls. Predeclare a trigger precision/false-branch budget and profile full episode time, including retrieval.

## Reproduction

Run `python scripts/run_m08_surprise_memory_experts_v01.py`. Seeds, schedule, thresholds, candidate grid and criteria are in the JSON config; the corrected raw file contains calibration details, seed-level metrics, diagnostics, timing, and environment.
