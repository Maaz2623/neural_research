# M13-BRN-UNCERTAINTY-MARKER-REPLICATION-V01

- Date/time: 20261210_114332; fresh paired seeds: [70601, 70607, 70613]; CPU-only PyTorch 2.15.0+cpu; hardware/software details are in raw JSON.
- **Question:** Does marking corrupted memory values with low confidence help when marked and unmarked models receive exactly the same value IDs and the same clean-target proportion, on a new domain and held-out wording?
- **Hypothesis:** For each training seed, both corruption arms use identical data: 75% correct target IDs and 25% incorrect IDs. Marked arm sets confidence to 0.05 only for corrupted rows; unmarked arm sets it to 1.0 everywhere. The actual-retrieval BRN confidence route is a context control, not the primary causal comparison.
- **Domain/template:** Domain E; facts and queries evaluated using held-out `fieldnotes_v04`; parser uses balanced role paraphrases. Parser accuracy mean 98.23% (per seed [99.73, 95.45, 99.52]); minimum passed 95%.
- **Training:** 12 episodes, 250 decoder updates per task and prose objective, batch size 32, context 128, hidden size 64, Adam learning rate 0.001, weight decay 0.01; seed-specific settings and memory state are in raw JSON.
- **Measured resources:** CPU-only, four threads; decoder parameters 77568, parser parameters 40195; process peak RSS and training time are tabulated below.

## Results (mean ± sample SD, 3 seeds)

| Route | Exact free answers | Character similarity | Retrieval accuracy | Shakespeare PPL | Decoder training s/seed | Queries/s | Peak RSS MB | Decoder parameters | State B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| brn_confidence | 9.72 ± 4.05% | 0.481 | 54.59% | 11.298 ± 0.114 | 40.8 | 203.1 | 366.9 | 77568 | 2370 |
| brn_corrupt_25_unmarked | 11.69 ± 1.33% | 0.483 | 54.59% | 11.176 ± 0.084 | 43.7 | 189.9 | 366.6 | 77568 | 2370 |
| brn_corrupt_25_marked | 24.04 ± 1.81% | 0.560 | 54.59% | 11.344 ± 0.123 | 40.5 | 215.4 | 356.0 | 77568 | 2370 |

![Matched uncertainty marker comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M13-BRN-UNCERTAINTY-MARKER-REPLICATION-V01_20261210_114332.svg)

## Paired differences

- brn_corrupt_25_marked_minus_brn_corrupt_25_unmarked: +12.35 ± 0.57 pp; per-seed [12.73, 11.69, 12.62]
- brn_corrupt_25_marked_minus_brn_confidence: +14.31 ± 4.86 pp; per-seed [19.21, 9.49, 14.24]
- brn_corrupt_25_unmarked_minus_brn_confidence: +1.97 ± 4.35 pp; per-seed [6.48, -2.2, 1.62]

Primary paired effect (marked minus unmarked) was +12.35 ± 0.57 percentage points, positive on 3/3 seeds. Mean prose perplexity ratio marked/unmarked was 1.0150; screen criterion met: **True**.

## Interpretation and limitations

The marker improved exact generation over the identical unmarked corruption arm on this screen, and the effect reproduced across three fresh seeds in a different domain and held-out template family. It **does not establish robustness without oracle supervision**: both matched corruption arms use the correct target value ID in 75% of training rows. This is a narrow confidence-feature intervention within BRN-conditioned synthetic answer generation, not evidence that a new neuron beats an established baseline or models natural language better. Retrieval errors remain in the remaining examples; the standard actual-retrieval route is included for context and is not the matched causal control. Three seeds are a small screen; another independent replication is warranted before keeping the feature.

The run completed all three seeds and preserved all per-seed records, then the original runner failed during SVG plotting because the new condition labels lacked colors. Raw finalization and the graph/report were reconstructed from the preserved partial JSON; training was not repeated.

## Reproduction

- Config: `experiment_configs/m13_brn_uncertainty_marker_replication_v01.json`
- Runner: `scripts/run_m13_brn_supervised_relational_byte_generation_v01.py`
- Finalization: `scripts/finalize_m13_marker_replication_v01.py`
- Raw: `results/raw/M13-BRN-UNCERTAINTY-MARKER-REPLICATION-V01_20261210_114332.json`
- Plot: `results/plots/M13-BRN-UNCERTAINTY-MARKER-REPLICATION-V01_20261210_114332.svg`
