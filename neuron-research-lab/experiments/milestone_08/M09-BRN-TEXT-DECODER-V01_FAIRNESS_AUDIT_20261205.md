# M09-BRN-TEXT-DECODER-V01 fairness audit — run excluded

Date: 2026-12-05. The completed run `M09-BRN-TEXT-DECODER-V01_20261205_124007` produced raw results, a report, and a graph, and met its configured criterion. During post-run review, I found that `train_decoder()` used a different RNG seed offset for each condition. Consequently, although the dataset, question examples, and shuffling were paired, the shared decoder weights were not initialized identically. This introduces avoidable initialization variance into the treatment comparison.

**Decision:** preserve the raw record, report, graph, and checkpoints, but exclude this run from confirmatory conclusions and the active leaderboard. The result remains a promising preliminary signal, not a confirmed method win.

Observed paired accuracy differences in the excluded run were confidence-BRN minus global-copy BRN: +23.26, +29.69, +42.27, +28.04, +30.73 pp; and confidence-BRN minus last-write: +21.79, +30.38, +34.29, +34.11, +29.17 pp. These are preserved observations only.

**Correction:** reset the same model seed before constructing each treatment so the shared GRU encoder and answer head begin from identical weights. Gate parameters are initialized afterward according to their predeclared values. Rerun the same five seeds and protocol; do not change the success criterion or training budget.

The runner failed to serialize the earlier fully completed attempt because the success criterion was configured as a prose string but consumed as a mapping. That attempt's printed accuracies and serialization failure are preserved separately in `results/raw/M09-BRN-TEXT-DECODER-V01_FAILED_CRITERION_SCHEMA.json`.
