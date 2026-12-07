# Research decisions

- Use small CPU-only runs while framework dependencies are absent.
- Do not substitute a non-trainable baseline for RNN/GRU/LSTM/Transformer or claim completeness.
- Collect diagnostic baseline measurements, then prioritize trainable recurrent comparisons on delayed recall.


### 2026-12-03 — recurrent baseline training did not learn V22 task

Keep the RNN/GRU/LSTM result as a negative training result. Do not claim Sparse BRN beats recurrent networks generally: they remained at chance with terminal-only labels and finite training. Diagnose supervision and memory capacity while freezing the V22 test set. The next experiment should add training-only periodic relation probes, preserve the unprobed held-out evaluation, and determine whether the recall skill transfers.
