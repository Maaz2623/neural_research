# Research decisions

- Use small CPU-only runs while framework dependencies are absent.
- Do not substitute a non-trainable baseline for RNN/GRU/LSTM/Transformer or claim completeness.
- Collect diagnostic baseline measurements, then prioritize trainable recurrent comparisons on delayed recall.


### 2026-12-03 — recurrent baseline training did not learn V22 task

Keep the RNN/GRU/LSTM result as a negative training result. Do not claim Sparse BRN beats recurrent networks generally: they remained at chance with terminal-only labels and finite training. Diagnose supervision and memory capacity while freezing the V22 test set. The next experiment should add training-only periodic relation probes, preserve the unprobed held-out evaluation, and determine whether the recall skill transfers.

### 2026-12-13 — adaptive retrieval fusion is established prior work

The V24 feature-conditioned NLL gate is close to the retrieval adaptor in *Efficient Nearest Neighbor Language Models* (He et al., EMNLP 2021), which trains a lightweight adaptor to maximize interpolated LM/retrieval likelihood with a frozen base model and held-out validation data. Pointer Sentinel Mixture Models and neural cache LMs are also prior learned/adaptive memory mixtures. Do not present V24 as a novel architecture. Its value is a controlled byte-level result and a testable transfer hypothesis. V25 tests reciprocal corpus transfer; later success still requires fresh-text replication and free-generation evaluation because lower teacher-forced perplexity may not improve open-ended generation. See `docs/retrieval_fusion_related_work.md`.

### 2026-12-13 — covariance-preconditioned delta is established; frozen-GRU sidecar is rejected

The V27 diagonal and full-covariance directions match published Interference-Aware DeltaNet. V27R1 found a revision-accuracy signal at 16 keys/16 dimensions, but a fresh-seed V27R2 confirmed it only at the highest key-correlation profile and failed the predeclared multi-profile criterion. V28–V30 then found no held-out byte-NLL improvement from static, residual, or prequential fast-weight memory over frozen GRU states; all calibrated routes chose zero memory strength on every seed. Stop iterating on post-hoc associative sidecars for this representation. Any continuation must change the key-learning/representation mechanism and compare against the existing GRU and retrieval baselines. See `docs/fast_weight_memory_related_work.md`.
