# Structured Event Transformer v0.1

## Research purpose

This is a trainable direct-reader control for delayed relational recall. It tests whether a Transformer can retrieve answers from a full event history when each event is represented as predicted structured fields rather than a pooled natural-language sentence vector. It is a diagnostic architecture, not a proposed neuron and not a language model.

## Representation

Each event is `e_t = (c_t, s_t, r_t, v_t)` for context, subject, relation, and observed value. A frozen text parser predicts these fields. The reader embeds a composite key `k_t = (c_t, s_t, r_t)`, value `v_t`, and event position, then applies attention over the full ordered event sequence. A query `(c_q, s_q, r_q)` is embedded as a query key and cross-attends over all cached events; a linear output predicts one of 64 values. Event order and duplicates are retained; the reader must learn which events answer a query.

The parser predictions are shared with memory controls. No evaluator labels are supplied. Parser training, one-time feature caching, reader training, and query-time processing are measured separately.

## Learning and complexity

Reader weights are trained with cross-entropy and AdamW. For hidden width `d` and history length `T`, attention over each query requires approximately `O(T d)` score/value work per head after event embeddings are cached; caching avoids re-encoding all text for every query. The current implementation uses 97,088 reader parameters and 34,499 parser parameters. Cached representations scale with `T d`; this is separate from persistent relational-memory state.

## V04 experiment and interpretation

Configuration: 4 contexts × 12 subjects × 3 relations, 64 values, 720 updates, 0.25 revision probability, noise shift 0.15→0.40, 128 training episodes per seed, 96 supervised queries per training episode, 12 epochs, 16 validation episodes, and three seeds [24101, 24117, 24129]. Held-out scoring uses 12 episodes per seed and wording with 24 sampled queries per episode.

The parser was nearly perfect on familiar templates (relevant field accuracy 0.9994), yet the reader scored 0.0185 ± 0.0072 exact answers against 1/64 = 0.015625 chance. Its train loss fell from about 4.28 to 3.43, while best validation accuracy remained 0.020–0.021. Thus familiar-template failure is not explained by parser errors. On held-out wording, parser relevant-field accuracy fell to 0.8916 and query-key accuracy to 0.7735; the reader scored 0.0174 ± 0.0092.

On the same streams, familiar exact-answer accuracy was 0.6481 ± 0.0244 for last-write, 0.6539 ± 0.0087 for sparse BRN, and 0.6597 ± 0.0092 for full score-gradient BRN. Sparse BRN used an estimated 2,370 B vs 17,864 B for last-write; its memory update was slower (0.00633 vs 0.00116 seconds/episode). Held-out wording reduced every memory method to 0.2037–0.2234 accuracy. These are three-seed synthetic results and do not establish a general Transformer comparison: the learned reader and fixed online memories have different learning regimes.

## Decision and next test

The pooled-sentence reader failure persisted after expanding data (V03) and changing to structured predicted fields (V04). The structured-field hypothesis did not rescue supervised attention learning. Retain this as a negative control. Next, test whether exposing query supervision throughout each stream (an interleaved probe curriculum) improves a trainable sequential baseline without leaking test labels, while keeping an untouched delayed-query evaluation. Alternatively, validate a standard Transformer on a conventional synthetic grammar/QA task. Do not continue tuning this direct reader without first isolating its optimization/data bottleneck.

Primary V04 artifacts: report `experiments/milestone_08/M08-TRANSFORMER-STRUCTURED-MEMORY-V04_20261203_153415.md`, raw JSON `results/raw/M08-TRANSFORMER-STRUCTURED-MEMORY-V04_20261203_153415.json`, plot `results/plots/M08-TRANSFORMER-STRUCTURED-MEMORY-V04_20261203_153415.svg`, configuration `experiment_configs/m08_transformer_memory_v04.json`.
