# Transformer text bridge v0.1

## Components

The M08 transformer experiment uses two separately trained Transformer classifiers.

### Sentence-to-event extractor

Input is a single short synthetic fact or query utterance. Whitespace token IDs are embedded at dimension 48, summed with learned absolute position embeddings, and processed by one bidirectional Transformer encoder layer with 4 heads and a 144-wide feed-forward layer. Padding positions are masked and the non-padding outputs are mean-pooled. Four linear heads predict context, subject, relation, and value. Training uses summed categorical cross-entropy, AdamW at 0.001 with weight decay 0.01, gradient clipping at 1.0, and six epochs over 12,000 utterances/seed. It has 34,499 trainable parameters.

The extractor maps all 720 text updates and the sampled final questions into event fields. The memory receives predicted IDs, never evaluator IDs. Field-level accuracy is reported independently from final answer accuracy.

### Direct transcript QA Transformer

Training examples concatenate up to the latest 96 generated fact statements with a query statement; the target is the exact value class among 64 options. The model uses learned token and position embeddings of width 64, two bidirectional Transformer encoder layers, four attention heads, a 192-wide feed-forward layer, masked mean pooling, and one 64-class output head. It has about 140k parameters (small seed-to-seed differences arise from positional-table length). AdamW, learning rate 0.001, weight decay 0.01, gradient clipping at 1.0, six epochs, and 24 sampled queries from each of 12 training episodes are used.

At evaluation, this model sees the most recent 96 update statements plus one question. The online memory systems process all 720 updates. This is an architectural feasibility comparison, not an equal-context or equal-compute comparison. A window-oracle score measures whether the latest observed value for the queried key matches the final truth, exposing the information available in that limited transcript.

## M08 V01 result

On familiar templates, the sentence extractor reached 99.996% fact-field accuracy and 100% query-key accuracy (corrected metric excludes the query value field, which is undefined). Sparse BRN reached 66.49% exact answers, full score-gradient BRN 66.84%, and last-write 60.59%. On new held-out templates, relevant field accuracy was 89.88% +/- 5.80% (fact fields 90.07%; query-key fields 82.23%); the three memory methods scored 24.83%, 25.35%, and 24.65%, respectively. Sparse BRN used 2,370 estimated state bytes, compared with 17,836 for last-write and 37,217 for full BRN; it remained slower than last-write.

The direct QA Transformer achieved 2.08% exact answers against 1.5625% chance, and final training cross-entropy remained 4.05–4.08 versus `ln(64) ≈ 4.159`. This training budget did not produce a capable direct QA baseline. Its 96-update window had 27.78% exact latest-value oracle accuracy on sampled test queries. The result does not show BRN superiority over a well-trained Transformer. See the experiment report and raw JSON for per-seed measurements.

## Limitations and next experiment

The language is synthetic and templated; this does not test a pretrained or corpus-trained LLM. The direct QA model repeats context tokens for each question and is CPU-expensive. The next implementation should encode episode context once and reuse its representation across questions, increase training examples, preserve a larger seed count, and compare its answer accuracy against an adequate context oracle. Keep extraction accuracy separate from memory retrieval accuracy.
