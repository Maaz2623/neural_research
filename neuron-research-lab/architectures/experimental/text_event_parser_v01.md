# Text Event Parser v0.1

## Purpose

This is a learned front end for translating short fact and question utterances into the discrete event format consumed by relational-memory candidates. It isolates the text-to-relation interface; it is not a language model and does not generate answers.

## Representation and computation

Each utterance is tokenized into whitespace-separated whole-word symbols and mapped to a fixed vocabulary. Token ID 0 is padding; ID 1 is the unknown-token bucket. An embedding table maps IDs to 48-dimensional vectors. A one-layer bidirectional GRU with 48 hidden units per direction encodes the sequence. A masked mean over token outputs is passed to four independent linear heads predicting context, subject, relation, and value IDs. Queries use value label 0, which is ignored by memory lookup but retained in the shared parser accuracy accounting.

For token embeddings `e_t`, bidirectional recurrent outputs `h_t`, and non-padding mask `m_t`, the pooled representation is:

`z = sum_t(m_t h_t) / max(1, sum_t m_t)`.

Each field head minimizes categorical cross-entropy; the four losses are summed. Training uses AdamW, learning rate 0.002, weight decay 0.01, batch size 128, and 10 epochs. The V01 parser has 35,662 trainable parameters.

## Training and evaluation language

Training uses 12,000 independently generated single-utterance examples per seed from four fact templates and four query templates. Entity/value symbols are compositional (`c0`, `s3`, `r1`, `v7`). The familiar-template test uses the same template family with new generated streams. The held-out-template test uses two paraphrase templates absent from training. The exact token parser is an oracle parsing reference only; the learned parser receives no relation IDs from the evaluator at inference.

## Interface contract

For each fact, the parser supplies `(context, subject, relation, value)` to the memory. For each query, only the first three IDs are used. The memory then returns a predicted value. The final-answer metric is exact value accuracy; field-level parsing accuracy is reported separately. Update and query statements are both parsed, so query-key errors count toward end-to-end performance.

## Complexity and limitations

Parser storage and inference costs are independent of memory state and are reported separately. A single utterance is processed by a fixed-width recurrent encoder; runtime scales linearly with token count. V01 uses a tiny, closed synthetic vocabulary and whole-word tokenization. It does not address subwords, real morphology, ambiguity, coreference, open vocabulary, retrieval from prose, or self-supervised language learning. Held-out-template words map to the unknown bucket when absent from training.

## V01 decision

On familiar templates, parsing was exact, but sparse BRN still trailed last-write memory by 4.04 percentage points on the 64-slot / 160-update stream. On held-out wording, parser field accuracy fell to 91.53%; the two memory methods both degraded and BRN remained behind. The actual observation-noise rate was 0.15 while BRN initialized its online estimate to 0.275; the alternate 0.40 configuration value was not used to generate V01 events. This prior mismatch is a confound to correct in V02. The interface is executable, but this experiment does not support a BRN advantage in text. See the M08 V01 report and raw JSON. Next, increase stream evidence to match the density of the earlier V20/V22 memory experiments and use an explicit noise schedule, then add a learned Transformer parser or Transformer-only context baseline.
