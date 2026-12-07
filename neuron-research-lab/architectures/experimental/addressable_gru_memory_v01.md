# Addressable GRU Memory v0.1

## Hypothesis and success criterion

Test whether a learned relation-addressable recurrent state improves delayed relational recall over a conventional GRU when streams, supervised query labels, optimizer, training examples, epoch count, validation rule, and final evaluation are shared. The predeclared primary criterion is a mean gain of at least 10 percentage points with positive paired gains on all three seeds. This is a targeted representation test, not a claim about all recurrent models.

## Definition

For each relation key `k=(context, subject, relation)`, keep a hidden slot `m_k ∈ R^d`, initialized to zero per episode. A shared value embedding maps the observation `v_t` to `x_t = E_v(v_t)`. Only the addressed slot is updated:

`m_(k_t) ← GRUCell(x_t, m_(k_t))`.

Other slots remain unchanged. For query `q`, predict the value from the queried slot:

`p(v | q) = softmax(MLP(m_q))`.

The finite key address is supplied by the benchmark. The model must learn how to update an addressed slot from noisy/revising observations. All trainable weights are shared across slots; slot state resets between episodes. Learning uses backpropagation through all 720 event updates with AdamW and final-state cross-entropy labels.

The implementation is `architectures/experimental/addressable_gru_memory_v01.py`. With `d=32`, 144 slots, and float32 state, persistent episode state is 18,432 B. It has 11,552 trainable parameters. The matched GRU baseline has 71,904 parameters and a 384 B hidden state (96 float32 values).

## V01 and fresh-seed V02 measurements

Both experiments use 96 training episodes/seed, 96 final query labels/episode, eight epochs, AdamW learning rate 0.001, three seeds, and 12 final-only test episodes/seed with 24 queries each. The V01 seed block [26101, 26117, 26129] exactly matches the corrected recurrent-probe benchmark's generated streams. V02 repeats with fresh seeds [27103, 27109, 27127], without changing architecture or hyperparameters. Each run uses its own independent training, validation, and test streams generated from that seed block.

Across the original three seeds, addressable memory reached 57.18% ± 3.87% vs GRU 1.97% ± 0.72%; paired gain +55.21 ± 3.87 percentage points, positive on all three seeds. On fresh seeds, it reached 57.87% ± 3.82% vs GRU 1.27% ± 0.53%; paired gain +56.60 ± 3.35 points, again positive on all seeds. The predeclared criterion passed in both seed blocks. Across six seed means, addressable was 57.52% ± 3.46%, GRU 1.62% ± 0.68%.

Online controls remain stronger on accuracy. Across the six seeds, last-write scored 60.76% ± 2.85%, sparse BRN 64.41% ± 3.52%, and full score-gradient BRN 64.18% ± 3.30%. Addressable's paired gap was -3.24 ± 1.88 points vs last-write, -6.89 ± 1.71 vs sparse BRN, and -6.66 ± 2.02 vs full BRN. It used an estimated 18,432 B episode state, compared with 2,370 B for sparse BRN, and inference took about 0.186–0.194 s/episode vs 0.0060–0.0061 s for sparse BRN. State estimates exclude weights, optimizer state, training activations, Python/process overhead, and allocator memory. Addressable did use fewer parameters than the GRU and trained in about 118–120 s/seed vs 77–81 s/seed, but its online update path is much slower in this Python CPU implementation.

Thus the targeted result is positive and independently repeated: explicit relation addressing solves much of the GRU's task-specific recall failure under the same supervised episode/query budget. It does not beat the best online-memory controls and has higher state and inference cost than sparse BRN. It is a synthetic known-key task, not language modeling or open-ended key discovery. Six seeds across two blocks are still a small study; test more values, more keys, noisy keys, and alternative trainable memory baselines before broader claims.

## Decision

Keep this as a promising learned representation. Next investigate update efficiency without changing the successful memory rule: avoid per-step full-table cloning, implement an indexed in-place/autograd-safe update, and compare accuracy-identical outputs and measured CPU latency. Then scale the key/value universe and add noisy key fields. Any optimized implementation must reproduce predictions on paired streams and preserve previous versioned artifacts.


## Training-scale V03: 24 epochs vs the BRN target

On fresh seeds [28103, 28109, 28127], the addressable model was trained for 24 epochs (same architecture, 96 episodes, optimizer, and 96 final labels/episode). It scored 59.03% ± 4.00%; GRU 1.27% ± 0.20%; last-write 59.26% ± 2.46%; sparse BRN 64.70% ± 2.56%; full score-gradient BRN 65.51% ± 1.78%. Addressable-minus-sparse was -5.67 ± 2.89 points, negative on all seeds; the predeclared BRN criterion failed. Addressable was nearly tied with last-write but was far slower and slightly larger in state.

Validation accuracy averaged 65.16% ± 5.06%, while test was 59.03%; this suggests a validation-to-test generalization gap. Extending training alone did not make addressable memory beat BRN. Its training took 350 s/seed, with 18,432 B state and 0.185 s/episode inference.

A report-generation bug initially checked the primary flag against GRU rather than the configured sparse-BRN baseline. The corrected JSON/report show the criterion as false; the originally emitted JSON is preserved as `M08-ADDRESSABLE-MEMORY-V03-TRAINING-SCALE_20261203_173142_AS_REPORTED_BEFORE_CORRECTION.json`. Raw episode scores were not changed.
