# Probe-supervised recurrent memory diagnostic

## Model

The test model is a 96-hidden GRU. Each input event has a finite relation key `k_t=(context, subject, relation)` and observed value `v_t`. Learned key and value embeddings are concatenated and fed to the GRU:

`h_t = GRU(h_(t-1), [E_k(k_t); E_v(v_t)])`.

For a query key `q`, a learned readout predicts the value from the recurrent state and query embedding:

`p(v | q, h_t) = softmax(MLP([h_t; E_k(q)]))`.

The GRU has 71,904 trainable parameters. It receives every event sequentially and compresses all relational memory into its hidden state; there is no external register bank.

## Training-signal hypothesis

Terminal-only training asks 96 questions after all 720 events. Probe training asks 24 questions after each of 180, 360, 540, and 720 events. The corrected comparison has exactly 96 labeled question targets per episode in both schedules. Probe targets describe the simulator's current latent relation values, and are used only in training. Validation and test are final-only delayed queries without probes.

This tests whether intermediate supervision improves credit assignment or memory organization. It does not test whether a different neuron representation is better; the persistent state is still a conventional GRU hidden vector.

## V02 result

Three seeds, 96 training episodes/seed, 8 epochs, CPU. Terminal-only and probe schedules both achieved 1.736% exact answer accuracy (chance is 1.5625%); paired per-seed difference averaged 0.0000 ± 0.0092. This small run does not prove equivalence, but it gives no evidence that probes solved the failure. Both remained far below online memory controls (last-write 61.00%, sparse BRN 63.77%, full score-gradient BRN 63.89%). These controls use different learning procedures, so the gap is descriptive rather than a fair compute-normalized win.

The initial V01 pilot is invalid for a matched-budget claim: terminal training accidentally received 24 labels/episode and probe training 96. Its artifacts are retained and explicitly corrected in the research log. V02 fixes the label count.

## Decision

Do not add more probe schedules until capacity or key-addressing is isolated. The hidden state must retain 144 relations across 720 updates; conventional GRU compression may be the bottleneck. Next evaluate parameter-matched memory representations with explicit relation-addressed state and compare online update cost, retained bytes, and accuracy on identical streams.
