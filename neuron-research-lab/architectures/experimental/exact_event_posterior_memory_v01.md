# Exact Event-Posterior Memory V0.1

## Purpose

This reference architecture stores a categorical posterior for each fixed key. It is designed for event streams where the hidden relation can change and the observed value can be corrupted independently.

## State

For each slot/key `k`, store `p_k(z)` for every value `z ∈ {0,…,V−1}` and an initialization bit. The probabilities sum to one. The state size is `O(KV)` for `K` keys and `V` values; each observation update costs `O(V)`.

## Generative assumptions

At each observation of a key, the hidden value changes with probability `r`. If it changes, it becomes a uniformly selected value other than the current one. After the transition, the observation is corrupted with probability `n`; a corruption emits a uniformly selected value different from the new latent value.

Transition matrix:

`T(u,z) = 1-r` when `u=z`, otherwise `r/(V-1)`.

Emission likelihood:

`E(y|z) = 1-n` when `y=z`, otherwise `n/(V-1)`.

## Update

For an observed value `y_t`, first predict:

`q_t(z) = Σ_u p_(t-1)(u) T(u,z)`

Then condition on the observation:

`p_t(z) = q_t(z) E(y_t|z) / Σ_j q_t(j) E(y_t|j)`

The first observation starts from a uniform latent prior and is conditioned on with the same emission model. Query returns the maximum a posteriori value. This deliberately differs from initializing the observed value as certainly correct.

## Learning and adaptation

V0.1 does not train `r` or `n`: the benchmark supplies the true rates. The posterior updates online without backpropagation, but parameter adaptation remains future work. It is an exact filter for the specified synthetic process, not an assumption-free memory neuron.

## Benchmark observation

On the 2026-12-04 M08 paired synthetic evaluation, it exceeded known-rate sparse BRN by 0.40 percentage points on high-noise balanced revisions and 3.11 points on high-noise slow revisions, with all five paired seeds positive in each case. The predeclared primary threshold of +2 points on balanced revision failed. It used 4,297 B and about 3.15 ms/episode on the primary profile, compared with sparse BRN at 1,250 B/2.06 ms and last-write at 8,149 B/0.26 ms. This is a conditional memory accuracy signal with an unfavorable efficiency tradeoff, not a general architecture win.

Full setup and profile table: `experiments/milestone_03/M08-EXACT-EVENT-POSTERIOR-MEMORY-V01_20261204.md`.

## Limitations

- Fixed, finite key and value spaces.
- Requires known, stationary revision and corruption rates.
- Dense `O(V)` per-key state/update.
- Tested only on synthetic terminal recall.
- No neural-sequence or language-model comparison.
- Runtime depends on the Python implementation and CPU measurement method.


## Critical model-scope correction — 2026-12-04

M08 revision/noise streams choose exactly one event type: revision, corruption, or clean repetition. This architecture's likelihood applies revision and corruption independently in sequence, so it is misspecified for those recorded M08 benchmarks. It remains exact for the independent-channel process specified in its original sections, but those benchmark gains cannot be interpreted as exact Bayesian filtering performance. The correctly matched model is documented in `exclusive_event_posterior_memory_v02.md`.
