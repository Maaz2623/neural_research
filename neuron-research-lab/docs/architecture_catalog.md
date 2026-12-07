# Architecture catalog

## Empirical first-order Markov v1

Estimates p(j|i)=(Cij+α)/(Σj Cij+αV), with α=1. State is the preceding token. Training stores a V×V count table; inference is O(V) per token. Expected weakness: cannot condition on a long context. It is a reference, not a proposed new neuron.

## Sequence baselines

PyTorch implementations and equations are documented in `architectures/baselines/README.md`. Transformer positional variants are preserved in `architectures/baselines/pytorch_sequence.py`: learned absolute positions (v1), fixed sinusoidal absolute positions (v2), and clipped learned relative attention bias (v3). On train length 8/test length 12, none generalized; relative bias was at chance. These negative results are specific to this setup.

## Adaptive event memory v0.9

Fixed-slot stable/candidate state with two-observation revision confirmation and global decayed persistence/reversion evidence. Full design: `architectures/experimental/adaptive_event_memory_v09.md`. V17 reduced estimated state substantially but did not beat last-write on accuracy or runtime; its rule also mismatched single-observation revisions.

## Sparse Bayesian relational neuron v0.10

Top-two categorical posterior with uniform residual probability mass. Full design: `architectures/experimental/sparse_bayesian_v10.md`. V18 matched full known-mean Bayesian and last-write accuracy at reported precision while cutting state and processing time relative to full Bayesian; last-write remained faster.

## Adaptive sparse Bayesian relational neuron v0.11

Adds a shared score-gradient noise-rate estimator to the top-two sparse posterior. Full design and V20 fresh-seed scale confirmation: `architectures/experimental/sparse_bayesian_v11_online.md`. It nearly matched full score-gradient BRN accuracy with about 87% less estimated state and 72% less processing time on the 32-value/144-slot benchmark; last-write remained faster but less accurate.

## Learned addressable GRU memory v0.1

Keeps a separate recurrent state slot for each known relation key and applies a shared GRUCell update only to the observed slot. On a matched synthetic delayed-recall task it scored 57.18% vs 1.97% for a 96-hidden GRU, then reproduced at 57.87% vs 1.27% on three fresh seeds. It used fewer learned parameters than the GRU, but more persistent state and slower CPU inference; online BRN and last-write controls scored higher. Complete equations, costs, paired measurements, and next steps: `architectures/experimental/addressable_gru_memory_v01.md`.


## Exact event-likelihood rate bank v0.1

Maintains an exact per-slot posterior filter for each candidate exclusive-event rate pair, scores the full predictive event likelihood, and discounts old rate evidence for regime adaptation. Single-candidate state matched the dense exact filter exactly on the deterministic validation stream. On repeated synthetic shifts, the bank improved first-shift query accuracy over the moment BOCPD and rolling-window refitter, but required about 90× top-2 state and remained slower than frozen memory. Full design and limitations: `architectures/experimental/exact_event_likelihood_bank_v01.md`; experiment `M08-EXACT-LIKELIHOOD-ADAPTATION-V01`.
