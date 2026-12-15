# BRN V0.12 — revision-aware sparse posterior

## Research motivation

M03-BRN-CONTINUAL-STREAM-V02 found that BRN V0.11's shared score-gradient noise estimate climbed above the configured corruption rate and reduced late revision accuracy by 21.8 percentage points against fixed V0.10. The estimator appears to confuse true changes and isolated key conflicts with observation noise.

V0.12 keeps V0.10's fixed-rate sparse Bayesian posterior and adds a per-key candidate register. It does not adapt the global noise rate. The candidate register tests whether repeated evidence for a conflicting value can be handled as revision evidence rather than being pushed into the noise estimate.

## State

For each key, retain the V0.10 state:

- Top candidate value and probability: `(v1, p1)`.
- Second candidate value and probability: `(v2, p2)`.
- Residual mass over all other values.

Add three bounded per-key fields:

- Pending conflicting value `c` (one byte; zero means none).
- Pending support count `n` (saturating byte).
- Last supporting event index `t` (32-bit unsigned integer).

## Update rule

For an observed value `x`:

1. If the key is uninitialized, initialize the ordinary BRN posterior and clear the candidate.
2. If `x` matches the dominant value `v1`, clear pending conflicting evidence and apply the normal V0.10 Bayesian update.
3. Otherwise, if `x` matches pending `c` and `step - t <= W`, increment `n`. If not, replace `c` with `x` and set `n=1`.
4. Apply the ordinary fixed-prior V0.10 update.
5. When `n >= 2`, commit the candidate as top value with probability 0.85; preserve the previously dominant value as the second value with 0.1125 probability and allocate 0.0375 to residual mass. Clear pending state.
6. A candidate outside the configured event window is discarded when a new candidate arrives.

V0.12 does not claim that repeated reports are independent or true. A repeated false value can also be promoted; the benchmark must include such cases before any reliability claim. One-shot revisions intentionally do not pass the confirmation path and remain governed by the base Bayesian posterior.

## Complexity and tradeoff

Update and read retain V0.10's top-two posterior calculations plus O(1) candidate bookkeeping. Added state is O(number of relation keys), approximately 6 bytes per key before Python/container overhead. The confirmation path may improve repeated revisions but adds latency and can reject genuine one-shot changes.

## Implementation

`architectures/experimental/brn_v12_revision_aware.py`, class `RevisionAwareSparseBRNV12`.

## Evaluation gates

Compare with V0.10, V0.11, and last-write on identical streams. Report one-shot and confirmed revision accuracy separately; stable and never-revised retention; false repeated-conflict promotions; revision latency; state bytes; measured update/read time; and noise-rate calibration. Use fresh tuning seeds and fresh confirmation seeds. A gain on confirmed revisions does not offset severe failure on one-shot changes.
