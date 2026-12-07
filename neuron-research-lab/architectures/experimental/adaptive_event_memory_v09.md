# Adaptive Event Memory (AEM) v0.9

## Hypothesis

A fixed-slot, packed stable/candidate representation can approach the noise tolerance of Bayesian relational memory with constant-time event updates and much less state.

## State and update

For each known relation slot, AEM stores an 8-bit stable value, an 8-bit pending value, an 8-bit support count, and a 32-bit last-evidence step. Two global decayed evidence totals track whether corroborated candidates more often persist (revision) or revert (noise). A new contradictory observation becomes pending; a second matching contradiction commits it. A return to the stable value clears the candidate as noise. Unresolved candidates are answered using the global revision/noise evidence odds.

Update and query work are O(1) in the number of possible values, with fixed preallocated O(number of slots) storage. Value IDs are limited to 0..253. The method depends on known, preallocated relation slots.

## V0.9 experiment

See `experiments/milestone_03/M03-BRN-CONSTANT-TIME-MEMORY-V17_20261203_114000.md` and its raw JSON and SVG. On five seeds × 128 episodes, each with 720 events and a 0.05→0.50 noise-rate shift, AEM reached 0.5031 ± 0.0086 accuracy, used an estimated 551 B of packed state, and processed an episode in 0.000498 s. Last-write reached 0.5042 ± 0.0082, 4,480 B, and 0.000321 s. Score-gradient Bayesian reached 0.5056 ± 0.0053, 1,973 B, and 0.01455 s; six-rate Bayesian ensemble reached 0.5069 ± 0.0056, 11,037 B, and 0.03638 s.

Paired AEM minus last-write accuracy was -0.00109 ± 0.00149 across five seeds. AEM's final noise estimate was 0.333 ± 0.004, short of the late-phase 0.50 rate. The method therefore reduces packed state but has no demonstrated accuracy or runtime advantage over last-write. This benchmark includes single-observation revisions, while AEM's two-observation commit rule was designed for corroborated changes; its weaker result is an expected mismatch that must be addressed before the idea can be fairly credited.

The memory figures are estimates for model state, not process RSS. They include packed buffers and scalar objects for AEM, and container contents for last-write; they do not include common Python interpreter/runtime overhead.

## Decision and next hypothesis

Retain v0.9 as a compact negative-result baseline. Do not tune its thresholds on the confirmation set. The next candidate should keep a compact probability summary per relation, rather than require two identical observations. A sparse top-two categorical posterior with a uniform residual bucket is a testable O(K) approximation (K=2) to the full Bayesian belief update. Evaluate it on the same shifted-noise stream and on a corroborated-change stream, with exact full Bayesian memory and last-write as controls.
