# Fast-weight memory: related work and research boundary

Updated 2026-12-13. V27–V29 examine whether fast-weight associative updates transfer from synthetic key-value recall to natural-text language modelling. These are memory-mechanism probes; they do not establish a new neuron architecture.

## Closest prior methods

- **Interference-Aware DeltaNet (IA-DeltaNet)** separates the key used to compute the prediction error from the direction used to write the correction. It derives the full-covariance direction `u = C⁻¹k / (kᵀC⁻¹k)` and a diagonal approximation. The V27 full-covariance and diagonal methods implement these same update directions with recursive inverse-covariance updates. Therefore those update rules are established prior work, not inventions of this lab. The paper evaluates the mechanism in streaming-video models; our V27 tests a small synthetic associative stream, and V28 tests byte-GRU states. [Paper](https://arxiv.org/abs/2611.34985)
- **Preconditioned DeltaNet** derives links between linear recurrences and online least squares and studies preconditioning in language sequence modelling. This further narrows any novelty claim around covariance-aware delta updates. [Paper](https://proceedings.mlr.press/v306/tumma26a.html)
- **Online Scaled DeltaNet (OSDN)** studies an online diagonal preconditioner for delta-rule linear attention. [Paper](https://arxiv.org/abs/2605.13473)

## What this lab measured

V27's over-capacity pilot used 64 arbitrary associations in 16 input dimensions. Its near-zero revised-key recall under standard delta cannot isolate interference from representation capacity; retain it as a stress pilot only.

V27R1 reduced the task to 16 keys in 16 dimensions. The full-covariance rule beat or tied standard delta on revision accuracy for all 15 seed/profile pairs, with mean gains of 0.20, 0.25, and 0.30 at key-correlation levels 0.0, 0.5, and 0.85. But the predeclared retention-gain rule failed because standard delta already retained nearly every unchanged key. Its added state was 1,024 bytes and update latency was about 2.3× standard delta.

V27R2 used five fresh seeds. The revision gain replicated at the highest-correlation profile (mean +0.25; ≥0.15 gain on 4/5 seeds) but did not meet the predeclared requirement across at least two of three profiles. This supports a narrower signal under strong key overlap, not a broad win.

V28 trained a 13,056-parameter byte GRU on the first 80% of Tiny Shakespeare, fitted each memory from frozen hidden states, calibrated one scalar on the middle 10%, and evaluated the final 10%. All four memory routes selected zero memory strength on every seed; memory-only accuracy was below the GRU. The current frozen-hidden-state association is not useful for this language task.

V29 fit label and residual memories on a separate 70–80% text block the GRU did not train on. All six routes again selected zero strength on all seeds; the best standalone memory reached 14.70% accuracy versus 16.71% for the GRU. V30 then allowed memory updates after each observed test byte and scored before feedback. Across five fresh seeds, all four update rules still selected zero memory strength; the final-tail NLL was unchanged at 3.2373 ± 0.0327. This bounds the negative result to post-hoc linear fast-weight memories over frozen GRU features under the tested protocol. It does not rule out jointly learned memory representations or other continuous-learning architectures.

## Next research question

Do not add another retrieval gate to these frozen representations. If fast associative state is revisited, train the key representation jointly with its memory objective and measure whether that resolves the observed address/prediction mismatch. Compare with a GRU-only model and established n-gram or nearest-neighbor retrieval under matched data, held-out calibration, and compute. Require a held-out natural-text loss gain before any generation-quality follow-up.
