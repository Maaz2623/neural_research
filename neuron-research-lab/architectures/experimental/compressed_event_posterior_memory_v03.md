# Fast Compressed Event-Posterior Memory V0.3

V0.3 is a low-allocation update for the top-K plus uniform-residual posterior. Because the transition is affine in each prior probability and the emission treats all non-observed symbols identically, only the old K retained values and the current observation need explicit candidate weights. Every other symbol remains equal under the residual assumption.

This avoids V0.2's per-event dictionaries, sets, and value-space scan. Candidate sorting is limited to K or K+1 items. State format and probability approximation are unchanged; predictions must therefore match V0.2 for the same K.

On five fresh seeds in the high-noise/slow-revision task, V0.3 exactly matched V0.2 on all benchmark accuracies and on 300-event deterministic replay. Update time improved 31.1% for K=2 and 28.4% for K=4. Top-2 used 1,234 B and 3.66 ms/episode; top-4 used 1,874 B and 4.81 ms. Sparse BRN used 1,250 B and 3.34 ms. Thus top-2 is now close to BRN runtime; top-4 remains slower.

Full report: experiments/milestone_03/M08-FAST-COMPRESSED-POSTERIOR-V03_20261204.md.


## Retrospective model-specification correction — 2026-12-04

The M08 event generator makes revision, corruption, and clean repetition mutually exclusive branches. The full posterior V0.1 and compressed V0.3 filters used here assume independent sequential transition and emission channels. Their models were therefore misspecified for these streams. Historical accuracy, timing, and paired comparisons remain the measurements from the recorded methods on identical streams; however, V0.1 must not be called the exact posterior for this generator or an accuracy ceiling. The corrected exclusive-event filter and calibration are documented in `M08-UNKNOWN-RATE-TOP2-V02-JOINT_20261204.md` and `architectures/experimental/exclusive_event_posterior_memory_v02.py`. Reproduce prior top-2 wins with the corrected joint-event model before attributing them to likelihood-model quality.
