# Literature notes

Initial scan (2026-12-02), used to shape candidate selection rather than claim results:

- Schlag, Irie & Schmidhuber, [Linear Transformers Are Secretly Fast Weight Programmers](https://arxiv.org/abs/2102.11174) (2021), relates linearized attention to fast associative weight updates and studies delta-rule updates. This suggests separating key/value association quality and correction behavior from a generic recurrent state in future experiments.
- Behrouz, Zhong & Mirrokni, [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663) (2025 preprint), proposes a learned neural memory alongside attention. It motivates testing memory updates under controlled recall tasks before language-model comparisons. Reported paper results are not independently verified here.
- Schlag, Munkhdalai & Schmidhuber, [Learning Associative Inference Using Fast Weight Memory](https://arxiv.org/abs/2011.07831) (2020), studies differentiable fast-weight memory for compositional association; it motivates a later associative-recall task.

Research gap for this lab: isolate which update rule and memory state help on compact, reproducible tasks, with matched parameter and runtime budgets. Literature motivates experiments; it does not establish an advantage for our candidates.

## Event-triggered updates

- [Online Learning Of Neural Computations From Sparse Temporal Feedback](https://proceedings.neurips.cc/paper/2021/file/88e1ce84f9feef5a08d0df0334c53468-Paper.pdf) studies online temporal learning using event-based updates without backpropagation through time. This supports treating event frequency and adaptation cost as first-class metrics.
- [NISPA: Neuro-Inspired Stability-Plasticity Adaptation for Continual Learning in Sparse Networks](https://proceedings.mlr.press/v162/gurbuz22a/gurbuz22a.pdf) studies a fixed-density sparse network for continual learning. It motivates a future matched sparse baseline; it does not validate the symbolic EDRN rule here.

Our EDRN v0.2 is a deliberately simple event policy (new slot or repeated changed fact triggers a relationship write). The delayed-query benchmark is designed to test this concrete rule and its failure modes, not to claim novelty relative to the cited work.

## Sparse posterior and streaming Bayes context (2026-12-03)

- Shelton et al., [GP-select: Accelerating EM using adaptive subspace preselection](https://arxiv.org/abs/1412.3411) (2016) uses posterior-mass concentration to select a compact latent subspace and reduce inference computation. Its approximation differs from our per-relation top-two plus uniform residual representation, but the general sparse-posterior idea clearly predates this project.
- Fang et al., [Streaming Bayesian Deep Tensor Factorization](https://proceedings.mlr.press/v139/fang21d.html) (ICML 2021) uses assumed-density filtering / expectation propagation and moment matching for incremental Bayesian updates on streaming data. This is a strong precedent for online approximate Bayesian learning.
- Chen, Chang & Mehta, [Differentiable Filtering for Learning Hidden Markov Models](https://proceedings.mlr.press/v331/chen26c.html) (L4DC 2026) formulates a Bayesian belief filter as a structured recurrent neural network and learns its transition/emission parameters. It reinforces that recurrent belief-state representations are an established connection.

Research decision: BRN v0.11's broad ingredients are not claimed as novel. Its specific top-two/residual update combined with a shared score-gradient noise estimate is an empirical candidate. Any contribution would need a reproducible practical advantage on broader tasks and a careful comparison with existing sparse inference, online filtering, and recurrent baselines.

## Associative retrieval under noisy cues

- Danihelka et al., [Associative Long Short-Term Memory](https://proceedings.mlr.press/v48/danihelka16.html) (ICML 2016) combines recurrent computation with holographic key-value storage and redundant copies to improve retrieval from noisy memory traces.
- Karbasi et al., [Iterative Learning and Denoising in Convolutional Neural Associative Memories](https://proceedings.mlr.press/v28/karbasi13.html) studies recovering memorized patterns from noisy versions and uses learned redundancy for denoising.

These papers make noisy-key recall an established research area. V22 is a simple relational-stream stress test, not a novelty claim. Next comparisons should include a noise-tolerant associative-memory baseline if the key corruption benchmark is extended.
