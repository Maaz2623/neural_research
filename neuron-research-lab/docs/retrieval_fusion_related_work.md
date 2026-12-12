# Related work: neural language models with retrieval fusion

Updated 2026-12-13. This note scopes the V20–V25 byte-level experiments. Adaptive mixing of neural predictions with copied or retrieved tokens is established research; V24 is a small controlled reproduction and transfer probe, not a novel fusion architecture.

## Existing mechanisms closest to this lab

- **Pointer Sentinel Mixture Models** (Merity et al., ICLR 2017) add a learned gate that interpolates an RNN softmax with a pointer distribution over recent context. The sentinel is part of the pointer mechanism and learns when to fall back to the neural vocabulary. This predates our n-gram sidecar and is a stronger, end-to-end integrated memory interface. [Paper](https://arxiv.org/abs/1609.07843)
- **Continuous Neural Cache** (Grave et al., 2017) stores recent hidden activations and interpolates a cache distribution with a neural LM. It is a lightweight adaptive-memory precedent for making the prediction depend on recent context. [Paper](https://arxiv.org/abs/1612.04426)
- **kNN-LM** (Khandelwal et al., ICLR 2020) interpolates a neural LM with a nearest-neighbor distribution from a text datastore, with the interpolation coefficient tuned on validation data. It reports perplexity and domain-adaptation benefits from retrieval. [Paper](https://mlanthology.org/iclr/2020/khandelwal2020iclr-generalization/)
- **Efficient Nearest Neighbor Language Models** (He et al., EMNLP 2021) are especially close to V24: they use a small retrieval-adaptor MLP over neural and count-based features and explicitly train a context-dependent interpolation weight by maximizing likelihood while freezing the base LM. They hold out validation data to train the adaptor. Thus the core V24 method—NLL-trained feature-conditioned interpolation—is not novel. V24 instead probes it with a tiny byte GRU and exact variable-order counts, with a calibration-fitted scalar control. [Paper](https://aclanthology.org/2021.emnlp-main.461/)
- **Test-Time Training layers** (Sun et al., ICML 2024) make a model's hidden state itself a learned linear or MLP function updated through self-supervised steps as input arrives. This is a closer architectural direction for our goal of a state that learns continuously, although its published evidence is at 125M–1.3B parameters and does not directly answer our CPU-scale task. [Paper](https://arxiv.org/abs/2407.04620)
- **Titans** (Behrouz et al., NeurIPS 2025) update a neural associative memory online using a key-value reconstruction loss, surprise-sensitive updates, momentum, and forgetting. It already combines fast memory learning with a separate processing core and persistent parameters. [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf)
- **Integral DeltaNet** (Oh et al., arXiv, November 2026) combines a fast delta state with an integral history state to retain information that delta updates may discard; it reports language-model experiments at 340M and 1.3B parameters. This makes a generic fast/slow state blend a weak novelty claim by itself. [Paper](https://arxiv.org/abs/2611.32063)
- **Interference-Aware DeltaNet** (Chu et al., arXiv, October 2026) identifies how standard delta-rule updates perturb prior keys and proposes a covariance-preconditioned write direction, including a diagonal approximation. Its evaluation focuses on streaming video rather than byte language modeling. Our next small experiment should compare the interference mechanism on controlled key-value streams before any claim about a language model. [Paper](https://arxiv.org/abs/2611.34985)

## Important objective gap

Teacher-forced NLL and perplexity do not guarantee better open-ended generation. A study of interpolation-based retrieval LMs found lower perplexity but no consistent improvement in generated-text metrics, with some metrics worse, including on fictional books. [kNN-LM Does Not Improve Open-ended Text Generation](https://aclanthology.org/2023.emnlp-main.929/)

Therefore any positive V25 transfer result would justify a fresh-text replication and generation-quality evaluation; it would not establish the final language-generation goal. Report likelihood and generated-text results separately.

## Consequences for our experiment plan

1. Keep fixed interpolation and a calibration-fitted scalar in every gate comparison.
2. Use a genuinely held-out calibration segment; fitting the adaptor on base-model training predictions can bias it because the retrieval store contains training examples.
3. Test cross-corpus transfer with a frozen adaptor and source normalization. This checks whether the gate learned reusable conditions for retrieval rather than source-corpus-specific thresholds.
4. De-duplicate V24's repeated memory-entropy input in V25 and report feature normalization shift.
5. Measure throughput and memory because the prior literature treats retrieval cost as a primary tradeoff.
6. If a retrieval-adaptor result survives cross-corpus and fresh-text tests, evaluate both teacher-forced loss and free generation; do not describe lower NLL alone as a language-generation breakthrough.

V25 did not pass in both directions. V26 found that target-only feature normalization makes the weak transfer direction more stable and beats fixed/scalar controls, but it does not reliably beat source normalization itself. Stop iterating on the fusion gate after recording V26 and test a different memory update primitive.

## Literature details relevant to novelty

The 2021 retrieval adaptor receives neural and count-derived features, predicts a context-dependent interpolation value, and directly maximizes the combined likelihood. Its authors also report that a binary classifier objective for deciding whether retrieval beats the neural model performed on par with a random removal baseline in preliminary work, illustrating the danger of turning correctness classification into a mixture coefficient. This is consistent with our V22/V23 failure and V24 improvement, but our five-seed byte-level result remains a small-scale replication of an established method.
