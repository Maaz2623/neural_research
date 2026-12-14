# Learned Associative Byte Language Model v0.1

## Research question

Does a causal byte-GRU gain from a latent key/value memory when the query/key address space and memory-use gate learn directly from next-byte prediction loss? This follows the unresolved V31 decision after V28–V30 showed that post-hoc updates over frozen GRU states were ignored by calibration.

This is a small language-model experiment, not a novelty claim. Nearest-neighbor language models and memory-augmented Transformers already establish that learned hidden-state keys can address stored token/value records. The contribution sought here is evidence about whether a jointly learned latent relational address helps this lab's compact recurrent model under a controlled, causal split.

## Computation

For byte input (x_t), a GRU produces hidden state (h_t) and ordinary next-byte distribution (p_\theta(v\mid h_t)). A shared learned query and key projection maps states to normalized address vectors:

\[
q_t=\operatorname{norm}(W_q h_t),\qquad k_j=\operatorname{norm}(W_k h_j).
\]

At training time, the local memory associates each earlier key (k_j) with the observed next byte (y_j=x_{j+1}). For each query (t), only (j<t) is visible. The top-(K) cosine scores are softmax-weighted to produce (p_M(v\mid q_t)). A learned gate (g_t\in[0,1]), conditioned on (h_t), maximum similarity and retrieval entropy, controls a probability-space mixture:

\[
p(v\mid x_{\le t})=(1-g_t)p_\theta(v\mid h_t)+g_t p_M(v\mid q_t).
\]

The whole mixture is optimized with next-byte cross-entropy. Gradients reach (W_q), (W_k), the gate, and (in the joint condition) the GRU itself. The diagonal and all future key positions are masked. At corpus evaluation, a key/value bank is built from training bytes only, then the learned query/key projections retrieve from it. A local-window route is scored separately.

## Conditions and fairness

- `GRU20_250`: shared pretrained checkpoint before memory adaptation.
- `GRU20_500`: same-width GRU trained for 500 updates.
- `GRU21_500`: plain GRU with parameter count close to the memory model, trained for 500 updates.
- `frozen_global`: train the query/key/gate on the second 250-update block while freezing the 20-unit GRU.
- `joint_global`: continue from the same 250-update checkpoint and jointly train the GRU and memory path for 250 updates.
- The same pre-generated training windows are used at each matched update; all neural conditions use AdamW, clipping, batch size, and optimizer-step counts from the config.
- A compact order-4-to-1 byte n-gram model is an established, non-neural retrieval control. Its mixture is selected only on calibration bytes.

The global index stores one training association every 64 bytes. Memory scale is selected on the chronological middle 10%; the final 10% is never used for training, index construction, or calibration. The validation/test sampling stride is fixed at 16 bytes. Training, index construction, retrieval, inference latency, parameter count, and memory state are reported separately.

## Preregistered gate and interpretation limits

The primary candidate is `joint_global`. It must improve final-tail NLL by at least 0.02 nats/byte against both GRU20_500 and parameter-matched GRU21_500 on at least four of five paired seeds, without losing more than one percentage point of byte accuracy. Latency and memory are separate axes; a route over 2× matched-GRU inference latency cannot be called efficient.

Tiny Shakespeare is one small corpus and a single chronological split. The retrieval bank is discrete next-byte supervision, not parsed BRN triples. Therefore even a win would support a learned latent associative primitive for byte prediction; it would not establish open-domain relations, continual document learning, a novel architecture, or an LLM.

## Related work

- [Generalization through Memorization: Nearest Neighbor Language Models](https://arxiv.org/abs/1911.00172) extends a pretrained LM with nearest-neighbor retrieval; this experiment's retrieval premise is established work, not a novelty claim.
- [Memorizing Transformers](https://arxiv.org/abs/2203.08913) study approximate nearest-neighbor lookup over recent key/value pairs for language modeling, another close architectural predecessor.
- [kNN-LM Does Not Improve Open-ended Text Generation](https://aclanthology.org/2023.emnlp-main.929/) motivates treating lower teacher-forced NLL and free-generation quality as separate gates.
- [Memorizing Transformers](https://arxiv.org/abs/2203.08913) attach a non-differentiable key/value memory to a language model.
- [RETRO](https://proceedings.mlr.press/v162/borgeaud22a.html) conditions generation on retrieved text chunks through a separate retrieval pathway.

The design differs in scale and training setup, but latent nearest-neighbor memory itself is established prior work. No novelty claim should be made from a benchmark gain alone.

## Evidence to date

The initial five-seed Tiny Shakespeare screen scored 2.63573 ± 0.04808 nats/byte for `joint_global`, vs 2.77682 ± 0.04893 for the parameter-matched GRU21; the paired gain was 0.14108 ± 0.09226, with lower loss on all five seeds. A fresh-seed block on the same corpus scored 2.66859 ± 0.06965 vs 2.75068 ± 0.04037, a gain of 0.08208 ± 0.04932, also 5/5. On a fresh Frankenstein block, `joint_global` scored 2.57907 ± 0.03880 vs 2.71212 ± 0.03396, gain 0.13305 ± 0.04369, 5/5; however, it beat the jointly trained no-memory ablation by only 0.00517 ± 0.00332. Across all runs, the compact four-gram control was much stronger (1.88853/1.89954 on Shakespeare; 1.53541 on Frankenstein). The preregistered GRU-comparison gate passed, but generated samples remain garbled, the global bank adds 0.39–1.00 MB, and training is slower than matched GRUs. This reproduces a narrow next-byte-loss gain over small GRUs; it does not establish useful generation, improved efficiency, open-domain relational learning, continual learning, or novelty.

At 2,000 updates on three same-seed Tiny Shakespeare runs, joint-global reached 2.15257 ± 0.02679 nats/byte, 0.12780 ± 0.06680 lower than matched GRU21 and 0.06707 ± 0.01177 lower than joint-no-memory (3/3). Against the paired 500-update version, NLL improved by 0.50293 ± 0.06376. On the three-seed Frankenstein transfer, joint-global reached 2.14435 ± 0.01046, 0.08002 ± 0.01363 below matched GRU21 and only 0.01359 ± 0.01442 below joint-no-memory (3/3). The four-gram baselines remained stronger: 1.81855 ± 0.00571 on Shakespeare and 1.48763 ± 0.00185 on Frankenstein. Samples on both books remained garbled; simple diversity/repetition diagnostics worsened against the 500-update sources. Training took 128 s/seed on Shakespeare and 144 s/seed on Frankenstein, versus about 101/113 s for GRU21; inference was slower and the global bank used about 1 MB on Shakespeare and 386 KB on Frankenstein. No efficiency or working-generation claim is supported.

The V31–V34 reports and configs are indexed in `RESEARCH_LOG.md`. Do not treat this candidate as a BRN/EDRN implementation: its keys and byte values are learned latent associations, not discovered symbolic concepts and relations. The next research work returns to the pending BRN/EDRN compositional and natural-document-to-prose gates; further bank-density tuning is not justified by current results.
