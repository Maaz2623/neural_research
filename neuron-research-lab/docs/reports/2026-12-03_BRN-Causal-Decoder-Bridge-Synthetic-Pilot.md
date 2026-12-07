# A Causal Decoder with Online Relational Memory

## A controlled synthetic pilot of BRN-conditioned answer prediction

**Research note · 3 December 2026**  
**Status:** Exploratory; three-seed result; predeclared BRN criterion not met

### Abstract

Can an online relational memory provide useful information to a small causal language-style decoder? We compared an identical miniature Transformer decoder under three input conditions: event history alone, event history plus a last-write memory value, and event history plus a sparse Bayesian Relational Neuron (BRN) memory value. The experiment used a controlled synthetic stream of relational facts and a one-token answer task. Across three paired random seeds, mean exact answer accuracy was 4.05% for direct decoding, 15.97% with last-write memory, and 15.39% with BRN. BRN's mean paired gain over the no-memory decoder was 11.34 percentage points, but one seed showed no gain, so the predeclared criterion failed. BRN did not outperform last-write in accuracy. It used a smaller estimated memory state but took longer to process memory updates and queries. The result demonstrates a working software interface between a causal decoder and online memory, not a natural-language capability or a language model advantage.

### Research question

Does a retrieved value from an online relational memory help a causal decoder answer questions about a stream of facts, compared with the same decoder receiving no memory value? Does BRN improve on a simple last-write memory when both provide the same kind of value hint?

### System design

Each generated observation is a tuple \(e_t=(c,s,r,v)\), denoting context, subject, relation, and value. Each episode contains 96 observations and questions about the final value of a subject–relation pair.

For computational efficiency, an event is represented by one learned compositional token:

\[
z_t=E_{type}(OBS)+E_s(s_t)+E_r(r_t)+E_v(v_t)+E_p(t).
\]

The causal decoder receives the sequence

\[
[BOS,z_1,\ldots,z_{96},MEM(m),QUERY,SUBJECT(s),RELATION(r),ANSWER]
\]

and predicts one of 32 value classes from the final answer position. It is a one-layer causal Transformer with width 32 and 19,264 trainable parameters. Its attention mask prevents access to future positions.

Three conditions use the same decoder architecture, training labels, data splits, optimizer, epoch count, and validation checkpoint selection:

1. **Direct decoder:** the memory slot indicates no value; the model must infer the answer from event history.
2. **Last-write:** the memory slot contains the most recently observed value for the queried relation.
3. **Sparse BRN:** the memory slot contains the value retrieved by the sparse Bayesian Relational Neuron.

The decoder is trained separately for each condition. Memory is reset for each episode. The memory systems receive structured event tuples directly. No text parser is trained in this experiment.

### Experimental protocol

The study used three random seeds: 29101, 29117, and 29129. Each seed had 128 training episodes, 16 validation episodes, and 12 held-out test episodes. Each training episode contributed 12 question examples. Each test episode contributed 24 sampled questions, for 288 test predictions per seed and condition. The query episodes were generated separately from training and validation episodes.

Each episode had one context, 12 subjects, 3 relations, 32 possible values, and 96 updates. Relation values were revised with probability 0.25. Observation noise shifted from 0.15 to 0.40 halfway through the stream. Training ran for eight epochs with batch size 32, AdamW learning rate 0.001, and weight decay 0.01. The checkpoint with the best validation answer accuracy was evaluated.

The benchmark and script ran on CPU under Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0, and Windows 11. The host had an Intel i7-8665U, four physical cores, eight logical processors, and approximately 15.8 GiB RAM; no GPU was used.

### Results

Values are means and sample standard deviations across the three seed-level scores. The chance reference for a uniform guess over 32 values is 3.125%.

| Decoder input | Exact answer accuracy | Memory retrieval accuracy | Answer NLL | Decoder parameters | Training time per seed | Estimated memory state | Memory processing per episode |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct, no value hint | 4.05% ± 1.78 pp | — | 3.478 | 19,264 | 8.91 s | 0 B | 0 s |
| Last-write value hint | 15.97% ± 13.77 pp | 56.94% | 3.185 | 19,264 | 8.60 s | 4,237 B | 0.000067 s |
| Sparse BRN value hint | 15.39% ± 14.57 pp | 57.52% | 3.188 | 19,264 | 8.58 s | 858 B | 0.000513 s |

![Held-out answer accuracy by decoder input condition; error bars show sample standard deviation across three seeds.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M08-BRN-LANGUAGE-BRIDGE-V02_20261203_175857.svg)

Paired BRN-minus-direct gains were +7.64, 0.00, and +26.39 percentage points. Their mean was +11.34 pp (sample SD 13.58 pp). The predeclared success criterion required a mean gain of at least 10 pp and a positive gain on every seed. It was **not met** because one seed was tied.

Paired BRN-minus-last-write differences were -2.43, 0.00, and +0.69 pp, averaging -0.58 pp. Therefore BRN did not beat last-write in accuracy. Its estimated state was 858 B, compared with 4,237 B for last-write, while its memory processing time was about 7.7 times longer. These state sizes are implementation estimates, not process-level peak-memory measurements. Decoder training and inference times were similar across the three conditions; they are CPU-specific.

### Interpretation

The experiment establishes a narrow engineering result: a causal decoder can be conditioned on a value retrieved from an online relational memory, and those hints can help on this generated task. It does not establish that BRN is better than last-write. The direct decoder stayed close to chance, and seed-to-seed variation was large, so the observed memory benefit is not yet reliable.

### Limitations and claim boundary

- Inputs are structured synthetic tuples, not natural language.
- The BRN and last-write systems are given the event fields directly; there is no learned text extraction stage.
- The output is one categorical answer token. The experiment does not measure free-form generation, corpus perplexity, language quality, or a general next-token task.
- Only three seeds were run, and the standard deviations are large.
- The direct decoder is a weakly trained reference on this task; the results do not compare BRN against a capable Transformer language model.
- Memory processing time covers the online memory path, not decoder training. Estimated memory bytes are not measured peak RSS.
- A first five-token-per-event version created 487-position sequences and was stopped after several minutes without completing its first seed or saving a checkpoint. It produced no accuracy result. The tested version instead uses 102 positions. These versions are not an accuracy comparison.

Accordingly, no claim is made that this method is a language model, improves language modelling, beats established sequence models, or constitutes a new scientific breakthrough.

### Reproducibility and artifact record

The complete machine-readable configuration is `experiment_configs/m08_brn_language_bridge_v02.json`. Reproduce the run from the project root with:

```powershell
.venv\Scripts\python.exe scripts\run_m08_brn_language_bridge_v02.py
```

The timestamped report is `experiments/milestone_08/M08-BRN-LANGUAGE-BRIDGE-V02_20261203_175857.md`; raw per-seed results are in `results/raw/M08-BRN-LANGUAGE-BRIDGE-V02_20261203_175857.json`; the graph is in `results/plots/M08-BRN-LANGUAGE-BRIDGE-V02_20261203_175857.svg`; checkpoints are in `checkpoints/M08-BRN-LANGUAGE-BRIDGE-V02/`.

### Next experiment

First verify that the decoder can learn an easier contextual pattern. Then evaluate a decoder-requested subject–relation lookup that returns a value embedding from BRN or last-write memory. Use identical generated streams, fresh paired seeds, and the direct decoder as a control. Keep the task synthetic until the decoder learns reliably; after that, add a small text corpus and proper language-model metrics. A separate achievement report should wait for a substantial, independently replicated result.
