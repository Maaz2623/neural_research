# Learning to Copy from Relational Memory

## A ten-seed study of a memory-to-decoder interface

**Research report · 3 December 2026**  
**Status:** Replicated synthetic-task improvement; not evidence of a language-model advantage

### Abstract

A small causal Transformer decoder was paired with two online relational memories: last-write memory and a sparse Bayesian Relational Neuron (BRN). In an initial three-condition pilot, memory hints improved mean answer accuracy over direct decoding, but the decoder used the hints inconsistently. We tested a small intervention: add a trainable scalar copy bias to the answer logit corresponding to the retrieved value. Across two disjoint five-seed blocks (ten seeds total), this path improved BRN-conditioned decoding over the same BRN decoder without the copy bias by 16.42 percentage points on average, with positive paired gains on all ten seeds. It also improved last-write-conditioned decoding. BRN plus the path did not outperform last-write plus the path. This is a reproducible result about answer routing on a controlled synthetic recall task, not a natural-language or LLM result.

### Question and intervention

The experiment asks whether a decoder that receives a retrieved value learns to turn that hint into the answer. Each fact is a structured tuple e_t=(c,s,r,v) representing context, subject, relation, and value. A 96-event sequence is followed by a query for a subject–relation value.

A causal Transformer forms answer logits \ell(h) from the history and query. In copy-path conditions, the retrieved memory value m adds a learned scalar to its corresponding answer logit:

\[\ell'(y)=\ell_y(h)+\alpha\,\mathbf1[y=m],\]

where the scalar \alpha is optimized jointly with the decoder. If no memory value is present, the added vector is zero. This introduces one parameter and leaves the Transformer, event input, and answer task unchanged.

### Protocol

Five conditions were compared: direct decoder; decoder + last-write; decoder + BRN; decoder + last-write + copy bias; decoder + BRN + copy bias. Every condition used the same generated episodes and query targets within a seed. The original block used seeds `[30103, 30109, 30127, 30133, 30139]`; a preplanned confirmation block used the disjoint seeds `[31103, 31109, 31127, 31133, 31139]`. Each seed used 128 training episodes, 16 validation episodes, 12 held-out test episodes ×24 queries, 96 events per episode, 32 values, eight epochs, batch size 32, AdamW learning rate 0.001, and weight decay 0.01. Checkpoints were chosen by validation accuracy. The decoder has one causal Transformer layer, width 32, four heads, and 19,264 parameters; copy-path conditions have 19,265.

Data are synthetic symbolic relation streams with one context, 12 subjects, three relations, revision probability 0.25, and observation-noise rate shifting from 0.15 to 0.40 halfway through an episode. BRN and last-write receive the structured events directly; no language parser is used. Experiments ran on CPU with Python 3.13.4, PyTorch 2.15.0+cpu, and NumPy 2.3.0 on a Windows 11 host with an Intel i7-8665U, four physical cores, eight logical processors, and approximately 15.8 GiB RAM.

### Results

Mean and sample standard deviation are over ten seed-level accuracies. Chance for a uniform guess over 32 answer values is 3.125%.

| Condition | Exact answer accuracy | Memory retrieval accuracy | Decoder parameters | Train seconds/seed | Estimated memory state | Memory processing/episode |
|---|---:|---:|---:|---:|---:|---:|
| direct | 3.23% ± 0.90 pp | — | 19264 | 8.50 | 0 B | 0.000000 s |
| last write | 35.49% ± 20.31 pp | 60.90% | 19264 | 8.73 | 4260 B | 0.000070 s |
| brn | 33.58% ± 19.86 pp | 62.22% | 19264 | 8.87 | 858 B | 0.000514 s |
| last write gated | 50.94% ± 10.26 pp | 60.90% | 19265 | 9.23 | 4260 B | 0.000070 s |
| brn gated | 50.00% ± 10.69 pp | 62.22% | 19265 | 10.22 | 858 B | 0.000514 s |

![Ten-seed comparison of direct, memory-conditioned, and copy-path decoder conditions.](../../results/plots/M08-BRN-COPY-GATE-10SEED-20261203.svg)

Paired differences across the ten seeds:

- **brn_gated_minus_brn:** +16.42 ± 12.44 pp; all paired values `[5.56, 22.92, 10.42, 10.07, 3.47, 35.42, 17.36, 10.42, 39.58, 9.03]`.
- **last_write_gated_minus_last_write:** +15.45 ± 11.51 pp; all paired values `[7.99, 15.28, 9.03, 18.4, 4.51, 32.99, 19.1, 9.03, 36.11, 2.08]`.
- **brn_gated_minus_last_write_gated:** -0.94 ± 5.88 pp; all paired values `[4.17, 7.29, -10.07, -5.56, -5.21, 2.43, -7.99, 4.17, -0.35, 1.74]`.
- **brn_gated_minus_direct:** +46.77 ± 11.25 pp; all paired values `[59.72, 47.22, 49.65, 26.04, 56.6, 35.42, 37.85, 57.99, 41.67, 55.56]`.

The predeclared criterion for BRN plus copy bias was a gain of at least five percentage points over plain BRN and positive paired gains on all five confirmation seeds. It passed both the initial block and the independent confirmation block. In the combined ten seeds, BRN plus copy bias improved over plain BRN on all ten.

### Interpretation

The principal result is that a one-scalar copy path makes a retrieved value much easier for this decoder to use. The improvement appears for both BRN and last-write, so it is a general interface improvement rather than a BRN-specific gain. BRN and last-write with the copy path have nearly identical ten-seed mean accuracy; the paired difference is -0.94 pp (sample SD 5.88 pp). BRN retains a lower estimated state size, while its memory processing takes longer.

### Limits of the claim

This is a synthetic single-token answer task, not a text corpus or language-model benchmark. The direct decoder is near chance, while memory-conditioned systems solve a substantial part of the structured recall task. RNN, GRU, LSTM, and standalone Transformer language-model baselines were not trained on this same protocol, so this study does not establish a win over those models. The copy bias helps whichever memory supplied the value; it does not establish that BRN is the best memory. Memory state size is estimated, not measured peak process memory. Ten seeds still show substantial between-seed variation.

The result supports a narrower claim: a small trainable copy path improves the reliability with which an identical decoder uses a retrieved value on this controlled synthetic task. Whether it helps text extraction, open-vocabulary facts, long-context language modelling, or continual learning remains untested.

### Reproduction record

Configurations: `experiment_configs/m08_brn_language_bridge_v03_copy_gate.json` and `experiment_configs/m08_brn_language_bridge_v03_copy_gate_confirm.json`. Runner: `scripts/run_m08_brn_language_bridge_v03_copy_gate.py`. Aggregate script: `scripts/aggregate_m08_copy_gate_runs.py`. Per-block reports and raw JSON records are linked below.

- Original five-seed report: `experiments/milestone_08/M08-BRN-LANGUAGE-BRIDGE-V03-COPY-GATE_20261203_182146.md`
- Confirmation report: `experiments/milestone_08/M08-BRN-LANGUAGE-BRIDGE-V03-COPY-GATE-CONFIRM_20261203_182638.md`
- Aggregated per-seed metrics: `results/processed/M08-BRN-COPY-GATE-10SEED-AGGREGATE.json`
- Figure: `results/plots/M08-BRN-COPY-GATE-10SEED-20261203.svg`

The aggregate can be regenerated from the two preserved raw JSON files with `.venv\Scripts\python.exe scripts\aggregate_m08_copy_gate_runs.py`.

### Next experiment

Test a confidence-conditioned copy gate: BRN should provide a confidence score or posterior, and the decoder should learn when to trust that retrieval. Preserve last-write, plain BRN, direct decoding, and copy-path controls. Then test the interface with a learned text-to-relation parser. Only after that works should it be evaluated on a small language corpus.

### Why BRN + copy slightly trails last-write + copy

The pooled paired accuracy difference is small: BRN + copy minus last-write + copy is -0.94 ± 5.88 percentage points across ten seeds, with five seed differences in BRN's favor and five against. This is not a consistent BRN deficit. BRN retrieval was slightly more accurate overall (62.22% vs 60.90%). When retrieval was correct, the decoder produced the correct answer 80.08% of the time with BRN and 83.01% with last-write. When retrieval was wrong, it was almost always wrong for both (0.46% vs 0.98%). The difference therefore appears mainly in how well the decoder converts a correct BRN retrieval into an answer; BRN's slightly higher retrieval accuracy offsets most of that gap.

A deterministic replay reconstructed all 2,880 BRN test queries and matched every saved BRN retrieval exactly. Posterior confidence carries useful but imperfect information: among 1,279 queries with confidence above 0.9, retrieval accuracy was 87.33%; among 1,024 queries with confidence 0.5–0.6, it was 49.12%. Ten-bin expected calibration error was 0.072. This gives a specific next test: use posterior confidence to scale the copy path, then compare against the fixed copy path and last-write+copy. Diagnostic implementation: `scripts/analyze_m08_brn_copy_gate_confidence.py`; output: `results/processed/M08-BRN-COPY-GATE-CONFIDENCE-DIAGNOSTIC.json`.
