# Confidence-Aware BRN on Multi-Context Associative Recall

## Ten-seed transfer test

**Research report · 4 December 2026**  
**Status:** Predeclared transfer criterion not met; exploratory results retained

### Research question

Does confidence-conditioned BRN-to-decoder routing transfer from synthetic subject–relation streams to a distinct associative key–value task with more keys, multiple address spaces, unseen queries, and noise/revisions?

### Task and models

Each episode initializes a random value for each of 64 keys (four address spaces, each with 16 keys flattened into key IDs). A stream of 96 observations samples keys uniformly. With probability 0.25, an observation is a true revision; transient corruption probability changes from 0.15 to 0.40 halfway through. Remaining observations repeat the current value. After the stream, sampled keys are queried for their final values. The model predicts one of 16 categorical values.

A one-layer, width-32 causal Transformer receives the same event history and query. Compared conditions are direct decoding; last-write with a trainable global copy scalar; plain BRN; BRN with the same global copy scalar; and BRN with confidence-conditioned copy strength \(alpha(c)=softplus(w0+w1 logit(c))\). The memory and decoder are trained/evaluated on identical generated episodes and sampled queries per seed. BRN and last-write get structured key/value events directly; no text parser is used.

Protocol: ten seeds `[33101, 33107, 33113, 33119, 33127, 33133, 33139, 33149, 33157, 33163]`; 128 training episodes/seed; 16 validation episodes; 12 held-out test episodes ×24 queries; eight epochs; AdamW 0.001; batch size 32. Test query keys are sampled from the 64-key set and can include keys not encountered in that episode's event stream. Software: Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0; CPU.

### Results

Mean ± sample SD across seed-level accuracy; uniform chance is 6.25%.

| Condition | Exact answer accuracy | Memory retrieval accuracy | Parameters | Train seconds/seed | Estimated memory state |
|---|---:|---:|---:|---:|---:|
| direct | 6.42% ± 1.48 pp | — | 19,824 | 9.95 | — |
| last write copy | 53.30% ± 4.40 pp | 54.48% | 19,825 | 10.49 | 6866 B |
| brn plain | 36.98% ± 20.58 pp | 52.85% | 19,824 | 10.45 | 1250 B |
| brn global copy | 51.56% ± 3.52 pp | 52.85% | 19,825 | 10.53 | 1250 B |
| brn confidence copy | 53.78% ± 2.55 pp | 52.85% | 19,826 | 10.70 | 1250 B |

![Ten-seed comparison of confidence routing and memory baselines.](../../results/plots/M08-BRN-ASSOCIATIVE-CONFIDENCE-V01_20261204.svg)

Paired confidence-BRN minus global-copy BRN: +2.22 ± 3.50 pp; positive on 7/10 seeds. Paired confidence-BRN minus last-write-copy: +0.49 ± 4.60 pp; positive on 4/10 seeds. Predeclared discovery criterion: **False**.

### Interpretation

Confidence-aware BRN averaged 53.78%, only 0.49 percentage points above last-write copy at 53.30%, with mixed per-seed differences. It exceeded global-copy BRN by 2.22 points, but only on 7/10 seeds; the predeclared requirement was at least 8/10. The overall criterion therefore failed. Mean BRN retrieval accuracy was 52.85%, below last-write's 54.48%. Confidence-routing's substantial relational-task advantage did not transfer to this larger random key-value task. No fresh confirmation was launched because discovery failed its preset rule.

Direct decoder accuracy was 6.42%, close to 6.25% chance. Global copy improved BRN substantially over plain BRN, but the confidence-conditioned transformation provided little added value against last-write. BRN estimated state was 1,250 B vs last-write's 6,866 B, while its memory-processing time was about 5.6× slower. Estimated state is not process peak memory.

### Decision and next experiment

Do not promote confidence-aware routing as a general associative-memory win. Retain it as the leader on the previous relational benchmark and as an unconfirmed transfer hypothesis here. Diagnose why BRN retrieval is less accurate than last-write when mappings are revised and some keys are absent. A focused next experiment should separate (a) unseen-key coverage, (b) stale-vs-current key-value revisions, and (c) transient-noise rejection, while reporting answer accuracy conditional on memory retrieval being correct. Keep the language-generation objective; this negative result narrows the memory subsystem work before text integration.

### Reproduction

Config: `experiment_configs/m08_brn_associative_confidence_v01.json`; runner: `scripts/run_m08_brn_associative_confidence_v01.py`; raw per-seed data: `results/raw/M08-BRN-ASSOCIATIVE-CONFIDENCE-V01_20261204_122954.json`; graph: `results/plots/M08-BRN-ASSOCIATIVE-CONFIDENCE-V01_20261204.svg`. The runner reuses the matched decoder training loop with an alternative explicit episode generator. The generator creates the initial key-value mapping independently per episode and uses fixed seeds.

### Retrieval failure anatomy

A deterministic replay of all 2,880 held-out queries split results by event history. For 623 unseen keys, neither memory had evidence and both retrieval accuracies were 0%. Among 806 observed keys with no true revision and no noisy final event, BRN retrieval was 93.1% vs last-write 100%. For 763 keys with at least one true revision and a clean final event, BRN was 68.9% vs last-write 100%. For 688 keys whose final observation was corrupt, BRN recovered the latent value 35.8% of the time while last-write necessarily returned the corrupt value (0%). These categories partition the sampled queries. BRN's Bayesian filter rejects some transient corruption, but often retains stale beliefs after real revisions.

The confidence signal also transferred less cleanly: among 1,444 BRN queries with confidence above 0.9, retrieval accuracy was 80.3%; in the 0.5–0.6 bin (653 queries), it was 43.6%. This is weaker separation than in the earlier relational task.

![BRN and last-write memory retrieval accuracy by event-history category.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M08-BRN-ASSOCIATIVE-RETRIEVAL-DIAGNOSTIC_20261204.svg)

This resolves the near tie: last-write wins on clean values and revisions, while BRN wins when the latest observation is transiently corrupt. The overall task's mixture and sparse evidence per key leave them close. Next, test a memory update rule that can confirm persistent revisions while rejecting one-off corruption, and vary repeated evidence explicitly.

Diagnostic script: `scripts/analyze_m08_associative_retrieval_failures.py`; replay summary: `results/processed/M08-BRN-ASSOCIATIVE-RETRIEVAL-DIAGNOSTIC.json`.
