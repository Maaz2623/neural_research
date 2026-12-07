# Confidence-Aware Relational Memory Routing

## A 15-seed study against global-copy and last-write baselines

**Research report · 4 December 2026**  
**Status:** Fresh-seed confirmation passed on a controlled synthetic recall task; language-model effects remain untested

### Abstract

An earlier decoder–memory experiment found that a trainable global copy bias improved how a causal decoder used retrieved relational values. BRN plus that global path was approximately tied with last-write plus the same path. We tested whether BRN's posterior confidence could scale copying query by query. The confidence path uses alpha(c)=softplus(w0+w1 logit(c)), where c is BRN's top-value posterior confidence. A five-seed discovery block and five-seed fresh confirmation both showed gains over plain BRN+global-copy; the confirmation also beat last-write+global-copy on all five seeds. Across both blocks (15 paired seeds including the ten-seed discovery set), confidence-aware BRN reached 59.63% ± 3.44% answer accuracy, versus 49.07% ± 11.28% for BRN with global copy, 50.02% ± 10.06% for last-write with global copy, 32.06% ± 20.83% for plain BRN, and 3.19% ± 0.90% for direct decoding. This supports a confidence-aware memory-routing improvement for this synthetic task. It does not establish language generation or broad superiority of the BRN architecture.

### Research question and design

Does conditioning copy strength on BRN posterior confidence help the decoder use BRN retrieval more effectively than a single global scalar? Does the resulting BRN decoder surpass last-write with its own learned global copy scalar?

For an answer value y and BRN retrieval m with confidence c, ordinary decoder logits ell_y(h) receive the following memory route:

\[ell'_y(h,m,c)=ell_y(h)+alpha(c) 1[y=m], \quad alpha(c)=softplus(w0+w1 log(c/(1-c))).\]

The two-parameter confidence gate is optimized jointly with the decoder. Its initial value at c=0.6 is about 0.34, matching the approximate global copy strength from the prior experiment. The baseline uses the same one-layer width-32 causal Transformer with one trainable global copy scalar, initialized to zero. No-memory and plain-BRN controls are retained.

### Protocol

The discovery block used seeds `[30103, 30109, 30127, 30133, 30139, 31103, 31109, 31127, 31133, 31139]`; fresh confirmation used `[32101, 32107, 32117, 32123, 32129]`. Each seed used 128 training episodes, 16 validation episodes, 12 fresh test episodes with 24 queries each, 96 structured events per episode, 32 values, eight epochs, batch size 32, AdamW learning rate 0.001, and validation-accuracy checkpoint selection. All compared conditions share generated stream/query targets within each seed. Conditions differ only in the decoder–memory input or copy route. The Transformer has 19,264 parameters; global copy conditions 19,265; confidence path 19,266.

Events are generated symbolic tuples, not natural language. BRN/last-write receive structured event fields directly. Values shift under observation noise (0.15 to 0.40 halfway through an episode), with relationship revision probability 0.25. Runs use Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0, and CPU on an Intel i7-8665U Windows 11 host.

### Results

Mean ± sample standard deviation across 15 seed-level scores:

| Condition | Exact answer accuracy | Parameters | Training seconds/seed | Estimated memory state |
|---|---:|---:|---:|---:|
| direct | 3.19% ± 0.90 pp | 19,264 | 9.35 | 0 B |
| last write copy | 50.02% ± 10.06 pp | 19,265 | 9.74 | 4254 B |
| brn plain | 32.06% ± 20.83 pp | 19,264 | 8.97 | 858 B |
| brn global copy | 49.07% ± 11.28 pp | 19,265 | 9.18 | 858 B |
| brn confidence copy | 59.63% ± 3.44 pp | 19,266 | 9.88 | 858 B |

![Fifteen-seed comparison of confidence-aware routing and baselines.](../../results/plots/M08-BRN-CONFIDENCE-COPY-15SEED-20261204.svg)

**Fresh confirmation (five seeds):** confidence BRN averaged 60.07%; global-copy BRN 47.22%; last-write+copy 48.19%. Paired improvement was +12.85 percentage points over global-copy BRN (4/5 seeds positive) and +11.88 pp over last-write+copy (5/5 positive). Both confirmation thresholds were met: ≥2 pp mean gain and at least 4/5 positive paired seeds for both comparisons.

**Combined paired differences (15 seeds):** confidence BRN minus global-copy BRN was +10.56 ± 9.48 pp (13/15 positive). Confidence BRN minus last-write+copy was +9.61 ± 8.78 pp (13/15 positive). Global-copy BRN minus plain BRN was +17.01 ± 13.23 pp (15/15 positive).

### Interpretation

The immediate performance gap to last-write is addressed in this controlled benchmark: confidence-aware BRN exceeded last-write+copy by 11.88 points on average in the fresh confirmation block, with positive differences on all five confirmation seeds. In the combined 15-seed set, the paired advantage averaged 9.61 points, positive on 13 seeds. BRN's confidence appears to help the decoder decide how strongly to use its retrieval. This is a meaningful, independently confirmed result for the synthetic memory interface.

### Limitations

This is still one synthetic structured-recall task with one-token categorical answers. It is not a language corpus, a text parser, or a language-generation benchmark. RNN, GRU, LSTM, and standalone Transformer baselines were not run under this exact task. Memory state sizes are estimates; CPU times are implementation-specific. Confidence calibration was audited on the preceding ten-seed block; the fresh block evaluates accuracy, not a separately fitted calibration method. The finding does not show that BRN is a better general memory architecture or that it improves an LLM.

### Reproduction records

- Runner: `scripts/run_m08_brn_confidence_copy_v01.py`
- Discovery config: `experiment_configs/m08_brn_confidence_copy_v01.json`
- Confirmation config: `experiment_configs/m08_brn_confidence_copy_v01_confirm.json`
- Discovery raw data: `results/raw/M08-BRN-CONFIDENCE-COPY-V01_20261204_120749.json`
- Confirmation raw data: `results/raw/M08-BRN-CONFIDENCE-COPY-V01-CONFIRM_20261204_121218.json`
- Aggregated measurements: `results/processed/M08-BRN-CONFIDENCE-COPY-15SEED-AGGREGATE.json`
- Figure: `results/plots/M08-BRN-CONFIDENCE-COPY-15SEED-20261204.svg`

Reproduce a block from the project root with `.venv\Scripts\python.exe scripts\run_m08_brn_confidence_copy_v01.py --config experiment_configs\m08_brn_confidence_copy_v01.json` (substitute the confirmation config for the fresh block).

### Next experiment

Keep confidence-aware routing as the current synthetic-task leader. Next connect the memory to a learned text-to-relation parser and verify parsing, retrieval, and answer routing separately on controlled text. Then add character/byte next-token language modeling. Compare against small RNN, GRU, and Transformer language models on the same corpus, token budget, seeds, and hardware. Language generation remains the ultimate objective; this result is one intermediate component, not its completion.
