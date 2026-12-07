# BRN byte-language interface v0.1

## Purpose

Test the smallest direct connection between the current parser-derived Bayesian Relational Neuron (BRN) and a causal byte decoder. This is an experimental memory route for controlled fact-answer generation, not a new general-purpose language model architecture.

## Model

The decoder is a byte GRU with 256 output classes. Input bytes are shifted by one to reserve zero for padding. For a sequence (x_{1:T}), it produces causal hidden states (h_t = \mathrm{GRU}(e(x_{\le t}))) and next-byte logits (z_t = W h_t+b).

Each fact/query episode first goes through the already trained bidirectional-GRU event parser. Predicted (context, subject, relation, value) tuples alone enter memory. A query retrieves a value (m) and posterior confidence (c); its canonical value text is encoded as bytes (v_1,\dots,v_K\). For answer positions, memory changes the byte logits as

\[
z'_{t,b}=z_{t,b}+\alpha(c)\,\mathbf{1}[b=v_j],\quad
\alpha(c)=\operatorname{softplus}(w_0+w_1\operatorname{logit}(c)).
\]

The route is active only over the answer span. The decoder is trained with next-byte cross-entropy on answer spans and ordinary Tiny Shakespeare next-byte windows. Last-write and BRN-global controls use a trainable scalar logit bias. The direct control has no memory route. Within a seed, all conditions reset the decoder seed and use identical QA examples, Shakespeare windows, and update counts.

## Evaluation

The experiment reports separate metrics:

- Shakespeare chronological 90/10 byte perplexity and byte accuracy for ordinary prose prediction.
- Held-out controlled QA answer-byte NLL, byte accuracy, and exact selection among 48 answer strings by length-normalized causal sequence log-likelihood.
- Parser field accuracy and memory retrieval accuracy.
- Parameters, decoder training and inference time, process peak RSS, and estimated memory-state bytes.

The answer vocabulary is closed and synthetic. Its score cannot establish open-ended language generation or replace prose perplexity. The byte GRU is approximately 58k decoder parameters; parser-plus-decoder totals about 97k parameters. The Tiny Shakespeare reference used smaller ~12–14k models and a different training budget, so compare it only as task context, not a matched baseline.

## Experimental controls

1. Direct byte decoder, no memory.
2. Last-write retrieval with a learned global byte-copy bias.
3. Sparse BRN retrieval with a learned global byte-copy bias.
4. Sparse BRN retrieval with a learned confidence-conditioned bias.

All streams are generated per seed and passed through the same learned parser for all conditions. Noise and revisions are present in the same observed event sequences. Held-out question templates are used for validation and test.

## Reproduction

- Config: `experiment_configs/m09_brn_byte_lm_v01.json`
- Runner: `scripts/run_m09_brn_byte_lm_v01.py`
- Pilot command (plumbing only; never benchmark evidence): `.venv\\Scripts\\python.exe scripts\\run_m09_brn_byte_lm_v01.py --pilot`
- Full command: `.venv\\Scripts\\python.exe scripts\\run_m09_brn_byte_lm_v01.py`
- Versioned outcomes: `experiments/milestone_08/M09-BRN-BYTE-LM-V01_*.md`


## M09-BRN-BYTE-LM-V01 result (2026-12-07)

Five paired seeds `[61001, 61007, 61013, 61019, 61031]`, 12 training episodes, 6 test episodes (864 queries/seed), 250 paired update rounds (one QA batch plus one Shakespeare batch per round). Parser field match was 99.96% ± 0.05%. Exact candidate selection was 30.83% ± 4.59% for confidence BRN, 4.28% ± 1.52% BRN-global, 4.33% ± 1.57% last-write and 2.20% ± 0.69% direct. Confidence BRN beat BRN-global by +26.55 ± 3.67 percentage points and last-write by +26.50 ± 3.55 points, positive on all five seeds. The preregistered gate passed.

BRN retrieval itself was 64.35% ± 1.28%, the same for both BRN routing variants. Therefore the measured gain is specifically the confidence-conditioned output route; global-copy BRN did not beat last-write. Confidence route answer-byte accuracy was 71.42% ± 1.94% and answer-byte NLL 1.300 ± 0.051. Shakespeare byte perplexity was 12.31 ± 0.20 for confidence BRN versus 12.53 ± 0.21 for BRN-global; the paired delta was -0.224 ± 0.031, descriptive only and not preregistered as a success criterion.

The estimated BRN state was 2,370 B vs 17,850 B for last-write. Confidence routing used 97,285 parameters total (parser plus decoder), trained in 38.6 s/seed vs 31.5 s for BRN-global, and took 4.13 s/test set in candidate-ranking inference vs 3.69 s for BRN-global. It is not an efficiency win on time. RSS in the report is sampled process RSS during decoder training, not isolated per-model peak memory. This is a closed-vocabulary controlled fact-answer benchmark and not evidence of unrestricted language generation. See the full report and raw results in the versioned artifacts linked from `CURRENT_STATUS.md`.
