# Architecture catalog

## Compact open-address byte n-gram memory v0.1

Stores packed byte-context keys and sparse next-byte count rows in flat arrays, indexed by open addressing. Orders 1–4 support exact lookup and variable-order fallback. Used as a non-neural retrieval sidecar to a 16,192-parameter byte-GRU. On Tiny Shakespeare, it matched the dictionary-index NLL seed-for-seed and cut estimated index state 71.6%, while increasing build/training/inference cost. On Frankenstein it reproduced the stored NLL within 1.5×10⁻⁹ nats/byte (different software environment, so no efficiency comparison). It is a low-memory retrieval component, not a novel neuron or standalone LM. Full formulation/results: `architectures/experimental/compact_open_address_byte_ngram_v01.md`; Shakespeare paired report: `experiments/milestone_08/NATURAL-TEXT-COMPACT-NGRAM-INDEX-COMPARISON-V17R1.md`; Frankenstein check: `experiments/milestone_08/NATURAL-TEXT-COMPACT-NGRAM-LM-FRANKENSTEIN-REPLICATION-V19R1.md`.

## Empirical first-order Markov v1

Estimates p(j|i)=(Cij+α)/(Σj Cij+αV), with α=1. State is the preceding token. Training stores a V×V count table; inference is O(V) per token. Expected weakness: cannot condition on a long context. It is a reference, not a proposed new neuron.

## Sequence baselines

PyTorch implementations and equations are documented in `architectures/baselines/README.md`. Transformer positional variants are preserved in `architectures/baselines/pytorch_sequence.py`: learned absolute positions (v1), fixed sinusoidal absolute positions (v2), and clipped learned relative attention bias (v3). On train length 8/test length 12, none generalized; relative bias was at chance. These negative results are specific to this setup.

## Adaptive event memory v0.9

Fixed-slot stable/candidate state with two-observation revision confirmation and global decayed persistence/reversion evidence. Full design: `architectures/experimental/adaptive_event_memory_v09.md`. V17 reduced estimated state substantially but did not beat last-write on accuracy or runtime; its rule also mismatched single-observation revisions.

## Sparse Bayesian relational neuron v0.10

Top-two categorical posterior with uniform residual probability mass. Full design: `architectures/experimental/sparse_bayesian_v10.md`. V18 matched full known-mean Bayesian and last-write accuracy at reported precision while cutting state and processing time relative to full Bayesian; last-write remained faster.

## Adaptive sparse Bayesian relational neuron v0.11

Adds a shared score-gradient noise-rate estimator to the top-two sparse posterior. Full design and V20 fresh-seed scale confirmation: `architectures/experimental/sparse_bayesian_v11_online.md`. It nearly matched full score-gradient BRN accuracy with about 87% less estimated state and 72% less processing time on the 32-value/144-slot benchmark; last-write remained faster but less accurate.

## Provenance-aware event-driven relational neuron v0.5

Adds a pending candidate source ID to packed EDRN V0.4. Repeated matching reports from that same source do not confirm a change; a distinct source commits it, and an explicitly trusted event may update immediately. The metadata is supplied externally and is not learned from text. In five-seed synthetic text experiments it passed the predeclared gate for distinct-source confirmation, delayed confirmation, trusted one-shot updates, and rejection of repeated same-source noise, but accepted two-source coordinated false reports and did not learn untrusted one-shot changes. Full design: `architectures/experimental/event_driven_relational_v05_provenance.md`; experiment: `experiments/milestone_03/M03-EDRN-PROVENANCE-V01_20261208_122433.md`.

## Provenance-aware event-driven relational neuron v0.6

Adds decaying Beta-style source reputation estimated from independent corroboration and contradiction; ignores external trust flags. In a five-seed source-drift stream it lowered a source score from 0.82 to 0.25 after adjudicated false updates, then recovered it to 0.83 after fresh corroborated evidence. It withheld a correct one-shot update during low confidence and recovered later. It tied last-write and static-trust V0.5 on final accuracy, but used an estimated 15,639 B due to source bookkeeping. This is mechanism evidence, not an efficiency win. Design: `architectures/experimental/event_driven_relational_v06_reputation.md`; experiment: `experiments/milestone_03/M03-EDRN-PROVENANCE-V03-DRIFT-REPUTATION_20261208_124959.md`.

## Learned addressable GRU memory v0.1

Keeps a separate recurrent state slot for each known relation key and applies a shared GRUCell update only to the observed slot. On a matched synthetic delayed-recall task it scored 57.18% vs 1.97% for a 96-hidden GRU, then reproduced at 57.87% vs 1.27% on three fresh seeds. It used fewer learned parameters than the GRU, but more persistent state and slower CPU inference; online BRN and last-write controls scored higher. Complete equations, costs, paired measurements, and next steps: `architectures/experimental/addressable_gru_memory_v01.md`.

## Bounded provenance-aware event-driven relational neuron v0.6b

Replaces V0.6's unbounded float dictionary with 16 fixed source slots and 1/8-precision evidence counts. In a source-churn stream it cut state from 18,031 B to 3,235 B (82%) but increased update time (4.9 vs 3.3 ms) and averaged 66 evictions. Final accuracy was 91.7%, below last-write and V0.5 trust-on (100%). All methods accepted 100% of a two-source collusion attack, then corrected it after fresh sources reported the truth. This is a storage/runtime tradeoff, not a general improvement. Design: `architectures/experimental/event_driven_relational_v06b_bounded_reputation.md`; benchmark: `experiments/milestone_03/M03-EDRN-PROVENANCE-V04-COLLUSION-CACHE_20261208_130008.md`.


## Exact event-likelihood rate bank v0.1

Maintains an exact per-slot posterior filter for each candidate exclusive-event rate pair, scores the full predictive event likelihood, and discounts old rate evidence for regime adaptation. Single-candidate state matched the dense exact filter exactly on the deterministic validation stream. On repeated synthetic shifts, the bank improved first-shift query accuracy over the moment BOCPD and rolling-window refitter, but required about 90× top-2 state and remained slower than frozen memory. Full design and limitations: `architectures/experimental/exact_event_likelihood_bank_v01.md`; experiment `M08-EXACT-LIKELIHOOD-ADAPTATION-V01`.

## Decoder-integrated EDRN V0.4 (M09 evidence)

EDRN V0.4 supplied a binary retrieval-availability hint to the shared byte decoder; BRN V0.11 was evaluated with global and confidence-conditioned routes. Across five paired seeds on closed-vocabulary delayed fact QA, EDRN reached 2.9% ± 1.6% exact candidate selection, versus 22.3% ± 4.6% for BRN-confidence, while using 1,426 B vs 2,370 B state. The predeclared EDRN non-inferiority gate failed. Confidence-conditioned BRN beat BRN-global by 19.10 ± 4.70 pp on the same QA task. These findings motivate adding calibrated confidence to EDRN but do not show unrestricted language generation. Report: `experiments/milestone_08/M09-EDRN-BYTE-LM-V03-INDEPENDENT-DOMAIN_20261208_131046.md`.

## EDRN V0.4 with stability-confidence decoder routing (M09 V04)

The packed neuron is unchanged; its pending-revision state supplies a two-level uncertainty hint to a causal byte decoder: confidence 1.0 when the stable value has no live candidate, 0.5 while a live conflicting candidate is pending, and no hint if there is no value. A learned gate maps this feature to a retrieved-byte logit bias. Across discovery and fresh-seed runs (five paired seeds each), the route beat EDRN-global in exact selection on 10/10 seeds. Mean exact selection was 29.6% in discovery and 24.8% in fresh seeds. Against BRN-confidence it scored 29.6% vs 22.3% in discovery, but only 24.8% vs 24.3% in fresh seeds; over all ten paired seeds the mean paired difference was +3.91 ± 4.81 pp (8/10 wins). It preserved the 1,426 B EDRN memory state and improved descriptive Shakespeare byte perplexity in both runs. This is a promising memory-routing result in one synthetic, closed-vocabulary QA setup, not broad evidence of language-model superiority. Full equations, per-seed results, and caveats: `RESEARCH_LOG.md` entry and reports `M09-EDRN-BYTE-LM-V04-STABILITY-CONFIDENCE_20261208_133648.md` / `M09-EDRN-BYTE-LM-V04R1-FRESH-SEEDS_20261208_140659.md`.

### Cross-domain transfer (M09 V05R1)

## EDRN V0.4 stability-confidence routed byte generation (M10)

At decode time, a state-derived stability hint (1.0 when no conflicting revision is pending; 0.5 while one is pending; no hint when retrieval is unavailable) modulates a learned copy gate for position-wise bytes from the retrieved value. Across five paired seeds on held-out synthetic fact QA, autoregressive exact generation was 25.83% ± 1.76%, vs 18.82% ± 3.00% BRN-confidence and 0.42% ± 0.59% EDRN-global; paired advantages were +7.01 ± 1.87 pp vs BRN-confidence and +25.42 ± 2.27 pp vs EDRN-global, positive on 5/5 seeds. This is a memory-assisted short-answer result: retrieved bytes are supplied as hints, so it does not establish open-ended language generation. EDRN state was 1,426 B vs BRN 2,370 B, while route throughput was lower (1,613 vs 1,777 queries/s). Full report/raw/plot: `experiments/milestone_08/M10-EDRN-FREE-BYTE-GENERATION-V01_20261208_153718.md`, `results/raw/M10-EDRN-FREE-BYTE-GENERATION-V01_20261208_153718.json`, and `results/plots/M10-EDRN-FREE-BYTE-GENERATION-V01_20261208_153718.svg`.

With training-only parser paraphrases covering varied role markers and field order, the same decoder route transferred to new contexts, subjects, relation labels, values, and held-out docket/record questions. Across five seeds, parser field accuracy averaged 99.69%. Exact candidate selection was 35.7% ± 3.8% for EDRN stability-confidence, 34.3% ± 4.1% BRN-confidence, and 4.5% ± 2.3% EDRN-global. EDRN confidence beat its global control on 5/5 seeds and BRN confidence on 4/5 (+1.48 ± 3.23 pp). State remained 1,426 B. This is a fresh-domain controlled QA transfer result; it is not unconstrained language-generation evidence. Complete design: `architectures/experimental/edrn_stability_confidence_decoder_v01.md`; benchmark: `experiments/milestone_08/M09-EDRN-BYTE-LM-V05R1-PARSER-AUGMENT_20261208_145755.md`.

### Independent replication (M10 V01R1)

On five fresh seeds, a second generated fact lexicon and ledger templates, EDRN stability-confidence achieved 24.14% ± 2.80% exact autoregressive answers vs 15.95% ± 1.57% BRN-confidence; paired gain +8.19 ± 3.73 pp, positive 5/5. It also beat EDRN-global 5/5 (+24.05 ± 2.96 pp). The parser passed at 99.65% mean field accuracy. This reproduces memory-assisted fact answering across two synthetic domains, with position-wise retrieved-byte hints. It still does not test compositional generation from relational state alone. Throughput was 1,493 queries/s vs 1,539 for BRN-confidence; some outputs repeated until the cap. Full report/raw/plot: experiments/milestone_08/M10-EDRN-FREE-BYTE-GENERATION-V01R1-DOMAIN-D_20261208_160535.md and matching files in results/raw and results/plots.

## Relational value-conditioned byte-GRU (M11)

Rather than passing the retrieved answer spelling as byte hints, M11 maps the retrieved categorical value ID to a learned embedding and conditions a causal byte-GRU. V01 added the vector only to the initial hidden state and achieved 0% exact answers over five seeds. V02 concatenated it to every recurrent input and reached 16.71% with BRN-global, 14.79% BRN-confidence, 12.57% last-write, 9.33% EDRN stability-confidence, 8.22% EDRN-global, and 0% direct. Thus persistent relation context enabled no-hint short-answer generation, but EDRN trailed BRN and missed its own 5 pp confidence-over-global gate. Synthetic Domain D only; not a language model. Reports M11 V01/V02 hold full methods and per-seed artifacts.

### M11 V03 oracle-retrieval diagnostic

Using the M11 V02 persistent-context decoder, an oracle categorical value ID yielded 83.26% ± 4.15% exact answers, while actual EDRN stability-confidence yielded 7.27% ± 1.28% with only 55.63% ± 2.13% retrieval accuracy. BRN-global achieved 15.58% ± 2.79%. Oracle is an upper-bound diagnostic, not a deployable system: it uses the target value ID but never its bytes. It shows memory retrieval is the dominant bottleneck; decoder composition still has residual errors. M11 V03 report contains full details.


## EDRN support-threshold sweep (M12)

On five fresh Domain D seeds with a shared held-out parser, BRN-global achieved 64.88% ± 2.21% exact retrieval; last-write and EDRN threshold 1 both scored 60.93% ± 0.73%; threshold 2 scored 55.25% ± 2.25%; threshold 3 scored 40.16% ± 1.93%. Threshold 1 exactly matched last-write on every seed because it commits each changed observation immediately. Higher fixed thresholds incur revision lag and did not improve final accuracy on this mixed noise/revision stream. EDRN uses 1,426 B vs BRN 2,370 B and was faster in this CPU memory-pass microbenchmark, but it did not beat BRN on accuracy. This is a retrieval-only synthetic diagnostic. See M12 versioned report and raw results.


## M13 — BRN-supervised relational byte generation

A decoder-training intervention kept BRN as the primary memory and evaluated every BRN variant using actual retrieved value IDs; no answer-byte hints or oracle test IDs were used. Five paired seeds gave 53.47% ± 5.13% exact answers for clean-value warmstart, 39.05% ± 6.59% for a 50/50 clean/retrieved mix, and 19.21% ± 4.44% for standard BRN training. Clean warmstart beat standard BRN on all five seeds (+34.26 ± 7.07 pp). Tiny Shakespeare PPL was 11.24 vs 11.47; training took 35.7 vs 33.0 seconds/seed. This indicates a strong value-to-byte supervision signal, but remains synthetic short-answer generation and needs fresh-seed/domain replication. Full method: `experiments/milestone_08/M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01_20261208_210708.md`; design `architectures/experimental/brn_supervised_relational_byte_generation_v01.md`.


### M13 V01R1 fresh-seed replication

The clean-value BRN warmstart repeated on five fresh seeds: 52.36% ± 5.85% exact generation vs 19.14% ± 1.58% standard BRN, paired gain +33.22 ± 4.97 pp (5/5); mixed training scored 36.23%. BRN retrieval was 63.59%. Decoder training cost rose to 42.6 vs 35.3 s/seed. This supports a repeatable synthetic supervised signal, but the vocabulary and templates are unchanged and the value encoder is a fixed ID lookup. Next, test compositional value representations and lexical/template transfer. Full report: `experiments/milestone_08/M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01R1-FRESH-SEEDS_20261208_214000.md`.


## Recent M13 decoder variants

- `architectures/experimental/brn_explicit_reliability_channel_v01.md`: separate reliability feature projection; screened and rejected for factual generation due lower answer exactness.
- `architectures/experimental/brn_late_memory_injection_v01.md`: memory supplied only at answer boundary; mixed small result, primary gate failed.


## Natural-text retrieval LM

The order-4 causal byte retrieval model and its current evidence are documented in `architectures/experimental/causal_ngram_retrieval_lm_v01.md`. It lowers held-out NLL on two small prose corpora, but external retrieval costs make it slower than a plain GRU; no neuron-level efficiency result has been established.

## Jointly learned associative byte LM v0.1

A byte-GRU jointly learns query/key projections and a next-byte key/value retrieval path. The causal local memory masks future values; a second route retrieves from a training-only global bank. Two five-seed Tiny Shakespeare blocks and a five-seed Frankenstein block beat matched GRU NLL; the external bank's increment was small on Frankenstein. At 2,000 updates, the Shakespeare three-seed screen reached 2.15257 ± 0.02679 nats/byte, lower than matched GRU21 by 0.12780 ± 0.06680 and joint-no-memory by 0.06707 ± 0.01177 (3/3). The Frankenstein three-seed transfer screen reached 2.14435 ± 0.01046, lower than matched GRU21 by 0.08002 ± 0.01363 and joint-no-memory by only 0.01359 ± 0.01442 (3/3). The four-gram controls remained substantially stronger (1.81855 ± 0.00571 on Shakespeare; 1.48763 ± 0.00185 on Frankenstein). Samples remained ungrammatical; training and inference cost more than matched GRU. This is a narrow held-out-loss result, not a language-generation breakthrough, efficiency win, or symbolic BRN/EDRN. Formulation and limits: `architectures/experimental/learned_associative_byte_lm_v01.md`; current reports are indexed in `RESEARCH_LOG.md`.
