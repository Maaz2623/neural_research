# Roadmap to a language-generation model

Updated 2026-12-14 from the full `CURRENT_STATUS.md` and `RESEARCH_LOG.md` audit. This roadmap is subordinate to [`CURRENT_STATUS.md`](../CURRENT_STATUS.md), which records the full evidence and experiment history.

## Current position

**Roadmap: 42.0% complete; 58.0% remains.** This is an evidence-gate estimate, not a probability of success. Research is not a dead end: several controlled memory-conditioned generation results replicate across seeds. But none establish a fluent, corpus-trained language model or an efficient replacement for a conventional LM.

### Demonstrated achievements

- SGTM achieved 29.7% ± 5.8% exact free-generation accuracy against 16.8% EDRN and 6.5% direct over two independent five-seed blocks; it beat EDRN on 10/10 paired seeds. Query wording transferred in the tested held-out forms. This is controlled synthetic QA with categorical values and structured parsing.
- BRN clean-supervised byte answer generation achieved 52.36% ± 5.85% against 19.14% ± 1.58% standard BRN on five fresh paired seeds. This is fixed-vocabulary synthetic QA.
- EDRN stability-confidence achieved 24.14% ± 2.80% exact no-candidate-list answers on a fresh synthetic domain, against 0.09% EDRN-global and 15.95% BRN-confidence.
- Literal payload memory and span-copy diagnostics show exact unseen strings can be emitted when extraction and retrieval succeed. Learned span extraction and retrieval remain variable and template-sensitive.
- Jointly trained latent associative memory lowered held-out byte NLL against parameter-matched GRUs on Tiny Shakespeare and Frankenstein, but four-gram controls remained substantially better, compute/state costs were higher, and generations were incoherent. This branch is not BRN/EDRN.
- Causal byte retrieval with variable-order backoff lowered NLL on three small prose corpora, but is an established external n-gram sidecar with significant throughput and memory costs, not a new neuron result.

### The actual open gate

Train a small byte-level generator on real prose, derive memory only from the training documents, then test whether that memory improves held-out document-grounded continuation and factual consistency. Evaluate ordinary next-byte loss, memory-dependent answer copying, and free-running text as separate outcomes. Include matched no-memory GRU and retrieval controls, fresh seeds, memory/runtime costs, and a second corpus.

M10 V02/V03 are useful controlled bridge diagnostics, not this gate: confidence BRN lowered continuation NLL by 0.0641 ± 0.0062 nats/byte on 3/3 seeds, but neural exact value-prefix and full-continuation scores were 0%; evaluation-only hard copy reached 44.91% ± 1.12%, matching BRN retrieval, while suffix generation still failed. The task used generated facts and narrative prompts rather than facts extracted from real documents.

The first source-text bridge, M10 document-speaker-memory V01R1, used explicit Tiny Shakespeare speaker labels and training-only last-utterance payloads. Across five seeds, no-memory and learned soft-hint routes both scored 0/26 exact held-out-query answers; the hint lowered teacher-forced answer NLL by 0.58235 ± 0.00552 but slightly worsened ordinary held-out byte NLL by 0.00291 ± 0.00116. Literal copying was exact on 26/26 by construction. This confirms the soft hint/readout gap on variable strings from real source text; the 13-speaker evaluation slice is small, labels are supplied, and no architecture or language-quality gate passes. The corpus readiness report's original V01 counts were invalid; use corrected V01R1 counts (552 known-speaker / 365 cold-start tagged rows in the 90/10 tail).

## Latest M10 pointer follow-ups (2026-12-14)

The learned source pointer in V02 achieved 100% exact output (26/26) on five seeds with explicit speaker IDs and training-only utterance payloads, versus 0% without memory. Ordinary held-out byte NLL worsened by 0.0757 ± 0.0260 nats/byte. V03 gate-only training worsened it by 0.2006 ± 0.0069. V04 auxiliary vocabulary weight 1 reduced the regression to 0.0158 ± 0.0107; V05 weight 2 worsened it to 0.0292 ± 0.0081 (all five paired seeds in both cases). Both auxiliary variants preserved exact copy. This supports a narrow copy interface and rejects gate-only and simple scalar-loss repair hypotheses. It does not demonstrate open-ended language generation or better ordinary language modeling. No established LM baseline was beaten.

Partial roadmap credit is 0.5 point for source-string generation from real text (42.0% total); the natural-text quality gate stays open. Next, stop scalar tuning and test candidate retrieval, wrong-memory/shuffled controls, and abstention on a held-out document or second corpus.

## Retrieval selector results (2026-12-14)

M10 V06R1 tested mean-pooled query-to-utterance selection over 13 stored candidates. It retrieved 0/13 held-out queries on all three seeds; exact generation was 0%, and held-out text NLL regressed +0.0118 ± 0.0111 nats/byte. V07 added explicit speaker keys paired with stored utterances, but also retrieved 0/13 on every seed, with NLL regression +0.0238 ± 0.0084. These reject the current mean-pooled addressing implementations at this training budget. The initial V06 output was invalidated by a byte-position broadcast bug and is preserved as superseded. No roadmap credit is added.

Next test token-level query/key encoders with cross-attention and direct candidate-ranking supervision. Validate held-out retrieval above chance with exact-key and shuffled-key controls before adding the copy decoder.

## Milestones

| Milestone | Status | Evidence / exit gate |
|---|---|---|
| Reproducible infrastructure and small byte-LM baselines | **Complete** | RNN/GRU/LSTM/Transformer baselines, configs, logs, and reproducible runners exist. |
| Controlled text parsing and relational memory | **Complete for synthetic domains** | Learned parser and online memories tested on generated statements and held-out templates; open-document extraction is unproven. |
| Controlled memory-conditioned generation | **Complete for finite-vocabulary synthetic QA** | SGTM/BRN/EDRN seed replications documented above; no broad language claim. |
| Compositional spelling and payload transfer | **Explored; learned generalization unresolved** | Held-out spelling neural decoding failed; literal copy can reach retrieval ceiling; learned parser-to-payload retrieval remains variable. Do not rerun old closed-vocabulary screens. |
| Memory integrated with natural-text LM | **Open — bridge diagnosed, no generation win** | Source-grounded speaker-memory V01R1 lowers teacher-forced answer NLL but remains 0% exact free generation; ordinary held-out byte NLL is slightly worse. An explicitly trained pointer/copy route now gives exact source copying on a narrow real-text task but harms ordinary text NLL; the next gate is multi-candidate retrieval with wrong-memory controls and held-out document transfer. |
| Useful free-running language generation | **Open** | Human-readable held-out generations must improve without hiding behind forced copying or teacher-forced loss. |
| Multi-document continual learning | **Open** | Measure retention, revisions, contradictions, forgetting, and update cost in the same language model. |
| Efficiency and scale | **Pending capability evidence** | Match parameters and compute; independently reproduce quality and cost on fresh text/seeds. |

## Next experiment plan

1. Select one existing small Gutenberg corpus with natural recurring entities and a chronological train/calibration/test split; preserve text order and ensure the memory index sees training bytes only.
2. Define a narrow, auditable document-fact extraction task from repeated mentions. Record parser coverage and precision separately; add an oracle-span diagnostic only as an upper bound.
3. Train the same byte-GRU baseline for every route. Compare no memory, BRN/EDRN relational memory, and a variable-order retrieval control. Do not count ordinary n-gram retrieval gains as a neuron improvement.
4. Evaluate full held-out tails for byte NLL/PPL; separately score fact-query exactness, copied-value accuracy conditional on correct retrieval, and free-running samples. Measure train/inference time, peak RSS, parameter count, and index/state bytes.
5. Use paired seeds and a predeclared gate. The current source-grounded result localizes failure after retrieval: the target payload is present but soft logit hints fail at free-running decoding. The trained pointer gate can copy when supplied the payload, but V06R1/V07 selectors retrieved 0/13 held-out candidates. Next train token-level query/key retrieval with cross-attention and direct ranking supervision, then test copy only if retrieval generalizes.
6. Replicate a positive result with fresh seeds and a second corpus before awarding further roadmap credit.

## Guardrails

- Keep raw prior experiments and reports; mark protocol failures rather than deleting them.
- Never conflate synthetic exact-answer accuracy, byte NLL, prose quality, or efficiency into one score.
- Do not claim an architecture breakthrough from a teacher-forced loss gain if generations remain incoherent.
- Keep the roadmap at 42.0% until a stronger real-text language-quality or generalization gate passes.

Full checkpoint and immediate resume details: [`CONTINUATION_CHECKPOINT.md`](CONTINUATION_CHECKPOINT.md). Full result inventory: [`CURRENT_STATUS.md`](../CURRENT_STATUS.md) and [`RESEARCH_LOG.md`](../RESEARCH_LOG.md).
