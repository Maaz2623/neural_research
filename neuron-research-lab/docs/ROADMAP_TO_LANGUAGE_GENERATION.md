# Roadmap to a language-generation model

Updated 2026-12-15 from the full `CURRENT_STATUS.md` and `RESEARCH_LOG.md` audit. This roadmap is subordinate to [`CURRENT_STATUS.md`](../CURRENT_STATUS.md), which records the full evidence and experiment history.

## Current position

**Roadmap: 42.0% complete; 58.0% remains.** This is an evidence-gate estimate, not a probability of success. Research is not a dead end: several controlled memory-conditioned generation results replicate across seeds. But none establish a fluent, corpus-trained language model or an efficient replacement for a conventional LM.

### Demonstrated achievements

- SGTM achieved 29.7% ± 5.8% exact free-generation accuracy against 16.8% EDRN and 6.5% direct over two independent five-seed blocks; it beat EDRN on 10/10 paired seeds. Query wording transferred in the tested held-out forms. This is controlled synthetic QA with categorical values and structured parsing.
- BRN clean-supervised byte answer generation achieved 52.36% ± 5.85% against 19.14% ± 1.58% standard BRN on five fresh paired seeds. This is fixed-vocabulary synthetic QA.
- EDRN stability-confidence achieved 24.14% ± 2.80% exact no-candidate-list answers on a fresh synthetic domain, against 0.09% EDRN-global and 15.95% BRN-confidence.
- Literal payload memory and span-copy diagnostics show exact unseen strings can be emitted when extraction and retrieval succeed. Learned span extraction and retrieval remain variable and template-sensitive.
- Jointly trained latent associative memory lowered held-out byte NLL against parameter-matched GRUs on Tiny Shakespeare and Frankenstein, but four-gram controls remained substantially better, compute/state costs were higher, and generations were incoherent. This branch is not BRN/EDRN.
- Causal byte retrieval with variable-order backoff lowered NLL on three small prose corpora, but is an established external n-gram sidecar with significant throughput and memory costs, not a new neuron result.

## New component milestone: learned address plus source copy (M10 V10/V11)

A character-CNN closed-set speaker classifier reached 90.4% ± 8.9% held-out query-template accuracy across three seeds over 274 keys. Integrated with a byte-GRU copy mixture, V11 and fresh V11R1 together produced 38/156 exact stored-utterance answers (24.4%) and improved held-out byte NLL by 0.0215 ± 0.0082 nats/byte vs the paired no-memory route on all six seeds. The pointer route cost about 1.9× training time and was evaluated on only 13 known speakers / 26 repeated prompts; outputs copy stored lines, so this is not open-ended generation. No established LM baseline was beaten. The result earns no additional roadmap credit: V12 shows the active-parameter-matched GRU is better for language loss and training time. Retain only the earlier 0.5 point for source-copy capability (42.0% total).

V12/V13 completed active-parameter and approximate wall-clock GRU comparisons. Next test higher pointer training budgets only if the exact-answer utility justifies the prose-quality and compute cost, then validate a second document source. Keep NLL, copying, free-running prose, and efficiency separate.


V12 controlled the V11 interpretation with a fully active 104-unit byte-GRU (119,129 parameters) on the same six seeds and update schedule. Its held-out NLL was 2.22322 ± 0.00846 vs 2.38179 ± 0.00676 for CNN-pointer, better on 6/6 seeds; training was 27.14 vs 43.96 seconds. The pointer still copied 38/156 answers vs GRU 0/156. Therefore the pointer offers a narrow factual copy capability, not improved general language modeling. Retract the extra partial roadmap point previously attributed to V11's weak no-memory ablation; remain at 42.0%. Next test a time-matched larger GRU and second-corpus memory retrieval.


V13 used approximately equal wall-clock time: the 104-unit GRU trained 300 iterations (42.97 sec) while pointer trained 180 (40.10 sec). GRU NLL was 2.09614 ± 0.00446 vs pointer 2.37917 ± 0.00967, better 3/3 seeds; exact answers were 0/78 vs 24/78. At matched time, standard GRU predicts prose better, while memory copy answers some exact queries. This is a Pareto tradeoff, not an LM breakthrough. Next test longer pointer address training and second-corpus transfer; roadmap stays 42.0%.


## M10 V14: full-budget recall vs language quality

Five fresh paired seeds, 600 QA+text iterations per route, 274 memory keys, 13 known test speakers × ten held-out phrasings, and full-tail byte NLL. The CNN-pointer copied **607/650 answers (93.4% ± 5.1%)**; the active 104-unit GRU generated **0/650** exactly. But pointer full-tail NLL was **2.0465 ± 0.0099** vs GRU **1.9583 ± 0.0011**, worse on all five seeds, with ~1.48× training time. This is stronger known-key copying, not improved language quality. No additional roadmap credit; remain at 42.0%. Next test leave-identity-out dynamic retrieval with full seed/evaluation coverage.

## M10 V15: leave-identity-out retrieval

The dynamic token-level candidate matcher trained on 219 identities and retained all 274 training-text key/value entries, including 55 identities excluded from QA training. Across five seeds it retrieved **18.00% ± 12.60%** of unseen identities (uniform chance 0.365%), with shuffled-key control **1.49% ± 0.90%**. Seen identities with new prompts scored **41.68% ± 19.73%**, and ranged 15.8–65.8% by seed. A closed-set CNN scored 93.92% ± 1.46% on seen keys and 0% on unseen keys by construction. Thus the candidate model contains a weak key-transfer signal but does not reliably generalize to novel prompt forms; one seed was near chance on held-out identities. Lexical exact-key matching scored 98.18% with 100 ambiguous queries, an oracle ceiling rather than learned performance. This experiment did not include answer copying or language-model evaluation. No established baseline or language metric was beaten, so roadmap remains 42.0%. See [full report](../experiments/milestone_08/M10-LEAVE-IDENTITY-OUT-RETRIEVAL-V15_20261215_014446.md) and [raw records](../results/raw/M10-LEAVE-IDENTITY-OUT-RETRIEVAL-V15_20261215_014446.json).

**Next:** test content-based entity addressing without an explicit speaker name, using another utterance as query evidence. Preserve identity holdout and shuffled-memory controls; measure retrieval and exact copy separately.

## M10 V16: shared character dual encoder for unseen keys

On the same five seeds and leave-identity-out split as V15, a shared character-level BiGRU dual encoder reached **58.44% ± 7.72%** unseen-identity retrieval, compared with **18.00% ± 12.60%** for cross-attention; paired gain **+40.44 ± 12.99 pp (5/5)**. Training time fell from 192.10 ± 4.59 to 59.83 ± 3.45 sec (~3.2× faster). Shuffled-key control was 2.29%; deterministic exact lexical matching scored 98.18%. Per-template unseen accuracy ranged from 25.5% to 82.2%. The model is a strong improvement over V15, but still trails simple lexical matching and each prompt contains the exact speaker name. No answer copying, language loss, or free-form generation was tested; roadmap stays 42.0%. [Report](../experiments/milestone_08/M10-LEAVE-IDENTITY-OUT-DUAL-ENCODER-V16_20261215_090900.md), [raw](../results/raw/M10-LEAVE-IDENTITY-OUT-DUAL-ENCODER-V16_20261215_090900.json).

**Next:** evaluate content-based addressing with the speaker name removed: provide a different utterance by that speaker as evidence, then retrieve the latest stored utterance. Hold identities out from QA training and report retrieval and exact copy separately.

## M10 V17: name-free quote-address lexical baseline

The query now contains a different earlier utterance by the target speaker and omits the name; the exact query utterance is removed from every candidate profile. Across all 5,841 eligible utterances from 228 speakers, character 3–5-gram TF-IDF scored **6.61% overall / 6.67% on 55 identity-held-out speakers**, and word 1–2-gram TF-IDF scored **5.41% / 5.22%** (chance 0.365%). Five shuffled-profile controls averaged 0.41% and 0.39%. This gives a weak lexical content-addressing signal, not a learned architecture or language-generation result. No roadmap credit. [Report](../experiments/milestone_08/M10-NAME-FREE-QUOTE-ADDRESS-LEXICAL-V17_20261215_092745.md), [raw data](../results/raw/M10-NAME-FREE-QUOTE-ADDRESS-LEXICAL-V17_20261215_092745.json).

**Next:** train a low-rank query-to-profile metric on this exact task; compare against TF-IDF and shuffled-profile controls across fresh seeds before attempting answer generation.

## M10 V18: low-rank metric negative result

The V17 name-free quote task was expanded to ten held-out prompt forms (58,410 prompt rows over 5,841 quotes), with five fresh seeds and 219/55 identity holdout. A 16,385-parameter low-rank metric reached **0.141% ± 0.085%** on held-out identities, below 0.365% chance in every seed. Seen-ID accuracy was 6.30% ± 0.30%. Frozen full-prompt LSA scored 2.04%; V17 character TF-IDF quote-only scored 6.67%. The metric failed to transfer, so reject this configuration and do not attach a decoder. This is a retrieval result, not language-model progress; roadmap remains 42.0%. [Report](../experiments/milestone_08/M10-NAME-FREE-QUOTE-ADDRESS-LOWRANK-V18_20261215_094147.md), [raw](../results/raw/M10-NAME-FREE-QUOTE-ADDRESS-LOWRANK-V18_20261215_094147.json).

**Next:** preserve individual utterance memories instead of averaging whole speaker profiles; exclude the exact query quote, score query-to-event matches, and aggregate matches by speaker with shuffled-memory controls.

## The actual open gate

Train a small byte-level generator on real prose, derive memory only from the training documents, then test whether that memory improves held-out document-grounded continuation and factual consistency. Evaluate ordinary next-byte loss, memory-dependent answer copying, and free-running text as separate outcomes. Include matched no-memory GRU and retrieval controls, fresh seeds, memory/runtime costs, and a second corpus.

M10 V02/V03 are useful controlled bridge diagnostics, not this gate: confidence BRN lowered continuation NLL by 0.0641 ± 0.0062 nats/byte on 3/3 seeds, but neural exact value-prefix and full-continuation scores were 0%; evaluation-only hard copy reached 44.91% ± 1.12%, matching BRN retrieval, while suffix generation still failed. The task used generated facts and narrative prompts rather than facts extracted from real documents.

The first source-text bridge, M10 document-speaker-memory V01R1, used explicit Tiny Shakespeare speaker labels and training-only last-utterance payloads. Across five seeds, no-memory and learned soft-hint routes both scored 0/26 exact held-out-query answers; the hint lowered teacher-forced answer NLL by 0.58235 ± 0.00552 but slightly worsened ordinary held-out byte NLL by 0.00291 ± 0.00116. Literal copying was exact on 26/26 by construction. This confirms the soft hint/readout gap on variable strings from real source text; the 13-speaker evaluation slice is small, labels are supplied, and no architecture or language-quality gate passes. The corpus readiness report's original V01 counts were invalid; use corrected V01R1 counts (552 known-speaker / 365 cold-start tagged rows in the 90/10 tail).

## Latest M10 pointer follow-ups (2026-12-14)

The learned source pointer in V02 achieved 100% exact output (26/26) on five seeds with explicit speaker IDs and training-only utterance payloads, versus 0% without memory. Ordinary held-out byte NLL worsened by 0.0757 ± 0.0260 nats/byte. V03 gate-only training worsened it by 0.2006 ± 0.0069. V04 auxiliary vocabulary weight 1 reduced the regression to 0.0158 ± 0.0107; V05 weight 2 worsened it to 0.0292 ± 0.0081 (all five paired seeds in both cases). Both auxiliary variants preserved exact copy. This supports a narrow copy interface and rejects gate-only and simple scalar-loss repair hypotheses. It does not demonstrate open-ended language generation or better ordinary language modeling. No established LM baseline was beaten.

Retain 0.5 point for exact source-string copying only (42.0% total); V12 withdrew the NLL point after the active-parameter-matched GRU comparison. V13 completed the equal-time screen. Next test higher pointer training budgets and second-corpus transfer if exact memory recall justifies the prose-quality cost.

## Retrieval selector results (2026-12-14)

M10 V06R1 tested mean-pooled query-to-utterance selection over 274 stored candidates. It retrieved 0/26 held-out prompts on all three seeds; exact generation was 0%, and held-out text NLL regressed +0.0118 ± 0.0111 nats/byte. V07 added explicit speaker keys paired with stored utterances, but also retrieved 0/26 prompts on every seed, with NLL regression +0.0238 ± 0.0084. These reject the current mean-pooled addressing implementations at this training budget. The initial V06 output was invalidated by a byte-position broadcast bug and is preserved as superseded. No roadmap credit is added.

V08 cross-attention and V08R1 replication are now complete; the high seed scores did not replicate. V10/V11 provide a faster closed-set key classifier and a six-seed copy/NLL result, summarized above. Do not repeat these screens.


V08 tested token-level cross-attention over the actual 274 training-memory keys (the earlier 13-key report assumption was incorrect and corrected). Held-out retrieval was 11.5%, 76.9%, and 61.5% across three seeds on 26 repeated query rows; all exceed 1/274 chance, but variance is high. Fresh-seed V08R1 scored only 7.7%, 15.4%, and 3.8% (mean 9.0% ± 5.9%), far below V08’s 50.0% ± 34.2%; shuffled-key control was 3.8% ± 3.8%. This did not replicate the high retrieval scores. Do not integrate copy yet; diagnose seed sensitivity and improve the retrieval evaluation. This is not an LM quality gain.

## Milestones

| Milestone | Status | Evidence / exit gate |
|---|---|---|
| Reproducible infrastructure and small byte-LM baselines | **Complete** | RNN/GRU/LSTM/Transformer baselines, configs, logs, and reproducible runners exist. |
| Controlled text parsing and relational memory | **Complete for synthetic domains** | Learned parser and online memories tested on generated statements and held-out templates; open-document extraction is unproven. |
| Controlled memory-conditioned generation | **Complete for finite-vocabulary synthetic QA** | SGTM/BRN/EDRN seed replications documented above; no broad language claim. |
| Compositional spelling and payload transfer | **Explored; learned generalization unresolved** | Held-out spelling neural decoding failed; literal copy can reach retrieval ceiling; learned parser-to-payload retrieval remains variable. Do not rerun old closed-vocabulary screens. |
| Memory integrated with natural-text LM | **Open — bridge diagnosed, no generation win** | Source-grounded speaker-memory V01R1 lowers teacher-forced answer NLL but remains 0% exact free generation; ordinary held-out byte NLL is slightly worse. CNN-selected copying now improves held-out byte NLL by 0.0215 ± 0.0082 across six paired seeds on one corpus, but exact query copying is only 24.4%, uses explicit keys and costs ~1.9× training time. It is not open-ended text generation. Next compare active-parameter-matched GRUs and a second corpus. |
| Useful free-running language generation | **Open** | Human-readable held-out generations must improve without hiding behind forced copying or teacher-forced loss. |
| Multi-document continual learning | **Open** | Measure retention, revisions, contradictions, forgetting, and update cost in the same language model. |
| Efficiency and scale | **Pending capability evidence** | Match parameters and compute; independently reproduce quality and cost on fresh text/seeds. |

## Next experiment plan

1. Select one existing small Gutenberg corpus with natural recurring entities and a chronological train/calibration/test split; preserve text order and ensure the memory index sees training bytes only.
2. Define a narrow, auditable document-fact extraction task from repeated mentions. Record parser coverage and precision separately; add an oracle-span diagnostic only as an upper bound.
3. Train the same byte-GRU baseline for every route. Compare no memory, BRN/EDRN relational memory, and a variable-order retrieval control. Do not count ordinary n-gram retrieval gains as a neuron improvement.
4. Evaluate full held-out tails for byte NLL/PPL; separately score fact-query exactness, copied-value accuracy conditional on correct retrieval, and free-running samples. Measure train/inference time, peak RSS, parameter count, and index/state bytes.
5. Use paired seeds and a predeclared gate. The current source-grounded result localizes failure after retrieval: the target payload is present but soft logit hints fail at free-running decoding. The trained pointer gate can copy when supplied the payload, but V06R1/V07 selectors retrieved 0/26 prompts over 274 candidates. V08 cross-attention produced a high-variance signal that weakened on fresh seeds. V10/V11 improved address and copy quality, but requires active-parameter-matched and second-corpus validation.
6. Replicate a positive result with fresh seeds and a second corpus before awarding further roadmap credit.

## Guardrails

- Keep raw prior experiments and reports; mark protocol failures rather than deleting them.
- Never conflate synthetic exact-answer accuracy, byte NLL, prose quality, or efficiency into one score.
- Do not claim an architecture breakthrough from a teacher-forced loss gain if generations remain incoherent.
- Keep the roadmap at 42.0% until a stronger real-text language-quality or generalization gate passes. V14 improves copy accuracy but does not pass the language-quality gate.

Full checkpoint and immediate resume details: [`CONTINUATION_CHECKPOINT.md`](CONTINUATION_CHECKPOINT.md). Full result inventory: [`CURRENT_STATUS.md`](../CURRENT_STATUS.md) and [`RESEARCH_LOG.md`](../RESEARCH_LOG.md).
