# Current status

## Active resume point — 2026-12-11

**Packed index optimization replicated on two corpora:** after feature-parity checks, fresh five-seed comparisons showed identical NLLs for tuple and packed lookup on Frankenstein and Alice. Packed index cut fixed-retrieval training by 3.92× and validation raised throughput by 3.28× on Frankenstein; on Alice the corresponding gains were 3.47× and 2.93×. Estimated payload fell 16–18%; measured index RSS fell about 12–13% (allocator effects apply). This is a CPU implementation optimization for external retrieval, not a new neuron representation.

**Variable-order fallback improves NLL across three prose corpora:** packed order-4 retrieval fell back to 1–3 byte contexts only when exact evidence was unavailable. Against packed exact order-4 retrieval at fixed λ=.93, it reduced NLL on every seed/corpus: Frankenstein −0.03121 ± 0.00061 (5/5; fallback on 2.05% of bytes), Alice −0.06899 ± 0.00128 (5/5; 5.85%), and Tiny Shakespeare −0.03201 ± 0.00059 (5/5; 4.20%). Retrieval coverage rose to 100%. Throughput was mixed: faster on Frankenstein and Alice in these runs, slower on Shakespeare; the extra shorter-context tables increased measured index RSS (13.28 MB Frankenstein, 8.82 MB Alice, 24.07 MB Shakespeare). These are strong NLL results for a small GRU+external-memory setup, not an efficiency breakthrough over plain GRU or language-model superiority. Reports: `experiments/milestone_08/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-PACKED-BACKOFF-V01_20261211_114932.md`, `...ALICE-PACKED-BACKOFF-V01_20261211_115331.md`, and `...SHAKESPEARE-PACKED-BACKOFF-V01_20261211_115659.md`.

**Order-3-only fallback ablated on Frankenstein and Alice:** on five fresh paired seeds per corpus, order-3-only retained 84.1% of full 4→3→2→1 fallback's NLL gain on Frankenstein, but only 78.9% on Alice. Relative to full fallback, its NLL penalty was +0.00497 ± 0.00033 on Frankenstein and +0.01462 ± 0.00069 on Alice, consistently worse 5/5 each. Coverage fell to 99.71% and 98.56%, respectively. It reduced estimated index payload by only 6.5% (Frankenstein) and 8.8% (Alice), measured RSS by 0.41 and 0.37 MB, with modest build-time savings. The NLL tradeoff is too large for the small memory reduction on Alice; keep full backoff as the quality candidate and do not replace it with order-3-only globally. Reports: `experiments/milestone_08/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-BACKOFF-ORDER3-ABLATION-V01.md` and `...ALICE-BACKOFF-ORDER3-ABLATION-V01.md`.

**Flat full-backoff index work, V01/V02:** Flat V01 is feature/NLL equivalent on Frankenstein and Alice (five matched seeds each). A runner accounting bug initially overstated its estimated payload; corrected estimates are 3.62 vs 5.43 MB (-33%) on Frankenstein and 2.58 vs 3.59 MB (-28%) on Alice. However, V01 peak RSS rose (20.12 vs 13.32 MB; 13.13 vs 9.15 MB). V02 builds one order at a time and packs metadata: exploratory isolated subprocesses measured estimated payload 4.03/2.88 MB and peak RSS delta 14.24/9.13 MB (Frankenstein/Alice), close to the Counter reference. V02 feature parity is exact on sampled Frankenstein positions, not yet trained. **Next:** repeat fresh-process memory/build measurements and compare isolated lookup throughput with alternating order on both corpora; then run paired Alice V02 training only if those measurements hold. Report: `experiments/milestone_08/NATURAL-TEXT-RETRIEVAL-LM-FLAT-BACKOFF-REPRESENTATION-COMPARE-V01.md`.

## Active resume point — 2026-12-10

**Causal byte retrieval transferred NLL gains across three small prose corpora, but not efficiency:** on 15,200 of 15,448 Alice heldout bytes/seed (98.4%; the evaluator skips boundary bytes), reused checkpoints yielded NLL 3.2567 ± 0.0194 plain GRU, 1.6439 ± 0.0019 fixed λ=.93, and 1.6256 ± 0.0056 learned gate. On a third corpus (Frankenstein; five fresh seeds, 42,370 of 42,890 validation bytes/seed (98.8%; same boundary skip)), plain GRU was 3.1535 ± 0.0255, fixed .93 1.5358 ± 0.0008, learned gate 1.5390 ± 0.0023. Fixed .93 beat the plain GRU by 1.61768 ± 0.02601 nats/byte, 5/5 seeds; the learned gate lost to fixed .93 by 0.00321 ± 0.00247, also 5/5. The gate only beat fixed .93 on Alice; it lost on Shakespeare and Frankenstein, so robust quality-aware gating is not supported. Frankenstein fixed retrieval took 6.1× training time and 4.3× lower validation throughput than plain GRU, with 11.32 MB measured index RSS. This is a retrieval-augmented GRU NLL result, not a neuron or efficiency breakthrough.

**Next:** first fix evaluation window stride to score every validation byte; then test variable-order/backoff retrieval and faster index layouts with identical seeds/routes and exhaustive holdouts. Require the retrieval improvement to survive end-to-end throughput and RAM accounting before scaling.

# Current status

## Active resume point — 2026-12-10

**Natural-text causal retrieval LM, second-corpus transfer complete:** Tiny Shakespeare V01R1 (5 fresh seeds) reached NLL 1.5322 ± 0.0039 with a learned gate vs 3.3585 ± 0.0208 without retrieval. V02 then showed the gate did not improve over fixed λ=.93 (+0.00306 ± 0.00236 nats/byte, worse 5/5), meaning the original Shakespeare gain was primarily fixed high-weight retrieval. On a separate chronological split of Project Gutenberg *Alice’s Adventures in Wonderland* (five new seeds, 3,800 validation bytes each), fixed λ=.93 reached NLL 1.5558 ± 0.0015 vs plain GRU 3.2691 ± 0.0197; paired gain −1.71331 ± 0.02083 nats/byte, 5/5. Learned gate was 1.5433 ± 0.0047 and beat fixed .93 modestly (−0.01250 ± 0.00532, 5/5), reversing the Shakespeare V02 comparison. Treat adaptation as a corpus-dependent lead requiring replication. Retrieval cost: about 5.2× training time and 3.9× lower validation throughput vs plain GRU; ~7.16 MB measured index RSS increase on Alice. This is retrieval augmentation, not a new neuron or efficiency win. Original runner failed at report finalization due missing paired config entry; all checkpoints were recovered and reevaluated, and the report/raw/plot record the recovery. The evaluated validation slice is only 3,800 of ~15,110 bytes.

**Next:** repair runner preflight and cumulative leaderboard logging; extend causal retrieval to backoff/variable-order matching and evaluate the full held-out Alice tail plus another independent prose corpus. Compare fixed interpolation weights and learned gate on the same expanded validation positions, with retrieval lookup cost and index bytes included. Do not scale to a larger LM until retrieval retains its gain at a credible end-to-end cost.

# Current status

## Active resume point — 2026-12-10

**M13 sequence of confidence and routing screens:** (1) calibrated confidence and hard thresholding failed against raw scalar confidence; (2) same-ID marked-vs-unmarked corruption replicated a +12.35 ± 0.57 pp marker effect on 3/3 seeds in Domain E, but both arms had correct target IDs on 75% of training rows (oracle-heavy supervision); (3) the no-oracle Domain F follow-up removed that apparent gain: marker vs unmarked was +1.16 ± 0.87 pp and missed its 2 pp gate; the additive explicit reliability channel fell to 0.62% exact vs 2.43% scalar, despite better Shakespeare PPL; (4) late-only memory injection yielded +1.31 ± 0.81 pp on clean actual retrieval but −0.35 ± 1.01 pp under marked corruption, so its primary gate failed. These are synthetic QA diagnostics, not language-model improvements; none beat an established baseline. Parser gates passed (Domain E mean 98.23%; Domain F 99.26%). Reports/raw/plots are under `experiments/milestone_08/` and `results/` with IDs `M13-BRN-UNCERTAINTY-MARKER-REPLICATION-V01_20261210_114332`, `M13-BRN-EXPLICIT-RELIABILITY-CHANNEL-V01_20261210_120159`, and `M13-BRN-LATE-MEMORY-INJECTION-V01_20261210_121756`.

**Next:** shift from categorical fact decoding to a causal natural-text retrieval LM. Build a training-split-only chunk index from Tiny Shakespeare, retrieve continuations from prefix matches, and compare a matched byte-GRU with (a) no retrieval, (b) fixed retrieval conditioning, and (c) a learned gate conditioned on retrieval quality. Enforce causal retrieval and held-out validation; report validation NLL/PPL, bytes/sec, parameter count, index memory, and retrieval cost separately. Prior simple n-gram cache logit bias degraded the GRU, so the new hypothesis is that retrieval must enter hidden-state conditioning and be suppressible when neighbors are poor.

# Current status

## Active resume point — 2026-12-09

**M13 corruption V01 complete (negative):** three paired seeds showed clean-only 50.81% ± 3.87%; 80/20 44.06% ± 1.95%; 10% target-preserving wrong-ID corruption 42.01% ± 2.31%; 25% 24.61%; 40% 14.85%; standard BRN 16.20%. Corrupted input with correct byte targets hurts, increasingly with corruption. Next try explicit memory uncertainty signaling rather than silently replacing a clean value with a wrong one. Report: `experiments/milestone_08/M13-BRN-TARGET-PRESERVING-CORRUPTION-V01_20261209_194128.md`.

# Current status

## Active resume point — 2026-12-09

**M13 V02 clean/retrieved exposure experiment complete:** across five fresh paired seeds, 80/20 clean/retrieved scored 48.84% ± 3.35% exact answers; 50/50 scored 39.38% ± 4.48%; clean-only scored 54.93% ± 3.69%; standard BRN retrieved 19.91% ± 3.10%. The 80/20 mixture improves on 50/50 but does not beat clean-only. Keep as a robustness option, not a replacement. Raw completed; automatic plot step failed for missing color map and report reconstructed. Report: `experiments/milestone_08/M13-BRN-CLEAN-TO-NOISY-MIX-V02_20261209_125026.md`. Next: reduce reliance on clean IDs with retrieval-corruption augmentation/confidence-aware sampling.

# Current status

## Active resume point — 2026-12-09

**M10 BRN natural-text side-channel V01 complete (screening):** 3 seeds × 6 controls completed; held-out parser accuracy 98.19%. BRN confidence exact synthetic free answers 3.41%; direct 0%; EDRN stability confidence 5.50%. Shakespeare PPL direct 13.88, BRN confidence 13.45, EDRN confidence 12.96. Memory was applied to factual answer positions, not ordinary prose. The raw runner crashed only in report finalization due config key mismatch; all 18 records are preserved and report reconstructed. Do not claim BRN improves prose. Next: repair config gate, integrate BRN-retrieved natural-document context into prose continuation, compare matched byte LMs. Report: `experiments/milestone_08/M10-BRN-NATURAL-TEXT-SIDECHANNEL-V01_20261209_123612.md`.

# Current status

## Active resume point — 2026-12-09

**Natural text memory probe V01 complete (negative):** a 4-byte causal n-gram cache degraded the matched tiny GRU on Tiny Shakespeare, NLL 3.4595 ± 0.0202 vs 3.3771 ± 0.0101, worsening on all three seeds. Reject simple cache-logit bias at this budget. This is an associative baseline screen, not BRN. Next: test relational fact-memory side channel in causal byte generation while measuring prose loss separately. Report: `experiments/milestone_08/NATURAL-TEXT-MEMORY-PROBE-V01_20261209_123235.md`.

## Active resume point — 2026-12-09

**M10 V01R1 fresh-domain unconstrained byte generation complete:** five paired seeds; EDRN stability-confidence 24.14% ± 2.80% exact answers vs 0.09% EDRN-global and 15.95% BRN-confidence. Paired improvement +24.05 ± 2.96 pp vs EDRN-global and +8.19 ± 3.73 pp vs BRN-confidence, 5/5. Parser accuracy 99.65%. The no-candidate-list synthetic answer-generation gate passed. Natural-text generation remains untested. Next resume: build the natural-text relational byte-LM integration with matched byte baselines. Report: `experiments/milestone_08/M10-EDRN-FREE-BYTE-GENERATION-V01R1-DOMAIN-D_20261209_115842.md`; roadmap: `RESEARCH_ROADMAP.md`.

## Active resume point — 2026-12-09

**Language-facing copy-gate confirmation:** M08 V03 fresh five-seed run passed its criterion: BRN+copy 48.98% vs plain BRN 26.57% (+22.36 ± 14.25 pp, positive 5/5); gated last-write matched BRN+copy on average. This is controlled answer classification, not open-ended generation. Next: causal byte continuation with unconstrained decoding and separate prose/factual metrics. Report: `experiments/milestone_08/M08-BRN-LANGUAGE-BRIDGE-V03-COPY-GATE-CONFIRM_20261209_114624.md`.

## Active resume point — 2026-12-09

**CBRM V01 milestone result:** Compositional Byte Relation Memory was implemented and tested on five paired seeds with four held-out spellings, 48 relation slots, repeated queries, and isolated conflicting writes. Exact retrieval was 91.67% for CBRM and EDRN, ~68.83% mean for last-write, and 91.67% for categorical memory on the seen-value subset. CBRM estimated state was 9,496 B. This establishes that byte-string memory can retain unseen spellings after observation, not infer novel values; the EDRN tie means CBRM did not beat the strongest control. Query wording and neural language generation remain open. Report: `experiments/milestone_04/CBRM-COMPOSITIONAL-TRANSFER-V01_20261209_113653.md`; runner: `scripts/run_cbrm_compositional_transfer_v01.py`.

## Active resume point — 2026-12-09

**M13 BRN-supervised relational byte generation reproduced on five fresh seeds.** Clean-value warmstart reached 52.36% ± 5.85% exact synthetic answer generation vs 19.14% ± 1.58% standard BRN-global (+33.22 ± 4.97 pp, 5/5); 50/50 clean/retrieved training scored 36.23%. BRN retrieval was 63.59% ± 3.84%. Warmstart decoder training took 42.6 vs 35.3 s/seed. This is a replicated fixed-vocabulary synthetic QA result, not open-ended language-model evidence.

**Roadmap checkpoint:** COMPLETE — trainable byte-LM baseline exists; COMPLETE — parser/BRN controlled-text pipeline; COMPLETE — BRN-conditioned synthetic answer generation and fresh-seed replication. PENDING — compositional transfer to held-out value spellings and wording (next); PENDING — BRN-backed natural-text model with matched LM baselines; PENDING — multi-document continual learning; PENDING — efficiency/scale comparison.

**Next experiment:** test a compositional value encoder on held-out lexical combinations and query wording, keeping fixed-ID BRN, direct, last-write, BRN-confidence, and EDRN controls. Roadmap: `RESEARCH_ROADMAP.md`; detailed gates/history: `docs/ROADMAP_TO_LANGUAGE_GENERATION.md`. M13 report/raw/graph: `experiments/milestone_08/M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01R1-FRESH-SEEDS_20261208_214000.md` and matching result files.

## Prior resume notes

**Previous cycle — EDRN stability-confidence transfer to a new domain:** The first cross-domain attempt failed its 95% parser gate: on seed 69201, overall held-out field accuracy was 85.70%, and query relation extraction was only 33.3%. I stopped after one complete paired seed; its memory scores are preserved as partial diagnostics, not model evidence. Root cause: the held-out query wording shifted too far beyond parser training. A parser-only follow-up added training-only role-marker/field-order paraphrases and evaluated a distinct held-out wording; seed 69301 reached 99.83% parser field accuracy. The full five-seed matched transfer run then passed the parser gate at 99.69% mean. EDRN stability-confidence scored 35.7% ± 3.8% exact candidate selection vs BRN-confidence 34.3% ± 4.1%, EDRN-global 4.5% ± 2.3%, BRN-global 5.0% ± 3.0%, last-write 4.9% ± 3.1%, and direct decoder 2.1% ± 0.3%. It beat EDRN-global 5/5 seeds (+31.27 ± 3.06 pp) and edged BRN-confidence 4/5 (+1.48 ± 3.23 pp). State remained 1,426 B vs BRN's 2,370 B. This is our strongest fresh-domain result: the route transfers to new entities, relation labels, values, contexts, and held-out wording after parser training is made robust. The advantage over BRN is modest and task-specific; it is still candidate-ranked synthetic QA, not open-ended language generation. Canonical report/raw/graph: `experiments/milestone_08/M09-EDRN-BYTE-LM-V05R1-PARSER-AUGMENT_20261208_145755.md`, `results/raw/M09-EDRN-BYTE-LM-V05R1-PARSER-AUGMENT_20261208_145755.json`, `results/plots/M09-EDRN-BYTE-LM-V05R1-PARSER-AUGMENT_20261208_145755.svg`. Architecture design: `architectures/experimental/edrn_stability_confidence_decoder_v01.md`. **Next:** preserve these exact candidate answers as one diagnostic and switch the primary test to unconstrained byte continuation: give a prompt with a fact query, let the decoder generate without a candidate list, then score factual correctness, perplexity, time, and memory separately against direct, EDRN-global, and BRN-confidence routes.

**Latest cycle — stability-aware EDRN decoder route (M09 V04 + fresh-seed reproduction):** I converted EDRN's live pending-revision state into a two-level uncertainty hint and let the byte decoder learn its copy strength. Discovery run: five seeds, EDRN stability-confidence 29.6% ± 8.0% exact closed-vocabulary answer selection vs 2.9% ± 1.6% for EDRN-global and 22.3% ± 4.6% for BRN-confidence. It beat EDRN-global on 5/5 seeds; mean Shakespeare byte perplexity improved from 12.21 to 11.60; memory stayed 1,426 B. Fresh-seed reproduction (five new seeds): 24.8% ± 8.9% vs 5.0% ± 3.0% EDRN-global and 24.3% ± 8.4% BRN-confidence; EDRN-confidence beat its global control on 5/5, but beat BRN-confidence on only 3/5 and by just +0.53 ± 1.20 pp. Pooling all ten paired seeds gives EDRN-confidence 27.2% ± 8.4% vs BRN-confidence 23.3% ± 6.4%, paired gain +3.91 ± 4.81 pp and wins on 8/10; treat this as a promising small advantage, not settled broad superiority. Mean parser field accuracy passed 95% in both runs, although individual seeds ranged down to 91.7%, and the fresh final seed's retrieval was weak. Ordinary Shakespeare perplexity improved consistently, but is a separate task on this same corpus. This is still a byte-GRU with memory-assisted candidate ranking over 48 synthetic answers, not an open-ended language model. Reports/raw/graphs: `experiments/milestone_08/M09-EDRN-BYTE-LM-V04-STABILITY-CONFIDENCE_20261208_133648.md`, `results/raw/M09-EDRN-BYTE-LM-V04-STABILITY-CONFIDENCE_20261208_133648.json`, `results/plots/M09-EDRN-BYTE-LM-V04-STABILITY-CONFIDENCE_20261208_133648.svg`; fresh reproduction: `experiments/milestone_08/M09-EDRN-BYTE-LM-V04R1-FRESH-SEEDS_20261208_140659.md`, corresponding raw/plot files. **Next:** hold out a genuinely different synthetic fact domain and query-template family; compare stability-aware EDRN, EDRN-global, BRN-confidence, and direct decoding. This tests transfer rather than another resampling of the same templates. If that holds, continue to unconstrained byte continuation with memory hints only in context and evaluate factual consistency separately from perplexity.

**Latest cycle — EDRN/BRN memory with a byte decoder:** M09 compared five matched conditions over five fresh seeds: direct decoder, last-write, BRN global-copy, BRN confidence-conditioned routing, and EDRN V0.4 global routing. In closed-vocabulary delayed fact QA, BRN confidence achieved 22.3% ± 4.6% exact candidate selection, versus 3.3% ± 2.2% last-write, 3.2% ± 1.9% BRN-global, 2.9% ± 1.6% EDRN, and 2.1% ± 0.2% direct. Its gain over BRN-global was +19.10 ± 4.70 percentage points, positive on all five seeds. EDRN used the smallest memory state (1,426 B vs BRN 2,370 B), but failed its predeclared non-inferiority gate by 19.37 points against BRN-confidence and did not materially beat no-memory. This supports confidence-conditioned retrieval as useful in this narrow setup; it does not establish free-form language-generation ability. Tiny Shakespeare byte perplexity was 11.97 ± 0.16 for BRN-confidence; this is descriptive, with no matched external LM claim. Canonical report/raw/graph: `experiments/milestone_08/M09-EDRN-BYTE-LM-V03-INDEPENDENT-DOMAIN_20261208_131046.md`, `results/raw/M09-EDRN-BYTE-LM-V03-INDEPENDENT-DOMAIN_20261208_131046.json`, `results/plots/M09-EDRN-BYTE-LM-V03-INDEPENDENT-DOMAIN_20261208_131046.svg`. **Next:** give EDRN a learned, calibrated retrieval-confidence signal based on its candidate/stable/pending relationship state; compare confidence-conditioned EDRN routing against BRN-confidence using the identical decoder/data/seed protocol. Preserve the current binary-hint EDRN result as the control. Only proceed to free-form memory-conditioned continuation if the route improves held-out QA without harming ordinary byte prediction.

**Latest cycle — collusion and bounded reputation:** M03 V04 compared full EDRN V0.6 with a 16-source quantized cache V0.6b and five baselines on five seeds. All seven systems accepted 100% of a two-source coordinated false update, then corrected it after fresh independent reports; provenance and learned source scores cannot detect collusion before contrary evidence. V0.6b reduced final estimated state from 18,031 B to 3,235 B (82%) but increased stream update time from ~3.3 to ~4.9 ms and had 66 average cache evictions. Final accuracy: last-write 100%, EDRN V0.5 trust-on 100%, BRN V0.11 89.6%, V0.6 91.5% ± 0.3%, V0.6b 91.7%, EDRN V0.4 and V0.5 trust-off 66.7%. V0.6b did not beat last-write or V0.5, and its bounded cache compromises retention; it is a memory/runtime tradeoff, not a replacement. Report/raw/graph: `experiments/milestone_03/M03-EDRN-PROVENANCE-V04-COLLUSION-CACHE_20261208_130008.md`, `results/raw/M03-EDRN-PROVENANCE-V04-COLLUSION-CACHE_20261208_130008.json`, `results/plots/M03-EDRN-PROVENANCE-V04-COLLUSION-CACHE_20261208_130008.svg`. **Next:** integrate BRN and the strongest EDRN variants as controlled memory ablations beside the same byte decoder, starting with structured text QA and then measuring whether retrieved facts improve autoregressive continuations. Keep parser, memory, and decoder costs separate.

**Latest cycle:** M03-EDRN-PROVENANCE-V03-DRIFT-REPUTATION is the current resume point. EDRN V0.6's source score rose from 0.50 to 0.83 after corroborated evidence, fell to 0.25 after independent corrections of source errors, and recovered to 0.83 after new corroboration. It withheld a correct one-shot update while confidence was low (91.7% at that checkpoint), then returned to 100% final accuracy. On the seven-document synthetic stream, final accuracy was V0.6 100%, last-write 100%, V0.5 trust-on 100%, BRN V0.11 91.7%, EDRN V0.4 75.0%, and V0.5 trust-off 75.0%. It used 15,639 B, far more than V0.5 (2,082 B) and V0.4 (1,426 B). Thus it beats BRN and V0.4 on this final protocol, ties last-write and V0.5 trust-on, but has a substantial memory cost and hasn't been tested against collusion. Canonical artifacts: `experiments/milestone_03/M03-EDRN-PROVENANCE-V03-DRIFT-REPUTATION_20261208_124959.md`, `results/raw/M03-EDRN-PROVENANCE-V03-DRIFT-REPUTATION_20261208_124959.json`, `results/plots/M03-EDRN-PROVENANCE-V03-DRIFT-REPUTATION_20261208_124959.svg`. **Next:** test colluding sources and reduce per-source state with bounded/quantized reputation before deciding on decoder integration.

M03-EDRN-PROVENANCE-V02-RELIABILITY-SHIFT completed on five seeds. A six-document, 144-key synthetic stream tested a source that was reliable and explicitly trusted, then became unreliable while the stale `trusted` flag remained set. Trust-enabled V0.5 reached 100% on correct trusted revisions but accepted all stale-trust errors at the shift (10% of keys), temporarily falling to 90.3% exact accuracy. Independent correct corroboration restored it to 100%. The trust-disabled ablation rejected all stale-trust errors but stayed at 79.9% because it never received a second independent confirmation for the first revisions. Last-write, BRN V0.11, and EDRN V0.4 also accepted false updates and recovered after later correct reports. All systems ended tied at 100%; V0.5's estimated state was 2,082 B, below BRN (2,370 B) and last-write (17,936 B), above V0.4 (1,426 B). Trust is an external shortcut, not learned reliability. Report/raw/graph: `experiments/milestone_03/M03-EDRN-PROVENANCE-V02-RELIABILITY-SHIFT_20261208_123727.md`, `results/raw/M03-EDRN-PROVENANCE-V02-RELIABILITY-SHIFT_20261208_123727.json`, `results/plots/M03-EDRN-PROVENANCE-V02-RELIABILITY-SHIFT_20261208_123727.svg`.
M03-EDRN-PROVENANCE-V03-DRIFT-REPUTATION then tested EDRN V0.6, which ignores `trusted` and uses a decaying Beta-style source score updated from independent corroboration and contradiction. In the seven-document, five-seed stream, source 21's reputation rose to 0.82 after bootstrap and V0.6 correctly handled the next 24 one-shot updates. At drift it still accepted all 12 false claims (it cannot predict a change without evidence). After independent corrections, reputation fell to 0.25, and V0.6 withheld 12 later correct one-shot updates, scoring 91.7% vs 100% for trust-on V0.5 and last-write at that stage. After 42 fresh corroborations, reputation recovered to 0.83 and V0.6 returned to 100% accuracy. Final accuracy ties last-write and V0.5 trust-on; no baseline was beaten at final audit. The cost is substantial: 15,639 B estimated state due to per-source reputation bookkeeping, vs 2,082 B for V0.5 and 1,426 B for V0.4. This supports proof-of-mechanism for delayed source-reliability adaptation but fails to demonstrate an accuracy or memory advantage. Source collusion was not tested. Canonical report/raw/graph: `experiments/milestone_03/M03-EDRN-PROVENANCE-V03-DRIFT-REPUTATION_20261208_124959.md`, `results/raw/M03-EDRN-PROVENANCE-V03-DRIFT-REPUTATION_20261208_124959.json`, `results/plots/M03-EDRN-PROVENANCE-V03-DRIFT-REPUTATION_20261208_124959.svg`.

M03-EDRN-PROVENANCE-V01 completed on five fresh seeds; parser field accuracy was 100%. Packed EDRN V0.5 requires distinct supplied `source_id`s for corroboration, while `trusted=true` can commit one-shot. It reached 100% revised-key accuracy on independent-source, delayed independent-source, and trusted one-shot revisions and rejected same-source repeat noise. It accepted coordinated multi-source false reports: provenance does not establish truth. Untrusted one-shot changes and repeated same-source revisions remained uncommitted. The predeclared gate passed. This validates a metadata-conditioned memory rule on controlled fact streams, not language generation.

V0.5 report/raw/graph: `experiments/milestone_03/M03-EDRN-PROVENANCE-V01_20261208_122433.md`, `results/raw/M03-EDRN-PROVENANCE-V01_20261208_122433.json`, `results/plots/M03-EDRN-PROVENANCE-V01_20261208_122433.svg`; leaderboard: `results/leaderboard/edrn_provenance.csv`; design/implementation/config/runner: `architectures/experimental/event_driven_relational_v05_provenance.md`, `architectures/experimental/event_driven_relational_v05_provenance.py`, `experiment_configs/m03_edrn_provenance_v01.json`, `scripts/run_m03_edrn_provenance_v01.py`. A previous full execution reached summary aggregation but crashed on a report-gate lookup before saving per-condition output; it is explicitly excluded in `experiments/milestone_03/M03-EDRN-PROVENANCE-V01_REPORT_FAILURE_20261208.md`. The successful rerun saved per-seed checkpoints before summarizing.

**Next:** test source collusion and limit the reputation table's memory cost, which currently erases V0.5's compactness benefit. Compare fixed trust, V0.6, a bounded/quantized source cache, EDRN V0.4, BRN, and last-write under honest drift, recovery, and coordinated false reports. Integrate with the byte decoder only if the candidate shows a useful accuracy/robustness tradeoff at acceptable state cost. Language-generation evidence remains open.

M03-EDRN-REVISION-ROBUSTNESS-V01 completed with five paired seeds and 100% parser field accuracy. We compared last-write, adaptive BRN V0.11 and packed EDRN V0.4 over four update protocols. EDRN reached 100% late recall on adjacent and spaced two-confirmation revisions, +9.72 pp over BRN in each (5/5 seeds). With single-confirmation revisions it scored 79.86% vs BRN's 90.28% (−10.42 pp); it correctly preserved old facts but accepted none of those changes. With two repeated wrong statements as clustered noise, EDRN scored 83.06% vs BRN's 90.28% (−7.22 ± 0.83 pp), committing the repeated noise. It remains compact at 1,426 B estimated state and fast per update, but the preregistered cross-protocol robustness criterion failed. This shows its strength is confirmed revisions with isolated noise; its fixed two-support rule fails on single-event changes and correlated noise bursts. BRN had larger state (2,370 B) and slower updates in this implementation, but was more robust across these protocols. Neither subsumes the other.

Final report/raw/plot: `experiments/milestone_03/M03-EDRN-REVISION-ROBUSTNESS-V01_20261208_120625.md`, `results/raw/M03-EDRN-REVISION-ROBUSTNESS-V01_20261208_120625.json`, `results/plots/M03-EDRN-REVISION-ROBUSTNESS-V01_20261208_120625.svg`; leaderboard: `results/leaderboard/edrn_robustness.csv`; config/runner: `experiment_configs/m03_edrn_robustness_v01.json`, `scripts/run_m03_edrn_robustness_v01.py`. Two earlier full-run artifacts are preserved but excluded due to benchmark construction bugs: `20261208_115645` used a shared clock that unfairly shortened EDRN's evidence window; `20261208_120154` used repeated same-key old facts as spacing fillers, which canceled pending updates. The final `120625` run fixed both.

**Next:** explore EDRN V0.5 with evidence provenance: repeated statements from the same document/source should not count as independent confirmation. Test whether source-diverse confirmation can suppress clustered noise while retaining delayed-change learning, then add an explicit one-shot high-confidence update path and compare both against BRN. No hybrid/replacement decision yet.

M03-BRN-CONTINUAL-DOCUMENTS-V01 completed on five paired seeds. We streamed six documents across 144 keys, with 20% confirmed revisions and one-off contradictory noise on 10% of keys/document. Observation parser field accuracy was 100% on the generated text. Adaptive BRN V0.11 and fixed-noise BRN V0.10 were **identical in exact answers**: late-doc accuracy 95.28% ± 0.84%, with zero paired gain on all five seeds; the predeclared adaptation hypothesis failed. Last-write matched them. Event-driven EDRN V0.3 and packed V0.4 reached 96.67% ± 1.17%, +1.39 ± 1.37 pp over BRN, positive in 4/5 seeds. Packed V0.4 preserved V0.3 accuracy using 1,426 B estimated state vs 20,532 B for dictionary V0.3; it also used less estimated state than BRN (2,370 B) and last-write (17,936 B). However, this stream presents revisions as two adjacent confirmations, which matches EDRN's rule and may favor it. The outcome supports event-confirmation for this protocol, not broad continual-learning or LM superiority.

M03 report: `experiments/milestone_03/M03-BRN-CONTINUAL-DOCUMENTS-V01_20261207_131431.md`; raw: `results/raw/M03-BRN-CONTINUAL-DOCUMENTS-V01_20261207_131431.json`; graph: `results/plots/M03-BRN-CONTINUAL-DOCUMENTS-V01_20261207_131431.svg`; leaderboard: `results/leaderboard/continual_documents.csv`; config/runner: `experiment_configs/m03_brn_continual_documents_v01.json`, `scripts/run_m03_brn_continual_documents_v01.py`.

**Superseded next step:** the confirmation-count, spacing, and clustered-noise robustness sweep is complete; see M03-EDRN-REVISION-ROBUSTNESS-V01 above.

M09-BRN-BYTE-LM-V02-INDEPENDENT-DOMAIN completed on five fresh paired seeds with a new fact lexicon (assigned instrument, shift weekday, delivery method) and a separate ledger-style held-out template set. Exact selection among 48 answers: confidence BRN **24.61% ± 8.47%**, BRN-global 3.98% ± 1.50%, last-write 3.87% ± 1.13%, direct 2.18% ± 0.25%. Confidence routing beat BRN-global by **+20.62 ± 7.47 pp** and last-write by **+20.74 ± 7.83 pp**, positive in 5/5 seeds; preregistered gate passed. Mean parser field exact match was 97.46% (one seed at 92.67%); memory retrieval was 52.64%. State estimate remained 2,370 B vs 17,669 B for last-write. Decoder training was 31.2 s/seed vs 32.1 s BRN-global, but candidate-ranking inference was slower (4.31 vs 3.67 s/test set); no total efficiency win. Shakespeare perplexity was 11.99 ± 0.22 vs 12.22 ± 0.23 for BRN-global, descriptive only. This is an independent replication of confidence-routed answer-selection gains in a second controlled domain, not evidence of general language-model superiority. The undertrained one-seed plumbing pilot is excluded.

V02 report: `experiments/milestone_08/M09-BRN-BYTE-LM-V02-INDEPENDENT-DOMAIN_20261207_121846.md`; raw: `results/raw/M09-BRN-BYTE-LM-V02-INDEPENDENT-DOMAIN_20261207_121846.json`; plot: `results/plots/M09-BRN-BYTE-LM-V02-INDEPENDENT-DOMAIN_20261207_121846.svg`; leaderboard: `results/leaderboard/brn_byte_lm_m09_brn_byte_lm_v02_independent_domain.csv`; config: `experiment_configs/m09_brn_byte_lm_v02_independent.json`; domain: `experiment_configs/m09_brn_domain_b.json`.

Reader-facing PDF: `output/pdf/BRN_Confidence_Routed_Memory_Research_Brief.pdf`. Technical report: `experiments/milestone_08/M09-BRN-BYTE-LM-V01_20261207_114116.md`; raw: `results/raw/M09-BRN-BYTE-LM-V01_20261207_114116.json`; graph: `results/plots/M09-BRN-BYTE-LM-V01_20261207_114116.svg`; leaderboard: `results/leaderboard/brn_byte_lm.csv`. Architecture: `architectures/experimental/brn_byte_lm_v01.md`. Two expensive attempts and all tiny parser/decoder pilots are explicitly excluded: `experiments/milestone_08/M09-BRN-BYTE-LM-V01_RESOURCE_STOPS_20261207.md`.

**Next:** investigate the observed parser sensitivity and test sequential multi-document updates, conflicting facts, and forgetting with the same byte-decoder controls. The new-domain gain replicated, but effect size was smaller than V01 and parser quality varied by seed. Measure whether confidence routing stays useful as knowledge accumulates and relationships change. Keep prose perplexity separate and do not claim general LM improvement from closed-vocabulary results.


Milestone 0 infrastructure and initial baseline establishment are complete. On the three-seed 8-token delayed-copy task with roughly matched 13.7kâ€“13.8k parameters, the causal Transformer reached 1.000 token and exact-sequence accuracy; vanilla RNN reached 0.7293 Â+/- 0.0464 token and 0.0951 Â+/- 0.0488 exact sequence; GRU reached 0.5596 Â+/- 0.0035 and 0.0039 Â+/- 0.0068; LSTM reached 0.5871 Â+/- 0.0037 and 0.0078 Â+/- 0.0068. This shows a task-specific Transformer advantage, not a new primitive. Details and raw measurements are in the dated M00 report.

Runtime is isolated in `.venv` with Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0, and psutil. Intel CPU, 8 logical processors, 15.79 GiB RAM; GPU tooling unavailable. Neural baseline runs save per-seed checkpoints and sample process RSS. Implemented references now include Markov, RNN, GRU, LSTM, causal Transformer and feedforward MLP. Language-model training remains unimplemented.

The fresh-seed M01 robustness study found order invariance for Hebbian updates, as expected. At 128 bindings and clean queries, Hebbian reached 0.6458 Â+/- 0.0239; damped delta eta=0.1 reached 0.6250 Â+/- 0.0391 forward and 0.6536 Â+/- 0.0369 in reverse. Full-step delta was much worse (0.3438 Â+/- 0.0406 forward). At noise 0.2, Hebbian and damped delta were approximately tied (0.3932); exact nearest-key lookup was 0.9740 but stored about 4,224 scalars versus 512 fast-weight matrix scalars. No robust candidate advantage is established.

Length generalization is also unresolved: training on L=8 and testing L=12 gave zero exact sequences for RNN, GRU, LSTM, and Transformer. Sinusoidal Transformer positions modestly raised token accuracy to 0.1933, while relative bias reached 0.1292; neither is useful recall performance. This identifies a strong extrapolation weakness.

Milestone 2 classification sanity check: on continuous XOR, MLP achieved 0.9941 Â+/- 0.0020 accuracy (162 parameters) while linear model reached 0.4818 Â+/- 0.0669 (6 parameters). This verifies the feedforward baseline on an intentionally nonlinear task, not a primitive improvement.

## Resume point â€” 2026-12-02

User asked to stop the active experiment and continue later. The V03 run completed at the same time the stop request arrived; no process remains active. Its raw result and report are `results/raw/M03-EDRN-CONTINUAL-RELATIONAL-CPU-V03_20261202_185954.json` and `experiments/milestone_03/M03-EDRN-CONTINUAL-RELATIONAL-CPU-V03_20261202_185954.md`.

The intended direction is the user-proposed RSN v0.2 / event-driven relational neuron: update relation memory for novelty or corroborated relationship change, suppress redundant facts, and handle noisy observations while preserving multiple contexts. EDRN v0.2, an RSN v0.1 reimplementation, and RNN/GRU baselines are implemented.

Important benchmark correction: the first pilot (`M03-EDRN-CONTINUAL-RELATIONAL-CPU-V02`) asked queries immediately after facts, exposing the target value to neural baselines. Its raw results are preserved, but the report correction at `experiments/milestone_03/M03-EDRN-CPU-V02_BENCHMARK-CORRECTION.md` says not to treat it as evidence. Corrected `delayed_queries_v2` interleaves four relation events before querying; V03 results below are from that protocol.

On the corrected delayed-query protocol, EDRN was 1.000 Â+/- 0.000 query accuracy; last-write memory was 0.934 Â+/- 0.002; RNN 0.091 Â+/- 0.006; GRU 0.100 Â+/- 0.001; the RSN v0.1 reimplementation 0.084 Â+/- 0.002. EDRN committed writes for 77.0% of observations, but its approximate state (4,705 bytes) exceeded last-write memory (4,480 bytes), and online processing (0.0449s) was slower than last-write (0.0345s). This is a three-seed result on a rule-matched synthetic task: revisions were duplicated and noise was isolated. It does not establish a general advantage.

The full 3,000-episode configuration was stopped for CPU cost and is documented in `experiments/milestone_03/M03-EDRN-RESOURCE-STOP.md`. The corrected reduced run used 512 training episodes, 256 test episodes, 8 epochs and three seeds. No RSN or EDRN superiority claim has been established. Preserve the user's supplied RSN v0.1 numbers as unverified historical context; the reimplementation uses a new benchmark and is not an exact reproduction.

## Latest cycle â€” 2026-12-02

M03 V04 tested the exact weakness identified above: true relationship revisions became single observations, queries remained delayed across four slots, and contradictory noise varied across 0.05, 0.15, 0.25, and 0.35 while the true revision rate stayed 0.35. Each condition used five seeds and 256 independent test episodes per seed. The redundant-event probability filled the remainder. This was a deterministic memory-rule comparison (EDRN v0.2 vs last-write), not a neural-baseline comparison.

EDRN overall accuracy was 0.7540Â+/-0.0065, 0.7524Â+/-0.0047, 0.7564Â+/-0.0038, and 0.7575Â+/-0.0034 across the four noise rates. Its revision-query accuracy was only 0.0116â€“0.0141; it mostly retained the old value because the single changed observation was discarded at the subsequent query. Last-write overall accuracy declined with noise: 0.9721Â+/-0.0015, 0.9176Â+/-0.0015, 0.8628Â+/-0.0007, and 0.8059Â+/-0.0022. Last-write had perfect revision-query accuracy but zero noise-query accuracy. Thus last-write beat EDRN overall at all tested settings. EDRN filtered one-off noise better, but the protection caused severe revision failures.

EDRN committed 36 writes per 72 observations (initial facts only) while last-write committed 72. EDRN's state estimate was 4,711â€“4,717 bytes vs 4,480 bytes for last-write; processing took about 0.038â€“0.046 s vs 0.030â€“0.036 s, respectively. The estimate is Python object sizing, not process peak memory. No neural baseline was run in this focused rule stress test, so no established neural baseline was beaten. Full metrics and exact setup: `experiments/milestone_03/M03-EDRN-SINGLE-REVISION-NOISE-SWEEP-V04_20261202_230153.md`, raw data `results/raw/M03-EDRN-SINGLE-REVISION-NOISE-SWEEP-V04_20261202_230153.json`.

Interpretation: when a real revision and a noisy observation have the same one-event encoding and no distinguishing evidence before query, their identity is unobservable from that event alone. A state rule must trade revision acceptance against noise rejection. The v0.2 confirmation gate chose noise rejection, and this task's aggregate results show it is worse than the simple last-write baseline. Next test should give the stream additional, non-leaking evidence (multiple independent corroborating observations over a configurable horizon) and compare a confidence-based event rule against both v0.2 and last-write, with the evidence budget and update latency reported. Do not claim a general advantage from the present synthetic benchmark.

### Follow-up: provisional confidence state (V05â€“V07)

Implemented EDRN v0.3: each relation has a stable value and an optional provisional candidate with support count and evidence timestamp. Candidate evidence accumulates across intervening events, expires after a configurable window, and is canceled when the stable value is observed. The candidate is committed at a support threshold. Dedicated design notes: `architectures/experimental/event_driven_relational_v03.md`.

Same-task continuous stream results on 36 relations, 108 updates, and delayed final recall: V05 threshold 2/window 12 scored 0.4321Â+/-0.0068 over three seeds, improving over v0.2 (0.3759Â+/-0.0063) but behind last-write (0.6710Â+/-0.0046). V06 tuned threshold/window on five validation seeds; threshold 2/window 24 led (0.4728Â+/-0.0021). This was validation-only.

V07 confirmed that setting on five fresh seeds. EDRN v0.3 reached 0.4729Â+/-0.0065, v0.2 0.3778Â+/-0.0040, last-write 0.6651Â+/-0.0051. RNN/GRU/LSTM reached 0.0815/0.0825/0.0832, approximately the 1/12 chance level after 10 epochs; these learned models did not learn the memory task under this budget, so they are not meaningful baseline wins. v0.3 wrote 42.5 of 144 observations and used an estimated 9,701 bytes vs last-write's 144 writes and 4,480 bytes; stream processing was 0.000134 vs 0.000075 seconds per episode. It improves on v0.2's accuracy, but loses to last-write and costs more memory/time.

V07 artifacts: report `experiments/milestone_03/M03-EDRN-CONFIDENCE-CONFIRM-V07_20261202_230955.md`, raw `results/raw/M03-EDRN-CONFIDENCE-CONFIRM-V07_20261202_230955.json`, comparison graph `results/plots/M03-EDRN-CONFIDENCE-CONFIRM-V07_20261202_230955.svg`. V06 tuning artifacts use the corresponding `M03-EDRN-CONFIDENCE-TUNING-V06_20261202_230938` stem. Next: either improve the state representation to share/compress evidence and test the frontier, or evaluate whether training improvements can make a learned recurrent baseline competitive. Do not claim v0.3 beats the established last-write rule.

### Packed state follow-up (V08)

EDRN v0.4 stores stable value, pending value, support, and timestamp in four packed arrays indexed by a fixed slot universe. Paired replay used exactly the V07 held-out streams. Predictions and writes matched v0.3 exactly: 0.4729Â+/-0.0065 accuracy and 42.46 writes/episode. Estimated state dropped from v0.3's 9,701 B to 562 B (about 94%); processing was 0.000091 s/episode vs v0.3 0.000084 and last-write 0.000050. Last-write remained more accurate (0.6651Â+/-0.0051) and used 4,480 B. Thus v0.4 improves memory while preserving v0.3's behavior, but adds no accuracy and remains slower than last-write. The fixed-size slot assumption and 0â€“254 value encoding limit generality. See `architectures/experimental/event_driven_relational_v04.md` and V08 report/raw/SVG: `experiments/milestone_03/M03-EDRN-PACKED-CONFIRM-V08_20261202_231407.md`, `results/raw/M03-EDRN-PACKED-CONFIRM-V08_20261202_231407.json`, `results/plots/M03-EDRN-PACKED-CONFIRM-V08_20261202_231407.svg`.

Next: test a sparse slot allocator on a larger/unbounded key stream, and investigate vectorized packed lookup/update to reduce per-event latency. Retain last-write as the accuracy/speed reference. Do not claim an overall win.

### Bayesian evidence update (V09â€“V10)

EDRN v0.5 / Bayesian relational filtering stores a categorical belief for each slot and applies the exact transition/observation update implied by the synthetic stream. On the paired 35%-noise, 35%-revision V09 test, it scored 0.66517Â+/-0.00230 vs last-write 0.66515Â+/-0.00507 (effectively tied), but used 14,416 B estimated state and 0.001147 s/episode vs 4,480 B and 0.000055 s/episode for last-write.

V10 varied noise while holding revision at 0.35. The filter received the exact generator rates; this is a known-prior test. It matched last-write at noise 0.05 (both 0.9516), 0.15 (both 0.8595), and 0.35 (0.6671 vs 0.6643); at noise 0.50 it scored 0.5601Â+/-0.0071 vs last-write 0.5262Â+/-0.0040 (+3.40 percentage points). It did not win on memory or speed. No RNN/GRU/LSTM were rerun at these rates. This is a conditional accuracy improvement, not a general win.

V09 files: `experiments/milestone_03/M03-BRN-BAYES-CONFIRM-V09_20261202_234707.md`, `results/raw/M03-BRN-BAYES-CONFIRM-V09_20261202_234707.json`, `results/plots/M03-BRN-BAYES-CONFIRM-V09_20261202_234707.svg`. V10 files use stem `M03-BRN-BAYES-NOISE-SWEEP-V10_20261202_234913` in report/raw/plot folders. Architecture notes: `architectures/experimental/bayesian_relational_v05.md`.

Next experiment: compress Bayesian beliefs to packed float32 or quantized per-slot arrays and measure whether the high-noise accuracy gain survives while reducing state and latency. Keep rate knowledge explicit, then add a separately evaluated online rate estimator. The last-write method remains the speed/accuracy reference on the balanced-noise benchmark.

### Rate adaptation and measurement correction (V11â€“V14)

Corrected a NumPy object-size accounting issue: `sys.getsizeof(array)` included the data buffer, which had also been added through `nbytes`. Historical records remain unchanged; see `experiments/milestone_03/M03-BRN-MEMORY-ESTIMATE-CORRECTION.md`. Corrected BRN v0.5 state is 10,960 B. Packed float32 BRN v0.6 preserved every prediction and reduced it to 1,949 B. V11 confirmed the same accuracy over noise rates 0.05â€“0.50; it remains about 19x slower than last-write.

V12 tested online noise estimation on 108 updates with noise shifting 0.05â†’0.50. The final estimated noise was only 0.359; accuracy was 0.5984 vs last-write 0.6012. The stream gave too little repeated evidence per relation.

V13 increased to 720 updates and tuned forgetting on five validation seeds. Forgetting 0.02 was selected; final estimated noise was 0.486 and accuracy 0.5071 vs last-write 0.5004. A first implementation was 0.156 s/episode; vectorized likelihood updates and removing unnecessary per-event predictions reduced this to 0.0264 s/episode in the rerun.

V14 confirmed on five fresh seeds. The noise estimate reached 0.4812Â+/-0.0037 for the final 0.50 phase. Accuracy was 0.5066Â+/-0.0038 vs last-write 0.5017Â+/-0.0049; paired gain +0.0049Â+/-0.0037 across seeds, too uncertain to call a decisive gain. Runtime 0.02795 s/episode vs 0.000280 for last-write (~100x); state 11,037 B vs 4,480 B. Known-mean Bayesian and last-write both scored 0.5017. Packed EDRN v0.4 was 0.1829 on this long stream. The rate adaptation works, but the current implementation does not meet the accuracy-confidence or efficiency goal.

Neural references on the shorter V12 switched stream after 20 epochs: RNN 0.0776Â+/-0.0023, GRU 0.0811Â+/-0.0011, LSTM 0.0812Â+/-0.0035 (12-way chance 0.0833). They did not learn this task under the current setup; improve the training/task interface before treating recurrent comparisons as informative.

V14 artifacts: `experiments/milestone_03/M03-BRN-ONLINE-RATE-CONFIRM-V14_20261203_001248.md`, `results/raw/M03-BRN-ONLINE-RATE-CONFIRM-V14_20261203_001248.json`, `results/plots/M03-BRN-ONLINE-RATE-CONFIRM-V14_20261203_001248.svg`. V13 validation artifacts use stem `M03-BRN-ONLINE-RATE-TUNING-V13_20261203_000847`; V12 uses `M03-BRN-ONLINE-RATE-SHIFT-V12_20261203_000030`.

Next research step: reduce the online hypothesis bank to a cheap O(1) per-event rate estimator or sparse candidate update, then fresh-seed compare against last-write and packed BRN. Separately expand model-rate inference to revision probability only if the noise-only estimator demonstrates useful accuracy without an excessive runtime penalty.

### Single-state score-gradient estimator (V15â€“V16)

Replaced the six parallel noise hypotheses with one categorical belief vector per slot and a score-gradient update to the global noise-rate estimate (class `GradientBayesianRelationalNeuronV08`). It knows revision rate but does not receive noise labels or the current noise rate.

V15 validation selected update step 0.002. On the same validation episodes, score-gradient accuracy was 0.5075 vs last-write 0.5078 (tie); final noise estimate 0.479; state 1,973 B vs 4,480 B; processing 0.0125 s/episode vs 0.00022.

V16 fresh confirmation: score-gradient 0.5056Â+/-0.0053 accuracy, final noise estimate 0.4820Â+/-0.0017, 1,973 B, 0.01191 s/episode. Last-write 0.5042Â+/-0.0082, 4,480 B, 0.000427 s/episode. Paired accuracy difference +0.00139Â+/-0.00351 across five seeds, not decisive. Six-model adaptive ensemble scored 0.5069Â+/-0.0056 but used 11,037 B and 0.02872 s/episode. Score-gradient reduces ensemble state by ~82% and time by ~59%, yet is still ~28Ã— slower than last-write. Packed EDRN scored 0.1813 on this long-shift task, with 562 B state and 0.000587 s/episode.

V16 report/raw/graph: `experiments/milestone_03/M03-BRN-SCORE-RATE-CONFIRM-V16_20261203_002330.md`, `results/raw/M03-BRN-SCORE-RATE-CONFIRM-V16_20261203_002330.json`, `results/plots/M03-BRN-SCORE-RATE-CONFIRM-V16_20261203_002330.svg`. V15 tuning artifacts use stem `M03-BRN-SCORE-RATE-TUNING-V15_20261203_002125`.

Decision: keep v0.8 as the more compact adaptive model, but do not claim it beats last-write overall. Next optimize the O(V) belief update or test a compact O(1) sufficient-statistic approximation; retain last-write as the speed/accuracy control. The online estimator uses a known revision rate; inferring both rates is still open.

### Compact event-memory test (V17)

Added AEM v0.9, a fixed-slot stable/candidate memory with a two-observation revision rule and global exponentially-decayed evidence about whether candidates persist or revert. On the same five-seed Ã— 128-episode, 720-event noise-shift benchmark as V16, it scored 0.50313 Â+/- 0.00863; last-write scored 0.50421 Â+/- 0.00818; single-state score-gradient Bayesian scored 0.50560 Â+/- 0.00531; six-rate Bayesian ensemble scored 0.50686 Â+/- 0.00563; known-mean Bayesian scored 0.50421 Â+/- 0.00818; packed EDRN scored 0.18125 Â+/- 0.00308. AEM's paired accuracy difference vs last-write was -0.00109 Â+/- 0.00149 over five seeds. AEM used 551 B estimated packed state and 0.000498 s/episode; last-write used 4,480 B and 0.000321 s/episode. AEM therefore saves estimated state but is slower and slightly less accurate; no overall win.

AEM's final noise estimate was 0.333 Â+/- 0.004 despite the late-phase rate of 0.50. Its two-observation confirmation rule also mismatches this stream's single-observation revisions. Preserve the candidate as a negative-result baseline. V17 artifacts: `experiments/milestone_03/M03-BRN-CONSTANT-TIME-MEMORY-V17_20261203_114000.md`, `results/raw/M03-BRN-CONSTANT-TIME-MEMORY-V17_20261203_114000.json`, `results/plots/M03-BRN-CONSTANT-TIME-MEMORY-V17_20261203_114000.svg`; config `experiment_configs/m03_constant_time_memory_v17.json`; architecture `architectures/experimental/adaptive_event_memory_v09.md`.

### Sparse Bayesian compression test (V18)

Implemented BRN v0.10 with two explicit values per relation and a uniform residual probability bucket. On the same five paired seeds Ã— 128 episodes and 720-event noise-shift streams, sparse BRN reached 0.50421 Â+/- 0.00818 accuracy, matching the full known-mean categorical BRN and last-write to displayed precision. It used 858 B estimated state and 0.002634 s/episode, versus full BRN at 1,949 B and 0.007244 s, and last-write at 4,480 B and 0.000299 s. This is a real efficiency improvement over full BRN (56% lower estimated state, 64% lower processing time) without a measured accuracy loss, but it remains 8.8Ã— slower than last-write and did not beat it on accuracy. The sparse model uses the average noise rate 0.275 as a fixed prior and does not adapt to the shift.

In the same comparison, score-gradient BRN reached 0.50560 Â+/- 0.00531 (1,973 B, 0.01327 s/episode), the six-rate ensemble reached 0.50686 Â+/- 0.00563 (11,037 B, 0.03189 s), AEM v0.9 reached 0.50313 Â+/- 0.00863 (551 B, 0.000494 s), and packed EDRN reached 0.18125 Â+/- 0.00308 (562 B, 0.000652 s). The five seeds are paired with prior V16 streams and are not a fresh-seed reproduction. Exact experiment comparisons did not include RNN/GRU on this protocol.

V18 artifacts: `experiments/milestone_03/M03-BRN-SPARSE-POSTERIOR-V18_20261203_114517.md`, `results/raw/M03-BRN-SPARSE-POSTERIOR-V18_20261203_114517.json`, `results/plots/M03-BRN-SPARSE-POSTERIOR-V18_20261203_114517.svg`; config `experiment_configs/m03_sparse_posterior_v18.json`; architecture `architectures/experimental/sparse_bayesian_v10.md`.

V18's planned scale-up and fresh-seed check were completed in V19â€“V20 below.

### Scale-up and adaptive sparse posterior (V19â€“V20)

V19 scaled to 32 values and 144 relation slots using five fresh seeds (64 episodes/seed). Sparse-known BRN matched full known-mean BRN and last-write accuracy at 0.53644 Â+/- 0.00368, while using 2,370 B versus 18,761 B for full Bayesian (87% less) and 17,936 B for last-write. Processing was 0.00399 s/episode vs 0.01040 s full Bayesian and 0.000573 s last-write. Score-gradient BRN reached 0.55964 Â+/- 0.00266; the fixed average noise prior did not capture the shifted-noise accuracy gain.

V20 added online score-gradient noise adaptation to the sparse posterior and confirmed on a second fresh seed set at the same scale. Sparse-online accuracy was 0.55827 Â+/- 0.00595, almost identical to full score-gradient BRN at 0.55846 Â+/- 0.00603 (paired difference -0.00020 Â+/- 0.00166). Against last-write, sparse-online gained 0.02428 Â+/- 0.00275 accuracy across seeds (55.83% vs 53.40%), using 2,370 B vs 17,936 B estimated state (87% less). Processing was 0.004277 s/episode vs 0.015114 s for full score-gradient (72% faster), but 0.000383 s for last-write (sparse-online remains about 11Ã— slower). This is the strongest result so far: a clear accuracy/state tradeoff against last-write and a major state/compute reduction while retaining score-gradient accuracy. It is not yet evidence of a general neuron or language-model advantage.

V19 artifacts: `experiments/milestone_03/M03-BRN-SPARSE-SCALE-V19_20261203_114904.md`, `results/raw/M03-BRN-SPARSE-SCALE-V19_20261203_114904.json`, `results/plots/M03-BRN-SPARSE-SCALE-V19_20261203_114904.svg`; config `experiment_configs/m03_sparse_scale_v19.json`. V20 artifacts: `experiments/milestone_03/M03-BRN-SPARSE-ADAPTIVE-V20_20261203_115056.md`, `results/raw/M03-BRN-SPARSE-ADAPTIVE-V20_20261203_115056.json`, `results/plots/M03-BRN-SPARSE-ADAPTIVE-V20_20261203_115056.svg`; config `experiment_configs/m03_sparse_adaptive_v20.json`; architecture `architectures/experimental/sparse_bayesian_v11_online.md`.

V20's planned altered-rate evaluation was completed in V21 below.

V21 completed a changed-rate evaluation on five additional fresh seeds (revision 0.25; noise 0.20â†’0.45; 32 values; 144 slots). Sparse-online scored 0.62873 Â+/- 0.00567, versus full score-gradient BRN 0.63368 Â+/- 0.00560 and last-write 0.57237 Â+/- 0.00615. Paired sparse-minus-full was -0.00495 Â+/- 0.00140, while sparse-minus-last-write was +0.05636 Â+/- 0.00520. Sparse-online retained 2,370 B state and 0.003707 s/episode, compared with 18,785 B / 0.012975 s for full score-gradient and 17,936 B / 0.000381 s for last-write. Thus the compact memory's accuracy/state tradeoff generalizes across this schedule, but exact parity with full BRN does not.

V21 artifacts: `experiments/milestone_03/M03-BRN-SPARSE-SHIFT-GENERALIZATION-V21_20261203_115533.md`, `results/raw/M03-BRN-SPARSE-SHIFT-GENERALIZATION-V21_20261203_115533.json`, `results/plots/M03-BRN-SPARSE-SHIFT-GENERALIZATION-V21_20261203_115533.svg`; config `experiment_configs/m03_sparse_shift_generalization_v21.json`.

The relational-memory Pareto frontier is regenerated from the cumulative leaderboard with `scripts/update_relational_pareto.py` and stored at `results/leaderboard/pareto_relational_memory.csv`.

Finding note: `docs/research_finding_sparse_brn_v0_11.md` records the result, update equations, state/update recipe, paired comparisons, reproduction commands, failed hypotheses, prior-work context, and next experiment.

### Noisy relation-key stress test (V22)

Ran five fresh seeds with 64 values, 144 relation slots, revision 0.25, observation-noise shift 0.15â†’0.40, and 5% independent corruption probability per key field on update observations. Initial bindings and final query keys remained clean; 14.28% of update keys had at least one corrupted field (the realized per-field corruption rate was 5.001%). Sparse-online BRN scored 0.58416 Â+/- 0.00189, versus full score-gradient BRN 0.59128 Â+/- 0.00255, six-rate ensemble 0.59412 Â+/- 0.00310, fixed-mean Bayesian 0.58236 Â+/- 0.00309, and last-write 0.51372 Â+/- 0.00527. Paired sparse-online minus last-write was +0.07044 Â+/- 0.00486; sparse-online minus full score-gradient was -0.00712 Â+/- 0.00125.

Sparse-online used 2,370 B estimated state and 0.003765 s/episode, versus full score-gradient's 37,217 B / 0.013948 s and last-write's 17,936 B / 0.000356 s. It gained 7.04 accuracy points over last-write and reduced state by 93.6% relative to full BRN, while remaining about 10.6Ã— slower than last-write. This is evidence for resilience to occasional corrupted update keys when initial bindings and queries are clean; it is not a test of noisy initial keys, noisy queries, or open-ended key discovery.

V22 artifacts: `experiments/milestone_03/M03-BRN-NOISY-KEY-STRESS-V22_20261203_121301.md`, `results/raw/M03-BRN-NOISY-KEY-STRESS-V22_20261203_121301.json`, `results/plots/M03-BRN-NOISY-KEY-STRESS-V22_20261203_121301.svg`; config `experiment_configs/m03_noisy_keys_v22.json`.

Next: train RNN/GRU/LSTM baselines on the same event encoding and train/test stream distribution, then evaluate them on the identical held-out noisy-key episodes. Report their training budget and parameter count separately from non-trainable memory rules. Afterward, test corruption on initial bindings and query keys.


### Noisy-key neural baseline comparison (V23–V24)

V23 trained RNN/GRU/LSTM but initially assigned the +500,000 seed offset to held-out evaluation; it did not use V22's exact test episodes. Its raw results are preserved and its report now documents the mismatch. V24 fixes the split: neural training uses the offset seed range, while held-out episodes match V22 exactly, including key corruption. The sparse BRN control reproduces V22 accuracy to reported precision.

On five seeds, RNN (128 hidden; 35,776 parameters) reached 1.513% +/- 0.158%, GRU (96; 58,912 parameters) 1.606% +/- 0.132%, and LSTM (80; 58,624 parameters) 1.495% +/- 0.127%, against 1.5625% chance. They did not learn delayed recall under 128 train episodes and 12 epochs. Sparse-online BRN scored 58.416% +/- 0.189%, full score-gradient BRN 59.128% +/- 0.255%, and last-write 51.372% +/- 0.527%. Treat this as a recurrent-training failure on the tested protocol, not evidence against these architectures generally. The different learning/resource regimes also preclude an overall fairness claim.

V24 config: `experiment_configs/m03_noisy_keys_neural_v24.json`; V23 config preserved at `experiment_configs/m03_noisy_keys_neural_v23.json`; report/raw/graph: `experiments/milestone_03/M03-NOISY-KEY-NEURAL-BASELINES-V24_20261203_123005.md`, `results/raw/M03-NOISY-KEY-NEURAL-BASELINES-V24_20261203_123005.json`, `results/plots/M03-NOISY-KEY-NEURAL-BASELINES-V24_20261203_123005.svg`. Leaderboard and Pareto records regenerated.

Next: begin a controlled text bridge for the relational memory. Convert synthetic facts and questions into short text, train a text-to-relation interface without oracle IDs at test time, then compare a small Transformer answering from context against the same Transformer paired with BRN. Track extraction and retrieval errors separately. Keep the V24 recurrent underlearning result as an open, separate training-method issue.

Foundational method and evidence guide: [`research.md`](research.md). It summarizes BRN v0.11, update equations, benchmark results, reproduction commands, limitations, and the staged path toward a Transformer-plus-memory evaluation.


## Latest cycle — 2026-12-03 — M08 synthetic text-to-memory V01

Started Milestone 8 with a controlled text bridge. A 35,662-parameter bidirectional-GRU parser was trained on 12,000 short fact/query utterances per seed (10 epochs; mean training time 14.26 s/seed on CPU). Three seeds, 48 held-out episodes each, 64 relation slots, 32 values, 160 updates/episode, revision rate 0.25, and observation noise 0.15 were used. It was tested on four familiar templates and two unseen paraphrase templates. The exact parser is an upper-reference condition, not a learned component.

On familiar templates, the learned parser reached 1.000 field accuracy. Last-write memory achieved 0.7802 +/- 0.0025 exact-query accuracy; sparse-online BRN v0.11 achieved 0.7398 +/- 0.0075. The paired BRN-minus-last-write difference was -0.04036 +/- 0.00524 across seeds. BRN used an estimated 1,250 B vs last-write's 7,666 B, but required 0.00153 vs 0.00041 s/episode. With unseen templates, parser field accuracy fell to 0.9153 +/- 0.0206; last-write scored 0.4590 +/- 0.0866 and BRN 0.4117 +/- 0.0790. Paired BRN-minus-last-write was -0.04731 +/- 0.00863. Both lost substantially from parsing errors; BRN remained behind.

The hypothesis that the earlier BRN gain would persist on this initial text bridge failed. Likely factors to isolate next: only 2.5 updates per relation on average, lower stationary noise than the earlier shift benchmarks, and BRN's initial noise estimate mismatch. This is a small pilot and does not compare a text Transformer or real language. Do not claim a language-model gain.

Artifacts: report `experiments/milestone_08/M08-SYNTHETIC-TEXT-MEMORY-V01_20261203_135156.md`; raw per-episode data `results/raw/M08-SYNTHETIC-TEXT-MEMORY-V01_20261203_135156.json`; graph `results/plots/M08-SYNTHETIC-TEXT-MEMORY-V01_20261203_135156.svg`; config `experiment_configs/m08_synthetic_text_memory_v01.json`; parser design `architectures/experimental/text_event_parser_v01.md`; leaderboard `results/leaderboard/language_bridge.csv`.

Next: repeat with the update density and shifting-noise schedule from V20/V22, paired text streams, and add full score-gradient BRN. Expand parser training with varied wording, then add a small Transformer text parser or Transformer-only transcript QA model on identical streams. Keep parsing errors, memory retrieval, parser training cost, memory state and end-to-end runtime separate.


## Latest cycle — 2026-12-03 — M08 text bridge V02

V02 used 4 contexts × 12 subjects × 3 relations (144 slots), 64 values, 720 updates/episode, revision 0.25, and an observation-noise shift 0.15→0.40 halfway through. Three seeds, 32 episodes/seed. Initial noise estimate 0.275 matches the schedule mean. The 41,507-parameter bidirectional-GRU parser trained on 16,000 examples/seed across six fact and six query templates, including the V01 held-out phrase forms. New held-out templates were evaluated separately. The V01 and V02 test streams are distinct; parser held-out scores across versions are not a causal paired comparison.

On familiar templates with exact or neural parsing (both 100% field accuracy), last-write scored 0.61661 ± 0.00296, sparse BRN 0.65278 ± 0.00832, and full score-gradient BRN 0.65379 ± 0.00810. Paired sparse-minus-last-write was +0.03617 ± 0.00651; full-minus-sparse +0.00101 ± 0.00098. Sparse BRN used 2,370 B estimated state, versus 17,850 B last-write and 37,217 B full BRN. Memory processing was 0.00739 s/episode vs 0.00172 last-write and 0.02069 full BRN. Thus BRN gained accuracy and state over last-write on this synthetic shifting-noise text stream, while remaining about 4.3× slower; sparse BRN was about 2.8× faster than full BRN with nearly tied accuracy on three seeds.

With the learned parser on new held-out templates, field accuracy was 0.95840 ± 0.01550. Last-write scored 0.38788 ± 0.00479, sparse BRN 0.41131 ± 0.00861, and full BRN 0.41175 ± 0.00888. Paired sparse-minus-last-write was +0.02344 ± 0.00604; full-minus-sparse +0.00043 ± 0.00038. Parser field errors still sharply lowered exact-answer accuracy. This does not establish a natural-language or LLM benefit.

V02 artifacts: report `experiments/milestone_08/M08-SYNTHETIC-TEXT-MEMORY-V02_20261203_140558.md`; raw `results/raw/M08-SYNTHETIC-TEXT-MEMORY-V02_20261203_140558.json`; plot `results/plots/M08-SYNTHETIC-TEXT-MEMORY-V02_20261203_140558.svg`; config `experiment_configs/m08_synthetic_text_memory_v02.json`; parser note `architectures/experimental/text_event_parser_v02.md`; cumulative language bridge board `results/leaderboard/language_bridge.csv`.

Next: add a small Transformer direct transcript-answer control and a Transformer plus learned extraction/BRN path on the identical generated text. Keep last-write/full BRN controls; isolate parsing and retrieval errors.


## Latest cycle — 2026-12-03 — M08 Transformer text/memory V01

A 3-seed CPU run compared (a) a Transformer directly answering from the most recent 96 fact statements plus each query and (b) a separately trained Transformer sentence extractor feeding full-stream online memory. Last-write and full score-gradient BRN controls were included. The memory paths saw all 720 updates; direct QA saw only a recent window, so this is not an equal-context or equal-compute comparison. Test uses 8 episodes/seed/wording and 24 paired sampled queries per episode. A first full-144-query attempt was stopped before producing results due CPU cost; no data from that attempt are reported.

On familiar wording, corrected fact-field parse accuracy was 0.99996 +/- 0.00004 and query-key accuracy 1.000; last-write answer accuracy 0.60590 +/- 0.02460, sparse BRN 0.66493 +/- 0.02101, full score-gradient BRN 0.66840 +/- 0.02407. Paired sparse-minus-last-write was +0.05903 +/- 0.04178; full-minus-sparse +0.00347 +/- 0.00301. Estimated state: 17,836 B last-write, 2,370 B sparse, 37,217 B full. Processing per episode: 0.0008, 0.0073, and 0.0232 s respectively.

On held-out wording, corrected relevant parse accuracy was 0.89877 +/- 0.05800 (fact fields 0.90068 +/- 0.05828; query keys 0.82234 +/- 0.05743); last-write 0.24653 +/- 0.10417, sparse BRN 0.24826 +/- 0.11215, full BRN 0.25347 +/- 0.11215. Paired sparse-minus-last-write +0.00174 +/- 0.01311; this is no meaningful observed gain. Direct QA Transformer scored 0.02083 +/- 0.03608 (chance 1/64=0.015625), with final train loss 4.05–4.08 vs ln(64)=4.159. It did not learn useful recall under this small training budget. Its window-oracle latest-value accuracy was 0.27778, so its 96-update context is materially constrained; the memory systems process the full 720. QA model had about 140k parameters and took 218–248 seconds to train per seed. The event parser had 34,499 parameters and trained in 43–45 seconds/seed. The high CPU cost reflects repeated context attention for each query. This is not evidence BRN beats a capable Transformer.

Artifacts: report `experiments/milestone_08/M08-TRANSFORMER-TEXT-MEMORY-V01_20261203_145120.md`; raw `results/raw/M08-TRANSFORMER-TEXT-MEMORY-V01_20261203_145120.json`; graph `results/plots/M08-TRANSFORMER-TEXT-MEMORY-V01_20261203_145120.svg`; config `experiment_configs/m08_transformer_memory_v01.json`; architecture detail `architectures/experimental/text_transformer_v01.md`; leaderboard `results/leaderboard/language_bridge_transformer.csv`.

Next: optimize direct QA by encoding each episode context once and reusing it across queries, increase supervised training episodes and test seeds, and track latest-window coverage. In parallel improve held-out parser generalization. Keep same-stream last-write/full/sparse BRN controls and separate text extraction from memory retrieval.


### Parser metric clarification

A post-run deterministic parser re-evaluation corrected the parse metric to exclude the undefined value field on query utterances. This did not change any model predictions, answers, or memory scores. Familiar fact-field parsing was 0.99996 +/- 0.00004 and query-key parsing 1.000. Held-out fact-field parsing was 0.90068 +/- 0.05828; held-out query-key parsing was 0.82234 +/- 0.05743; combined relevant parse accuracy was 0.89877 +/- 0.05800. Corrected measurements and per-episode metrics are stored in the V01 raw JSON under `parser_metric_correction` and each episode row. Reproduce the parser-only recalculation with `scripts/recompute_transformer_parser_metrics_v01.py`.


## Latest cycle — 2026-12-03 — M08 full-context reader V02–V04

V02 removed V01's 96-update context restriction by caching all 720 sentence-event representations; direct QA stayed near 1/64 chance. V03 expanded supervision to 128 training episodes × 96 questions (12,288 QA examples per seed) and still did not learn useful recall: 1.736% ± 1.040% familiar, 1.505% ± 0.804% held-out, vs 1.5625% chance. Training loss improved only modestly, and validation stayed near chance.

V04 tested a different reader representation: the frozen Transformer parser's predicted context/subject/relation/value fields plus event order were embedded and cross-attended over the full 720-event history. Three seeds [24101, 24117, 24129], 128 training episodes × 96 queries, 12 epochs. Parser fields were shared with memory controls; the reader received no evaluator labels. Familiar parser field accuracy was 99.944%, yet the reader reached only 1.852% ± 0.723%; held-out was 1.736% ± 0.919% (parser relevant fields 89.16%, query keys 77.35%). The reader has 97,088 parameters. Train loss fell 4.278→3.430 on seed 24101, but best validation stayed around 2.0–2.1%. Therefore the structured-field representation hypothesis did not solve the optimization/supervision issue.

Same-stream V04 memory controls: familiar exact accuracy last-write 64.81% ± 2.44%, sparse BRN 65.39% ± 0.87%, full score-gradient BRN 65.97% ± 0.92%. Held-out wording: 22.34% ± 10.59%, 20.37% ± 12.33%, 20.25% ± 12.71%, respectively. Sparse BRN used 2,370 B estimated state vs last-write 17,864 B, but was slower to update (0.00633 vs 0.00116 s/episode); full BRN used 37,217 B and 0.01734 s/episode. This is not a claim against a capable trained Transformer, as the learning procedures differ.

**Next:** diagnose training signal before another direct-reader representation change. Compare terminal-only and interleaved auxiliary-probe supervision on matched training streams, but evaluate on untouched delayed-query episodes with no test-label probes. Validate Transformer learning independently on a conventional synthetic grammar/QA task. Do not make a Transformer/BRN superiority claim from these runs.

V04 report: `experiments/milestone_08/M08-TRANSFORMER-STRUCTURED-MEMORY-V04_20261203_153415.md`; raw: `results/raw/M08-TRANSFORMER-STRUCTURED-MEMORY-V04_20261203_153415.json`; graph: `results/plots/M08-TRANSFORMER-STRUCTURED-MEMORY-V04_20261203_153415.svg`; config: `experiment_configs/m08_transformer_memory_v04.json`; architecture: `architectures/experimental/structured_event_transformer_v01.md`. The V02–V04 cumulative board is `results/leaderboard/language_bridge_full_context.csv`.


## Latest cycle — 2026-12-03 — M08 recurrent training signal V01/V02

Tested whether interleaved answer probes fix recurrent delayed recall. An audit caught a V01 budget bug: terminal mode got 24 labels/episode and probe mode 96. Those artifacts are retained but invalid for a matched-budget conclusion. Corrected V02 uses exactly 96 labels/episode in both schedules (96 terminal or 24 at each of four prefixes), three seeds, 96 training episodes/seed, 8 epochs. Test remains final-only with no probes.

The 71,904-parameter GRU scored 1.736% in both terminal and probe conditions; chance is 1.5625%. Paired probe-minus-terminal was 0.0000 ± 0.0092. Thus intermediate supervision did not help in this setup. Last-write reached 61.00% ± 4.11%; sparse BRN 63.77% ± 3.65%; full score-gradient BRN 63.89% ± 2.62% on the same test streams. Do not call this a fair trainable-model win: model and online memory controls have different learning/compute regimes.

Next: directly test the representational bottleneck by comparing 96-dimensional recurrent compression against explicit addressable state, with matched input stream and transparent parameter/state/runtime accounting. V02 report/raw/plot: `experiments/milestone_08/M08-RECURRENT-PROBE-CURRICULUM-V02_20261203_155756.md`, `results/raw/M08-RECURRENT-PROBE-CURRICULUM-V02_20261203_155756.json`, `results/plots/M08-RECURRENT-PROBE-CURRICULUM-V02_20261203_155756.svg`. Architecture: `architectures/experimental/probe_supervised_recurrent_v01.md`. V01 correction is attached to its report and raw JSON.


## Latest cycle — 2026-12-03 — M08 learned addressable memory V01/V02

**Goal and predeclared pass rule:** Test whether a learned per-relation state table improves delayed recall over a GRU under the same data, labels, optimizer, episode count, epochs, validation rule, and test streams. Pass rule: +10 percentage points average over GRU and positive gains on every seed.

The 32-value slot model updates only the addressed one of 144 relations with a shared GRUCell. It has 11,552 parameters and 18,432 B state. The baseline GRU has 71,904 parameters and 384 B state. Both learned systems received 96 training episodes/seed × 96 final query labels, eight epochs, AdamW 0.001. Test is 12 delayed-query episodes/seed × 24 questions; the online controls see those same held-out streams.

V01 on seeds [26101, 26117, 26129]: addressable 57.18% ± 3.87%, GRU 1.97% ± 0.72%; paired gain +55.21 ± 3.87 points, positive on each seed. V02 independently reproduced with fresh seeds [27103, 27109, 27127]: addressable 57.87% ± 3.82%, GRU 1.27% ± 0.53%; paired gain +56.60 ± 3.35 points, positive on each seed. The predeclared criterion passed twice. Across all six seed means: addressable 57.52% ± 3.46%; GRU 1.62% ± 0.68%.

Comparison across six seeds: last-write 60.76% ± 2.85%, sparse BRN 64.41% ± 3.52%, full score-gradient BRN 64.18% ± 3.30%. Addressable did not beat these online references. It uses 18,432 B state and 0.186–0.194 s inference/episode, vs sparse BRN 2,370 B and 0.0060–0.0061 s. The learned addressable model also trained slower than GRU (118–120 vs 77–81 s/seed), despite fewer parameters. The narrow win is against the matched trainable GRU representation on this task, not an overall efficiency win.

**Next:** optimize the slot update path while preserving exactly the same predictions, then scale the relation-key universe and test noisy keys. If the optimized version retains accuracy, rerun on fresh seeds and compare a differentiable addressable-memory baseline. The result is synthetic structured-event recall, not language or LLM evidence.

V01 report/raw/graph: `experiments/milestone_08/M08-ADDRESSABLE-MEMORY-V01_20261203_163919.md`, `results/raw/M08-ADDRESSABLE-MEMORY-V01_20261203_163919.json`, `results/plots/M08-ADDRESSABLE-MEMORY-V01_20261203_163919.svg`. Fresh V02 reproduction: `experiments/milestone_08/M08-ADDRESSABLE-MEMORY-V02-FRESH-SEEDS_20261203_165036.md`, `results/raw/M08-ADDRESSABLE-MEMORY-V02-FRESH-SEEDS_20261203_165036.json`, `results/plots/M08-ADDRESSABLE-MEMORY-V02-FRESH-SEEDS_20261203_165036.svg`.


## Latest cycle — 2026-12-03 — M08 addressable training-scale V03

Asked whether 24 training epochs (vs 8 in V01/V02) could close the addressable model's gap to BRN. V03 used three fresh seeds [28103, 28109, 28127], 96 training episodes × 96 labels, and matched the GRU's data/optimizer/epoch/checkpoint budget.

Results: addressable 59.03% ± 4.00%, GRU 1.27% ± 0.20%, last-write 59.26% ± 2.46%, sparse BRN 64.70% ± 2.56%, full BRN 65.51% ± 1.78%. Addressable-minus-sparse was -5.67 ± 2.89 percentage points and negative on every seed, so the predeclared goal of beating sparse BRN was **not met**. Addressable almost tied last-write in mean accuracy but was slower and used slightly more estimated state. It trained ~350 s/seed, used 18,432 B state, and inferred in ~0.185 s/episode; sparse BRN used 2,370 B and ~0.006 s. Validation averaged 65.16% ± 5.06%, above held-out test accuracy; more epochs did not close the BRN gap.

**Reporting correction:** the first V03 report generator accidentally evaluated the primary criterion against GRU instead of sparse BRN. The raw measurements are unchanged. The corrected report/raw now show the predeclared criterion as false; original raw output preserved with `_AS_REPORTED_BEFORE_CORRECTION`. The runner has been fixed to compute all paired comparisons and honor the configured primary baseline.

**Next:** keep BRN as the winner on this benchmark; do not keep increasing epochs blindly. Probe corrupted/noisy key fields and newly introduced relations, where learned state may offer capabilities not tested by the current clean finite-key setup. Preserve GRU, last-write, and BRN controls.

V03 report/raw/graph: `experiments/milestone_08/M08-ADDRESSABLE-MEMORY-V03-TRAINING-SCALE_20261203_173142.md`, `results/raw/M08-ADDRESSABLE-MEMORY-V03-TRAINING-SCALE_20261203_173142.json`, `results/plots/M08-ADDRESSABLE-MEMORY-V03-TRAINING-SCALE_20261203_173142.svg`.


## Resume point — 2026-12-03 — First BRN + decoder bridge

The current research direction is the user's request to investigate building blocks for a language model using BRN. A publication-style achievement document should be written only after a substantial result is confirmed with fresh seeds. The experiment below is documented independently but is not presented as an achievement.

M08-BRN-LANGUAGE-BRIDGE-V01 expanded each event into five tokens (487 positions). The CPU run lasted several minutes without finishing its first seed or saving checkpoints; it was stopped as a resource failure. It produced no benchmark result.

M08-BRN-LANGUAGE-BRIDGE-V02 used one compositional event embedding per observation (102 positions). Three paired seeds compared the same one-layer, width-32 causal decoder in direct, last-write, and sparse-BRN conditions. Each decoder has 19,264 parameters. Training used 128 episodes/seed and eight epochs; test used 288 queries/seed from fresh episodes.

| Condition | Answer accuracy | Retrieval accuracy | Train seconds/seed | Estimated memory | Memory processing/episode |
|---|---:|---:|---:|---:|---:|
| Direct decoder | 4.05% ± 1.78 pp | — | 8.91 | 0 B | 0 |
| Last-write | 15.97% ± 13.77 pp | 56.94% | 8.60 | 4,237 B | 0.000067 s |
| Sparse BRN | 15.39% ± 14.57 pp | 57.52% | 8.58 | 858 B | 0.000513 s |

Paired BRN-minus-direct gains: +7.64, 0.00, +26.39 pp; mean +11.34 ± 13.58 pp. The predeclared rule (at least +10 pp mean and positive on every seed) failed because one seed tied. BRN-minus-last-write averaged -0.58 pp. BRN state was estimated smaller, but memory processing was about 7.7 times slower. The decoder-alone result is near the 3.125% uniform chance level for 32 values; variability is high.

This is a synthetic symbolic interface result only. It does not establish natural-language understanding, corpus perplexity gains, or LLM performance. Full report: `experiments/milestone_08/M08-BRN-LANGUAGE-BRIDGE-V02_20261203_175857.md`; raw results, graph, config, and design are linked in that report. Continue by validating decoder learning on an easier contextual pattern, then test decoder-requested subject/relation lookup with BRN and last-write controls. Add text only when the synthetic interface learns reliably.

## Latest cycle — 2026-12-03 — Decoder copy-path improvement, two-block confirmation

A trainable one-scalar copy path adds the retrieved value to the matching answer logit. Across the initial five seeds, BRN+copy improved over plain BRN by +10.49 pp and was positive on every seed. Fresh confirmation on five disjoint seeds improved by +22.36 pp, positive on all five. Across all ten seeds the paired gain was +16.42 ± 12.44 pp, positive on all ten.

Combined mean answer accuracy: direct decoder 3.23% ± 0.90 pp; last-write 35.49% ± 20.31 pp; BRN 33.58% ± 19.86 pp; last-write+copy 50.94% ± 10.26 pp; BRN+copy 50.00% ± 10.69 pp. Last-write+copy also improved on plain last-write by +15.45 ± 11.51 pp paired, positive on all ten. BRN+copy did not beat last-write+copy (-0.94 ± 5.88 pp paired). BRN uses an estimated 858 B memory state versus about 4,260 B last-write, with about 7.3× slower memory processing.

This is a replicated memory-to-decoder interface improvement on synthetic structured recall, not evidence BRN is a better memory or an LLM result. The copy route helped both memory types. RNN/GRU/LSTM and language-model baselines were not trained on this exact task.

Artifacts: standalone reader-facing report `docs/reports/2026-12-03_Learning-to-Copy-from-Relational-Memory.md`; architecture note `architectures/experimental/decoder_memory_copy_path_v01.md`; aggregate JSON `results/processed/M08-BRN-COPY-GATE-10SEED-AGGREGATE.json`; graph `results/plots/M08-BRN-COPY-GATE-10SEED-20261203.svg`; initial and confirmation raw/report files under `M08-BRN-LANGUAGE-BRIDGE-V03-COPY-GATE` stems.

**Next:** expose BRN retrieval confidence and test a confidence-conditioned copy route against the fixed-scalar path, plain BRN, last-write, and direct decoder. Then add a learned text-to-relation parser.

### Why BRN+copy slightly trails last-write+copy — per-query audit

The pooled paired difference is small: BRN+copy minus last-write+copy is -0.94 ± 5.88 percentage points across ten seeds, with five positive and five negative seed differences. This is not a stable BRN disadvantage. BRN's retrieval itself was slightly more accurate (62.22% vs 60.90%). Among queries where retrieval was correct, however, the decoder produced the correct answer 80.08% of the time with BRN and 83.01% with last-write. When retrieval was wrong, the answer was almost always wrong for both (0.46% vs 0.98%). Thus the decoder's use of correct BRN retrievals is about 2.93 points weaker; the higher BRN retrieval rate offsets most of that difference.

An exact replay of 2,880 BRN test queries reproduced every stored BRN retrieval. BRN confidence is informative but not calibrated perfectly: for 1,279 high-confidence queries (posterior >0.9), retrieval accuracy was 87.33%; in the 0.5–0.6 bin, 1,024 queries had 49.12% accuracy. Decile expected calibration error was 0.072. This supports the next focused test: condition copy strength on BRN posterior confidence and ask whether BRN can surpass last-write+copy, rather than moving to text yet. Diagnostic script: `scripts/analyze_m08_brn_copy_gate_confidence.py`; raw audit: `results/processed/M08-BRN-COPY-GATE-CONFIDENCE-DIAGNOSTIC.json`.



## Resume point — 2026-12-04 — Confidence-aware BRN routing confirmed

The ultimate objective is now explicit: build a trainable model that generates coherent language. Synthetic relational recall is an intermediate systems test, not the end goal.

M08-BRN-CONFIDENCE-COPY-V01 tested query-dependent copy strength alpha(c)=softplus(w0+w1*logit(c)) against a learned global BRN copy, last-write copy, plain BRN, and direct decoder. Ten-seed discovery: confidence BRN 59.41%, global BRN copy 50.00%, last-write copy 50.94%. Fresh five-seed confirmation: 60.07%, 47.22%, and 48.19%, respectively. Paired confirmation gains were +12.85 pp over global BRN (4/5 positive) and +11.88 pp over last-write (5/5 positive); both predeclared thresholds passed. Across all 15 paired seeds, confidence BRN averaged 59.63% ± 3.44 pp; global BRN copy 49.07% ± 11.28 pp; last-write copy 50.02% ± 10.06 pp; plain BRN 32.06% ± 20.83 pp; direct 3.19% ± 0.90 pp. Confidence BRN exceeded global BRN copy by +10.56 ± 9.48 pp (13/15 wins) and last-write copy by +9.61 ± 8.78 pp (13/15).

Analysis correction: initial runner applied 10-seed discovery win thresholds to the five-seed confirmation. Correct fresh-block rule was 4/5 wins and ≥2 pp mean for both comparisons. The corrected flag passes; prior raw preserved as `_AS_REPORTED_BEFORE_CRITERION_CORRECTION.json`; measurements unchanged. An earlier parameterization-mismatch pilot stopped before result files and is excluded.

This is a confirmed win on the specified synthetic relational-recall task, not a language-generation result or a universal BRN win.

Artifacts: standalone reader report `docs/reports/2026-12-04_Confidence-Aware-Relational-Memory-Routing.md`; design `architectures/experimental/brn_confidence_copy_path_v01.md`; aggregate `results/processed/M08-BRN-CONFIDENCE-COPY-15SEED-AGGREGATE.json`; graph `results/plots/M08-BRN-CONFIDENCE-COPY-15SEED-20261204.svg`; block reports in `experiments/milestone_08/`.

Next: validate confidence routing on a second memory-task family, then connect a learned text-to-relation parser. After that, train and evaluate a small character/byte causal language model against RNN, GRU, and Transformer baselines.


### Diagnostic follow-up — why the associative benchmark was a near tie

Replayed all 2,880 test queries and separated memory retrieval by event history. For 623 unseen keys, both memories had 0% retrieval accuracy. For 806 seen keys with no true revision and a clean final event, BRN was 93.1% vs last-write 100%. For 763 keys with a true revision and a clean final event, BRN was 68.9% vs last-write 100%. For 688 keys with a corrupt final observation, BRN recovered truth 35.8% of the time; last-write was 0% by construction. Thus BRN suppresses some transient corruption but often keeps stale values after real revisions. Confidence separation is weaker here too: posterior >0.9 (1,444 queries) yielded 80.3% retrieval accuracy; confidence 0.5–0.6 (653 queries) yielded 43.6%.

This diagnosis suggests the next representation change: keep a stable value and provisional candidate, accumulate evidence for repeated changes, and only commit when the candidate is corroborated. Test with explicitly repeated revision evidence and one-off corruptions; retain BRN, last-write, and confidence-copy controls. Diagnostic graph: `results/plots/M08-BRN-ASSOCIATIVE-RETRIEVAL-DIAGNOSTIC_20261204.svg`; replay code: `scripts/analyze_m08_associative_retrieval_failures.py`.


## Latest cycle — 2026-12-04 — Stable-plus-provisional event memory test

Implemented the next proposed memory rule by comparing packed event confirmation at support thresholds 2 and 3, plus existing adaptive event V09, against sparse BRN V11 and last-write. The independent associative task had 64 keys, 16 values, 512 updates/episode, and five profiles varying true revisions and transient corruption; five seeds × 40 episodes/profile.

Threshold-2 event memory failed its predeclared goal. At high noise with balanced revisions it scored 47.53% ± 0.82%, vs last-write 60.87% ± 1.43% and sparse BRN 63.65% ± 0.36%; paired threshold-2 minus last-write was -13.34 pp, negative on all five seeds. Low-noise balanced revision: 73.28% vs 94.80% last-write/BRN (-21.52 pp). Threshold 3 was worse. AEM V09 tied last-write at low/moderate noise and scored 59.84% at high balanced noise. One favorable regime: high noise + slow revision (0.10 revision, 0.40 noise), threshold-2 scored 70.34% vs last-write 59.76% (+10.59 pp), but BRN led at 75.56%.

Interpretation: simple support counting delays legitimate revisions too much and loses to BRN. Stable-plus-provisional state has a narrow tradeoff under slow change/high corruption, not a general improvement. State estimates: last-write 8,150 B; BRN 1,250 B; threshold-2/3 786 B; AEM 747 B. BRN update was 3.1–3.6 ms/episode vs last-write ~0.30 ms; event methods ~0.49–0.55 ms.

Report: `experiments/milestone_03/M08-EVENT-CONFIRM-MEMORY-V01_20261204.md`; raw: `results/raw/M08-EVENT-CONFIRM-MEMORY-V01_20261204_123756.json`; graph: `results/plots/M08-EVENT-CONFIRM-MEMORY-V01_20261204.svg`; config/runner in `experiment_configs/` and `scripts/`; comparison table `results/leaderboard/event_revision_noise.csv`.

Next: replace a fixed support threshold with a revision-aware sequential evidence rule that accounts for key revisit interval. Keep BRN and last-write controls.


## Latest cycle — 2026-12-04 — Per-key revision evidence did not improve memory

Tested a stable-plus-provisional state with log-likelihood evidence at odds thresholds 1, 3, and 10 against last-write, sparse BRN V11, fixed two-hit event confirmation, and adaptive event V09. The paired synthetic setup used 5 seeds × 40 episodes for each of five revision/noise profiles; each episode contained 64 keys, 16 values, and 512 updates.

The predeclared criterion failed. On high-noise/slow-revision streams, odds-3 scored 70.34% ± 0.81%, exactly matching fixed two-hit confirmation; paired gain was 0.00 pp with 0/5 positive seeds. Sparse BRN scored 75.56% ± 0.76%, 5.22 pp higher. In high-noise/balanced-revision streams, odds-3 scored 47.53% ± 0.82%, below last-write at 60.87% ± 1.43% and BRN at 63.65% ± 0.36%. Odds thresholds 1 and 3 matched each other/fixed confirmation across profile means. Threshold 10 reduced accuracy in four profiles by delaying commits. Thus this likelihood formulation failed to improve the representation.

The method used 1,209 B estimated state and about 0.6–0.7 ms update time per episode; sparse BRN used 1,250 B and about 3.3–3.6 ms, while last-write used about 8,150 B and 0.3 ms. These are implementation-specific state estimates and CPU microbenchmarks, not peak process memory or a neural sequence comparison. No RNN/GRU/LSTM baseline was tested in this associative-memory experiment.

Report: `experiments/milestone_03/M08-REVISION-EVIDENCE-MEMORY-V01_20261204.md`; raw: `results/raw/M08-REVISION-EVIDENCE-MEMORY-V01_20261204_124445.json`; graph: `results/plots/M08-REVISION-EVIDENCE-MEMORY-V01_20261204.svg`; runner/config and architecture are in `scripts/`, `experiment_configs/`, and `architectures/experimental/`. Results appended to `results/leaderboard/event_revision_noise.csv`.

Decision: retain as a negative result. Next analytically validate the likelihoods against the actual generator, then stratify candidate evidence by revisit interval and candidate age. Test calibrated evidence with priors estimated from training streams only, on fresh seeds, keeping last-write, fixed confirmation, and sparse BRN controls.


## Latest cycle — 2026-12-04 — Exact event-posterior memory

Creative redesign: replaced the single provisional-value likelihood rule with a full categorical posterior over each key's latent value, applying the generator's revision transition and corruption emission separately. Compared exact posterior with known-rate sparse BRN V10, online-rate BRN V11, two-hit event confirmation, and last-write on five fresh seeds × 40 episodes across each of five profiles (64 keys, 16 values, 512 updates).

Predeclared primary criterion failed: high-noise/balanced-revision accuracy was 64.09% ± 0.78% exact vs 63.69% ± 0.80% known-rate sparse BRN (+0.40 pp; 5/5 paired seeds positive), below the required +2 pp. Low-noise guard was tied. Secondary slow-revision/high-noise profile was a stronger signal: exact posterior 77.90% ± 0.83% vs BRN 74.79% ± 1.12% (+3.11 pp; 5/5 seeds). At high-noise balanced revision: last-write 60.42%, online BRN 62.68%, two-hit 46.91%.

The gain costs resources: exact posterior 4,297 B and 3.15 ms/episode on high-noise balanced, versus sparse BRN 1,250 B/2.06 ms and last-write 8,149 B/0.26 ms. Slow-profile timing was 3.71 ms exact vs 2.43 ms BRN. This does not establish an all-dimension win. No RNN/GRU/LSTM or language model was run; this remains a synthetic associative-memory experiment.

Artifacts: report `experiments/milestone_03/M08-EXACT-EVENT-POSTERIOR-MEMORY-V01_20261204.md`; raw result `results/raw/M08-EXACT-EVENT-POSTERIOR-MEMORY-V01_20261204_125152.json`; graph `results/plots/M08-EXACT-EVENT-POSTERIOR-MEMORY-V01_20261204.svg`; implementation/config/runner in corresponding `architectures/`, `experiment_configs/`, and `scripts/` paths; leaderboard `results/leaderboard/exact_event_posterior.csv`. CPU: Intel Core i7-8665U @ 1.90 GHz, Python 3.13.4, CPU-only.

Decision: keep this as an exact reference, not a replacement. The slow-revision gain deserves a fresh-seed confirmation plus an independent small dynamic-programming calculation. If confirmed, investigate sparse posterior compression to recover BRN's storage/runtime advantages; otherwise retain the result as profile-specific. Then progress toward a learned text-to-relation interface and language modeling only after the memory mechanism is reproducible.


## Latest cycle — 2026-12-04 — Exact posterior confirmed; top-K memory compression

Fresh confirmation used five untouched seeds on high-noise/slow-revision and high-noise/balanced profiles. Exact posterior reached 78.60% ± 2.06% on slow revision versus 75.91% ± 1.79% for known-rate sparse BRN, +2.70 pp and positive on all five seeds. Combined with the initial block, the paired gain is +2.90 ± 0.57 pp across 10 seeds, 10/10 positive. A separate matrix-form recurrence matched exact filter state within 2e-6 across seven observations.

Compression preserved top-K exact probabilities plus uniform residual mass. Top-2: 76.88% ± 1.80%, 1,234 B, 5.58 ms/episode; top-4: 78.55% ± 2.04%, 1,874 B, 7.13 ms; dense exact: 78.60% ± 2.06%, 4,297 B, 5.52 ms; sparse BRN: 75.91%, 1,250 B, 3.71 ms. Top-4 retains accuracy with 56% less estimated memory but is slower. Top-2 approximates BRN storage and has a small (+0.19 pp) mean accuracy edge that is not decisive. Compression did not improve speed. A first timed pass included an invariant check in the compressed update loop and is preserved, but corrected timing is from raw `M08-EXACT-POSTERIOR-CONFIRM-COMPRESS-V02_20261204_125954.json`, where checks run separately.

The exact model's task-specific accuracy improvement is now reproduced across ten paired seeds. It does not demonstrate a universal win, neural sequence-model superiority, or language generation. No RNN/GRU/LSTM baseline was included.

Report: `experiments/milestone_03/M08-EXACT-POSTERIOR-CONFIRM-COMPRESS-V02_20261204.md`; graph: `results/plots/M08-EXACT-POSTERIOR-CONFIRM-COMPRESS-V02_20261204.svg`; raw: `results/raw/M08-EXACT-POSTERIOR-CONFIRM-COMPRESS-V02_20261204_125954.json`; architecture: `architectures/experimental/compressed_event_posterior_memory_v02.md`; leaderboard: `results/leaderboard/posterior_compression.csv`.

Next: optimize compressed update execution and compare at equal state/equal runtime budgets. Then vary value count, key revisit frequency, and unknown-rate settings before connecting this memory to text.


## Latest cycle — 2026-12-04 — Low-allocation compressed posterior V0.3

Rewrote the compressed top-K update around its algebraic structure: only the old K retained categories and current observation need explicit updates; all remaining categories share residual probability. The implementation avoids V-wide scans, dictionaries, and sets. On fresh paired streams (5 seeds × 40 episodes, high-noise/slow-revision), V0.3 exactly matched V0.2 predictions on 300-event deterministic replay and preserved all seed-level benchmark accuracies.

V0.3 top-2: 76.27% ± 0.54%, 1,234 B, 3.66 ms/episode vs V0.2 76.27%, 1,234 B, 5.31 ms (31.1% faster). V0.3 top-4: 78.04% ± 0.52%, 1,874 B, 4.81 ms vs V0.2 78.04%, 1,874 B, 6.72 ms (28.4% faster). Sparse BRN V10 scored 75.55% ± 0.94%, 1,250 B, 3.34 ms; exact posterior scored 78.13% ± 0.51%, 4,297 B, 4.99 ms; last-write was 60.47% ± 1.47%, 8,151 B, 0.44 ms. Top-2 averaged +0.72 pp vs BRN (4/5 seed wins); top-4 +2.49 pp (5/5), with higher time than BRN for top-4.

This meets the implementation speed-up target while preserving predictions. It does not beat simple last-write on speed, nor establish a general architectural win. Report/raw/graph/config/runner and V0.3 architecture note: `experiments/milestone_03/M08-FAST-COMPRESSED-POSTERIOR-V03_20261204.md`, `results/raw/M08-FAST-COMPRESSED-POSTERIOR-V03_20261204_130629.json`, `results/plots/M08-FAST-COMPRESSED-POSTERIOR-V03_20261204.svg`, `experiment_configs/m08_fast_compressed_posterior_v03.json`, `scripts/run_m08_fast_compressed_posterior_v03.py`, `architectures/experimental/compressed_event_posterior_memory_v03.py`.

Next: profile remaining work and optimize further; compare equal-state/equal-time budgets on both slow-revision and balanced-revision streams. Keep exact posterior, BRN, last-write, and event confirmation controls.


## Latest cycle — 2026-12-04 — Top-2 matched-budget comparison passes

Predeclared fresh-seed test compared top-2 V0.3 with last-write, known-rate BRN V10, online BRN V11, two-hit memory, exact posterior, and top-4 V0.3. It used 10 fresh seeds × 30 episodes over high-noise/slow-revision and high-noise/balanced-revision streams. Timing used three interleaved passes with data/event creation outside the timed region.

On slow revisions, top-2 scored 76.13% ± 0.79 pp vs sparse BRN 75.12% ± 1.01 (+1.005 pp paired; SD 0.476; positive all 10 seeds), exact 78.04%, and last-write 59.62%. Top-2 used 1,234 B vs BRN 1,250 B and median update time 3.185 vs 3.014 ms (1.057×). On the balanced guard, top-2 was 63.36% vs BRN 63.23% (+0.125 pp). Thus all predeclared criteria passed: ≥1 pp mean gain, ≥8/10 positive seeds, ≤1 pp guard regression, ≤1,500 B, and ≤1.15× runtime.

Top-4 scored 77.86% slow-revision accuracy (+2.73 pp vs BRN, 10/10 seeds) but uses 1,874 B and 4.411 ms, beyond top-2's budget. The win for top-2 is a replicated candidate result in a defined synthetic memory regime, not a general architecture claim; balanced-profile difference is small, and RNN/GRU/LSTM/Transformer were not included.

Report: `experiments/milestone_03/M08-TOP2-MATCHED-BUDGET-V01_20261204.md`; raw: `results/raw/M08-TOP2-MATCHED-BUDGET-V01_20261204_131259.json`; graph: `results/plots/M08-TOP2-MATCHED-BUDGET-V01_20261204.svg`; config/runner in `experiment_configs/` and `scripts/`; leaderboard rows in `results/leaderboard/posterior_compression.csv`.

Next: fresh-seed reproduction plus a different key-sampling regime, followed by unknown-rate evaluation. Keep the predeclared thresholds fixed.


## Latest cycle — 2026-12-04 — Top-2 V0.3 survives Zipf-skewed key access

Fresh 10-seed × 30-episode comparison changed key sampling from uniform to Zipf α=1.1, preserving rates, event budget, methods, and predeclared criteria. All methods saw the same streams; coverage averaged ~91%. On high-noise/slow-revision streams, top-2 reached 62.59% ± 0.87% vs known-rate sparse BRN 60.07% ± 0.97% (+2.53 ± 1.14 pp paired, 10/10 seeds). Balanced revision: 56.49% ± 1.08% vs BRN 53.87% ± 1.33% (+2.62 ± 0.75 pp). Top-2 used 1,234 B vs 1,250 B, and median update was 2.820 ms vs 2.708 ms (1.041×), passing the unchanged accuracy, guard, state, and runtime criteria. Top-4 approached exact filter but exceeded top-2’s state budget.

Seen-key top-2 accuracy: 68.76% slow and 61.88% balanced, vs BRN 66.01% and 59.00%. This supports the top-2 win under two access regimes, but remains a synthetic associative task with known rates; no neural LM comparison.

Report/raw/graph/config/runner: `experiments/milestone_03/M08-TOP2-ZIPF-CONFIRM-V01_20261204.md`, `results/raw/M08-TOP2-ZIPF-CONFIRM-V01_20261204_131800.json`, `results/plots/M08-TOP2-ZIPF-CONFIRM-V01_20261204.svg`, `experiment_configs/m08_top2_zipf_confirm_v01.json`, `scripts/run_m08_top2_zipf_confirm_v01.py`. Leaderboard rows appended to `results/leaderboard/posterior_compression.csv`.

Next: test unknown revision/noise rates with calibration fitted only on separate training streams, then expand key-skew and value-space size. Keep known-rate results separate.


## Latest cycle — 2026-12-04 — Unknown-rate top-2 with corrected event model

A model audit found a generator/likelihood mismatch: the synthetic generator chooses revision, corruption, or clean repetition as mutually exclusive outcomes. Earlier full-posterior V0.1/top-2 V0.3 math applied revision and observation corruption independently. Their historical paired accuracy numbers remain measured, but V0.1 is not an exact posterior for this generator; correct earlier architecture interpretations in the dated reports. The initial unknown-rate V01 lag estimator also assumed independent channels and failed rate calibration; preserve it as a negative result.

Implemented the correct joint transition-observation posterior (dense and top-2) and a separate unlabeled calibration estimator. It fits lag-1/lag-2 symbol-match probabilities from calibration streams; formulas matched an explicit matrix calculation within 1e-10. Separate calibration data (40 streams/access-profile) estimated rates with maximum absolute error 0.020 across uniform and Zipf α=1.1 access, slow and balanced revision profiles. Evaluation used 10 fresh seeds × 20 episodes per condition. Estimated-rate joint top-2 remained never more than 0.063 pp below its oracle-rate counterpart; the largest absolute difference was 0.071 pp, used 1,234 B, and stayed within 1.2× sparse BRN median update time. All predeclared criteria pass after auditing the state-budget check.

Highlights: estimated joint top-2 76.45% vs oracle joint top-2 76.52% on uniform/slow; 63.48 vs 63.48 uniform/balanced; 63.68 vs 63.61 Zipf/slow; 56.34 vs 56.34 Zipf/balanced. It beat known-rate BRN by +1.15 pp uniform/slow and +3.00 pp Zipf/slow. These are synthetic key-value memory results with a stationary symmetric generator, not language-model evidence.

Report: `experiments/milestone_03/M08-UNKNOWN-RATE-TOP2-V02-JOINT_20261204.md`; corrected raw: `results/raw/M08-UNKNOWN-RATE-TOP2-V02-JOINT_20261204_133246.json`; failed V01 raw: `results/raw/M08-UNKNOWN-RATE-TOP2-V01_20261204_132507.json`; graph: `results/plots/M08-UNKNOWN-RATE-TOP2-V02-JOINT_20261204.svg`; corrected architecture: `architectures/experimental/exclusive_event_posterior_memory_v02.py`; leaderboard appended.

Next: test fewer calibration observations, another Zipf exponent, and a post-calibration change in event rates. Preserve separate calibration/evaluation streams. Re-run top-2 comparisons with the corrected joint event model before attributing past gains to model quality.


## Latest cycle — 2026-12-04 — Calibration sample-size robustness

Swept 1/2/4/8 calibration episodes per seed (five calibration seeds) across uniform, Zipf α=1.1, Zipf α=1.5 access, and slow/balanced high-noise profiles. Each condition reused the same independent 10-seed × 20-episode held-out block across calibration sizes. One episode/seed passed 5/6 conditions; it failed uniform/balanced revision with maximum rate error 0.066. Two episodes/seed (10 calibration streams, 5,120 updates total) passed all 6: worst rate error 0.028, max accuracy loss vs oracle joint top-2 0.18 pp, and state 1,234 B. Four and eight also passed. Zipf α=1.5 coverage was ~69.4–69.8%, vs 100% uniform; report seen-key accuracy separately.

This supports calibration efficiency under stationary rates and three access distributions. Timing was descriptive only. Full report/raw/graph/config/runner under M08-UNKNOWN-RATE-ROBUSTNESS-V03 stems; leaderboard appended.

Next: freeze calibration estimates, shift revision/noise rates during evaluation, and compare frozen estimates with phase-oracle and online adaptation. Report pre-shift and post-shift separately; keep independent calibration/evaluation streams.


## Latest cycle — 2026-12-04 — Online adaptation after rate shifts

Tested four isolated noise/revision shifts under uniform and Zipf α=1.5 access, with separate calibration (5 seeds × 2 episodes) and evaluation (10 fresh seeds × 10 episodes/condition). Top-2 online rate refitting used unlabeled lag moments over a rolling 1,024-event window, refreshed every 256. At the final checkpoint it averaged 79.20% across eight conditions, versus 74.25% frozen top-2, 74.10% BRN V11 online-noise, 73.35% last-write, 80.00% top-2 phase oracle, and 80.80% dense exact phase oracle. Paired gain online vs frozen: +4.95 ± 0.66 pp, 10/10 seeds; vs BRN V11: +5.10 ± 0.70 pp, 10/10. Online rate estimates finished within 0.05 of post-shift truth in all 8 conditions. Pre-shift online-minus-frozen mean was −0.64 pp. Update time was higher: ~58.4 ms/episode online versus ~12.8 ms frozen top-2; state estimates were about 1,234 B for both. Predeclared criteria passed (7/8 within 2 pp phase oracle; 7/8 gained ≥1 pp over frozen; post-rate tolerance 8/8).

Audit trail: a completed initial raw run is preserved but excluded because calibration episodes were accidentally concatenated across independent latent resets, biasing lag moments. The corrected estimator now counts within each episode; corrected raw result is `results/raw/M08-POST-CALIBRATION-RATE-SHIFT-V01_20261204_142537.json`. Another attempt stopped before serialization due missing config thresholds and produced no result. Full report/graph/config/runner in `experiments/milestone_03/M08-POST-CALIBRATION-RATE-SHIFT-V01_20261204.md`, `results/plots/M08-POST-CALIBRATION-RATE-SHIFT-V01_20261204.svg`, `experiment_configs/m08_post_calibration_rate_shift_v01.json`, and `scripts/run_m08_post_calibration_rate_shift_v01.py`.

This is an encouraging adaptation result for this synthetic associative-memory setup, not a language-model or RNN/GRU win. It trades computation for recovery and remains below oracle controls. Next isolate window size and refresh interval on fresh seeds; include repeated rate shifts and compare a Bayesian change-point estimator. Do not advance to text until adaptation latency/cost is better characterized.


## Latest cycle — 2026-12-04 — Repeated rate shifts, window sweep, BOCPD

Ran two three-phase, 1,024-update schedules (noise 0.15→0.45→0.15; revision 0.10→0.35→0.10) under uniform and Zipf α=1.5 access. Separate calibration used 5 seeds ×2 episodes; evaluation used 10 fresh seeds ×4 paired episodes per condition. At +512 after the first shift: phase oracle75.20%, window512/64 73.27%, 512/128 73.10%, BOCPD73.00%, frozen top-2 67.46%, BRN V11 67.32%, last-write66.84%. 512/64 paired gain vs frozen+5.81±1.18pp (10/10 seeds), vs BRN+5.95±1.36pp, vs last-write+6.44±1.48pp. But it cost233.71ms/episode vs125.78ms for512/128, for only+0.17pp; 512/128 is the sweep balance. BOCPD rate means were within tolerance4/4 but accuracy within2pp of phase oracle only2/4, failing its predeclared criterion. State5,301B (4.30× top-2), ~121ms/episode. At return-to-baseline, frozen estimates catch up by design.

Timing audit: final raw stores direct episode times; earlier repeated-shift pass with per-event field is preserved and superseded. Earlier single-shift report/table/leaderboard were corrected from a derived raw; source raw remains preserved (online58.36ms vs frozen12.75ms per2,048-event episode). Failed interim summary runs are disclosed in the dated report. Full report/graph/raw/config/runner and leaderboard under M08-REPEATED-SHIFT-ADAPTATION-V01.

Next: improve change detection with an event-sequence likelihood, then compare against the strongest 512/128 window method on fresh repeated-shift streams.


## Latest cycle — 2026-12-04 — Exact event-likelihood bank for repeated shifts

Designed a rate bank that maintains exact per-key categorical posterior filters for 27 candidate revision/noise pairs, updates each candidate with its predictive event likelihood, and discounts old evidence (ρ=.995/.999/.9995). A single-candidate bank matched the dense exact posterior within2e-6 on the validation sequence. Evaluation used the same repeated 3-phase schedules and access regimes on 10 fresh seeds ×4 episodes/condition. At first shift+512, primary .999 achieved75.68% mean all-key accuracy vs phase oracle75.21%, moment BOCPD73.09%, 512/128 window72.92%, frozen top-2 67.56%, BRN68.49%, last-write66.55%. Paired vs moment BOCPD +2.60±1.67pp (10/10); vs 512/128 +2.76±1.18pp (10/10). Within2pp oracle4/4 and under150kB cap at111,577B, but gained≥1pp over BOCPD in only2/4; predeclared composite criterion failed. Runtime85.38ms/episode, faster than the moment/window adapters but ~6.4× frozen top-2; state ~90× top-2. Faster decay .995 recovered better after return-to-baseline. This is a promising exact-likelihood memory ensemble with a large state tax, not a general win or LM result.

Artifacts: architecture note/implementation `architectures/experimental/exact_event_likelihood_bank_v01.md` and `.py`; report `experiments/milestone_03/M08-EXACT-LIKELIHOOD-ADAPTATION-V01_20261204.md`; raw `results/raw/M08-EXACT-LIKELIHOOD-ADAPTATION-V01_20261204_160520.json`; graph/config/runner/leaderboard under matching names. Previous BOCPD report and corrected timing history remain preserved. Next prune low-weight hypotheses and compress candidate state under a predeclared≤10× top-2 state limit, retaining full bank as accuracy control.

## Latest cycle — 2026-12-04 — Collapsed shared-memory likelihood bank

Tested a compact rate-hypothesis bank that scores candidate revision/noise pairs against one shared top-2 posterior, then writes weighted-average rates to that one memory. The likelihood identity matched explicit enumeration to 2.78e-17. Evaluation used six off-grid repeated-shift conditions (uniform and Zipf α=1.5 × noise, revision, and joint shifts), 5 seeds ×2 calibration episodes per condition, and 10 fresh seeds ×3 episodes per condition.

At first-shift+512, collapsed .995 averaged 68.13%, below window 512/128 at 69.74% and full exact bank at 71.61%. Paired across six conditions by seed: −1.61±1.00 pp vs window (1/10 seeds positive), −3.48±1.18 pp vs full bank (0/10 positive). State was 2,386 B (1.93× frozen top-2); runtime averaged 150.58 ms/episode vs 150.54 ms for window, worst condition 1.018×. Criteria failed: within3pp full in 3/6, gain ≥1pp vs window in 1/6, state passed, runtime failed. Sharing latent history compressed state but harmed shift recovery. Next test 1/2/4 change-triggered memory experts, retaining collapsed, pruned M6, full-bank, window, and oracle controls; measure and reduce hot-loop overhead before any speed claim.

Artifacts: `experiments/milestone_03/M08-COLLAPSED-LIKELIHOOD-BANK-V01_20261204.md`; `results/raw/M08-COLLAPSED-LIKELIHOOD-BANK-V01_20261204_165413.json`; `results/plots/M08-COLLAPSED-LIKELIHOOD-BANK-V01_20261204.svg`; architecture note, config, runner and plot script in their directories.

## Latest cycle — 2026-12-04 — Surprise-triggered relational memory experts

Tested event-driven global memory branches. A per-condition trigger threshold was calibrated as the 95th percentile of stationary adjacent 128-event predictive-loss jumps. Separate calibration: 5 seeds ×2 streams; fresh evaluation: 10 seeds ×3 paired streams in six off-grid repeated-shift conditions. One-expert rate/prediction validation matched collapsed .995 over 256 events.

Primary two-expert result at shift+512: 66.35% mean across conditions (avg within-condition seed SD 3.17 pp), vs collapsed 66.68%, window 68.88%, full exact bank 71.02%, phase oracle 71.01%, BRN V11 66.05%, and last-write 64.99%. Paired vs collapsed −0.32±0.70 pp (3/10 seeds positive); vs window −2.53±1.27 (0/10); vs full bank −4.67±0.80 (0/10). It used 4,944 B (worst state ratio4.24× frozen top-2), but runtime was 267.05 ms/episode (worst ratio1.85× window). Mean pre-first-shift branches .083/episode. Predeclared composite criterion failed: +1pp vs collapsed in1/6, within3pp full in2/6, state pass, runtime fail, pre-trigger false-branch pass. More global experts did not improve accuracy.

An earlier raw run (`...171917.json`) is preserved but excluded because its one-expert control accidentally used the branch-only rate decay; validation error .04196. Fixed the default rate decay, confirmed one-expert equivalence on the smoke sequence, and reran the unchanged seeds. Corrected raw: `results/raw/M08-SURPRISE-MEMORY-EXPERTS-V01_20261204_172646.json`. Report/plot/config/runner/architecture note are in their standard directories.

Next investigate key-local snapshots instead of global expert memories: branch only the key whose predictive relationship changes, route per key, keep one shared global rate estimate. Compare 1/2/4 snapshots/key against collapsed, M6, full bank, window, and oracle; predeclare trigger precision, state and runtime limits.

## Latest cycle — 2026-12-04 — Surprise-triggered relational memory experts

Tested event-driven global memory branches. A per-condition trigger threshold was calibrated as the 95th percentile of stationary adjacent 128-event predictive-loss jumps. Separate calibration: 5 seeds ×2 streams; fresh evaluation: 10 seeds ×3 paired streams in six off-grid repeated-shift conditions. One-expert rate/prediction validation matched collapsed .995 over 256 events.

Primary two-expert result at shift+512: 66.35% mean across conditions (avg within-condition seed SD 3.17 pp), vs collapsed 66.68%, window 68.88%, full exact bank 71.02%, phase oracle 71.01%, BRN V11 66.05%, and last-write 64.99%. Paired vs collapsed −0.32±0.70 pp (3/10 seeds positive); vs window −2.53±1.27 (0/10); vs full bank −4.67±0.80 (0/10). It used 4,944 B (worst state ratio4.24× frozen top-2), but runtime was 267.05 ms/episode (worst ratio1.85× window). Mean pre-first-shift branches .083/episode. Predeclared composite criterion failed: +1pp vs collapsed in1/6, within3pp full in2/6, state pass, runtime fail, pre-trigger false-branch pass. More global experts did not improve accuracy.

An earlier raw run (`...171917.json`) is preserved but excluded because its one-expert control accidentally used the branch-only rate decay; validation error .04196. Fixed the default rate decay, confirmed one-expert equivalence on the smoke sequence, and reran the unchanged seeds. Corrected raw: `results/raw/M08-SURPRISE-MEMORY-EXPERTS-V01_20261204_172646.json`. Report/plot/config/runner/architecture note are in their standard directories.

Next investigate key-local snapshots instead of global expert memories: branch only the key whose predictive relationship changes, route per key, keep one shared global rate estimate. Compare 1/2/4 snapshots/key against collapsed, M6, full bank, window, and oracle; predeclare trigger precision, state and runtime limits.

## Latest cycle — 2026-12-04 — Confirmation-gated relation writes

Tested holding unsupported key/value events in per-key pending state until recurrence, while updating the shared revision/noise posterior on every event. Two- and three-event thresholds were compared with the same baselines on six uniform/Zipf × noise/revision/joint shift cells, ten fresh evaluation seeds, and three streams per seed/condition. Stationary 256-event equivalence validation passed exactly (rate error 0; zero query mismatches).

Threshold 2 improved over collapsed memory in both noise-only cells (+3.70 and +3.49 pp), but damaged revision adaptation (−14.90 and −9.32 pp). Across all six cells at first-shift+512 it averaged 60.44%, vs collapsed 66.85%, rolling 512/128 window 68.89%, dense exact bank 71.19%, and phase oracle 71.23%; paired seed-level difference to collapsed −6.41±1.75 pp, 0/10 positive. Threshold 3 averaged 45.10%. Threshold 2 stayed within the state cap (2.81× frozen top-2) and runtime cap (1.006× collapsed), but failed the accuracy criterion. Recurrence reduced one-off noise effects by also blocking or delaying real revisions. This is a negative result; do not use it as the active method.

Artifacts: architecture `architectures/experimental/confirmed_relation_memory_v01.md`; report `experiments/milestone_08/M08-CONFIRMED-RELATION-MEMORY-V01_20261204_182203.md`; raw `results/raw/M08-CONFIRMED-RELATION-MEMORY-V01_20261204_182203.json`; graph `results/plots/M08-CONFIRMED-RELATION-MEMORY-V01_20261204_182203.svg`; runner/config under `scripts/` and `experiment_configs/`; leaderboard `results/leaderboard/confirmed_relation_memory.csv`.

Next test a confidence-weighted provisional relation: update bounded per-key evidence immediately, let it accumulate across separated events, and allow queries to combine stable and provisional beliefs. Tune on separate validation seeds and evaluate on fresh seeds; retain gate V01 and collapsed memory as controls.

## Latest cycle — 2026-12-04 — Queryable provisional relation V02

To avoid V01's hard confirmation delay, V02 kept stable top-2 memory and added one queryable provisional candidate with rate-weighted log odds and evidence decay λ=.90. The exact stationary baseline equivalence check passed. On the same six-cell, ten-fresh-seed benchmark, it averaged52.23% at first-shift+512, below collapsed memory66.85%, window512/12868.89%, full exact bank71.19%, BRN online-noise65.82%, and phase oracle71.23%. Paired difference to collapsed was−14.62±1.36 pp (0/10 seeds positive); it lost in all six cells. Final accuracy74.93% vs collapsed86.45%. State3012B and runtime107.25ms/episode met their caps; accuracy failed decisively. The hand-designed one-candidate score is not a normalized posterior over competing relation histories and is miscalibrated. Reject V02; preserve it as a negative control. Smoke run `...182748.json` used one seed and is not part of the benchmark.

Artifacts: architecture `architectures/experimental/queryable_provisional_relation_memory_v02.md`; report `experiments/milestone_08/M08-QUERYABLE-PROVISIONAL-RELATION-MEMORY-V02_20261204_182933.md`; raw `results/raw/M08-QUERYABLE-PROVISIONAL-RELATION-MEMORY-V02_20261204_182933.json`; plot/leaderboard under matching stem. Next: proper per-key Bayesian posterior over competing relation values/histories, first with known rates as an oracle diagnostic; then estimated rates. Prefer pruning/compressing the exact likelihood bank, the strongest current method, over more heuristic gates.

## Latest cycle — 2026-12-04 — Per-key Bayesian relation state

Tested a normalized per-key posterior over all categorical relation values. Each event applies an explicit relation-revision transition followed by an independent observation-noise likelihood. Brute-force posterior validation error was1.8e-8. Compared frozen calibrated rates and true phase-scheduled rates against top-2, phase-oracle top-2, exact/collapsed rate banks, window refit, BRN, and last-write on six shift/access cells, ten fresh seeds, three paired streams per cell.

With the true schedule supplied (same privileged rate schedule as phase-oracle top-2), the full posterior averaged72.24% at first-shift+512 vs phase-oracle top-2 71.23% and exact rate bank71.19%. Paired advantage was+1.01±0.28 pp vs phase-oracle top-2 and+1.05±0.32 pp vs exact bank; 10/10 seeds positive for both. This is a representation signal under known rates, not an online-learning win. Frozen calibrated-rate HMM averaged67.01% vs frozen top-2 66.69%, paired +0.31±1.25 pp (5/10 positive), so no robust benefit without rate adaptation. State was4,265 B (3.46× top-2); known-schedule runtime41.77ms/episode vs15.50ms top-2, though faster than exact-bank103.52ms. Final accuracies converge around86.7%. No language or neural baselines were run.

Artifacts: architecture `architectures/experimental/per_key_relation_hmm_v01.md`; report `experiments/milestone_08/M08-PER-KEY-RELATION-HMM-V01_20261204_234552.md`; raw `results/raw/M08-PER-KEY-RELATION-HMM-V01_20261204_234552.json`; plot and leaderboard in standard result folders. One-seed smoke (`...234408.json`) is excluded from inference.

Next: test whether the HMM's state-representation gain survives float16/adaptive sparse posterior compression, first with identical known-rate schedule, then combine compressed state with online rate hypotheses. Keep oracle-rate and deployable estimated-rate conclusions separate. The research goal remains an efficient continuously learning primitive suitable for later language generation; this memory diagnostic is not an LLM result.

## Latest cycle — 2026-12-04 — Bayesian relation posterior compression

Kept the V01 HMM equations and compared float32, float16, and genuinely sparse top-8/top-4 plus uniform residual storage under the same known-phase-rate diagnostic (six conditions, ten seeds, three streams/seed/condition). Brute-force filter check still passed at1.8e-8. At first shift+512, float32 and float16 both scored72.24%; top-8 also72.24%; top-472.22%. Paired top-4 vs float32 was−0.017±0.055 pp (1/10 positive). Float16 reduced state48% (4,265→2,217B); top-4 reduced60% (→1,705B), top-8 reduced30% (→2,985B). Yet top-m required reconstructing/pruning dense vectors and ran~110ms/episode vs39.51ms dense; float16 did not improve CPU runtime. All remain above top-2's1,234B. Oracle rates are supplied, so this is a compression diagnostic, not practical online superiority.

Artifacts: report `experiments/milestone_08/M08-PER-KEY-RELATION-HMM-COMPRESSION-V02_20261204_235115.md`; raw/plot/config/runner/leaderboard under corresponding experiment ID; compression notes `architectures/experimental/per_key_relation_hmm_compression_v02.md`. A prior smoke run with dense top-m arrays is preserved as `...234909.json` but is not evidence; the corrected full run uses true sparse storage. Next optimize sparse updates so they avoid full reconstruction, then add online rate learning without phase schedule information.

## Latest cycle — 2026-12-05 — Direct sparse HMM update V03

Tried replacing full-vector reconstruction/pruning with direct top-4-plus-uniform-tail updates using explicit transition and emission equations. Equivalence to the reconstruct-and-prune reference passed across1,200 changing-rate events: max posterior error8.94e-8, zero query mismatches. On the full six-condition, 10-seed paired benchmark, direct top-4 kept72.22% at shift+512, matching reconstruct/prune exactly (paired difference0.00 pp), with1,705B estimated state. The speed hypothesis failed: direct top-4 took123.57ms/episode vs102.93ms reconstruct/prune,37.47ms dense float32,37.72ms float16, and14.13ms phase-oracle top-2. Float16 is currently the best compact HMM state (2,217B,72.24%), but top-2 remains smaller/faster (1,234B,14.13ms). All HMMs used known phase rates; no deployable online win.

Audit: an initial direct draft omitted the observed value from the sparse candidate set and failed equivalence (raw `...235926.json`); after correcting it, the first smoke runner instantiated direct state densely (`...000004.json`). Both are preserved but excluded. The final full run `results/raw/M08-PER-KEY-RELATION-HMM-DIRECT-SPARSE-V03_20261205_000138.json` uses the corrected direct class and sparse state; math/equivalence validations pass.

Artifacts: report `experiments/milestone_08/M08-PER-KEY-RELATION-HMM-DIRECT-SPARSE-V03_20261205_000138.md`; graph and leaderboard under corresponding stems. Next test batched/compiled fused updates at larger key/value counts; then add online rate inference without the true phase schedule. Keep the language-generation objective explicit: memory research is a component, and actual corpus training remains unstarted.

## Latest cycle — 2026-12-05 — Corrected exclusive-event posterior

Audit found that the HMM V01–V03 serial transition/emission equations did not match the generator, where revision, noise, and stable observation are mutually exclusive. Historical raw files/reports are preserved but explicitly superseded. V04 implements the exact exclusive-event posterior and passed equality against the reference filter on600 events (zero error/mismatches); sparse top-4 matched its reconstructed top-m reference to2.98e-7.

Corrected six-condition, ten-seed results at first-shift+512: dense full posterior72.39%, sparse top-4 72.34%, phase-oracle top-2 71.23%, exact online rate bank71.19%. Dense paired vs phase oracle+1.15±0.55 pp (10/10 positive); sparse+1.10±0.58 pp. This remains an oracle-rate representation diagnostic. Frozen-rate full posterior66.70% vs top-2 66.69% (+0.01±0.72 pp,5/10). Dense state4,265B/runtime44.86ms; sparse top-4 1,817B/204.73ms; top-2 1,234B/26.35ms. No overall compute/memory advantage or language evidence. Full corrected report/raw/graph/config/runner under M08-EXCLUSIVE-PER-KEY-POSTERIOR-V04.

Next: batch/compile the corrected exclusive update at larger keys/values, comparing exact-equivalent results and actual CPU throughput. Then add online rate estimation without phase schedules; language remains the final objective.

## Latest cycle — 2026-12-05 — Batched exact posterior updates at larger scales

Following the corrected V04 event model, compared serial dense float32, batched dense float32/float16, direct sparse top-4, and phase-oracle top-2 on the same generated streams. Ten seeds × three profiles at each scale: K64/V16 with3,072 events/phase; K256/V64 with8,192 events/phase. All methods were given true rates per phase. Batched updates stable-sort by key, preserve within-key order, and vectorize independent keys only while rates are fixed.

Serial-vs-batch exact validation across3,900 events had zero posterior error and zero query mismatches. At K64/V16, float32 batch reached625,450 events/s vs130,961 serial (4.77×); at K256/V64 it reached1,094,427 vs143,924 events/s (7.86×). Accuracy was exactly identical across all seeds/conditions: small-scale first-shift 81.04%, large-scale83.76%; final92.19% and91.78%. At large scale state was65,897B float32 (same serial/batch), 33,129B float16,5,849B sparse top-4,4,114B top-2. Float16 was slower than batch float32; sparse top-4 was much slower (~890ms/episode); phase-oracle top-2 was~129ms, batch float32~23ms. The speed win comes from batching independent per-key work and does not reduce O(KV) state or infer rates. Phase rates are privileged.

Artifacts: report `experiments/milestone_08/M08-BATCHED-EXCLUSIVE-POSTERIOR-V05_20261205_113740.md`; raw/plot/leaderboard/config/runner under same stem. This compute result follows the V04 correction; serial-channel HMM V01–V03 remains superseded.

Next: add online rate inference without phase schedule access, refreshing rate hypotheses at bounded intervals and batching only within each interval. Measure adaptation delay and compare with exact rate bank, 512/128 refit, phase oracle, and top-2. Then connect the useful memory block to text parsing and a byte-level LM; language generation remains the final objective.


## Latest cycle — 2026-12-05 — First real-text byte LM baseline (M09)

Moved from synthetic-only evaluation to next-byte training on Tiny Shakespeare. Ran vanilla RNN (13,792 parameters), GRU (13,056), LSTM (12,244), and causal Transformer (13,808) on a shared chronological 90/10 split, 250 AdamW updates ×16×127 targets = 508,000 target bytes/run, and three seeds. Python 3.11.18 / PyTorch 2.15.0+cpu, Intel i7-8665U (4 cores/8 logical), CPU only.

Mean validation cross-entropy (nats/byte): RNN 3.105 ± 0.059; GRU 3.183 ± 0.060; LSTM 3.305 ± 0.015; Transformer 3.028 ± 0.029. Transformer had best validation loss; LSTM trained fastest and had highest inference throughput. All samples remained mostly garbled at this budget. No BRN/relational memory was included, so this is a language-model feasibility baseline, not a win for our method. The first v02 attempt failed at LSTM dispatch and was rerun after fixing the runner; the failed attempt is documented in the report.

Report: `experiments/milestone_08/M09-TINY-SHAKESPEARE-BYTE-LM-V02_20261205_115856.md`; raw: `results/raw/M09-TINY-SHAKESPEARE-BYTE-LM-V02_20261205_115856.json`; graph: `results/plots/M09-TINY-SHAKESPEARE-BYTE-LM-V02_20261205_115856.svg`; config and runner `experiment_configs/m09_tiny_shakespeare_byte_lm_v02.json`, `scripts/run_m09_tiny_shakespeare_byte_lm_v02.py`; leaderboard `results/leaderboard/language_model_byte.csv`.

Completed: BRN text-memory interface V01. Next: confidence-aware text answer decoder; see the latest resume point below.

## Resume point — 2026-12-05

Historical resume point (completed): BRN Text Interface V01 and its answer decoder are finished. The current active resume point is M09 Stage 3 byte-LM integration at the top of this file.


## Resume point — 2026-12-05 — Confidence-aware text answer decoder

M09 BRN text-memory V01 achieved 99.70% held-out template field accuracy and sparse BRN led last-write by +3.93±1.07 pp on all 5 paired seeds; its state estimate was 2,370 B vs17,842 B. Next implement a trainable question-answer decoder that receives parser-derived questions and confidence-routed memory hints. Conditions: same decoder/data with no memory, last-write, BRN global copy, and confidence-aware BRN. This is the immediate next task; do not run another standalone model-family benchmark. See `docs/ROADMAP_TO_LANGUAGE_GENERATION.md` and V01 report for limits (controlled text, no generator, exploratory threshold).

