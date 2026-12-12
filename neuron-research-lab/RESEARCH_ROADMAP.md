# Research roadmap: from BRN to language generation

Updated 2026-12-12. Status labels are **COMPLETE**, **IN PROGRESS**, and **PENDING**. This is the living roadmap; update it after each research cycle and include the current progress estimate in research summaries.

## Progress toward a useful language model

**Heuristic roadmap completion: 41.5% complete (about 42%); 58.5% remains (about 59%).** This is a weighted count of evidence gates, not a benchmark score, probability of success, or claim that the model is 41% capable. The weights emphasize the work still required to show that relational memory improves natural-text learning.

| Gate | Weight | Earned | Current evidence/status |
|---|---:|---:|---|
| Reproducible lab and standard LM baselines | 10% | 10% | CPU research pipeline and RNN/GRU/LSTM/Transformer corpus baselines. |
| Relational parser/memory and controlled retrieval | 10% | 10% | Synthetic text parsing, relational retrieval, exact memory controls; natural documents remain unproven. |
| Controlled synthetic fact-to-byte generation | 10% | 10% | Fresh-seed BRN/EDRN answer-generation results; fixed synthetic vocabulary and task. |
| Compositional/OOD value and query generalization | 15% | 3% | Exact string storage and some held-out tests exist; neural composition from unseen content is not established. |
| Standard natural-corpus language baseline | 5% | 5% | Byte-level neural models trained on Tiny Shakespeare; small/weak baselines, but the baseline gate is met. |
| BRN integrated into natural-text learning/generation | 25% | 2.5% | Controlled factual side-channel prototypes exist; no demonstrated BRN gain to open-ended prose loss or generation. |
| Multi-document continuous learning and retention | 15% | 1% | Five-seed sequential byte-GRU across three books with full-tail evaluation and replay baseline; no catastrophic forgetting appeared, but likely positive transfer among related books, and replay advantage was inconclusive. |
| Matched-compute efficiency and fresh independent LM replication | 10% | 0% | Not demonstrated for a BRN-backed natural-text model. |
| **Total** | **100%** | **41.5% ≈ 42%** | **58.5% ≈ 59% remains.** |

The estimate is intentionally conservative. M03 source-reputation results remain synthetic and do not earn natural-language integration credit. The continual byte-LM experiment earns 1 percentage point for establishing a five-seed, full-tail sequential learning and replay evaluation; it does not establish that replay or relational memory improves retention. Revisit the weights only when a gate's evidence changes, and preserve the previous estimate in the research log.

### Work completed so far

- Built reproducible synthetic and corpus benchmark infrastructure with standard neural baselines, raw per-seed records, reports, and plots.
- Implemented and compared relational/event-driven memory, Bayesian memory, provenance, replay, and neural controls across retrieval, revision, uncertainty, and rate-shift tasks.
- Reproduced controlled synthetic fact-answer generation results and found important limits in fixed vocabularies, source assumptions, update schedules, and language-task transfer.
- Tested source reliability turnover, randomized corroboration order, and two-source collusion across fresh seeds; V1.0 retained V0.8-level accuracy across the tested source patterns, with a clear speed/state tradeoff versus simpler EDRN controls.
- Established byte-level corpus baselines and several BRN-conditioned factual answer prototypes. None yet shows a replicated improvement in open-ended natural-text quality.
- Completed a five-seed sequential byte-LM study over three book corpora, with rotated task order, complete holdout evaluation after each stage, and a cumulative replay comparison. Current results show positive cross-book transfer and an inconclusive replay effect.
- Tested per-fact evidence aging against fixed global windows; V1.1 preserved delayed revisions across 3,072 unrelated events and transferred source-collusion/turnover behavior on fresh seeds. A paired-world test established an information limit when freshness is absent. A timestamp-aware V1.2 reached 100% on both paired cases when a truthful validity-time cue was supplied. A hand-written parser on four synthetic sentence forms and four date formats yielded 90.6% record coverage and 91.6% fact accuracy (vs 49.1% last-write). The frozen parser had 0% coverage on three held-out phrasings, and a plausible false future date flipped V1.2 to 0% accuracy. A source-gated temporal composite later reached 1.000 vs 0.750 for EDRN V1.1 and timestamp-only V1.2 across five seeds at two scales on mixed synthetic stress streams. This is promising within one benchmark family but depends on structured source/date metadata. A follow-up found trusted-source collusion, missing-time stale updates, and unanchored source churn remain failure modes; paired worlds confirm the source-churn case is unidentifiable without extra evidence. It does not advance natural-language LM gates.

### Remaining before the objective is met

- Learn compositional value/query representations that generalize beyond stored categories and fixed templates.
- Integrate memory into a corpus-trained language model so it can improve held-out language loss and useful generation, not only answer slots.
- Demonstrate multi-document retention, revision, contradiction handling, and continuous learning in that same model. Current small-byte-LM results did not produce forgetting and did not isolate a reliable replay benefit; test less-related domains and conflicting knowledge.
- Compare against matched RNN/GRU/Transformer baselines at equal parameters and compute; independently reproduce on fresh seeds and text.

## How far are we?

A trainable byte-level language-model baseline already exists: M09 trained RNN, GRU, LSTM, and Transformer models on Tiny Shakespeare. The outputs at that small budget were weak. We also have a BRN-conditioned byte-GRU that generates controlled fact answers without answer-byte hints. M13's fresh-seed run reached 52.36% ± 5.85% exact answer generation, compared with 19.14% ± 1.58% for standard BRN training, on five paired seeds.

That is a replicated **synthetic fact-answer generation** result. It is not yet a BRN-backed model that learns broad language from a corpus and generates useful open-ended text. The main unresolved gap is that the decoder maps a fixed set of categorical IDs to known spellings; training used clean synthetic value IDs, and the tested vocabulary/templates did not change during replication.

## Tracked roadmap

| Milestone | Status | Evidence / completion gate |
|---|---|---|
| 0. Reproducible research environment and byte-LM baselines | **COMPLETE** | Configured runners, per-seed records, plots, and RNN/GRU/LSTM/Transformer Tiny Shakespeare baselines exist. |
| 1. Text parser and relational memory | **COMPLETE for controlled synthetic text** | Parser-to-memory pipeline and BRN retrieval work on generated statements and held-out templates. Natural documents remain unproven. |
| 2. BRN-conditioned answer generation | **COMPLETE for fixed-vocabulary synthetic QA** | M13 clean-value training scored 52.36% ± 5.85% vs 19.14% ± 1.58% standard BRN, +33.22 ± 4.97 pp on five fresh paired seeds. |
| 3. Compositional value storage/retrieval | **COMPLETE for exact synthetic recall; neural composition PENDING** | CBRM V01 tested four unseen spellings on five seeds. It ties EDRN at 91.67% and beats last-write (~68.8%); this is direct string storage, not inferred composition. Query-wording and decoder-transfer tests remain pending. |
| 4. BRN/EDRN-backed unconstrained byte generation | **COMPLETE for controlled synthetic QA; natural-text LM PENDING** | M10 five-seed fresh-domain run: EDRN stability-confidence 24.14% ± 2.80% exact free answer generation vs 0.09% EDRN-global and 15.95% BRN-confidence, paired gain +24.05 ± 2.96 pp vs EDRN-global (5/5). Small controlled factual answers, not open-ended corpus-trained language. |
| 5. Natural-text byte model with relational memory | **IN PROGRESS — controlled fact side-channel built** | M10 three-seed joint byte training reports fact answers and prose PPL separately. BRN is used only at answer positions; no evidence yet it improves open-ended prose. Next expose retrieved relational context to natural-text continuation and compare matched byte baselines. | Train on a small real text corpus with BRN memory as an actual model component. Report held-out cross-entropy/perplexity and generated samples separately from factual recall. Compare matched byte RNN/GRU/Transformer baselines. |
| 6. Multi-document memory and continuous learning | **IN PROGRESS — language baseline measured** | M03-CONTINUAL-BYTE-LM-V02 established full-tail sequential byte-LM evaluation across three books and a replay control. No forgetting appeared under related prose; replay advantage was inconclusive. Next use less-related domains or controlled conflicting knowledge and add persistent relational memory. |
| 7. Efficiency and scale | **PENDING** | After a capability win, compare at matched parameter, training-compute, and inference-compute budgets; measure throughput, state, and peak memory. |

## Latest language-facing result

M10 V01R1 independently generated answers on held-out queries with no candidate list. Across five seeds, EDRN stability-confidence reached 24.14% ± 2.80% exact free-generation accuracy; EDRN-global 0.09% and BRN-confidence 15.95%. Gain vs EDRN-global was +24.05 ± 2.96 pp (5/5); vs BRN-confidence +8.19 ± 3.73 pp (5/5). Mean parser accuracy 99.65%. This passes the predeclared controlled-task gate and is real unconstrained byte answer generation, but not broad natural-text generation. Report: `experiments/milestone_08/M10-EDRN-FREE-BYTE-GENERATION-V01R1-DOMAIN-D_20261209_115842.md`.

M08 V03 copy-gate independent confirmation on five seeds: BRN+copy accuracy 48.98% mean; plain BRN 26.57%; paired improvement +22.36 ± 14.25 percentage points, positive 5/5. BRN+copy matches gated last-write on average (paired difference ~0.00 ± 4.75 pp); it beats direct decoder by +45.69 ± 10.39 pp. This is candidate answer classification in a controlled relation task, not free-form text generation. Full record: `experiments/milestone_08/M08-BRN-LANGUAGE-BRIDGE-V03-COPY-GATE-CONFIRM_20261209_114624.md`.

## Natural-text probe V01

A 3-seed Tiny Shakespeare screen (same 16,192-parameter GRU, 120 steps) found 4-byte cache augmentation worsened validation NLL from 3.3771 ± 0.0101 to 3.4595 ± 0.0202 nats/byte, paired harm +0.0824 ± 0.0104 on all seeds; byte accuracy fell 4.47 ± 0.16 pp. Simple n-gram bias rejected. This probe is not BRN integration. Report: `experiments/milestone_08/NATURAL-TEXT-MEMORY-PROBE-V01_20261209_123235.md`.

## Latest compositional-memory result

CBRM V01: exact synthetic recall 91.67% on five seeds (no seed variance because the 4/48 held-out slots are always counted wrong across all 48-slot queries); EDRN 91.67%; last-write 68.83% mean; categorical unknown 91.67%. CBRM spends an estimated 9,496 bytes over this 48-slot setup. This tests transparent string storage and robustness to isolated noisy writes, not neural inference or language generation. Report: `experiments/milestone_04/CBRM-COMPOSITIONAL-TRANSFER-V01_20261209_113653.md`.

## M13 explicit uncertainty follow-up

Three-seed run: low-confidence marking improved 25% corruption from 26.12% to 32.37% exact answers, but remained below clean-only/mixture controls and had higher prose PPL. Weak signal only. Report: `experiments/milestone_08/M13-BRN-EXPLICIT-UNCERTAINTY-V01_20261209_223323.md`.

## M13 target-corruption follow-up

Three-seed screening found clean-only 50.81%, 80/20 44.06%, 10% corrupted inputs 42.01%, 25% 24.61%, and 40% 14.85%. Wrong retrieved IDs paired with correct targets harmed generation. Next test explicit uncertainty signaling. Report: `experiments/milestone_08/M13-BRN-TARGET-PRESERVING-CORRUPTION-V01_20261209_194128.md`.

## M13 training exposure follow-up

80/20 clean/retrieved training reached 48.84% ± 3.35%, above 50/50 (39.38% ± 4.48%) but below clean-only (54.93% ± 3.69%). This suggests a clean-to-noisy compromise; training still uses oracle clean IDs on 80% of examples. Report: `experiments/milestone_08/M13-BRN-CLEAN-TO-NOISY-MIX-V02_20261209_125026.md`.

## Current baseline comparison

| Route in M13 fresh-seed replication | Exact synthetic answer generation |
|---|---:|
| BRN + clean-value decoder warmstart | **52.36% ± 5.85%** |
| BRN + 50/50 clean/retrieved training | 36.23% ± 4.88% |
| Standard BRN-global | 19.14% ± 1.58% |
| Last-write | 15.44% ± 3.27% |
| BRN-confidence | 14.98% ± 1.48% |
| EDRN stability-confidence | 7.20% ± 1.20% |
| Direct decoder | 0.00% |

BRN retrieval accuracy was 63.59% ± 3.84%. Clean warmstart took 42.6 s/seed vs 35.3 s for standard BRN in this CPU run. The byte-LM family results from M09 use different model sizes and training setups, so they are not a fair direct comparison to M13's factual-answer metric or prose side metric.

## Latest experiment and immediate next experiment

M03-SGTM byte-generation V04 tested a value-embedding initialization derived from answer-byte embeddings against random initialization, across five fresh seeds and matched EDRN/SGTM memory routes. Lexical initialization yielded 0.0% exact free-generation accuracy for both systems; random SGTM averaged 0.5% ± 1.12%, with one seed at 2.5%. It did not reliably improve answer NLL or generation. This rejects the simple lexical-bridge hypothesis. Report/raw: `experiments/milestone_03/M03-SGTM-BYTE-GENERATION-V04_20261212_140749.md` and `results/raw/M03-SGTM-BYTE-GENERATION-V04_20261212_140749.json`.

Two independent 480-update blocks (V05/V06, ten seeds) confirmed a controlled-task breakthrough: direct 6.5%, EDRN 16.8%, SGTM 29.7% exact answer generation. SGTM beat EDRN on 10/10 paired seeds (+12.90 ± 5.82 pp) and improved answer-byte NLL by 0.0183 ± 0.0115 nats/byte. Prose PPL did not improve (SGTM 9.031 vs EDRN 8.998). Combined report: `experiments/milestone_03/M03-SGTM-BYTE-GENERATION-480STEP-COMBINED_V01.md`; plot: `results/plots/M03-SGTM-BYTE-GENERATION-480STEP-COMBINED_V01.svg`.

V07 tested two held-out query phrasings on five fresh seeds. Parser subject accuracy remained 91.7% (familiar) vs 92.0% (held-out); SGTM retrieval was 38.4% vs 39.5%, and exact generation 33.2% vs 32.4%. The paired generation difference was −0.8 ± 2.1 pp, with SGTM retaining about a 12 pp advantage over EDRN in both conditions. This supports robustness to the two tested phrasings, not broad language generalization. Report: `experiments/milestone_03/M03-SGTM-BYTE-GENERATION-V07_20261212_180420.md`; plot: `results/plots/M03-SGTM-BYTE-GENERATION-V07-QUERY-TRANSFER.svg`.

**Immediate next:** prototype byte-compositional value conditioning and test unseen spellings. Existing learned value IDs and embeddings cannot generalize to unseen lexical strings directly, so isolate string encoding and decoding with explicit value-string extraction while measuring retrieval and generation separately. If it works, then move to corpus-trained natural-text integration. The breakthrough remains limited to controlled synthetic byte-answer generation; roadmap stays **41.5% complete (~42%); 58.5% remains (~59%)**.

## What counts as success

- **A trainable language model:** predicts and generates bytes from a corpus. A small traditional baseline exists.
- **A BRN-backed language-generation prototype:** BRN participates in a real text training/evaluation loop, and held-out language quality and memory-dependent factual generation are reported separately.
- **A useful BRN language model:** improves a relevant quality or retention measure against matched baselines without hiding added parameter, compute, or memory costs; replicates on fresh seeds and held-out text.

Current state: the first item is **COMPLETE** as a baseline; the second is **PENDING**; the third is a **long-term PENDING** objective.

For the detailed methods and historical evidence, see [`docs/ROADMAP_TO_LANGUAGE_GENERATION.md`](docs/ROADMAP_TO_LANGUAGE_GENERATION.md), [`RESEARCH_LOG.md`](RESEARCH_LOG.md), and [`CURRENT_STATUS.md`](CURRENT_STATUS.md).
