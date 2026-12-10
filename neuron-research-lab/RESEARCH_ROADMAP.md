# Research roadmap: from BRN to language generation

Updated 2026-12-09. Status labels are **COMPLETE**, **IN PROGRESS**, and **PENDING**. This is the living roadmap; the same short status summary should accompany research updates and answers in this chat.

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
| 6. Multi-document memory and continuous learning | **PENDING** | Introduce, revise, contradict, and revisit facts across documents; measure retention, forgetting, factual consistency, and update cost against replay and no-memory controls. |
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

## Immediate next experiment

Build a compositional value representation that can render held-out spellings from BRN-retrieved content instead of relying only on a trained category-ID-to-word table. Use paired seeds and held-out value combinations plus query wording. Compare fixed-ID and compositional encoders under the same decoder budget and include direct, last-write, standard BRN, BRN-confidence, and EDRN controls. Log parser accuracy, retrieval accuracy, exact generation, prose loss, training/inference time, parameters, state bytes, and process memory. Advance only if the held-out spelling result passes its predeclared gate; otherwise document the failure and revise the representation.

## What counts as success

- **A trainable language model:** predicts and generates bytes from a corpus. A small traditional baseline exists.
- **A BRN-backed language-generation prototype:** BRN participates in a real text training/evaluation loop, and held-out language quality and memory-dependent factual generation are reported separately.
- **A useful BRN language model:** improves a relevant quality or retention measure against matched baselines without hiding added parameter, compute, or memory costs; replicates on fresh seeds and held-out text.

Current state: the first item is **COMPLETE** as a baseline; the second is **PENDING**; the third is a **long-term PENDING** objective.

For the detailed methods and historical evidence, see [`docs/ROADMAP_TO_LANGUAGE_GENERATION.md`](docs/ROADMAP_TO_LANGUAGE_GENERATION.md), [`RESEARCH_LOG.md`](RESEARCH_LOG.md), and [`CURRENT_STATUS.md`](CURRENT_STATUS.md).
