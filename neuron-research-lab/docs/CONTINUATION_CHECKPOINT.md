# Continuation checkpoint — 2026-12-15

## BRN focus reset (latest)

The user has reset the active research direction to BRN. Target is a practical language-generation system that cuts adaptation/training cost, supports continual knowledge learning, and runs locally; it need not dominate Transformers on general language quality. BRN remains a relational-memory primitive coupled to a modest decoder unless experiments support a stronger claim.

Use the revised [BRN-first roadmap](../RESEARCH_ROADMAP.md), **36% complete / 64% remaining** under the newly defined weighted evidence score (not comparable with the old 42%). See [full BRN experiment audit](BRN_EXPERIMENT_AUDIT.md). M03-BRN-CONTINUAL-STREAM-V02 found a structured update-cost/retention tradeoff but showed that V0.11's global noise estimator confuses revisions with noise and harms revision accuracy.

**Latest run:** [M03-BRN-CONTINUAL-STREAM-V03](../experiments/milestone_03/M03-BRN-CONTINUAL-STREAM-V03_20261215_114651.md); five fresh seeds. V0.12 produced no MAP changes vs V0.10, despite 44% extra state. V0.10 remains the active sparse BRN reference.

**Next:** measure V0.10 posterior confidence calibration on held-out keys/forms; compare raw confidence routing with a validation-only calibration map, global-copy, and last-write. Use parser-predicted memory reads without clean retrieval-ID injection; report Brier/NLL/ECE, exact answers, prose loss, runtime, and memory.

## Resume here

No experiment is running. Goal: discover an efficient, continuously learning language-model primitive. V16 improved named-key retrieval, but V17/V18 moved to name-free quote addressing. The V18 low-rank metric fell below chance on held-out identities; the V17 TF-IDF baseline remains the only positive content-addressing signal. This is not yet a language-model breakthrough.

Full milestone-by-milestone roadmap: [RESEARCH_ROADMAP.md](../RESEARCH_ROADMAP.md).

**Historical score under the former broad-goal weighting: 42.0% complete; 58.0% remained.** This is superseded by the active BRN-first score (31% / 69%) above and is retained only to explain older experiment notes.

## Latest experiment: M10 V18 low-rank content retrieval

- Five seeds, all 5,841 quotes, ten held-out prompt forms (58,410 test prompts), 274 candidate profiles, 219/55 identity split; exact query quote removed from every profile.
- Learned 16,385-parameter metric: held-out accuracy **0.141% ± 0.085%**, below 0.365% chance in all five seeds; seen-ID 6.30% ± 0.30%. Frozen full-prompt LSA 2.04%; V17 char TF-IDF quote-only 6.67%. Training averaged 5.70 sec/seed; peak RSS ~946 MiB.
- Decision: reject low-rank profile metric for this task; no decoder integration and no roadmap credit. No language metric tested.
- Report/raw: [V18 report](../experiments/milestone_08/M10-NAME-FREE-QUOTE-ADDRESS-LOWRANK-V18_20261215_094147.md), [raw](../results/raw/M10-NAME-FREE-QUOTE-ADDRESS-LOWRANK-V18_20261215_094147.json).

## Latest experiment: M10 V17 name-free quote-address lexical screen

- Full coverage: 5,841 non-final utterance queries from 228 speakers; all 274 profiles retained; exact quote removed from every profile per query; fixed 219/55 identity split. CPU, deterministic vectors plus five shuffled-profile controls.
- Character 3–5-gram TF-IDF: **6.61% overall / 6.67% held out**. Word 1–2-gram TF-IDF: **5.41% / 5.22%**. Chance 0.365%; shuffled controls 0.41% ±0.18% and 0.39% ±0.11%. Runtime 4.4 sec, peak RSS ~374 MiB.
- Interpretation: weak lexical content signal, not a learned model. Derived exact-copy accuracy equals retrieval and is not independent. No language metric or baseline win; no roadmap credit.
- Report/raw: [V17 report](../experiments/milestone_08/M10-NAME-FREE-QUOTE-ADDRESS-LEXICAL-V17_20261215_092745.md), [raw](../results/raw/M10-NAME-FREE-QUOTE-ADDRESS-LEXICAL-V17_20261215_092745.json).

## Latest experiment: M10 V16 dual encoder

- Same five-seed fixed split as V15: 219/274 identities in QA training; 55 held out but kept in memory; 600 updates; four train templates, ten held-out templates; 2,740 queries/seed; CPU, four threads.
- Shared character-level BiGRU dual encoder: unseen identity **58.44% ± 7.72%**; seen identity/new prompt **72.70% ± 2.81%**; shuffled-key unseen **2.29% ± 1.00%**; training retrieval **99.13% ± 0.24%**.
- Compared with V15 cross-attention, unseen-ID gain was **+40.44 ± 12.99 pp on all five shared seeds**. Training time was **59.83 ± 3.45 sec** vs **192.10 ± 4.59 sec** (~3.2× faster); 37,409 parameters vs 33,249. Lexical key match scored 98.18%. Unseen template performance ranged 25.5–82.2%.
- Interpretation: real retrieval improvement and speedup over V15; still prompt-sensitive and below lexical matching because names are explicit in queries. No copy decoder, LM NLL or prose generation tested. No roadmap credit; retain 42.0%.
- Report/raw: [V16 report](../experiments/milestone_08/M10-LEAVE-IDENTITY-OUT-DUAL-ENCODER-V16_20261215_090900.md), [raw results](../results/raw/M10-LEAVE-IDENTITY-OUT-DUAL-ENCODER-V16_20261215_090900.json).

## Next experiment

Test event-level address memory: keep each utterance separate, exclude exact query copies, score the query against memory events, and aggregate nearest matches by speaker with max and top-k pooling. Preserve all 5,841 queries, 219/55 identity split, V17 lexical controls, five seeds, and shuffled-memory controls. Do not integrate copying unless retrieval improves reproducibly.

Workspace: `D:\projects\NEURAL_RESEARCH\neuron-research-lab`; CPU PyTorch, four threads.
