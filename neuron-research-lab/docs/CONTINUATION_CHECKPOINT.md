# Continuation checkpoint — 2026-12-14

## Resume here

No run is active. The latest completed cycle diagnosed the byte decoder interface using a deterministic copy override. The project's objective is still discovering a more efficient, continuously learning language-model primitive. Controlled-task breakthroughs have been established; no open-ended language-model breakthrough has been established.

The project has substantial controlled-task achievements that must not be erased from the summary: SGTM beat EDRN by +12.9 ± 5.8 pp in exact byte answer generation on 10/10 paired seeds; it transferred across two held-out query forms. Fresh-domain EDRN stability-confidence reached 24.14% ± 2.80% exact no-candidate-list answers vs 0.09% EDRN-global and 15.95% BRN-confidence. BRN-supervised generation reached 52.36% ± 5.85% vs 19.14% standard BRN on five fresh seeds. These are real results on finite-vocabulary synthetic fact tasks, not an open-ended language-model breakthrough. The status file and research log preserve their full details.

**Language-model roadmap: 41.5% complete; 58.5% remains.** This is a weighted evidence-gate estimate, not a capability or probability.

## Latest: M10 copy-interface V03

- Three paired seeds `[73701, 73707, 73713]`; direct, last-write, BRN-global, BRN-confidence, and hard-copy inference routes; same 64-unit byte-GRU, parser, generated episodes, 120 updates, and ordinary Tiny Shakespeare schedule.
- Soft BRN-confidence NLL gain over direct on the controlled continuation target: **0.0641 ± 0.0062 nats/byte**, 3/3 seeds. Exact value-prefix accuracy was **0%**; exact full-continuation accuracy was **0%**.
- The evaluation-only hard copy override forced retrieved bytes at target value positions. Exact value-prefix output was **44.91% ± 1.12%**, identical to BRN retrieval exactness on each seed. Full continuation exactness remained zero because the suffix still comes from the weak decoder. Hard-copy likelihood is uncalibrated and excluded.
- This separates two failures: retrieval is correct only about 45% of the time, and soft logit bias cannot make the decoder emit even correctly retrieved value strings under this budget. Hard copy is a diagnostic ceiling, not a trained architecture or language result.
- Shakespeare PPL is essentially unchanged; this task uses generated facts and controlled prose prompts, no free-running evaluation and no EDRN/n-gram comparator. No roadmap credit.
- Two implementation attempts failed before completion (integer/float scatter mismatch, then overflow computing perplexity after hard intervention); fixes were applied and final three-seed run completed.

Artifacts:
- Report: `experiments/milestone_08/M10-BRN-CONTINUATION-COPY-INTERFACE-V03_20261214_121631.md`
- Raw: `results/raw/M10-BRN-CONTINUATION-COPY-INTERFACE-V03_20261214_121631.json`
- Plot: `results/plots/M10-BRN-CONTINUATION-COPY-INTERFACE-V03_20261214_121631.svg`
- Runner/config: `scripts/run_m10_brn_prose_continuation_v03.py`, `experiment_configs/m10_brn_prose_continuation_v03.json`

## Protocol correction: V01 and V02

M10 V01 omitted the context key in two prompt forms while different contexts had different target values; distinct slots aliased to identical prompts. Preserve V01 but do not interpret its comparison. V02 fixed this and measured the same soft-route result with zero exact value prefixes/full continuations. Report: `experiments/milestone_08/M10-BRN-NARRATIVE-CONTINUATION-V02_20261214_120236.md`.

## Prior linked screen: M13 factorized payload memory

Three seeds, 48 slots, unseen lexical combinations, nine two-observation revisions, five isolated noisy writes. Unseen retrieval: learned span + confirmation **81.9% ± 21.4%**, learned + last-write **75.0% ± 19.1%**, oracle span + confirmation 100%, fixed IDs 0%. Keys were oracle controlled and values were copied from generated templates. This is a parser/storage diagnostic, not language progress. Report: `experiments/milestone_08/M13-FACTORIZED-PAYLOAD-MEMORY-V01_20261214_114848.md`.

## Next experiment

Do not repeat the already completed closed-vocabulary SGTM/EDRN/BRN comparisons. The unclosed milestone is document-grounded generation. A data-readiness scan now favors Tiny Shakespeare's explicit speaker tags for the first source-grounded bridge: use the existing chronological 90/10 split, build memory from training text only, and report the 555 known-speaker test lines separately from the 317 cold-start lines. Train a matched byte-GRU with no memory and compare retrieved-answer conditioning and a literal-copy upper bound. Score exact utterance recall, ordinary held-out byte loss, free-running text, and runtime/state separately. The Alice speaker-name heuristic was too ambiguous for reliable labels. After this narrow source-grounded test, move to learned extraction on ordinary prose and a second corpus. M10 V02/V03 use generated facts/prompts and therefore do not close this gate.

Data-readiness report and reproducible script: `experiments/milestone_08/M10-DOCUMENT-MEMORY-CORPUS-READINESS-AUDIT-V01_20261214.md`, `scripts/audit_document_memory_corpora_v01.py`.

Keep roadmap at 41.5% until an appropriate language evidence gate passes. Record failures and report synthetic task limits plainly.

## Environment

Workspace `D:\projects\NEURAL_RESEARCH\neuron-research-lab`; Python `.venv`; CPU PyTorch 2.15.0+cpu; four Torch threads.

```powershell
.\.venv\Scripts\python.exe scripts\run_m10_brn_prose_continuation_v03.py
```
