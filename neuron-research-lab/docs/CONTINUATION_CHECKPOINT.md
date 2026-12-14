# Continuation checkpoint — 2026-12-14

## Resume here

The V34 experiment is complete. Its raw results, report, and plot were generated; there is no active run to wait for and no need to rerun it. Read this checkpoint, then continue from `CURRENT_STATUS.md` and the focused plan in `docs/ROADMAP_TO_LANGUAGE_GENERATION.md`.

The first follow-up is also complete: M13 byte-payload V01 ran five seeds on a controlled stream. Literal payload storage plus two-confirmation updates achieved 100% exact output for unseen strings; fixed categorical IDs achieved 0%, and payload last-write achieved 90.8% under injected one-off noise. The parser was an exact template regex and there was no learned decoder. This is only an interface diagnostic; roadmap remains 41.5%.

Artifacts: `experiments/milestone_08/M13-BRN-BYTE-PAYLOAD-V01_20261214_003518.md`, `results/raw/M13-BRN-BYTE-PAYLOAD-V01_20261214_003518.json`, `results/plots/M13-BRN-BYTE-PAYLOAD-V01_20261214_003518.svg`; runner `scripts/run_m13_brn_byte_payload_v01.py`.

**Language-model roadmap: 41.5% complete; 58.5% remains.** This is a weighted evidence-gate estimate. V34 does not change it: the language-like samples are still incoherent, the established four-gram control is substantially better, there is no efficiency win, and the latent byte association is not BRN/EDRN.

## Latest experiment: V34

- **Question:** Does the V33 2,000-update result transfer from Tiny Shakespeare to Frankenstein, including free-generation structure?
- **Protocol:** Three paired seeds `[29301, 29307, 29317]`, same Frankenstein chronological 80/10/10 split as V31R2, 2,000-update GRU controls and jointly learned local/global memory routes, plus frozen-address and four-gram controls. The final 10% was held out from training and calibration.
- **Measured primary result:** joint-global test NLL **2.14435 ± 0.01046 nats/byte**, versus matched GRU21 **2.22437 ± 0.01698**; paired gain **0.08002 ± 0.01363**, lower on 3/3 seeds. Primary screening gate passed.
- **Key ablation:** joint-global beat joint-no-memory by only **0.01359 ± 0.01442 nats/byte** (3/3), with per-seed gains 0.00164, 0.02960, and 0.00952.
- **Established control:** calibrated four-gram mixture scored **1.48763 ± 0.00185**, substantially better than every neural route.
- **Longer-budget comparison:** joint-global improved **0.43111 ± 0.03600** vs paired 500-update runs. Matched GRU21 improved more: **0.50319 ± 0.04708**.
- **Generation/cost:** generated samples remained garbled. Against the 500-update source, distinct-bigram ratio fell **0.03838 ± 0.02352** and repeated-fourgram fraction rose **0.07030 ± 0.01354**. Joint-global used 14,081 parameters plus a 385,920-byte bank and trained in **144.01 s/seed** vs **113.15 s** for GRU21. No useful-generation or efficiency result.
- **Interpretation:** replicated narrow teacher-forced loss gain over a small GRU, but not over the four-gram control. Most of the gain is not attributable to the external bank. This is an established latent nearest-neighbor-style associative approach, not a novel symbolic neuron and not a breakthrough.

### V34 artifacts

- Report: `experiments/milestone_08/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01V34-FRANKENSTEIN-LONG-BUDGET_20261213_135153.md`
- Raw per-seed results: `results/raw/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01V34-FRANKENSTEIN-LONG-BUDGET_20261213_135153.json`
- Plot: `results/plots/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01V34-FRANKENSTEIN-LONG-BUDGET_20261213_135153.svg`
- Config: `experiment_configs/m09_learned_associative_byte_lm_v01v34_frankenstein_long_budget.json`
- Runner: `scripts/run_m09_learned_associative_byte_lm_v01.py`

## Research history to preserve

1. **V27–V30:** full-covariance delta updates are established IA-DeltaNet-style updates; correlation benefits were narrow and the predeclared multi-profile gate failed. Static, residual, and online fast weights over frozen GRU states all selected zero fusion on natural text. Stop iterating this frozen-state interface; this does not reject all learned memory.
2. **V31/V31R1/V31R2:** jointly learned latent address memory reduced held-out NLL against matched GRUs on Tiny Shakespeare and Frankenstein across 15 seeds. On Frankenstein, its gain over joint-no-memory was only 0.00517 ± 0.00332. Four-gram controls were much stronger; generation was incoherent.
3. **V32:** bank thinning on reused test data reduced state and lookup time with negligible quality change. It is a secondary storage/runtime diagnostic, not a new model result. Do not tune density further.
4. **V33/V34:** 2,000 updates improved neural-model NLL on two books, with three seeds per long-budget screen. V34 confirms a matched-GRU loss gain but its external-bank increment remains small; longer training did not make generation readable or beat four-gram.
5. **Separate BRN/EDRN evidence:** synthetic fact retrieval and short answer generation have replicated gains, including M13 fixed-vocabulary BRN-supervised generation (52.36% ± 5.85% exact answers vs 19.14% ± 1.58% standard BRN on five fresh paired seeds). This does not demonstrate compositional generalization or open-ended prose generation.

## Gaps and drift to resolve next

- The formal next gate in `docs/ROADMAP_TO_LANGUAGE_GENERATION.md` is **M13 compositional value/query transfer**: the best answer generator relies on categorical value IDs and fixed spelling/template families. The plan marks unseen spellings/combinations and held-out query wording as pending. Before building a new experiment, search all reports/configs/results to confirm that no later run actually closed this gate.
- A separate, previously planned **M10 natural-document-context-to-prose** experiment also remains open. M10 V01 used BRN hints at factual answer positions; it did not inject retrieved memory context across ordinary prose continuation positions. The planned test should be recovered from `CURRENT_STATUS.md`'s historical entry and `RESEARCH_LOG.md`'s “M10 BRN natural-text side-channel V01” section.
- Recent V31–V34 work was a useful but separate latent byte-memory branch. Do not present it as symbolic BRN/EDRN progress, and do not continue its bank tuning absent a new, falsifiable hypothesis.

## Recommended next session actions

1. Read this checkpoint, the top of `CURRENT_STATUS.md`, the full M13/M10 history in `RESEARCH_LOG.md`, and `docs/ROADMAP_TO_LANGUAGE_GENERATION.md`.
2. Run M13 byte-payload V02: replace the template regex with a learned parser/value-span extractor while retaining raw observed spans. Use held-out spellings and query wording; compare fixed-ID BRN, last-write payload, confirmation payload, and a direct-span oracle. Score parser key accuracy, span exactness, retrieval, exact generation, revisions/noise, state, and runtime independently. V01's perfect-regex result is only a ceiling.
3. If V02 parser/retrieval pass, complete M10 natural-document context integration: supply BRN/EDRN retrieved context during actual prose continuation, not only answer slots. Compare no-memory, last-write, BRN, and EDRN with matched decoder/data/budget. Score ordinary held-out next-byte loss separately from memory-dependent fact continuation and free-generation samples; build memory from training documents only.
4. Preserve failed runs and update report/raw/plot/log/status. Change the roadmap percentage only when a written language evidence gate passes. Do not describe exact payload copying as learned semantic composition.

## Environment and reproducibility

The V34 run used Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6, CPU-only execution with four threads on Intel64 Family 6 Model 142 Stepping 12. Reproduce V34 with:

```powershell
.venv\Scripts\python.exe scripts\run_m09_learned_associative_byte_lm_v01.py --config experiment_configs\m09_learned_associative_byte_lm_v01v34_frankenstein_long_budget.json
```

Reproduction is for auditing only; the existing run is complete and its historical results must not be overwritten.
