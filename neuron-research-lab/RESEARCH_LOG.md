# Research log — fast-weight memory from synthetic recall to byte language — 2026-12-13

## V31: jointly learned associative address for byte prediction

### Why this direction

The status-history audit found a gap: a planned BRN/EDRN natural-document-context path into prose continuation was never completed. The lab instead spent several cycles on established n-gram retrieval fusion and post-hoc fast weights over frozen GRU states. V28–V30 rejected that frozen-state interface. V31 is a deliberately separate candidate: a causal byte-GRU learns its query/key address jointly with a top-k latent key/value memory. It does **not** implement symbolic BRN/EDRN state discovery or relation parsing, and therefore does not close that earlier gap by itself.

Nearest-neighbor retrieval for LMs is established work, including [kNN-LM](https://arxiv.org/abs/1911.00172) and [Memorizing Transformers](https://arxiv.org/abs/2203.08913). A separate [generation study](https://aclanthology.org/2023.emnlp-main.929/) cautions that perplexity improvements need not improve open-ended text quality. V31 tests a small, joint-learning variant and keeps free generation as a separate criterion; it makes no novelty claim.

### Screening protocol

Tiny Shakespeare raw bytes; chronological 80/10/10 train/calibration/test; five paired seeds `[29101, 29107, 29117, 29123, 29129]`; context 128; batch 16; 250 shared pretraining updates plus 250 memory-objective updates; matched GRUs trained for 500 updates; 4 CPU threads. Test positions sampled every 16 bytes. Controls include GRU20-500, parameter-matched GRU21-500, frozen-address retrieval, joint memory with external lookup disabled, local causal memory, and compact 4-to-1-byte n-gram backoff. Calibration selects memory scale and n-gram mixture; the final 10% is untouched. Primary rule: joint-global must improve at least 0.02 nats/byte over both GRUs on ≥4/5 seeds with no more than a 1 pp mean accuracy loss.

### Screening results

- Joint global memory: **2.63573 ± 0.04808 nats/byte**, byte accuracy **28.02% ± 1.30%**, 14,081 parameters, 37.80 s/seed training, 1.00 MB global bank.
- Parameter-matched GRU21-500: **2.77682 ± 0.04893**, accuracy **25.36% ± 1.83%**, 13,822 parameters.
- Paired joint-global gains: **0.14108 ± 0.09226 nats/byte** vs GRU21 and **0.19350 ± 0.04378** vs same-width GRU20; 5/5 lower NLL. Joint-global also beat joint-no-memory by **0.04785 ± 0.02417**, 5/5.
- Frozen-address memory did not transfer the gain: 3.13337 ± 0.07917 NLL and worse than both GRU controls.
- Four-gram backoff remained the strongest control at **1.88853 ± 0.00674 NLL** and **48.60% ± 0.10%** byte accuracy. Joint/local memory routes were slower than the plain GRU in this screen; the global association bank adds substantial state.
- **Gate passed** for the narrow language-model loss comparison. Free samples were still garbled; no working-generation or efficiency result.

### V31R1 fresh-seed reproduction

Same Tiny Shakespeare bytes, split, model, optimizer budget, and evaluation; seeds changed to `[29201, 29207, 29217, 29223, 29229]`. Results: joint-global **2.66859 ± 0.06965** nats/byte, accuracy **27.86% ± 1.43%**; matched GRU21 **2.75068 ± 0.04037**, accuracy **26.30% ± 2.07%**. Paired gains were **0.08208 ± 0.04932 nats/byte** vs GRU21 and **0.20767 ± 0.07470** vs GRU20, lower NLL on 5/5 seeds. Joint-global beat joint-no-memory by **0.07420 ± 0.05261**, 5/5. Thus the preregistered threshold passed on all five fresh seeds. Four-gram backoff remained much stronger at **1.89954 ± 0.00722**. The generation sample remains incoherent. Joint-global uses 14,081 parameters and a 1,003,752-byte bank; its mean training was 41.55 s vs 33.47 s for GRU21. The route inference timings varied materially between runs, so no throughput conclusion is made.

### V31R2 fresh-corpus reproduction

Frankenstein raw bytes; new 80/10/10 chronological split; five fresh seeds `[29301, 29307, 29317, 29323, 29329]`; identical model code, context, optimizer updates, calibration, sampling, and baseline controls. Joint-global scored **2.57907 ± 0.03880 nats/byte**, byte accuracy **27.75% ± 0.68%**, vs parameter-matched GRU21 **2.71212 ± 0.03396** and **25.10% ± 2.13%**. Paired NLL gains were **0.13305 ± 0.04369** vs GRU21 and **0.12683 ± 0.03206** vs GRU20; 5/5 seeds in each comparison, so the predeclared gate passed. The key ablation changed the interpretation: joint-no-memory scored **2.58425 ± 0.03769**, and joint-global improved it by only **0.00517 ± 0.00332** (5/5), with byte accuracy 0.51 pp lower. The learned gate averaged **0.044** and global retrieval top-1 byte accuracy was **13.35% ± 3.35%**. The four-gram baseline scored **1.53541 ± 0.00444**, much lower loss and higher accuracy (55.91%). Joint-global had 14,081 parameters, 385,920-byte association bank, 37.83 s/seed training vs 29.79 s for GRU21, and 0.72 s test inference vs 0.53 s for GRU21. The generated sample was incoherent.

**Interpretation:** the jointly trained route beats matched GRUs in both books, but the persistent external bank is not the main source of the Frankenstein gain; the joint-no-memory model accounts for nearly all of it. The bank's incremental benefit is corpus-sensitive (0.048–0.074 NLL on Shakespeare blocks, 0.005 on Frankenstein). The established 4-gram remains ahead by about 0.75–1.04 nats/byte. No generation, efficiency, BRN/EDRN, or architecture breakthrough is established. Roadmap remains **41.5% complete / 58.5% remaining**.

### Decision and next experiment

The joint training path reproduces across two books and beats matched GRUs on teacher-forced held-out loss. The external bank provides a small consistent increment on Frankenstein but does not account for most of the gain; it remains much weaker than the n-gram control. This is not a breakthrough or a useful language generator: outputs are garbled, costs are higher, and the model is not BRN/EDRN. Do not add milestone credit yet. V32 completed a post-hoc bank-density screen; see below. The later open gap remains a BRN/EDRN natural-document-context path into actual prose learning, tested separately from standard nearest-neighbor retrieval.

## V32: global-bank density screen (secondary diagnostic)

**Hypothesis:** the low-gate Frankenstein memory is being suppressed by too many distractor addresses. Thin the global bank using byte write strides 64/128/256/512/1024, calibrate the memory-scale multiplier on the middle 10%, then score the final 10%. No model was retrained. The final block had already been scored in V31R2 and is reused here; V32 is exploratory, not independent confirmation.

On five saved V31R2 checkpoints, calibration selected stride 128 on two seeds and stride 256 on three. Fixed stride 128 halved bank state from **385,920 B to 192,960 B**, cut mean build time from **0.835 s to 0.432 s**, and lowered query time from **0.728 s to 0.420 s**. Test NLL changed from **2.57907 ± 0.03880** at stride 64 to **2.57814 ± 0.03874** at stride 128 (paired Δ **−0.00094 ± 0.00099**, lower on 4/5); top-1 retrieval rose from 13.35% to 14.37%. This is a tiny held-out effect on a reused test block. The per-seed calibration-selected density scored **2.57847 ± 0.03839**, only 0.00060 lower than stride 64 on average and better on 3/5 seeds. It did not meaningfully improve over the no-memory ablation (selected route vs joint-no-memory Δ **−0.00577 ± 0.00136**). Thus the density hypothesis is not supported as a quality improvement; the only practical signal is a smaller, faster bank with nearly unchanged quality. Stop tuning bank stride.

Report: `experiments/milestone_08/M09-ASSOCIATIVE-MEMORY-DENSITY-V32_20261213_131711.md`; config `experiment_configs/m09_associative_memory_density_v32.json`; runner `scripts/run_m09_associative_memory_density_v32.py`; raw and SVG share the report stem.

## V33: longer training budget and free-generation screen

**Question:** were V31's garbled samples mainly caused by the 500-update training budget? Use the same three seeds `[29101, 29107, 29117]` as the V31 screen, and extend the shared pretraining from 250 to 250 plus 1,750 joint memory-objective updates. Controls receive 2,000 optimizer updates; models use the same 80/10/10 Tiny Shakespeare split and calibration/test positions. Generate 512 bytes from `ROMEO:` and preserve the first 240 decoded characters for paired comparison with the 500-update samples. The character measures (UTF-8 replacement fraction, alphabetic/space ratios, unique bigram ratio, repeated 4-gram fraction) are descriptive only, not validated fluency metrics.

**Results:** joint-global test NLL **2.15257 ± 0.02679**, byte accuracy **37.22% ± 0.36%**, vs parameter-matched GRU21-2000 **2.28037 ± 0.04270**, accuracy **34.93% ± 1.16%**. Paired gain was **0.12780 ± 0.06680 nats/byte**, lower loss on 3/3; the predeclared screening gate passed. It also beat joint-no-memory by **0.06707 ± 0.01177**, 3/3. Against the same seeds' 500-update joint-global runs, the NLL reduction was **0.50293 ± 0.06376**. The four-gram control still scored **1.81855 ± 0.00571** and 48.73% byte accuracy.

The samples improved in visible source-style structure (speaker-like headers, line breaks, more frequent familiar English fragments) but remained ungrammatical; e.g. the joint output begins `Norger / And mace wece the to so crotherollen...`. The descriptive metrics did not support a broad quality improvement: paired distinct-bigram ratio fell **0.0614 ± 0.0285**, and repeated 4-gram fraction rose **0.0506 ± 0.0169** vs the 500-update outputs. Joint-global used 14,081 parameters plus a 1,003,752-byte bank, took **128.03 s/seed** to train vs **100.93 s** for GRU21, and **1.44 s** test inference vs **1.00 s**; no efficiency advantage. Frozen-address retrieval remained much worse than GRU. **Conclusion:** undertraining explains part of the loss gap and yields more language-shaped samples, but the model is still not a working text generator by the stated practical goal. This is not a breakthrough. Roadmap remains **41.5% complete / 58.5% remaining**.

Report: `experiments/milestone_08/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01V33-LONG-BUDGET_20261213_132458.md`; config `experiment_configs/m09_learned_associative_byte_lm_v01v33_long_budget.json`; source paired screen `results/raw/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01_20261213_122301_DIAGNOSTIC_CORRECTED.json`.

## V34: long-budget transfer to Frankenstein

**Question:** does V33's 2,000-update result transfer to another book, and does extra training make free output more readable? Three paired seeds `[29301, 29307, 29317]` reused the V31R2 Frankenstein split and compared 2,000-update GRU controls, joint latent-memory routes, frozen-address controls, and calibrated four-gram backoff. The protocol kept the chronological 80/10/10 split; the final tail remained untouched for training and calibration.

**Results:** joint-global scored **2.14435 ± 0.01046 nats/byte**, versus **2.22437 ± 0.01698** for parameter-matched GRU21, a paired gain of **0.08002 ± 0.01363** (lower NLL on 3/3 seeds). It beat joint-no-memory by **0.01359 ± 0.01442** (3/3), with paired gains `[0.00164, 0.02960, 0.00952]`; the external bank's incremental benefit is small. The four-gram mixture remained far ahead at **1.48763 ± 0.00185**. Against matched GRU, the primary NLL screen passed; this is a narrow held-out-loss result, not a readable-generation gate.

**Longer-budget comparison:** relative to same-seed 500-update models, joint-global NLL fell **0.43111 ± 0.03600**. The same reduction was **0.50319 ± 0.04708** for GRU21, **0.42144 ± 0.03147** for joint-no-memory, and only **0.04767 ± 0.00458** for the four-gram mixture. Thus more optimization improves the learned models, but the associative route did not have the largest paired reduction.

**Generation and cost:** Frankenstein samples remained garbled; joint-global's distinct-bigram ratio fell **0.03838 ± 0.02352** and repeated-fourgram fraction rose **0.07030 ± 0.01354** versus paired 500-update samples. The model used 14,081 parameters and a 385,920-byte global bank; training took **144.01 s/seed** versus **113.15 s** for GRU21. Test inference was 0.49 s versus 0.43 s. No efficiency or working-generation improvement is established. The V34 bank is a learned latent next-byte association, not BRN/EDRN relational state.

**Decision:** retain V31–V34 as a reproducible but weak byte-prediction branch; do not continue bank-density tuning or call it a breakthrough. Resume the open BRN/EDRN language path. The explicit M13 compositional value/query-transfer gate is still marked pending, while M10's planned natural-document-context-to-prose experiment was never completed; check existing artifacts before selecting the next protocol. Keep the language roadmap at **41.5% complete / 58.5% remaining**.

Report: `experiments/milestone_08/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01V34-FRANKENSTEIN-LONG-BUDGET_20261213_135153.md`; raw JSON, plot, and config use the same V34 stem (config `experiment_configs/m09_learned_associative_byte_lm_v01v34_frankenstein_long_budget.json`).

Artifacts:

- V31 screen: corrected report `experiments/milestone_08/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01_20261213_122301_DIAGNOSTIC_CORRECTED.md`; config `experiment_configs/m09_learned_associative_byte_lm_v01.json`; corrected raw and diagnostic in `results/raw/` with the `...20261213_122301_DIAGNOSTIC_CORRECTED` stem.
- V31R1: `experiments/milestone_08/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01R1-FRESH-SEEDS_20261213_124533.md`; config `experiment_configs/m09_learned_associative_byte_lm_v01r1_fresh_seeds.json`.
- V31 architecture: `architectures/experimental/learned_associative_byte_lm_v01.md`; runner `scripts/run_m09_learned_associative_byte_lm_v01.py`.
- V31R2: `experiments/milestone_08/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01R2-FRANKENSTEIN_20261213_130016.md`; config `experiment_configs/m09_learned_associative_byte_lm_v01r2_frankenstein.json`.

## V27: correlation, revision, and capacity screen

**Question:** do covariance-aware delta writes preserve associations under correlated keys and revisions?

**Literature/novelty check:** the diagonal and full-covariance directions are the same update family as published Interference-Aware DeltaNet (IA-DeltaNet), which derives `u = C⁻¹k / (kᵀC⁻¹k)` and a diagonal approximation. This cycle tests those established rules in our regimes; it does not introduce them. See `docs/fast_weight_memory_related_work.md` and [the IA-DeltaNet paper](https://arxiv.org/abs/2611.34985).

**V27 over-capacity pilot:** five seeds, 64 arbitrary keys in 16 dimensions, eight revised keys. The setup is a stress pilot because low revised-key accuracy mixes update interference with limited readout capacity. The first invocation stopped before measurements because `zipf_exponent` was absent; the next computed stream metrics but failed before artifact writing because threshold fields were absent. Both were runner/configuration failures, not experiment results. The corrected pilot was executed and preserved. It is not used to rank update rules.

**V27R1 rank-feasible screen:** five fresh seeds, 16 keys/16 dimensions, four revisions. At correlation 0.0/0.5/0.85, standard delta unchanged-key retention was 1.000/1.000/0.983; full-covariance delta was 1.000/1.000/1.000. Revised-key accuracy for standard delta was **0.80/0.75/0.65**, versus **1.00/1.00/0.95** for full covariance, paired mean gains **+0.20/+0.25/+0.30**. The full-covariance route tied or improved in all 15 paired cases. However, its predeclared gate required old-key retention gains, and retention was already at ceiling, so the rule failed. Full covariance used 2,304 state bytes vs 1,280 for delta and updated at about 19 μs/event vs 8 μs.

**V27R2 fresh-seed replication:** the revised-key gains were +0.10/+0.15/+0.25 at correlation 0.0/0.5/0.85. A ≥0.15 gain occurred on 2/5, 3/5, and 4/5 seeds, respectively; retention was 1.000 for both routes. The predeclared rule required the gain in at least two profiles and passed only 1/3 profiles. Thus the signal is limited to highly correlated keys. It is not a general associative-memory win.

## V28–V30: language task transfer and decision

**V28 static frozen-state memory:** train a 13,056-parameter 20-unit byte-GRU on 80% of Tiny Shakespeare; fit additive, delta, diagonal, and full-covariance memories from normalized GRU states sampled every 32 bytes; fit one positive logit scale on the next 10%, evaluate the final 10% every 16 bytes. Five seeds. GRU NLL was **3.21675 ± 0.02718 nats/byte**, accuracy **16.80% ± 0.98%**. Every memory selected α=0 on every seed, exactly matching the GRU. Memory-only accuracy ranged 5.70–14.70%, below the GRU. Preconditioned writes added 80 B or 1,600 B and were slower. **Hypothesis failed:** this frozen hidden-state linear readout did not carry useful next-byte information.

**V29 independent residual memory:** GRU training 70%, residual memory fit on a separate 70–80% block the GRU never trained on, calibration 80–90%, untouched final 10%. Six label/residual update variants, five fresh seeds. Every route selected α=0. GRU/test fused NLL was **3.20630 ± 0.04196** and accuracy **16.71% ± 1.45%**. Standalone memory accuracy stayed below the GRU. **Hypothesis failed:** removing in-sample residual bias did not make the memory useful.

**V30 prequential residual memory:** same 70/10/10/10 split; after scoring each sampled byte, reveal that true byte and update a bounded fast state; calibration/test states were reset to the same memory-fit checkpoint. Four update rules, five fresh seeds. Every route again selected α=0. Final-tail NLL remained **3.23730 ± 0.03270**, accuracy **16.89% ± 1.88%**, exactly matching GRU-only. Full-covariance memory state was 22,080 B; test-time update cost averaged about 72 μs per sampled update. **Hypothesis failed:** teacher-forced online updates did not provide useful prediction signal in this interface. The run wrote all five per-seed rows and raw JSON; a typo in report assembly (`np.__version()` call) stopped the first report step. The typo was corrected and a separate renderer produced the report, plot, and leaderboard without rerunning or altering measurements.

**Decision:** stop iterating on post-hoc linear fast-weight memories over frozen GRU keys. The data show an address/representation mismatch for this setup; they do not rule out all continual-learning architectures. The full-covariance write method is published IA-DeltaNet. No language-model baseline was beaten, no generation-quality test was run, and the roadmap remains **41.5% complete / 58.5% remaining**.

## Artifact index

- V27 pilot: `experiments/milestone_02/M02-FAST-WEIGHT-INTERFERENCE-V27-PILOT-OVERCAPACITY_20261213_010515.md`; raw JSON and SVG share the same stem.
- V27R1: report/raw/plot stem `M02-FAST-WEIGHT-INTERFERENCE-V27R1-RANK-FEASIBLE_20261213_010542`; config `experiment_configs/m02_fast_weight_interference_v27r1_rank_feasible.json`.
- V27R2: report/raw/plot stem `M02-FAST-WEIGHT-INTERFERENCE-V27R2-FRESH-SEED-REPLICATION_20261213_010749`; config `experiment_configs/m02_fast_weight_interference_v27r2_fresh_seed_replication.json`.
- V28: report/raw/plot stem `M02-FAST-WEIGHT-NATURAL-TEXT-V28_20261213_011405`; config `experiment_configs/m02_fast_weight_natural_text_v28.json`.
- V29: report/raw/plot stem `M02-FAST-WEIGHT-RESIDUAL-MEMORY-V29_20261213_011953`; config `experiment_configs/m02_fast_weight_residual_memory_v29.json`.
- V30: report/raw/plot stem `M02-ONLINE-RESIDUAL-MEMORY-V30_20261213_012551`; config `experiment_configs/m02_online_residual_memory_v30.json`.

## Next experiment

V34 is complete. The first follow-up, M13 raw-byte payload V01, is now implemented and run; see the result below. Next work is to replace its perfect regex parser with a learned text interface while preserving raw payloads, then evaluate BRN/EDRN update behavior under held-out spellings. M10 natural-document-context-to-prose remains the integration target. Do not change the language roadmap score for the synthetic payload diagnostic.

## 2026-12-14 — M13 BRN byte-payload V01

**Question:** can memory return an observed value spelling that was never present in the fixed categorical decoder vocabulary, and how does confirmation compare with last-write under isolated noise?

**Protocol:** five paired seeds `[73101, 73107, 73113, 73119, 73129]`; 48 relation slots per seed; 16 training spellings and 16 unseen combinations of seen morphemes; three templated fact forms; 20% two-confirmation revisions and 10% isolated conflicting writes. A matched template regex extracted `(slot, raw value bytes)`. Compared a fixed-ID table, payload last-write, and payload memory requiring two agreeing observations to commit a changed value. No decoder was trained; output was literal retrieval/copy.

**Results:** regex extraction exactness was 100% on these generated templates. For unseen combinations, fixed-ID exact output was **0.0% ± 0.0%**, payload last-write **90.8% ± 3.5%**, and two-confirmation payload memory **100.0% ± 0.0%** across seed-level slot accuracy. For seen values, the corresponding results were 100.0%, 92.5% ± 3.5%, and 100.0%. The two-confirmation route rejected the injected isolated bad writes and committed the designed paired revisions. Estimated payload state averaged 734 B for last-write and 793 B for confirmation.

**Interpretation:** supports the raw-byte memory interface over a fixed ID-to-spelling table and demonstrates the expected revision/noise tradeoff in this controlled stream. It does **not** show learned parsing, semantic composition, neural BRN superiority, or language generation: the exact answer string is copied from the source fact using a perfect template-specific extractor. Keep roadmap at **41.5% / 58.5% remaining**.

**Artifacts:** report `experiments/milestone_08/M13-BRN-BYTE-PAYLOAD-V01_20261214_003518.md`; raw `results/raw/M13-BRN-BYTE-PAYLOAD-V01_20261214_003518.json`; plot `results/plots/M13-BRN-BYTE-PAYLOAD-V01_20261214_003518.svg`; runner `scripts/run_m13_brn_byte_payload_v01.py`.

**Next experiment:** V02 should swap the template regex for the existing learned parser and stress unseen value strings and held-out wording, while the memory stores raw spans. Report parser key accuracy, span accuracy, retrieval accuracy, payload exactness, revisions/noise, state, and runtime separately. Keep fixed-ID BRN, last-write payload, confirmation payload, and direct-span oracle. If the parser cannot extract unseen spans, that is the blocker; do not credit the memory. A pass remains a controlled memory/text-interface result, after which the M10 natural-document-to-prose experiment is required.

## 2026-12-14 — M13 byte-payload V02 learned-parser screen

**V02 initial pooled-key screen:** three seeds found low key classification (20.1% fact / 28.5% query), zero exact value spans, and zero exact answers. This indicated a poor fit between pooled sequence classification and exact identifier extraction; it was not evidence against payload memory. Report/raw: `experiments/milestone_08/M13-BRN-BYTE-PAYLOAD-V02-LEARNED-PARSER_20261214_003916.md` and matching raw JSON.

**V02R1 targeted span-pointer revision:** replaced pooled entity classification with learned start/end pointers for the textual key and value; digits in the predicted key span are decoded to the slot ID. Three seeds trained on two fact/query forms and tested on an unseen fact template plus held-out query wording. Fact/query key span accuracy reached **100%** on all seeds, but unseen value-span exactness was **0%** and end-to-end answer exactness **0%** on all seeds. Value boundaries did not transfer from `value ...` forms to the held-out `payload [...]` form. The memory cannot help because the learned extractor returns no correct unseen value string. This does not refute payload copying under accurate span extraction.

The first V02R1 invocation failed before measurements due to a tuple/text handoff bug; it produced no records. The corrected runner completed and is the only measured result. Artifacts: report `experiments/milestone_08/M13-BRN-BYTE-PAYLOAD-V02R1-SPAN-PARSER_20261214_004141.md`, raw `results/raw/M13-BRN-BYTE-PAYLOAD-V02R1-SPAN-PARSER_20261214_004141.json`, plot `results/plots/M13-BRN-BYTE-PAYLOAD-V02R1-SPAN-PARSER_20261214_004141.svg`, runner `scripts/run_m13_brn_byte_payload_v02r1.py`.

**Next:** do not scale the decoder. Broaden local boundary-marker augmentation and add example-level predicted span traces plus training-span accuracy before another seed block. Test held-out templates whose boundary markers are represented compositionally during training. Keep roadmap at **41.5%**; this diagnostic earns no language-model credit.

**V02R2/V02R3 follow-up:** V02R2 trained on six fact layouts (rather than two), reached 100% training-span/key accuracy, and produced 21.5% ± 37.3% held-out span exactness (per-seed 0%, 64.6%, 0%). Its initial end-to-end protocol omitted writing test facts before query; report now explicitly invalidates that score. V02R3 fixes causal order and reuses the boundary-augmented parser: each held-out fact is parsed and written before its held-out query. Key extraction remained 100%; held-out span exactness **18.1% ± 31.3%** (0%, 54.2%, 0%); payload retrieval exactness **39.6% ± 12.7%**; gold exact answers **18.1% ± 31.3%**. So V01's perfect-regex ceiling is not approached by the current learned span pointer. The signal is concentrated in one seed, and overall the predeclared quality goal fails. Artifacts: `experiments/milestone_08/M13-BRN-BYTE-PAYLOAD-V02R3-CAUSAL-ORDER_20261214_111518.md`, matching raw JSON and SVG in `results/raw/` and `results/plots/`, runner `scripts/run_m13_brn_byte_payload_v02r3.py`.

**Next:** replace independent start/end selection with a per-byte BIO/span-tagging head and add error examples; current test suggests boundary positional generalization remains weak despite training augmentation. Keep this as a parser research problem and do not claim a language-model gain.

**M13 value pointer-copy V01:** tested a monotonic source-position pointer with teacher-forced byte copying and a learned stop decision, using oracle key control to isolate value extraction. Three seeds, 300 examples/seed, four epochs. Held-out exact span copying was **0% on all seeds**; examples show partial outputs (e.g. `eager-ea`, `frosted-`, and `fros:`), so the pointer confuses repeated byte patterns and stop timing. A first unoptimized invocation was stopped without measurements because it redundantly encoded each source at every output step; the measured run caches encodings and completes in about 3.2 s/seed. This candidate fails the 50% screen and should not be integrated. The experiment jointly held out value combinations and one sentence template, so it does not isolate which caused the failure. Report/raw: `experiments/milestone_08/M13-VALUE-POINTER-COPY-V01_20261214_112829.md` and matching raw JSON.

**Next:** separate lexical recombination from template transfer: same copy-pointer model and byte budget, but test unseen value combinations in the same templates as training, and log training-set autoregressive exactness. If training exactness is low, improve pointer learning/stop calibration; if in-template OOD passes but held-out templates fail, the weakness is boundary transfer. If it fails both, reject this copy pointer and stop this parser branch rather than adding parameters. No language-model credit.

**V04 longer-training in-template OOD split:** corrected alignment retained the original teacher forcing; raised the budget to 1,200 examples × 16 epochs/seed. Greedy training exactness reached **100% on all three seeds**, but unseen-combination exact copying remained **0% on all three seeds**, even with the same six surface templates. Outputs copied near-matches (`eager-rbr`, `frosted-mew`). Thus this pointer memorizes trained strings rather than composing unseen morpheme combinations. The previous “shift fix” runner V03 was incorrectly shifted and is invalid; V02 is the correct low-budget implementation, and V04 is the corrected long-budget result. Report/raw/plot: `experiments/milestone_08/M13-VALUE-POINTER-COPY-V04-LONGER-TRAINING_20261214_113741.md`, matching `results/raw/` and `results/plots/`; runner `scripts/run_m13_value_pointer_copy_v04.py`.

**Decision:** stop scaling the generic pointer copy model. Current exact-copy path memorizes output strings despite a fourfold data and epoch increase; it does not generalize lexical combinations. Next test a factorized mechanism with a learned value-start detector followed by deterministic contiguous source copying to a locally trained stop marker; this removes the need to learn character-by-character alignment while keeping boundary detection measurable. If that cannot beat the 0% unseen-combination result with a validated parser split, stop this synthetic branch and move the payload interface to natural-text span extraction. No LM credit; roadmap remains 41.5%.

## 2026-12-14 — M13 byte-payload V02R2 boundary augmentation

Six fact layouts were used to train key/value span pointers; one distinct layout composed familiar boundary markers for evaluation. On three seeds, training key and value span accuracy were 100%, and fact/query key accuracy was 100%. Held-out value-span exactness averaged **21.5% ± 37.3%** (per-seed 0%, 64.6%, 0%). This is a modest, unstable span-generalization signal, not a pass. **Protocol caveat:** the runner wrote seen training values to memory, then evaluated different unseen values without first writing those test facts; its 0% end-to-end score is therefore not a valid retrieval measure and must not be interpreted as such. Preserve V02R2 as a parser-only diagnostic; the report has this caveat and no end-to-end claim should be used. Next version must first feed the held-out fact through the learned parser and memory update, then issue the held-out query, recording span error and retrieved answer separately. The ideal fixed-ID 0% reference remains an analytic OOV ceiling, not a measured learned baseline. Roadmap remains **41.5%**.

---

# Research log — unlabeled target normalization V26 — 2026-12-13

## Question and hypothesis

V25 showed asymmetric cross-corpus transfer. V26 tests whether target-only, unlabeled feature mean/scale adaptation can stabilize the failing Frankenstein→Shakespeare direction while leaving the NLL-trained gate weights frozen. This is transductive covariate adaptation: it uses target calibration inputs, not labels. The predeclared success rule requires ≥0.005 nats/byte improvement over source normalization, fixed α=.93, and source-calibrated scalar on at least four of five seeds in the primary direction.

## Protocol

Five new seeds `[27601, 27607, 27613, 27617, 27623]`, both Frankenstein↔Shakespeare directions, same chronological 80/10/10 splits, 120-step 16,192-parameter byte-GRU and compact order-4 count index. A 145-parameter seven-feature gate was fitted on source calibration labels. It was evaluated with either source calibration mean/scale or target calibration mean/scale; target scaling consumed 14,264 (Frankenstein) or 37,148 (Shakespeare) feature rows with no target labels. Controls: GRU-only, fixed .93, source-fitted scalar. Every third byte sampled. Gate weights remain frozen during target evaluation.

## Results

**Primary Frankenstein→Shakespeare:** target-normalized gate NLL **1.95212 ± 0.00642**, versus source-normalized **1.98898 ± 0.04357**, fixed **2.00068 ± 0.00567**, and scalar **1.99167 ± 0.00574**. It beat fixed and scalar by ≥.005 on 5/5 seeds, but beat source normalization by ≥.005 on only 3/5. The paired mean difference target-normalized minus source-normalized was **−0.03686 ± 0.04010**; the compound predeclared criterion therefore failed. NLL seed SD fell from 0.04357 to 0.00642, a substantial stability signal.

**Reverse Shakespeare→Frankenstein:** target-normalized gate NLL **1.49589 ± 0.00201**, source-normalized **1.49709 ± 0.00519**, fixed **1.53911 ± 0.00143**, scalar **1.53795 ± 0.00166**. Target normalization beat source normalization by ≥.005 on only 1/5 seeds; it beat fixed and scalar on 5/5. The mean target-vs-source difference was −0.00120 ± 0.00566.

Across both directions accuracy remained unchanged (about 49.1% on Shakespeare and 56.3% on Frankenstein). The gate's main effect is better NLL calibration from the existing non-neural n-gram sidecar. Feature mean shift was higher in Frankenstein→Shakespeare (0.581 source-standardized units) than reverse (0.401), but the two-corpus analysis cannot prove this caused the effect.

## Decision and next direction

**Hypothesis partially supported, predeclared criterion failed.** Unlabeled target scaling beat fixed/scalar controls robustly and stabilized the weak direction, but did not reliably outperform source scaling. It does not establish a new primitive, better accuracy, open-ended generation quality, or an LLM architecture advantage. The adaptor itself is established prior work (see `docs/retrieval_fusion_related_work.md`). Roadmap remains **41.5% complete / 58.5% remaining**.

**V27:** leave the retrieval gate family and return to the computational memory primitive. Compare additive fast weights, standard delta-rule updates, and a diagonal covariance-preconditioned write direction on controlled correlated key-value streams with revisions and distractors. Report exact recall, old-key retention, update latency and memory bytes. Recent *Interference-Aware DeltaNet for Streaming Data* (October 2026) derives the covariance-preconditioned write direction but evaluates it in streaming video; our experiment should test the mechanism in a small associative-recall regime, then carry a winner into byte-LM generation only if it clears the memory baselines. *Integral DeltaNet* and TTT/Titans also show dual-state or test-time-learned memory are established areas, so no generic fast/slow or online-update novelty claim is justified.

Artifacts: config `experiment_configs/natural_text_target_norm_nll_gate_v26.json`, runner `scripts/run_natural_text_target_norm_nll_gate_v26.py`, report/raw/plot stem `NATURAL-TEXT-UNSUPERVISED-TARGET-NORMALIZATION-GATE-V26_20261213_004840`, leaderboard `results/leaderboard/natural_text_target_norm_gate_v26.csv`.

---

# Research log — reciprocal frozen-gate transfer V25 — 2026-12-13

## Research context

Literature review found that adaptive retrieval interpolation is established: Pointer Sentinel mixtures combine an RNN softmax and pointer distribution; neural-cache LMs interpolate recent-context memory; and the 2021 retrieval-adaptor work trains a small MLP on neural/count features to maximize the interpolated likelihood with a frozen LM. V24 therefore is not a new fusion architecture. The open research question here is narrower: does a likelihood-trained gate transfer across corpora without target labels? A later generation-quality test is necessary because lower perplexity alone does not ensure better open-ended text.

## Experiment

Trained separate 16,192-parameter GRUs and compact variable-order n-gram indices on the first 80% of Frankenstein (428,891 bytes) and Tiny Shakespeare (1,115,394 bytes). For each of five fresh seeds `[27501, 27503, 27507, 27511, 27517]`, fit gate weights and feature scaling on one source's next 10%, freeze them, and evaluate on the other corpus's final 10%. Reversed source/target roles. The target corpus's calibration labels were not used. Each segment sampled every third byte. Seven de-duplicated features: log support, top share, selected order, GRU entropy, memory entropy, KL disagreement, and argmax agreement. Controls: target GRU-only, fixed α=.93, and source-calibrated scalar α. The first runner invocation aborted after one seed during progress printing due a `flush` keyword typo and wrote no raw result; it was excluded. The corrected invocation completed and preserved all five seeds.

## Results

**Shakespeare→Frankenstein:** feature gate NLL **1.50062 ± 0.00843** vs fixed .93 **1.54022 ± 0.00076** and transferred scalar **1.53916 ± 0.00078**. Paired differences were **−0.03960 ± 0.00824** vs fixed and **−0.03854 ± 0.00823** vs scalar; ≥.005-nat improvement on 5/5 seeds for both. Accuracy was 56.27%, essentially equal to controls.

**Frankenstein→Shakespeare:** feature gate NLL **1.98680 ± 0.03137** vs fixed .93 **2.00035 ± 0.00519** and scalar **1.99180 ± 0.00527**. Paired differences were **−0.01356 ± 0.02854** vs fixed and **−0.00500 ± 0.02858** vs scalar. It beat fixed on 3/5 seeds (≥.005 on 3/5) and beat the scalar on 3/5 (≥.005 on only 2/5), so this direction fails the predeclared ≥4/5 threshold. Accuracy stayed about 49.09% with no clear gain.

Each source gate improved its own untouched temporal tail: Frankenstein feature gate/scalar NLL 1.49278/1.53881; Shakespeare 1.89658/1.98264. The weak direction therefore looks like transfer asymmetry, not an inability to fit the source calibration data. The target feature distribution's mean absolute source-standardized mean shift was 0.579 from Frankenstein→Shakespeare and 0.318 in reverse, consistent with (but not proving) a feature-distribution explanation.

## Decision and next experiment

**Hypothesis partially supported:** cross-corpus feature gating works Shakespeare→Frankenstein, but the reciprocal direction is not reliable. The broad zero-shot transfer claim failed. N-gram retrieval still beats GRU-only by a large margin, but that result is the established non-neural sidecar. No architecture breakthrough, broad generalization, or free-generation quality is established; roadmap stays **41.5% complete / 58.5% remaining**.

**V26:** test unlabeled target-statistic normalization. Keep source gate weights frozen, but compare (1) source-corpus feature mean/scale (V25), (2) target-corpus mean/scale from its calibration inputs only, (3) fixed α=.93, and (4) source-fitted scalar. Focus on Frankenstein→Shakespeare and retain the reverse as positive control. Use fresh paired seeds and never use target labels for normalization. If that fails, the current feature gate is corpus-specific; pivot to a different memory representation rather than piling on more gate complexity.

Related work: `docs/retrieval_fusion_related_work.md`. Artifacts: config `experiment_configs/natural_text_nll_gate_transfer_v25.json`, runner `scripts/run_natural_text_nll_gate_transfer_v25.py`, report/raw/plot stem `NATURAL-TEXT-NLL-GATE-CROSS-CORPUS-TRANSFER-V25_20261213_003648`, leaderboard `results/leaderboard/natural_text_nll_gate_transfer_v25.csv`.

---

# Research log — NLL-trained fusion gate V24 — 2026-12-13

## Question and hypothesis

V23 showed that predicted memory top-1 correctness is not a suitable retrieval mixture coefficient: applying it directly increased byte-GRU NLL by 0.204 nats/byte. V24 instead asks whether a small context gate trained on next-byte NLL can improve over a fixed mixture and a scalar mixture fitted to the same calibration data. Hypothesis: memory support/entropy and GRU-memory disagreement contain context-level evidence about optimal log-loss interpolation.

## Protocol

Frankenstein (428,891 bytes) was split chronologically 80/10/10: GRU and compact variable-order n-gram index trained from the first 343,112 bytes; gate and scalar tuned on the next 42,889; final 42,890 bytes untouched. Each seed evaluated every third byte on calibration/test windows (14,264 and 14,265 targets). Five paired seeds `[27401, 27407, 27409, 27427, 27431]`. GRU: 16,192 parameters, hidden 24, 120 AdamW steps, batch 16, context 96. Gate: 16 hidden tanh units, 100 AdamW steps, 161 total parameters. Routes: GRU-only, fixed α 0.20/0.50/0.70/0.93, calibration-optimized one-parameter scalar, and feature MLP. Eight input columns were log support, memory entropy, top-byte share, selected order, GRU entropy, memory entropy a second time, KL(p_GRU‖p_mem), and argmax agreement. The duplicated entropy column is an implementation redundancy and must be removed in V25. No test targets enter the gate fit.

## Results

Final-tail NLL mean ± sample SD across seeds: GRU-only 3.14572 ± 0.01355; fixed .93 1.54014 ± 0.00121; scalar fit 1.53870 ± 0.00127; feature gate 1.49253 ± 0.00127 nats/byte. Feature gate minus fixed .93 was **−0.04761 ± 0.00039** and feature gate minus scalar was **−0.04617 ± 0.00042**, better 5/5 seeds for each comparison. The mean learned α was .916 ± .001. Byte accuracy remained essentially unchanged at 56.31% versus fixed .93 at 56.32%. Index payload estimate averaged 1.50 MB; post-build RSS increase 4.42 ± 1.01 MB. Per seed: index build 1.64 ± .17s, GRU fit 4.56 ± .29s, gate fit 1.95 ± .19s, and batched GRU+index test inference 1.42 ± .14s for ~14.3k positions. Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0, Windows CPU-only host. Peak RSS was not measured; a mislabeled end-RSS field was corrected in the raw record.

## Interpretation and next decision

**Supported:** optimizing the actual next-byte log-loss objective with context features improves same-corpus retrieval fusion beyond a constant α on this split. **Not supported:** increased byte accuracy, cross-corpus generalization, improved neuron representation, or a language-model architecture breakthrough. The n-gram sidecar remains non-neural; same-book continuation statistics dominate the model. Test positions are correlated and only every third byte was sampled. Roadmap remains **41.5% complete / 58.5% remaining**.

**Next experiment V25:** fit gate normalization/weights and the scalar on source corpus calibration only, freeze both, and transfer to the other corpus with a separately trained target GRU and target-only training index. Run both Frankenstein→Shakespeare and Shakespeare→Frankenstein on five fresh paired seeds, compare with target fixed α=.93, and remove the duplicate entropy feature. Keep the direction-specific results separate. Require the feature gate to improve over the transferred scalar and fixed mix in both directions before considering a fresh-text replication.

Artifacts: config `experiment_configs/natural_text_nll_calibrated_fusion_v24.json`; runner `scripts/run_natural_text_nll_calibrated_fusion_v24.py`; renderer `scripts/render_natural_text_nll_fusion_v24.py`; report/raw/plot stem `NATURAL-TEXT-NLL-CALIBRATED-FUSION-FRANKENSTEIN-V24_20261213_002052`; isolated leaderboard `results/leaderboard/natural_text_nll_gate_v24.csv`.

---

# Research log — reliability diagnostic and transferred gate V22/V23 — 2026-12-12

## V22: does index confidence predict retrieval correctness?

Built compact variable-order byte n-gram counts on the first 75% of Tiny Shakespeare and Frankenstein. Fit logistic regression on positions 75–90%, test on the final 10%. Features: log support, normalized entropy, top-byte share, and selected n-gram order; no current target used as an input. On the final segment, logistic predictor Brier/ECE/AUC were 0.1851/0.0271/0.7961 on Shakespeare and 0.1712/0.0203/0.8221 on Frankenstein. Raw top-share Brier/ECE were 0.2095/0.0927 and 0.1751/0.0503. Cross-corpus AUC was 0.8198 Shakespeare→Frankenstein and 0.7892 Frankenstein→Shakespeare.

Accuracy stratification: low-entropy contexts were 66.6% correct Shakespeare and 75.7% Frankenstein; high-entropy contexts 31.3% and 30.4%. Backoff contexts were 24.0% correct in Shakespeare and 47.8% Frankenstein, lower than exact-order hits (50.7% / 56.6%). This shows confidence features predict *memory top-1 correctness* out of time and transfer between these corpora. It does not yet show that these features improve GRU-memory fusion.

## V23: transfer reliability prediction into a byte-GRU

Used the predictor fitted on Shakespeare’s calibration segment, froze its normalization and weights, and applied its predicted correctness probability directly as the memory mixture coefficient in a Frankenstein byte-GRU. Five fresh paired seeds, same split/training budget, fixed 0.93 backoff comparator. Transferred gate mean weight was 0.544. NLL was 1.7074 ± 0.0041 vs fixed 0.93 backoff 1.5034 ± 0.0008; paired harm +0.2040 ± 0.0044 nats/byte, worse 5/5 seeds. It still beat GRU-only 3.1475 by ~1.44 nats/byte, but the established count memory is doing the work.

**Hypothesis supported:** content features forecast memory top-1 reliability across temporal and corpus shifts. **Hypothesis rejected:** top-1 reliability probability is itself a good probability-interpolation weight. The objective mismatch is direct: even a correct argmax may have a diffuse memory distribution, and mixture utility depends on the GRU distribution and target log loss, not just top-1 correctness.

V20/V21 had also found the learned MLP gates converging near fixed 0.93 and failing to improve NLL. V23 sharply worsened quality when it mapped reliability probability directly to alpha. We should not repeat this gate unchanged.

**Next experiment:** train a gate to optimize next-byte log loss from target-excluded training/calibration positions. Candidate features should include memory distribution entropy, GRU entropy, KL/disagreement between the two distributions, support, fallback order, and reliability probability. Tune on a calibration segment, freeze, then evaluate later untouched bytes and transfer to another corpus. Compare with fixed alpha 0.2/0.7/0.93 and no memory; include parameter, build, train, inference, and memory costs. If none of the gates beats fixed backoff, stop gating and pivot to a learned associative memory core.

No roadmap change. Count-based retrieval is still the only route that beats the tiny GRU baseline; no new neuron or learned language architecture has beaten an established baseline. Roadmap remains 41.5% complete, 58.5% remaining.

Artifacts: V22 `scripts/run_natural_text_retrieval_reliability_v22.py`, config `experiment_configs/natural_text_retrieval_reliability_v22.json`, raw/report `NATURAL-TEXT-RETRIEVAL-RELIABILITY-V22_20261212_235005`; V23 config `experiment_configs/natural_text_cross_corpus_reliability_gate_frankenstein_v23.json`, shared LM runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`, raw/report `NATURAL-TEXT-CROSS-CORPUS-RELIABILITY-GATE-FRANKENSTEIN-V23_20261212_235122`; leaderboard `results/leaderboard/natural_text_reliability_gate_v23.csv`.

---

# Research log — learned retrieval fusion V20/V21 — 2026-12-12

## Research question

Can a learned confidence gate outperform a fixed 0.93 interpolation when using the compact causal byte n-gram memory on Frankenstein? Prior work showed corpus-dependent learned-vs-fixed behavior and mean learned gates near 0.93. The current retrieval model has high support and exact fallback coverage, so it is important to test rather than assume learned adaptation improves it.

## V20: learned gate on exact-order retrieval

Five fresh seeds [27101, 27107, 27113, 27119, 27127], same 90/10 Frankenstein split, byte-GRU hidden 24, 120 updates and compact index. Learned gate exact route mean NLL was 1.5366 ± 0.0025; fixed exact 0.93 was 1.5354 ± 0.0002; fixed variable-order backoff was 1.5040 ± 0.0004. Learned minus fixed exact was +0.00116 ± 0.00260 nats/byte; learned minus backoff +0.03260 ± 0.00276. Mean gate on available retrieval was 0.921. Predeclared backoff improvement gate failed. Interpretation: no useful gate adaptation and its route had no fallback distribution.

## V21: learned gate receives the same backoff memory

Corrected runner to provide variable-order fallback features to a learned-backoff route, then ran five fresh seeds [27201, 27203, 27211, 27217, 27221]. Fixed backoff NLL was 1.5041 ± 0.0007; learned-backoff gate NLL was 1.5050 ± 0.0027. Paired delta learned−fixed was +0.00084 ± 0.00219; learned was better on 1/5 seeds and the predeclared 0.005 gain on ≥4 seeds failed. Mean gate on available memories was 0.926, close to fixed 0.93. The gate added 481 parameters and showed no NLL benefit. This rejects the current learned gate architecture at this training budget; it does not reject all adaptive memory or reliability learning.

## Cycle interpretation

- **Tested:** learned mixing of recurrent LM probabilities and exact/backoff count memory.
- **Actually happened:** fixed 0.93 matched or narrowly beat learned gating; both retrieval routes strongly beat the tiny GRU-only byte baseline on this text split.
- **Hypothesis failed:** the existing MLP gate did not learn a helpful context-dependent weight and mostly reproduced the fixed mix.
- **Improvement:** V21 corrected a comparison mismatch by giving the learned gate the same fallback distribution as its fixed comparator.
- **Established baseline:** retrieval sidecar beats GRU-only NLL here; the candidate learned gate did not beat fixed retrieval.
- **Next:** analyze per-context memory utility/correctness against support and entropy; train a calibrated reliability predictor only with target-excluded training signals and test on held-out windows and a fresh corpus. If no gain, pivot from n-gram sidecars to a learned associative memory.

No roadmap percentage change: the language-quality gain is from a non-neural n-gram sidecar and no learned new primitive has beaten a baseline. Overall heuristic roadmap remains 41.5% complete, 58.5% remaining.

Artifacts: configs `experiment_configs/natural_text_compact_learned_fusion_frankenstein_v20.json`, `experiment_configs/natural_text_learned_backoff_fusion_frankenstein_v21.json`; shared runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; V20/V21 reports/raw/plots use stems `NATURAL-TEXT-COMPACT-LEARNED-FUSION-FRANKENSTEIN-V20_20261212_230523` and `NATURAL-TEXT-LEARNED-BACKOFF-FUSION-FRANKENSTEIN-V21_20261212_230935`.

---

# Research log — compact retrieval on a second corpus V19 — 2026-12-12

Applied `CompactOpenAddressByteNgramV01` to Frankenstein byte text using a chronological 90/10 split, five seeds [2201, 2203, 2207, 2213, 2221], the same GRU size (16,192 parameters), 120 updates and the same three routes as the prior packed-index run. The previous reference was recorded under Python 3.11.18 / NumPy 2.4.6; V19 used Python 3.13.4 / NumPy 2.3.0. Treat the comparison as an NLL replication, not a matched speed/memory comparison.

V19 NLL matched the stored reference per seed: no-retrieval 3.152807, fixed mix 1.535006, backoff 1.503801 nats/byte. Backoff versus the compact-index GRU-only route improved −1.64901 ± 0.01829 nats/byte (five seeds); variable-order fallback improved over exact-order fixed retrieval by −0.03121 ± 0.00061. Coverage 100%, fallback used 2.05% of bytes. The compact table held 385,997 order-4 observations, 25,658 exact-order contexts, and 8,450 shorter-order contexts; estimated payload 1,542,052 B, measured RSS increase 7.39 MB, build 2.24 s. No comparative efficiency claim on this corpus due the older reference environment.

**Hypothesis:** compact lookup preserves count distributions, gating, and validation quality on a second corpus. **Outcome:** supported at this controlled scale. It is not a novel architecture win; the n-gram sidecar supplies retrieval and no online/continual update was tested. Roadmap remains 41.5% complete / 58.5% remaining.

**Next:** test learned fusion and optimized batch lookups with compact memory on both Shakespeare and Frankenstein, then evaluate causal online document updates and retention. Compare memory, update/build cost, throughput, and held-out byte loss.

Artifacts: runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; architecture `architectures/experimental/compact_open_address_byte_ngram_v01.py`; V19 config/report/raw `natural_text_compact_ngram_lm_frankenstein_v19` / `NATURAL-TEXT-COMPACT-NGRAM-LM-FRANKENSTEIN-V19_20261212_220509`; comparison note `experiments/milestone_08/NATURAL-TEXT-COMPACT-NGRAM-LM-FRANKENSTEIN-REPLICATION-V19R1.md`.

---

# Research log — compact n-gram memory in natural text V17/V18 — 2026-12-12

## Question

Can the compact open-address byte-context table preserve the causal retrieval benefit in a language-model training loop while reducing memory? The Shakespeare setup used the same chronological split (90/10), five seeds [2401, 2407, 2411, 2417, 2423], 120 updates, batch 16, context 96, hidden size 24, and 16,192 parameters in all GRUs. V17 used the new compact index; V18 reran the prior packed Python dictionary-count index in the same environment. Both use only training bytes in the index and subtract the current target occurrence during training lookup.

## Results

Validation NLL was identical seed by seed for every route between V17 and V18. Mean NLL: no retrieval 3.390016, fixed 0.93 retrieval mix 1.766141, variable-order backoff 1.734128 nats/byte. Backoff remained better than fixed retrieval by about 0.0320 nats/byte on this split, but that quality gain belongs to the fallback route and is inherited from the prior experiment.

For either retrieval route, compact estimated index payload was 2,953,827 B vs 10,384,496 B (−71.6%). Measured RSS delta was 10,608,640 B vs 22,720,512 B (−53.3%). Compact build was 4.98s vs 3.55s (+40.5%). Backoff training averaged 8.52s vs 7.00s (+21.7%); validation inference averaged 7.26s vs 6.30s (+15.2%), decreasing throughput from 17,718 to 15,371 validation bytes/s. No trainable parameter count changed. Python / PyTorch / NumPy versions were matched between V17/V18; timestamps are 2026-12-12. RSS includes allocator effects.

A 2 KB fixture compared compact vs reference distributions and retrieval stats for all combinations of target-exclusion on/off and backoff on/off; arrays were exactly equal.

## Hypothesis outcome and decision

**Supported:** packed open addressing preserves exact count-memory behavior while reducing index memory in this task. **Not supported:** the compact index is not a total efficiency improvement; its current Python lookup path costs more compute and time. The result is a useful low-memory Pareto candidate for a small byte-level generator, not a better language architecture. The n-gram sidecar is non-neural and fixed-mix; it does not establish semantic generalization, learned gating, long-context capability, or continuous learning. No roadmap percentage change; remains 41.5% complete.

**Next:** test learned gating and batch/vectorized context lookups, then a second corpus and causal online index updates. Integrate further only if the memory reduction can be retained without an unacceptable throughput or text-quality penalty.

**Artifacts:** V17 config `experiment_configs/natural_text_compact_ngram_lm_shakespeare_v17.json`, V18 recheck config `experiment_configs/natural_text_packed_ngram_lm_shakespeare_recheck_v18.json`, shared runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`, index `architectures/experimental/compact_open_address_byte_ngram_v01.py`; reports `experiments/milestone_08/NATURAL-TEXT-COMPACT-NGRAM-LM-SHAKESPEARE-V17_20261212_215355.md`, `...PACKED-NGRAM-LM-SHAKESPEARE-RECHECK-V18_20261212_215822.md`, comparison `NATURAL-TEXT-COMPACT-NGRAM-INDEX-COMPARISON-V17R1.md`; raw and plots use the same IDs. Comparison CSV `results/leaderboard/natural_text_compact_index_comparison_v17.csv`.

---

# Research log — compact byte-arena index experiments V14–V16 — 2026-12-12

## V14: Python digest buckets

Tested bytearray payload storage with offset/length arrays and a Python dictionary from 64-bit digests to candidate IDs, with exact byte comparisons. On the same five-seed V13 streams, V14 returned the same answers as reference routes, and constant-hash buckets did not merge different strings. However, ordinary digest-bucket state was larger than dynamic interning (e.g., SGTM 48,466 vs 31,208 B at 200 unique strings) and slower to update (14.75 vs 6.58 μs/event). **Hypothesis rejected:** replacing bytes/list/dict interning with a Python digest dictionary alone does not make a compact store.

## V15: packed linear hash scan

Replaced the Python bucket map with packed arrays of hashes, offsets, and lengths. Exact output matched paired routes, including constant-hash mode. At 200 unique strings SGTM used 12,379 B vs 31,208 B for intern and 38,088 B for per-slot, but normal update cost was 18.11 μs/event vs 6.58 for intern. Forced collisions cost 72.30 μs/event. This shows a storage/compute tradeoff; O(U) scans become unattractive as U grows.

## V16: compact open addressing

Added parallel packed hash/ID arrays with linear probing, resizing at 70% load, and exact byte equality after hash matches. The first execution stopped before saving results because a duplicate lookup returned an ID where the caller expected a slot index; that return convention was corrected and the same five configured seeds were rerun successfully. No result artifact was written by the failed pass. Five seeds at 160 fact slots, initial unique counts 16/80/160, and 25% valid revisions followed by stale reports. Both ordinary BLAKE2b64 and constant-hash modes matched each paired representation's answers seedwise. At 200 observed unique values, SGTM estimated state was 16,995 B vs 31,208 B intern and 38,088 B per-slot; update costs were 9.50, 6.58, and 7.29 μs/event respectively. V15 linear scan was smaller (12,379 B) but slower (18.11 μs/event). Under constant-hash collisions V16 remained exact but updates took 83.26 μs/event. Query timings were ~2.75 μs open vs 2.29 μs intern; no general speed gain is shown. Python estimates exclude allocator fragmentation.

The temporal-policy comparison remained unchanged: SGTM was 100% overall/revision exact, while EDRN was 75% overall and 0% on revised slots because it ignores validity timestamps in this stream. The byte representation is not the cause.

**Decision:** keep V16 as the best balanced experimental storage candidate, not as a new language-model primitive yet. It reduces estimated state vs interning but has an update-cost penalty and a severe forced-collision slowdown. No established LM baseline was beaten; no LM roadmap credit.

**Next:** integrate V16 into a byte-level language-generation task with recurring and held-out entity names. Compare the same GRU with and without retrieval using held-out byte loss, exact entity copying, throughput, memory, and retention after document updates.

Artifacts: V14–V16 runners/configs under `scripts/` and `experiment_configs/`; reports/raw stem `M03-COMPACT-BYTE-ARENA-V14_20261212_212817`, `M03-COMPACT-BYTE-ARENA-LINEAR-V15_20261212_212930`, `M03-COMPACT-BYTE-ARENA-HASH-V16_20261212_213125`. Architecture note `architectures/experimental/COMPACT_BYTE_ARENA_V01.md`.

---

# Research log — corrected byte interning measurements and V13 conflict stress — 2026-12-12

## Audit correction to initial V11/V12 reports

The first intern-table estimator counted the same owned byte object once through the dictionary key and again through the reverse list. The first per-slot comparator also retained a reverse ID→bytes list it did not need. The initial V11/V12 reports are preserved, but their total state sizes and relative savings are superseded. Updated V11 runner counts aliased payload objects once. Updated V12 per-slot route retains the required bytes→ID input map and slot payloads, but no reverse table. Corrected reruns used the same configured seeds and protocols, creating timestamped replacement raw/report artifacts.

Corrected V11 stress results remain behaviorally unchanged: dynamic intern exact output equals the categorical ID route exactly (EDRN 20%, SGTM 40%). State estimates are 4,313 B EDRN / 4,713 B SGTM, still above bare ID cores at 40 slots. Corrected V12 clean repeated facts achieved 100% exact answers at 40/160/640 slots. At 640 slots with 16 unique strings, EDRN intern/per-slot estimates were 18,113/47,725 B; SGTM were 23,313/52,925 B. This is a high-reuse storage result, no speed claim.

## V13: high cardinality and stale-conflict stress

**Question:** Does interning retain its storage edge as the number of unique strings grows, and do representations preserve memory-policy decisions under revisions? Five seeds used 160 slots and 16/80/160 initial unique values (the last condition used one unique string per slot), with two-source newer revisions on 25% of keys followed by two stale reports. Including revisions, 56/120/200 strings were observed.

SGTM achieved 1.000 overall exact output and 1.000 revised-slot accuracy in all conditions; EDRN achieved 0.750 overall and 0.000 revised-slot accuracy while retaining 1.000 on stable slots. Interned and per-slot implementations matched outputs within each policy on all tested cases. This is the existing policy difference: EDRN ignores validity timestamps in this schedule, whereas SGTM rejects the stale reports. It is not an interning effect.

At 56 unique values, SGTM used 12,296 B with interning vs 20,360 B with per-slot copies (40% lower); at 200 unique values, 31,237 vs 38,117 B (18% lower). EDRN showed similar pattern: 10,936 vs 19,000 B (42% lower) at 56 unique and 29,877 vs 36,757 B (19% lower) at 200. Measurements are Python object estimates, exclude allocator fragmentation, and have no demonstrated speed implication.

**Decision:** retain interning as a storage candidate, but acknowledge that its advantage shrinks as byte diversity rises. EDRN's revision failure is a policy weakness on this task. No language-model baseline was beaten and no LM roadmap credit is earned.

**Next:** prototype a compact append-only byte arena plus offsets and a collision-safe hash index. Compare its exact retrieval, complete state, update/query time and revision behavior against the corrected intern/per-slot baselines; only integrate into text generation if it offers a measured advantage.

**Artifacts:** V11 corrected runner `scripts/run_m03_dynamic_byte_intern_v11.py`; V12 corrected runner `scripts/run_m03_dynamic_byte_intern_scaling_v12.py`; V13 runner `scripts/run_m03_dynamic_byte_intern_conflicts_v13.py`. Corrected reports/raw V11 `...212156`, V12 `...212406`, V13 `...212406`. Configs under `experiment_configs/`, aggregate CSV `results/leaderboard/m03_dynamic_byte_intern.csv`.

---

# Research log — V11/V12 online byte interning — 2026-12-12

## V11: arbitrary spellings on a shared stress stream

**Question/hypothesis:** Can online byte interning replace a fixed value lexicon and preserve retrieval behavior? Each seed generated 16 arbitrary spellings; IDs were allocated on first observation. Five seeds used identical streams for EDRN/SGTM ID routes and dynamic-byte wrappers. EDRN exact output was 20% ± 0%; SGTM 40% ± 0%, with dynamic output exactly matching its categorical counterpart. This supports behavioral equivalence, not better retrieval. At 40 slots, table-plus-core state was 4,929 B EDRN / 5,329 B SGTM, about 2.5 KB above bare cores. The measured 2.2–3.1 μs query times are noisy and slower than bare categorical lookup in this small screen. Hypothesis that interning immediately reduces small-store memory is rejected.

## V12: storage break-even scaling

**Question/hypothesis:** Does a shared byte table amortize better than one byte copy per committed fact as slot count grows? Five seeds per size used 16 arbitrary generated spellings and clean repeated facts at 40, 160, and 640 slots. All four policies (EDRN/SGTM × shared intern/per-slot payload) achieved 100% exact output. Complete state estimates (mean bytes) were:

| Slots | EDRN intern | EDRN per-slot | SGTM intern | SGTM per-slot |
|---:|---:|---:|---:|---:|
| 40 | 4,761 | 6,674 | 5,161 | 7,074 |
| 160 | 7,689 | 15,179 | 9,049 | 16,539 |
| 640 | 18,729 | 48,525 | 23,929 | 53,725 |

At 640 slots, estimates fell 61% for EDRN and 55% for SGTM versus per-slot copies. Query timing varied and showed no robust speed improvement. V12 isolates storage on clean repeated data; conflict/revision retention, unique-string growth, allocator/RSS costs, and byte-native arbitration remain untested. Python state estimates are approximate.

**Hypothesis outcome:** retain dynamic interning as a storage candidate for high reuse. It does not improve the underlying memory policy or language learning. V11's low stress accuracy exactly matched its ID controls, indicating the unchanged policy is the limiting factor there.

**Decision / next:** extend scaling to higher unique-value ratios and conflicting/revised facts; determine the break-even ratio. Only then test a byte-valued arbitration core. No established baseline or language-model benchmark was beaten; no roadmap credit. Overall roadmap remains 41.5% (58.5% remaining).

**Artifacts:** V11 `scripts/run_m03_dynamic_byte_intern_v11.py`, `experiment_configs/m03_dynamic_byte_intern_v11.json`, raw/report under `M03-DYNAMIC-BYTE-INTERN-V11_20261212_210316`; V12 matching runner/config/raw/report prefix `M03-DYNAMIC-BYTE-INTERN-SCALING-V12_20261212_210445`; architecture note `architectures/experimental/ONLINE_BYTE_STRING_INTERNING_V01.md`.

---

## 2026-12-12 — Neural text interface to SGTM (two independent blocks)

**Research question:** Does the SGTM stale-evidence gain survive when facts and questions use generated text and a learned parser? Five held-out fact forms and three held-out query forms used a 39,082-parameter bidirectional GRU parser. It was trained on 10,000 examples for eight epochs separately for each parser/data seed. Source IDs and four-formatted dates were extracted with fixed rules, not the neural parser. Exact answers were symbolic retrieval of the value token, not a byte decoder.

**Seed block V02:** parser field accuracy 0.961 ± 0.015; query fields 0.960 ± 0.038. SGTM exact answer accuracy 0.385 ± 0.052 vs EDRN V1.1 0.300 ± 0.047; paired +8.50 ± 1.37 pp, 5/5 seeds.

**Fresh-seed block V03:** parser field accuracy 0.956 ± 0.013; query fields 0.905 ± 0.110. SGTM exact answer accuracy 0.355 ± 0.060 vs EDRN V1.1 0.265 ± 0.022; paired +9.00 ± 6.02 pp, 5/5 seeds.

**Combined:** across ten independent parser/data seeds, SGTM averaged 0.370 vs EDRN 0.282; paired gain **+8.75 ± 4.12 pp**, positive 10/10. Date/source extraction was 100% because it used supported fixed rules; query parsing was imperfect in the fresh block. The SGTM advantage concentrates on stale-dated corroboration, not all failure modes.

**Decision:** keep SGTM for a byte-answer generation test. This is a replicated text-mediated retrieval improvement on controlled finite-vocabulary text, not neural answer generation, open-domain text, or an LM breakthrough. Trusted-source collusion, missing dates, source churn remain. Roadmap stays **41.5% (~42%)**, with **58.5% (~59%)** remaining. V01 pilot is superseded because the parser initialization seed was accidentally constant across data seeds; preserve but do not use as confirmatory evidence.

**Next:** train a byte-GRU answer decoder on retrieved memory values; compare routes at matched steps and report exact free generation, answer-byte NLL, prose validation loss, parameters, runtime, state. Only advance after fresh-seed replication.

Artifacts: corrected reports `experiments/milestone_03/M03-SGTM-NEURAL-TEXT-INTERFACE-V02_V02.md`, `...V03_V02.md`; corrected raw artifacts in `results/raw/`; combined plot `results/plots/M03-SGTM-NEURAL-TEXT-INTERFACE-V02_V02.svg`; configs `experiment_configs/m03_sgtm_neural_text_interface_v02.json` and `...v03.json`.

## 2026-12-12 — SGTM robustness boundaries and source-churn identifiability

SGTM V0.2 uses EDRN V1.1 when `valid_at` is missing; this intentionally retains source corroboration but gives up temporal stale filtering. Five-seed, 40-key mixed stress sweep results: SGTM V0.2 was correct on stale trusted pairs (1.00) and unknown-source future-date collusion (1.00), but failed on already-trusted-source collusion (0.00), missing-time stale pairs (0.00), and updates from two new sources without a trusted anchor (0.00). Full accuracy on its 40-key scope was 0.40. EDRN V1.1 scored 0.20; timestamp-only V1.2's fail-closed adapter scored 0.50 over 32 timestamp-supported keys (not directly comparable to the 40-key scores). Last-write scored 0.20. State estimate SGTM 2,841 B vs EDRN 2,441 B at 40 keys. Timings are microbenchmark scale only.

A paired-world source-churn experiment gave the same two new-source reports under opposite truth labels. Last-write, TVM V1.2, EDRN V1.1, and SGTM all made identical predictions in each pair; balanced accuracy was 0.500. This confirms no observation-only method can infer which world is true without a trusted anchor, extra evidence, or an explicit abstention/latency policy.

**Decision:** SGTM remains a narrow synthetic advance for stale *dated* corroboration when at least one trustworthy source anchor and truthful committed chronology are available. Trusted collusion, missing timestamps, and source churn are known failure boundaries. Still no language-model credit: **41.5% (~42%) complete, 58.5% (~59%) remains.**

**Next:** test document-text extraction and byte-answer generation; represent missing/ambiguous provenance explicitly and compare against byte-GRU/replay. Do not try to tune around observationally identical worlds.

Artifacts: `experiments/milestone_03/M03-SOURCE-GATED-ROBUSTNESS-V01_V01.md`; `...M03-SOURCE-CHURN-IDENTIFIABILITY-V01_V01.md`; raw files under matching IDs; configs under `experiment_configs/`.

## 2026-12-12 — Source-Gated Temporal Memory (SGTM V0.1)

**Hypothesis:** Gate validity-time advances on an EDRN V1.1 stable-value commit. This combines provenance/corroboration against false future dates with a committed-time watermark against delayed stale reports.

**Negative control V01:** On honest revisions, source reversal, and unknown-source collusion without delayed stale corroboration, SGTM and EDRN V1.1 both scored 1.000; SGTM used more state/time. This falsified a general advantage and established the need for the targeted stale-arrival condition.

**Matched stress V02:** Five seeds, 32 keys/16 values, four disjoint groups (honest revision, trusted-source reversal with correction, unknown-source collusion with false future timestamp, and true revision followed by two trusted stale confirmations). Final accuracy: SGTM 1.000 ± 0.000; EDRN V1.1 0.750 ± 0.000; timestamp-only V1.2 0.750 ± 0.000; last-write 0.500 ± 0.000.

**Fresh scale/seed replication V03:** Five new seeds, 48 keys/32 values, same schedule ratios. SGTM again 1.000 ± 0.000; EDRN V1.1 and V1.2 each 0.750 ± 0.000; last-write 0.500 ± 0.000. The four scenario slices expose complementary failure modes: EDRN reverts on corroborated stale reports; timestamp-only memory accepts unsupported future dates; last-write follows arrival order. SGTM's measured state was 3,089 B vs 2,625 B for EDRN V1.1 at 48 keys, and measured stream/query time 4.18 ms vs 4.00 ms. These microtimings are not robust speed claims.

**Decision:** retain SGTM as a promising composite for explicit, trusted timestamps and source IDs. It is a synthetic breakthrough within one benchmark family, not a language-model result. No roadmap credit; **41.5% complete (~42%)**, **58.5% remaining (~59%)**. Corrected V02 raw/report artifacts preserve originals and repair V03 protocol counts / collusion denominator; measured rows are unchanged.

**Next:** fresh wording and document-stream conditions with missing/wrong timestamps/source churn, followed by byte-answer generation and byte-GRU/replay comparison. Stop the branch if gains depend on oracle metadata.

Artifacts: `architectures/experimental/source_gated_temporal_memory_v01.py` / `.md`; reports `experiments/milestone_03/M03-SOURCE-GATED-TEMPORAL-V02_V02.md`, `...V03_V02.md`; corrected raw `results/raw/M03-SOURCE-GATED-TEMPORAL-V02_V02.json`, `...V03_V02.json`; configs `experiment_configs/m03_source_gated_temporal_v02.json`, `...v03.json`.

## 2026-12-12 — Text parser holdout and false-date attack (negative result)

**Question:** Does V03's extraction-to-register signal generalize to held-out wording and false but well-formed dates? The frozen V03 regex parser achieved **0/192** parse coverage on three new phrasings (5 seeds × 64 examples). In a direct V1.2 register probe over 64 facts/seed, truthful timestamps produced 1.000 accuracy, while assigning the older value a well-formed date ten years in the future produced 0.000 accuracy and a 1.000 attack-induced flip rate across all five seeds. This is expected from the max-timestamp rule: it has no mechanism to verify provenance or date truth.

**Hypothesis outcome:** reject timestamp-only memory as a robust natural-text learning path. Keep it only for trusted structured metadata. This is a clear failure against the generalization/security requirement, not an LM breakthrough; roadmap stays **41.5% (~42%)**, with **58.5% (~59%)** remaining.

**Next:** test whether source-conditioned reliability can repair false dates without reintroducing the known source-turnover/collusion failures. Use shared streams and baselines (V1.2, EDRN V1.1/V0.8, last-write, byte-GRU), held-out language, and matched budgets. If a false date cannot be distinguished from a valid one under identical evidence, document the limit and stop this branch.

Artifacts: `experiments/milestone_03/M03-TEMPORAL-CUE-ADVERSARIAL-V01_V01.md`; raw: `results/raw/M03-TEMPORAL-CUE-ADVERSARIAL-V01_V01.json`; runner: `scripts/run_m03_temporal_cue_adversarial_v01.py`.

## 2026-12-12 — Textual validity extraction V03 (synthetic templates)

**Question:** Can visible validity dates extracted from text improve delayed fact revision over arrival-order last-write? Five seeds each used 64 keys, two claims per key, randomized arrival order, four hand-designed sentence forms, four date formats, and 10% corrupted-to-unparseable date strings (12/128 records due integer truncation). The fixed regex/date parser achieved 0.906 ± 0.000 record coverage; Temporal Validity Memory V1.2 achieved 0.916 ± 0.038 final fact accuracy versus 0.491 ± 0.075 for last-write. This is a useful extraction-to-register feasibility signal on templated synthetic text, not learned natural-language understanding. V01/V02 are retained as failed parser iterations: comma-bearing dates broke the “As of” form; V03 corrected the date boundary. Plausible false dates, unseen wording, byte answer generation, and a learned baseline remain untested. No LM roadmap credit: **41.5% complete, 58.5% remains**.

**Next:** evaluate well-formed but false dates and genuinely held-out phrasings, then test text answer generation against byte-GRU/replay under matched data and compute. Reject the direction if its gains depend on the templates or trusted timestamps.

Artifacts: `experiments/milestone_03/M03-TEXTUAL-VALIDITY-EXTRACTION-V03_V01.md`; raw: `results/raw/M03-TEXTUAL-VALIDITY-EXTRACTION-V03_V01.json`; runner: `scripts/run_m03_textual_validity_extraction_v03.py`.

## 2026-12-12 — Timestamp cue resolves paired-world ambiguity (Temporal Validity Memory V1.2)

After M03-STALE-CONFIRMATION-IDENTIFIABILITY-V01 showed that no observation-only rule can separate identical streams with opposite truth labels, tested one explicit additional cue: a truthful claim-validity timestamp. TemporalValidityMemoryV12 stores each value with its maximum stated `valid_at` and ignores older claims. Five paired seeds used 3,072 unrelated events before the trusted corroboration. V1.2 scored 1.000 in both valid-new-revision and stale-false-confirmation conditions; last-write and EDRN V1.1 each scored 1.000 only on valid updates and 0 on stale updates. V1.2 state estimate was 296 B for eight fact slots (implementation estimate).

**Interpretation:** This resolves the ambiguity because the input differs in a usable, truthful timestamp field. It is a standard timestamp register and a cue-conditioned synthetic-memory win, not an inferred cue, a new neuron breakthrough, or a language-model result. Incorrect timestamps, extraction from varied natural text, equal-time conflicts, and answer generation are untested.

**Next major milestone:** parse temporal validity cues from varied natural text without oracle labels; test noisy/manipulated dates and equal-time conflicts; then generate byte answers from literal stored values and compare against a byte-GRU and replay at matched updates. Include extraction accuracy, exact answers, language loss, state, runtime, and parameters. Keep language roadmap at 41.5% ≈42%; 58.5% ≈59% remains until a natural-text language gate changes.

Report: `experiments/milestone_03/M03-TEMPORAL-VALIDITY-CUE-V01_V01.md`; raw: `results/raw/M03-TEMPORAL-VALIDITY-CUE-V01_V01.json`; plot: `results/plots/M03-TEMPORAL-VALIDITY-CUE-V01_V01.svg`; architecture: `architectures/experimental/temporal_validity_memory_v12.py` / `.md`.

## 2026-12-12 — Per-fact evidence delay, fresh transfer, and identifiability boundary

**EDRN V1.1 hypothesis:** age candidates by same-fact observations rather than total stream events.

**Matched delay V02:** five seeds at 0/128/768/3,072 unrelated events. V1.1 achieved 1.000 final revision/stable accuracy across delays, with 1.000 prequential accuracy on one-off false reports. V1.0-512 reached 0.042 ± 0.033 revision accuracy at 768 and 0.079 ± 0.031 at 3,072; V1.0-2048 handled 768 but reached 0.079 at 3,072. V1.1's immediate revision accuracy was 0.5 because it waits for corroboration. V0.8 reached 1.000 final accuracy on these clean delayed updates via immediate trusted-owner commits, but its separate source-reversal score was zero after a trusted source became false. V1.1 costs 2,993 B vs 2,321 B for V0.8/V1.0 on 64 facts and can be slower. V01 is preserved but superseded because several controls had a 100,000-event window and only final scores were reported.

**Fresh protocol checks:** V1.1 scored 1.000 low-change and 0.994 ± 0.014 in four source-pattern conditions, including two-source collusion (five new seeds); V0.8 was 1.000 in those schedules. In a separate fresh reversal replication, V1.1 scored 1.000 after the newly false report and the correction at two shift times (five new seeds each); V1.0 matched, V0.8 failed the immediate post-report metric. This supports a candidate temporal-evidence tradeoff, not dominance over all controls.

**Identifiability V01:** built paired worlds with identical initial facts, source evidence, candidate report, 3,072 unrelated events, and trusted corroboration, but opposite truth labels. Seven models (last-write, V0.5, V0.8, V1.0 windows 512/2048/4096, V1.1) produced identical predictions across paired worlds on five seeds. Balanced accuracy was 0.5 for all. V1.1 chooses the candidate in both worlds; short V1.0 windows choose the stable value in both. This falsifies the broad hypothesis that per-fact aging alone resolves stale confirmations. Resolving it requires an additional observable signal or an explicit latency/error policy.

**Decision and next milestone:** keep V1.1 as a candidate only. Add a realistic text-available freshness/revision cue and test whether a learned/local rule can use it without oracle labels; then integrate the best mechanism into continual byte-LM training and evaluate held-out text loss/retention. No natural-language LM gate changed, so roadmap stays 41.5% ≈42%, 58.5% ≈59% remaining.

Artifacts: `experiments/milestone_03/M03-PER-FACT-EVIDENCE-DELAY-V02_V01.md`; `...M03-SOURCE-PATTERN-TRANSFER-V08_V01.md`; `...M03-SOURCE-RELIABILITY-REVERSAL-V04_V01.md`; `...M03-STALE-CONFIRMATION-IDENTIFIABILITY-V01_V01.md`; raw and plots under matching IDs.

## 2026-12-12 — Per-fact evidence age (EDRN V1.1) and fresh transfer checks

**Hypothesis:** expire pending contradictions based on same-fact observations rather than total stream events, so unrelated keys do not erase delayed confirmations. V1.1 inherits V1.0's order-invariant trusted endorsement and uses a four-observation per-fact horizon.

**Diagnostic V01:** five seeds per delay at 0/128/768/3,072 unrelated events. V1.1 achieved 1.000 final revision and stable accuracy at every delay, while V1.0 with a 512-event global window fell to 0.042 ± 0.033 revision accuracy at 768 and 0.079 ± 0.031 at 3,072. V1.0 with a 2,048 window passed delay 768 but also fell to 0.079 at 3,072. V1.1 immediate revision accuracy was 0.5 because it waits for matching evidence; isolated-noise accuracy was 1.0. V01 is **superseded for fair comparisons**: V0.4/V0.5/V0.8 were accidentally configured with a 100,000-event window, and only final metrics were reported. Preserve its raw report.

**Matched V02:** all fixed-window controls use 512 events, with explicit V1.0-2048 comparator. V1.1 retained 1.000 ± 0.000 final revision/stable accuracy at all delays; isolated-noise prequential accuracy was 1.000. At 3,072 events, V1.0-512 and V1.0-2048 scored 0.079 ± 0.031 revision accuracy. V0.8 scored 1.000 final on the clean delayed task because it accepts a trusted owner immediately, but its immediate true-revision accuracy was 0.746 ± 0.052 versus V1.1's 0.500; this mechanism fails when a trusted source turns false. V1.1 estimated state was 2,993 B vs 2,321 B for V0.8/V1.0 on 64 keys and used ~1.86 s per long stream vs ~1.25 s for V1.0-512. It did not beat last-write/BRN on final clean accuracy.

**Fresh transfer and reversal:** source-pattern transfer on five new seeds gave V1.1 1.000 low-change and 0.994 ± 0.014 in four other schedules, including two-source collusion; V0.8 was 1.000 throughout. Source-reliability reversal on five new seeds at each of stages 3 and 5 gave V1.1 1.000 accuracy after the false report and correction; V0.8 was zero immediately after the false report, and V1.0 was also 1.000. Across these separate controlled protocols, V1.1 is a candidate that combines long-delay tolerance with conservative turnover behavior, at added state/time. It has not shown general dominance; very large windows or immediate commits can match individual tasks. This is a promising synthetic temporal-memory result, not language-model progress.

**Next:** test stale candidate confirmation against valid delayed revision under matched evidence cues; quantify the unavoidable latency/trust tradeoff. If the candidate survives, put it into multi-document byte-LM continual learning and seek held-out language-quality or retention gains. Keep roadmap at 41.5% ≈42%; 58.5% ≈59% remains.

Reports/raw/plots: `experiments/milestone_03/M03-PER-FACT-EVIDENCE-DELAY-V02_V01.md`, `experiments/milestone_03/M03-SOURCE-PATTERN-TRANSFER-V08_V01.md`, `experiments/milestone_03/M03-SOURCE-RELIABILITY-REVERSAL-V04_V01.md`; architecture `architectures/experimental/edrn_per_fact_evidence_v11.md`.

## 2026-12-12 — M03 continual byte-LM across three books (V02)

**Major milestone tested:** one 24-hidden-unit byte-GRU learned Tiny Shakespeare, Frankenstein, and Alice sequentially, with five paired seeds, three rotated book orders, 150 updates per book, and full chronological holdout tails scored after every stage. Compared sequential fine-tuning with a 50% cumulative reservoir replay route at equal batch tokens and optimizer steps. Replay capacity was 4,096 windows, evenly assigned across seen domains; final raw payload was 397,215 bytes.

**Correction preserved:** preliminary V01 replay replaced its memory on each stage, testing only the immediately preceding book. It is retained and marked superseded. V02 keeps windows from every learned book; use V02 as source of truth. A first V02 execution also exposed unequal final-window padding in the evaluator and terminated before writing results; corrected padding was applied before the successful run.

**What happened:** no catastrophic forgetting appeared in this three-book schedule. Average NLL on each book improved after subsequent training, including under sequential fine-tuning, consistent with positive transfer among related prose. Paired final replay-minus-sequential NLL was Shakespeare −0.112 ± 0.176, Frankenstein −0.039 ± 0.040, and Alice −0.065 ± 0.097 nats/byte (five matched seeds; negative favors replay). The effects varied by seed and are inconclusive. Replay did not establish a robust advantage; there is no relational-memory route in this experiment.

**Decision:** count 1 percentage point of the weighted language-model roadmap for the full-tail multi-document LM protocol and baseline comparison; completion is 41.5% ≈42%, 58.5% ≈59% remains. This is not evidence of a useful LM breakthrough or proven forgetting resistance.

**Next big milestone:** a harder continual-language setting with less-related domains or controlled conflicting natural-text facts; cross domain orders; compare sequential training, replay, and persistent relational memory at matched updates/tokens. Require held-out language loss and retention gains and report storage, parameter count, runtime, and process memory.

Report: `experiments/milestone_03/M03-CONTINUAL-BYTE-LM-V02_V01.md`; raw: `results/raw/M03-CONTINUAL-BYTE-LM-V02_V01.json`; SVG: `results/plots/M03-CONTINUAL-BYTE-LM-V02_V01.svg`; leaderboard: `results/leaderboard/continual_byte_lm.csv`; runner: `scripts/run_m03_continual_byte_lm_v01.py`.

## 2026-12-12 — Source reliability turnover, transfer failure, and order-invariant V1.0

**V0.9 reversal result (V02):** five seeds at each of two shift stages showed corrupted-key accuracy 1.000 after a previously reliable source reported a false value, and 1.000 after the other trusted source corrected it. V0.7/V0.8 gate and last-write transiently fell to 0 after the false report, then recovered to 1. This exposed that final-only accuracy hides temporary errors.

**V0.9 transfer failure (V06):** fresh five-seed source-pattern transfer with randomized event order yielded accuracy 0.846 ± 0.032 at low changes, 0.652 ± 0.074 at base independent noise, 0.604 ± 0.067 at high changes, 0.648 ± 0.075 with recurring noise, and 0.648 ± 0.075 under two-source collusion. V0.8 remained at 1.000 in all five schedules. The hypothesis that unconditional corroboration from a trusted *second* source would generalize failed because a genuine revision could present its established source first and a fresh source second. V0.9 is not promoted.

**V1.0 hypothesis and results (V07/V03):** allow a matching pair to commit if either the pending proposer or corroborator is trusted; keep a trusted participant as the stable owner. The stable value still rejects a conflicting candidate. Five fresh seeds yielded 1.000 accuracy/zero Brier in four source-pattern schedules including alternating two-ID collusion, and 0.994 ± 0.014 at high change (4/5 seeds perfect). On five new seeds at each reversal time, corrupted-key accuracy was 1.000 after both the false source-1 report and correct source-2 follow-up. The hypothesis passed these two protocol families. V0.8 matched V1.0 on accuracy; the candidate costs more than V0.4/V0.5 in time/state and depends on explicit source IDs. Not a language-model result.

**Next:** test delayed/interleaved confirmation, aging of source trust, source replacement, and coalitions including a previously trusted source. Preserve V0.8 as compact comparator. Keep roadmap estimate at 41% complete; synthetic memory evidence does not advance natural-language integration. Reports/raw/SVGs: `experiments/milestone_03/M03-SOURCE-RELIABILITY-REVERSAL-V03_V01.md`, `experiments/milestone_03/M03-SOURCE-PATTERN-TRANSFER-V06_V01.md`, `experiments/milestone_03/M03-SOURCE-PATTERN-TRANSFER-V07_V01.md`.

## 2026-12-09 — M13 explicit uncertainty V01

Three paired seeds tested 25% wrong inputs flagged with confidence 0.05. Exact answers: 32.37% ± 8.69%, vs 25% unmarked corruption 26.12% ± 9.49%; below 50/50 39.74%, 80/20 49.73%, and clean-only 56.91%. Prose PPL 11.47 vs 11.00 clean-only. Explicit uncertainty partly recovered from raw corruption but variance is high and no prior mixture/control was beaten. Mark as weak positive vs matched 25% corruption only; no breakthrough. Next test confidence calibration and trainable gating from actual BRN error likelihoods. Report: `experiments/milestone_08/M13-BRN-EXPLICIT-UNCERTAINTY-V01_20261209_223323.md`.

## 2026-12-09 — M13 target-preserving corruption V01

Tested 10%, 25%, and 40% wrong-value input corruption while keeping correct answer bytes across three paired seeds. Exact generation: clean-only 50.81% ± 3.87%; 80/20 clean/retrieved 44.06% ± 1.95%; 10% corruption 42.01% ± 2.31%; 50/50 33.91% ± 6.21%; 25% 24.61% ± 5.95%; 40% 14.85% ± 2.63%; standard retrieved BRN 16.20% ± 1.91%. Increasing target/input mismatch harms decoder generation; hypothesis that raw corruption exposure alone teaches robustness failed. Next add explicit uncertainty/abstention encoding and test confidence-aware rendering. Three-seed screening only. Report/raw/plot were generated normally.

## 2026-12-09 — M13 clean-to-noisy exposure V02

Five fresh seeds tested 80/20 clean/retrieved supervision. It scored 48.84% ± 3.35%, between clean-only 54.93% ± 3.69% and 50/50 39.38% ± 4.48%; standard retrieved BRN was 19.91% ± 3.10%. 80/20 improves over 50/50, but remains below clean-only. Decision: keep as useful robustness tradeoff, do not replace the clean warmstart; investigate retrieval-corruption augmentation and inference confidence. Run saved all 40 records and completed; only automatic report plotting failed on a missing color mapping, report reconstructed. Details: `experiments/milestone_08/M13-BRN-CLEAN-TO-NOISY-MIX-V02_20261209_125026.md`.

## 2026-12-09 — M10 BRN natural-text side-channel V01

Three paired seeds completed across direct, last-write, BRN global/confidence, and EDRN controls. EDRN stability confidence generated 5.50% exact fact answers, BRN confidence 3.41%, BRN global 0.17%, direct 0%. Shakespeare PPL: direct 13.88, BRN confidence 13.45, EDRN confidence 12.96 (means across three seeds). Crucial limitation: BRN hints affect answer positions only; prose positions are not memory-conditioned. This validates a jointly trained byte decoder with BRN factual side channel, not BRN-enhanced open-ended prose. The runner produced all seed records but report finalization errored due config key naming; saved partial JSON is source of truth and report reconstructed. Details in `experiments/milestone_08/M10-BRN-NATURAL-TEXT-SIDECHANNEL-V01_20261209_123612.md`. Next: fix runner config gate schema, then test prose continuation where BRN context is supplied in natural document continuation and compare held-out language loss.

## 2026-12-09 — Natural-text causal associative cache probe V01

A paired 3-seed screen compared the same 16,192-parameter GRU with/without an exact 4-byte-context cache on Tiny Shakespeare (90/10 chronological split; 120 optimizer steps). The cache was built from training bytes only and applied causally in validation with capped log-count bias. GRU NLL 3.3771 ± 0.0101 vs GRU+cache 3.4595 ± 0.0202; paired degradation +0.0824 ± 0.0104 nats/byte on 3/3 seeds. Accuracy declined 4.47 ± 0.16 pp. Reject this cache-bias hypothesis for this data/budget; exact local replay can mislead under distribution shift and harms the neural LM. This was not BRN, not a strong language model, and not evidence against all memory approaches. Report/raw/plot: `experiments/milestone_08/NATURAL-TEXT-MEMORY-PROBE-V01_20261209_123235.md`, raw JSON and SVG of same stem. Next: integrate relational key-value facts as an optional retrieval side channel in the causal byte-GRU; keep prose-only token positions untouched and first evaluate factual continuation plus matched validation NLL.

## 2026-12-09 — M10 free byte generation V01R1, Domain D fresh seeds

Five-seed run completed after resuming from a saved partial record. EDRN stability-confidence achieved 24.14% ± 2.80% exact unconstrained answer generation; EDRN-global 0.09%; BRN-confidence 15.95%; direct 0.00%. Paired gains were +24.05 ± 2.96 pp vs EDRN-global and +8.19 ± 3.73 pp vs BRN-confidence, positive on all five seeds. Parser field accuracy averaged 99.65%. Shakespeare validation PPL for EDRN stability-confidence was 11.60 ± 0.23; this same-corpus side metric is not a matched natural-language-model comparison. The synthetic controlled QA gate passes. This is the project's first completed fresh-domain no-candidate-list byte answer-generation replication, not an open-ended corpus-trained language model. Full report/raw/plot: `experiments/milestone_08/M10-EDRN-FREE-BYTE-GENERATION-V01R1-DOMAIN-D_20261209_115842.md` and matching result files. Next: train/evaluate a relational-memory-conditioned byte model on natural text, matched against small byte RNN/GRU/Transformer by parameters and compute.

## 2026-12-09 — M08 BRN language bridge V03 copy-gate fresh confirmation

Five fresh paired seeds independently confirmed the learned memory-to-logit copy path. BRN+copy scored 48.98% mean candidate answer accuracy vs 26.57% plain BRN (+22.36 ± 14.25 pp, positive 5/5). BRN+copy matched gated last-write on average (paired difference approximately 0 pp) and beat direct decoder by +45.69 ± 10.39 pp. Criterion passed. This supports memory-conditioned controlled answer generation, not open-ended language modeling; next test unconstrained byte continuation and report language metrics. Report/raw/plot: `experiments/milestone_08/M08-BRN-LANGUAGE-BRIDGE-V03-COPY-GATE-CONFIRM_20261209_114624.md`, `results/raw/M08-BRN-LANGUAGE-BRIDGE-V03-COPY-GATE-CONFIRM_20261209_114624.json`, matching SVG.

## 2026-12-09 — CBRM compositional transfer V01\n\n**Question:** Can direct UTF-8 relational memory retain held-out value strings and resist isolated contradictory writes compared with last-write and EDRN?\n\n**Method:** Five seeds, 48 shared relation slots, four values withheld from training vocabulary and assigned as test truths, 10 repetitions/seed, and one conflicting write on 12 randomly selected slots. CBRM stores literal UTF-8 payloads; EDRN and last-write receive the same observed data. Categorical unknown result reports the seen-value subset and is not a like-for-like memory algorithm comparison.\n\n**Results:** CBRM 91.67% exact retrieval on each seed; EDRN 91.67%; last-write mean ~68.83%; categorical known-value subset 91.67%. CBRM state estimate 9,496 B; runtime was a few milliseconds per seed in this tiny in-memory synthetic test. No parser or decoder was part of this experiment.\n\n**Decision:** The milestone is complete for exact string storage/retrieval under this protocol. CBRM ties EDRN, so it does not beat the strongest control. Its apparent held-out spelling coverage comes from literal storage after observation, not compositional inference. Continue with query-language transfer and a learned byte decoder only after a task split can test unseen combinations without leaking their values through memory writes.\n\n**Artifacts:** `experiments/milestone_04/CBRM-COMPOSITIONAL-TRANSFER-V01_20261209_113653.md`; `results/raw/CBRM-COMPOSITIONAL-TRANSFER-V01_20261209_113653.json`; runner `scripts/run_cbrm_compositional_transfer_v01.py`.\n\n## 2026-12-08 — M13 V01R1 fresh-seed reproduction

**Question:** Does clean-value supervision's BRN-conditioned answer generation advantage reproduce on five new seeds? Same Domain D, held-out ledger queries, architecture, optimizer schedule, and evaluation firewall as M13 V01. All BRN decoders receive actual BRN-global retrieved IDs at test time; clean IDs are decoder training inputs only. Other paired controls: direct, last-write, BRN-confidence, EDRN stability-confidence, and a half-clean/half-retrieved BRN decoder.

**Results (five fresh paired seeds, mean ± sample SD):** clean-value warmstart 52.36% ± 5.85%; standard BRN-global 19.14% ± 1.58%; mixed 36.23% ± 4.88%; BRN-confidence 14.98% ± 1.48%; last-write 15.44% ± 3.27%; EDRN stability-confidence 7.20% ± 1.20%; direct 0%. Warmstart paired gain over standard BRN was +33.22 ± 4.97 pp, positive on all five seeds. The mixed regime gained +17.08 ± 4.24 pp, also 5/5. BRN retrieval was 63.59% ± 3.84% and held equal across BRN decoder variants.

**Efficiency and interpretation:** Warmstart Shakespeare PPL was 10.99 ± 0.07 vs 11.26 ± 0.06 for standard BRN. Decoder parameters 77,568; parser 40,195; memory 2,370 B. Training time was 42.6 vs 35.3 s/seed, about 21% higher in this replication, with one unusually slow clean-training run preserved. This supports a repeatable synthetic supervised value-to-byte training signal, with an added compute cost. It is not a general LM result. Do not compare M13's PPL directly with M09's pure-prose RNN/GRU/LSTM/Transformer: M13 has a larger relational byte-GRU and a different training mix.

**Decision:** The predeclared same-protocol fresh-seed gate passes. Keep BRN as the primary memory path. The open question is generalization: the decoder has learned a mapping from a fixed categorical ID set to known value spellings. Next use changed value spellings and held-out query wording, with a compositional value representation, and keep all memory baselines.

**Artifacts:** report `experiments/milestone_08/M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01R1-FRESH-SEEDS_20261208_214000.md`; raw `results/raw/M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01R1-FRESH-SEEDS_20261208_214000.json`; graph `results/plots/M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01R1-FRESH-SEEDS_20261208_214000.svg`; config `experiment_configs/m13_brn_supervised_relational_byte_generation_v01r1.json`; runner `scripts/run_m13_brn_supervised_relational_byte_generation_v01.py`; leaderboard `results/leaderboard/m13_brn_relational_byte_generation_v01r1.csv`.

## 2026-12-08 — M13 BRN-supervised relational byte generation

**Question:** Does weak no-copy-hint BRN generation result from decoder training on noisy memory IDs? Five paired fresh seeds compared direct, last-write, BRN-global, BRN-confidence, EDRN stability-confidence, a BRN decoder trained with clean categorical value IDs, and a 50/50 clean/retrieved-ID BRN mix. Every BRN variant was evaluated on held-out queries using actual BRN-global retrieval; no target IDs, answer bytes, or candidate lists reached the generator at evaluation. All used the same byte-GRU, prose data/split, update budget, and paired seeds.

**Results (mean ± sample SD):** BRN clean-value warmstart 53.47% ± 5.13% exact generation; BRN half-clean/half-retrieved 39.05% ± 6.59%; standard BRN-global 19.21% ± 4.44%; BRN-confidence 15.21% ± 4.68%; last-write 14.77% ± 3.52%; EDRN stability-confidence 7.01% ± 3.20%; direct 0.09% ± 0.21%. Clean warmstart's paired gain over standard BRN was +34.26 ± 7.07 pp, positive on 5/5 seeds; mixed training gained +19.84 ± 4.18 pp, also 5/5. BRN retrieval was 62.29% ± 3.84%, identical across BRN decoder-training variants.

**Efficiency/language metrics:** Each decoder has 77,568 parameters; parser adds 40,195, for 117,763 learned parameters total. BRN state estimate is 2,370 B. Warmstart used 35.69 s/seed vs 32.96 s standard BRN (+8.3% decoder training time); it improved Tiny Shakespeare validation PPL to 11.24 ± 0.17 vs 11.47 ± 0.21. This is controlled synthetic fact answering; PPL is a separate same-corpus side metric, not a claim of open-domain generation. Clean target-ID supervision is available from the synthetic task labels during training and removed at inference.

**Hypothesis decision:** Supported at screening level. Clean supervised IDs taught the decoder a stronger mapping from relation-value identity to spelling; a mixed regime retained a smaller consistent gain. The retrieval module is still imperfect and the result does not establish superiority on natural language. Predeclared screening gate passed; fresh-seed and domain/template replications are needed.

**Next:** reproduce the training contrast on five fresh seeds, then use new value spellings and held-out templates. Gradually increase the retrieved-ID fraction in training. BRN remains the primary language-facing memory; EDRN remains a compact comparison.

**Artifacts:** report `experiments/milestone_08/M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01_20261208_210708.md`; raw `results/raw/M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01_20261208_210708.json`; plot `results/plots/M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01_20261208_210708.svg`; architecture `architectures/experimental/brn_supervised_relational_byte_generation_v01.md`; config/runner and leaderboard `results/leaderboard/m13_brn_relational_byte_generation.csv`.

## 2026-12-08 — M12 EDRN support-threshold retrieval sweep

**Question/hypothesis:** Does EDRN's fixed evidence support threshold explain the retrieval shortfall found by the M11 oracle diagnostic? If threshold 1 helps by reducing revision lag and thresholds 2–3 suppress transient noise, a useful accuracy tradeoff may appear. The benchmark compares last-write, BRN-global, and packed EDRN thresholds 1, 2, and 3 on identical parser-predicted events and held-out queries.

**Protocol:** Five fresh seeds (69901, 69907, 69913, 69919, 69929), six episodes/seed, 720 observations/episode, 144 queries/episode, Domain D, held-out ledger_v2 wording, 15%→40% observation-noise schedule, 25% revision probability, evidence window 512. One parser per seed was shared across all memory routes; parser field accuracy averaged 99.89% ± 0.22%. CPU-only Python/PyTorch versions and configuration are recorded in raw JSON. A one-seed pilot was only a plumbing check and is excluded from these benchmark results.

**Results (mean ± sample SD):** Exact query retrieval: BRN-global 64.88% ± 2.21%; last-write 60.93% ± 0.73%; EDRN threshold 1 60.93% ± 0.73%; EDRN threshold 2 55.25% ± 2.25%; EDRN threshold 3 40.16% ± 1.93%. Threshold 1 equaled last-write on every seed, as expected when every changed observation is committed immediately. Paired vs BRN-global: threshold 1 −3.96 ± 1.93 pp (0/5 positive), threshold 2 −9.63 ± 0.75 pp (0/5), threshold 3 −24.72 ± 0.63 pp (0/5). EDRN state estimate was 1,426 B for all thresholds vs 2,370 B BRN; last-write was about 17,838 B. Measured memory pass time was ~1.95–2.00 ms/episode for EDRN and 8.70 ms for BRN in this implementation. This microbenchmark does not include parser time in those memory timings and does not establish end-to-end throughput advantage.

**Hypothesis decision:** Reject the fixed-threshold-improvement hypothesis on this mixed stream. More confirmation did not deliver a useful noise/accuracy tradeoff in final recall: threshold 2 and 3 increasingly missed revised truths. Threshold 1 is semantically immediate overwrite and therefore reproduces last-write accuracy, not a new retrieval benefit. BRN remains the retrieval-accuracy winner; EDRN retains a smaller state and lower measured memory-pass time, but loses on accuracy. M11's oracle-to-actual gap remains unexplained by a simple threshold change.

**Next experiment:** Query memories at intermediate checkpoints and tag each error as revision lag, noise overwrite, or parser error. Then test one adaptive EDRN rule informed by observed evidence/noise statistics, with its own ablation and fresh seeds against BRN/last-write. Re-run the M11 no-hint generator only if retrieval improves without an unacceptable noise failure.

**Artifacts:** report `experiments/milestone_08/M12-EDRN-SUPPORT-THRESHOLD-RETRIEVAL-V01_20261208_183235.md`; raw `results/raw/M12-EDRN-SUPPORT-THRESHOLD-RETRIEVAL-V01_20261208_183235.json`; graph `results/plots/M12-EDRN-SUPPORT-THRESHOLD-RETRIEVAL-V01_20261208_183235.svg`; config and runner in `experiment_configs/` and `scripts/`; leaderboard `results/leaderboard/edrn_retrieval_threshold.csv`.

# Research log

## 2026-12-08 — M11 V03 oracle retrieval diagnostic

**Question:** Is weak no-hint EDRN answer generation mainly a decoder rendering problem or incorrect memory values? Five fresh paired seeds ran the M11 V02 persistent relation-context byte-GRU on Domain D with direct, last-write, BRN-global/confidence, EDRN-global/stability-confidence routes. A seventh diagnostic condition, EDRN-oracle, used the correct target categorical value ID in place of the value retrieved by EDRN. This oracle still generated answer bytes and never received target characters/bytes. It is not a deployable model or a fair system baseline.

**Results (mean ± sample SD):** Oracle exact answer generation 83.26% ± 4.15%, versus 7.27% ± 1.28% EDRN stability-confidence, 8.36% ± 2.57% EDRN-global, 15.58% ± 2.79% BRN-global, 12.34% ± 2.05% BRN-confidence, 12.52% ± 2.20% last-write, and 0% direct. Oracle used correct IDs on every query; actual EDRN retrieved the correct value 55.63% ± 2.13% of the time. Oracle's paired gain over EDRN stability-confidence was +75.99 percentage points on average and positive on all five seeds. Actual EDRN stability-confidence trailed BRN-confidence by 5.07 ± 1.43 pp (0/5 positive) and was 1.09 ± 2.18 pp below EDRN-global. Parser exact field accuracy averaged 99.94%, so parser failure does not explain the gap.

**Interpretation:** The relational-value-to-byte decoder is capable of rendering the categorical relation representation; it achieved high exactness with correct IDs. The principal measured bottleneck is producing the correct value ID from EDRN memory. The oracle still has ~17% answer errors, so decoder spelling/termination also needs work after retrieval. Repetition stops occurred in all routes; termination averaged 98.3% for EDRN stability and 97.0% for BRN-global. EDRN state remains compact at 1,426 B vs 2,370 B BRN, but EDRN retrieval/generation quality is behind BRN in this benchmark.

**Decision / next experiment:** Stop adding decoder modules for the moment. Run a focused EDRN write/retrieval sweep on the same noisy/revision episode distribution: support thresholds 1, 2, and 3, against fixed BRN and last-write. Decompose retrieval accuracy by correct stable fact, revision lag, transient noise acceptance, and unknown/missing fact if available. Seek retrieval gains without trading away noise robustness or compactness. Then retest the best rule with M11's no-hint generator.

**Artifacts:** report experiments/milestone_08/M11-RELATIONAL-STATE-BYTE-GENERATION-V03-ORACLE-DIAGNOSTIC_20261208_180058.md; raw results/raw/M11-RELATIONAL-STATE-BYTE-GENERATION-V03-ORACLE-DIAGNOSTIC_20261208_180058.json; plot results/plots/M11-RELATIONAL-STATE-BYTE-GENERATION-V03-ORACLE-DIAGNOSTIC_20261208_180058.svg; config experiment_configs/m11_relational_state_generation_v03_oracle.json; runner scripts/run_m11_relational_state_generation_v03_oracle.py.


## 2026-12-08 — M11 relation-conditioned byte generation without answer-byte hints

**Research question:** Can the decoder produce an answer byte sequence from a retrieved relation value representation instead of receiving retrieved target bytes position-by-position? We used the same Domain D ledger QA split, Tiny Shakespeare stream, parser, 250 paired QA/text updates, and six memory routes on five paired seeds. The value is communicated as one of 48 learned categorical embeddings; this still explicitly supplies the retrieved value identity, but not its spelling. Thus the experiment tests learned rendering from a relational value representation, not language understanding from raw text alone.

### V01 — relational value at the initial hidden state

A learned value embedding was projected into the GRU initial state before processing the long byte prompt. Across five seeds every route had 0% exact generation: direct, last-write, BRN-global, BRN-confidence, EDRN-global, and EDRN stability-confidence. Retrieval was 61.0% last-write, 65.3% BRN, and 54.0% EDRN. Outputs collapsed to repeated generic fragments. The EDRN-global gate failed completely (+0 pp, positive on 0/5). This hypothesis failed: initial-state-only conditioning did not preserve/use relational identity through the long prompt under this training budget. Design/results report: experiments/milestone_08/M11-RELATIONAL-STATE-BYTE-GENERATION-V01_20261208_170502.md.

### V02 — persistent relational context

**Change:** concatenate the projected value vector to every byte embedding at every recurrent step, not just the initial state. This keeps relation identity available during prompt processing and answer generation, without passing target bytes.

**Results (mean ± sample SD):** BRN-global 16.71% ± 4.93% exact generation; BRN-confidence 14.79% ± 4.50%; last-write 12.57% ± 3.35%; EDRN stability-confidence 9.33% ± 2.83%; EDRN-global 8.22% ± 3.22%; direct 0%. The persistent relation context made answer generation possible and beat direct decoding. EDRN stability-confidence beat direct and EDRN-global, but its gain over EDRN-global was only +1.11 ± 0.95 pp, positive in 4/5, below the predeclared 5 pp gate. It trailed BRN-global by 7.38 pp and BRN-confidence by 5.46 pp. EDRN retrieval was 55.16% vs BRN's 65.09%, explaining a material part of the gap. Newline termination was 98.2% EDRN-confidence and 97.6% BRN-global; repetition stops averaged 10.8 EDRN-confidence, 14.8 BRN-global. Persistent decoder had 77,568 params vs V01's 65,280, and ~35 s/seed decoder train time; EDRN state 1,426 B vs BRN 2,370 B. No overall compute win.

**Interpretation / next decision:** We have a successful proof that a learned relational value vector can condition byte-answer composition without direct answer-byte copying. The strongest route was BRN-global, not EDRN, and exact answer accuracy remains modest. Next add a clearly labeled EDRN oracle-retrieval diagnostic (replace the retrieved value ID with the known target ID for decoder training/evaluation) to separate memory retrieval failure from decoder rendering failure. If oracle generation remains weak, improve decoder/training interface; if strong, focus on EDRN retrieval and confidence.

**Artifacts:** V01 report/raw/plot in experiments/milestone_08, results/raw, results/plots; V02 report experiments/milestone_08/M11-RELATIONAL-STATE-BYTE-GENERATION-V02-PERSISTENT_20261208_173108.md, raw results/raw/M11-RELATIONAL-STATE-BYTE-GENERATION-V02-PERSISTENT_20261208_173108.json, graph results/plots/M11-RELATIONAL-STATE-BYTE-GENERATION-V02-PERSISTENT_20261208_173108.svg; configs experiment_configs/m11_relational_state_generation_v01.json, experiment_configs/m11_relational_state_generation_v02.json; runners scripts/run_m11_relational_state_generation_v01.py, scripts/run_m11_relational_state_generation_v02.py.


## 2026-12-08 — M10 V01R1 independent-domain replication

**Question:** Does the M10 stability-confidence result transfer to fresh seeds, a second fact lexicon, and held-out template family? The protocol used five new paired seeds (69501–69529), a disjoint set of 12 entities, 4 contexts, 3 relation labels and 48 values, and ledger-style held-out queries. Decoder/parser architecture, training schedule, seed pairing, and six routes matched M10 V01; parser predictions drove memory. Generator remained greedy autoregressive byte output without a candidate list, with retrieved values supplied as position-wise byte hints.

**Results (mean ± sample SD):** EDRN stability-confidence exact generation 24.14% ± 2.80%; BRN-confidence 15.95% ± 1.57%; EDRN-global 0.09% ± 0.21%; BRN-global 0.14% ± 0.31%; last-write 0.14% ± 0.31%; direct 0%. EDRN stability-confidence beat EDRN-global and BRN-confidence on 5/5 seeds: paired gains +24.05 ± 2.96 pp and +8.19 ± 3.73 pp. The predeclared EDRN-global criterion passed. Parser field accuracy averaged 99.65% (sample SD 0.53 pp), clearing the 95% gate on each seed. EDRN retrieval accuracy was 54.84% ± 2.35%, below BRN-confidence's 64.33% ± 1.51%, despite higher exact generated answers; this makes routing/generation error analysis important.

**Costs and limitations:** EDRN state was 1,426 B vs BRN 2,370 B. EDRN stability-confidence throughput was 1,492.7 queries/s vs 1,538.8 BRN-confidence; state size was smaller, but no overall speed or process-RAM win. Trainable parameters were ~98.2k, peak RSS ~364 MB. Tiny Shakespeare byte PPL was 11.60 ± 0.23 vs BRN-confidence 11.99 ± 0.27, descriptive only. EDRN and BRN confidence-route newline termination fell to ~92% on average because two final-seed conditions frequently repeated fragments until the 24-byte cap (termination 62%). More fundamentally, these are memory-assisted fact answers because retrieved answer bytes enter position-wise as hints; this is not free language generation.

**Interpretation / decision:** Independent synthetic-domain transfer reproduces the confidence-routing gain in two separate five-seed runs. This is meaningful evidence for a memory-to-decoder fact-answering interface. It does not show that the neuron alone learns language, that the model beats a Transformer, or that the total system is more efficient. Next remove direct answer-byte hints: provide a retrieved relational representation and require the byte decoder to compose the answer token/byte sequence. Add explicit repetition/termination diagnostics and maintain direct, EDRN-global, and BRN-confidence controls.

**Artifacts:** report experiments/milestone_08/M10-EDRN-FREE-BYTE-GENERATION-V01R1-DOMAIN-D_20261208_160535.md; raw results/raw/M10-EDRN-FREE-BYTE-GENERATION-V01R1-DOMAIN-D_20261208_160535.json; graph results/plots/M10-EDRN-FREE-BYTE-GENERATION-V01R1-DOMAIN-D_20261208_160535.svg; config experiment_configs/m10_edrn_free_byte_generation_v01r1.json; domain experiment_configs/m10_edrn_domain_d.json; runner scripts/run_m10_edrn_free_byte_generation_v01.py.


## 2026-12-08 — M10 EDRN stability-confidence free byte generation

**Question / preregistered hypothesis:** Does EDRN V0.4's stability signal improve short factual answers generated autoregressively without exposing a closed candidate list? Five paired seeds compared direct/no memory, last-write, BRN global/confidence, EDRN global, and EDRN stability-confidence. Each decoder had 250 matched QA/Tiny Shakespeare updates. Parser predictions drove memory. Test prompts were held-out fieldnotes in the new synthetic domain. Greedy output stopped at newline or 24 bytes.

**Interface caveat:** The generator emitted bytes autoregressively and consumed its own previous byte, but the memory interface also supplied a retrieved-value byte hint at each output position. Thus the result is free decoding without candidate ranking, but it is a memory-assisted fact-copy test, not unconstrained language generation. Candidate ranking remains a secondary diagnostic. EDRN confidence was a state-derived heuristic (1.0 absent pending revision, 0.5 with pending revision, 0 with no retrieved value), not a calibrated probability.

**Results (mean ± sample SD across five paired seeds):** Normalized exact free-generation accuracy: EDRN stability-confidence 25.83% ± 1.76%; BRN-confidence 18.82% ± 3.00%; EDRN-global 0.42% ± 0.59%; BRN-global 0.46% ± 0.60%; last-write 0.37% ± 0.56%; direct 0%. Paired EDRN-stability gains: +25.42 ± 2.27 percentage points vs EDRN-global (5/5 positive), +7.01 ± 1.87 pp vs BRN-confidence (5/5), and +25.83 ± 1.76 pp vs direct (5/5). Predeclared gate passed: ≥5 pp gain vs EDRN-global and ≥4/5 positive seeds; parser field accuracy averaged 99.62%. EDRN char similarity was 0.518 ± 0.018; newline termination 99.65%. The EDRN confidence route's memory retrieval accuracy was 50.79% ± 4.68%, so memory/parser errors remain substantial.

**Costs and separate prose metric:** Estimated persistent memory state: EDRN 1,426 B vs BRN 2,370 B; decoder+parser trainable parameters ~98.2k in every condition, peak process RSS ~363 MB. EDRN stability-confidence training averaged 34.55 s/seed (decoder only; parser was shared at 38.81 s/seed), generation throughput 1,613 queries/s vs BRN-confidence 1,777 queries/s. Tiny Shakespeare byte perplexity was 11.67 ± 0.22 vs 12.02 ± 0.27 BRN-confidence; no matched independent LM baseline was trained here, so treat this as descriptive. The smaller memory table did not produce an overall speed or RAM win.

**Interpretation / failed hypotheses:** This is a reproducible positive result for the state-confidence routing mechanism on held-out synthetic fact answers, and on this run it exceeded BRN-confidence on all five seeds. It does not establish a superior neuron across general tasks or a language model. Position-wise retrieved-byte hints provide direct answer content; this does not test whether the decoder can independently infer facts from text or produce open-ended prose. Also, candidate ranking substantially overstates literal generation performance. The broad language-generation hypothesis remains untested.

**Decision / next experiment:** Keep this route as the leading memory-assisted fact-answering condition, while preserving all controls. Independently reproduce on fresh seeds and a second generated fact domain/query family. Add an explicit no-copy/direct generation ablation and measure parser accuracy, retrieval accuracy, output exactness, prose loss, training/inference costs, state bytes and process memory separately. If benefit reproduces, progress from synthetic one-line fact answers to multi-document naturalized text with longer answers and explicit evidence attribution.

**Artifacts:** report `experiments/milestone_08/M10-EDRN-FREE-BYTE-GENERATION-V01_20261208_153718.md`; raw five-seed data `results/raw/M10-EDRN-FREE-BYTE-GENERATION-V01_20261208_153718.json`; graph `results/plots/M10-EDRN-FREE-BYTE-GENERATION-V01_20261208_153718.svg`; config `experiment_configs/m10_edrn_free_byte_generation_v01.json`; runner `scripts/run_m10_edrn_free_byte_generation_v01.py`. Pilot artifacts are marked pilot-only and excluded.

## 2026-12-08 — M09 cross-domain parser gate, parser repair, and EDRN stability-confidence transfer

**Initial cross-domain attempt and failed hypothesis:** New domain C changed entities, contexts, relation labels, values, and the held-out query surface. The first held-out family (`fieldnotes_v03`) shifted too far from parser training. In seed 69201, overall field accuracy was 85.70%; per field context 80.1%, subject 91.1%, relation 85.9%, value 85.7%. For queries alone, context/subject/relation accuracy was 57.5%/52.9%/33.3%. The low decoder QA scores are uninterpretable as a memory comparison because parser predictions were often wrong. The five-seed run was halted after one complete seed at the predeclared 95% parser gate; it is a preserved diagnostic, not model evidence.

**Parser change:** Added training-only balanced role/field-order paraphrases to the neural parser examples and held out a different docket/record wording (`fieldnotes_v04`). The parser architecture and memory remain unchanged; the parser sees new examples with varied surface structure. A reproducible parser-only check on seed 69301 reached 99.83% overall field accuracy; query context/subject/relation were 100%/96.4%/100%. Full-run seed field accuracy was 99.83%, 98.83%, 100%, 99.78%, and 100% (mean 99.69%). Diagnostic runner: `scripts/diagnose_m09_domain_c_parser.py`.

**Matched transfer protocol:** Five paired seeds (69301, 69307, 69313, 69319, 69329); new domain C with 4 contexts, 12 subjects, 3 new relations, and 48 categorical values. Test statements and questions use held-out fieldnotes_v04 templates. All six conditions shared each seed's parser, episodes, byte decoder initialization, data budget, and 250 mixed QA/Tiny Shakespeare updates: direct, last-write, BRN-global, BRN-confidence, EDRN V0.4-global, and EDRN V0.4-stability-confidence. Parser-predicted tuples drove all memory operations.

**Results:** Exact candidate answer selection (mean ± sample SD): direct 2.1% ± 0.3%; last-write 4.9% ± 3.1%; BRN-global 5.0% ± 3.0%; BRN-confidence 34.3% ± 4.1%; EDRN-global 4.5% ± 2.3%; EDRN-stability-confidence 35.7% ± 3.8%. The state-derived route beat EDRN-global by +31.27 ± 3.06 percentage points, positive on 5/5 seeds; it beat BRN-confidence by +1.48 ± 3.23 pp, positive on 4/5. Parser field accuracy averaged 99.69%. EDRN state was 1,426 B vs BRN 2,370 B. Shakespeare byte perplexity was 11.60 ± 0.16 for EDRN-stability-confidence vs 11.91 ± 0.22 BRN-confidence and 12.13 ± 0.28 EDRN-global; this remains descriptive, not a general LM claim. EDRN decoder training averaged 34.2 s/seed vs BRN confidence 36.1 s; candidate ranking was 3.43 s vs 3.29 s, so no overall speed claim.

**Decision:** The parser-augmented transfer meets its predeclared parser and EDRN-global route criteria. It shows that the stability signal survives a new fact domain and held-out wording; the average BRN advantage is small, varying by seed, so do not claim decisive superiority. Continue with an unconstrained generation test: allow the decoder to produce answer text without a candidate list, and score fact correctness separately from fluency/perplexity. Keep the failed V03 parser-shift trial as a negative result.

**Artifacts:** canonical V05R1 report/raw/graph `experiments/milestone_08/M09-EDRN-BYTE-LM-V05R1-PARSER-AUGMENT_20261208_145755.md`, `results/raw/M09-EDRN-BYTE-LM-V05R1-PARSER-AUGMENT_20261208_145755.json`, `results/plots/M09-EDRN-BYTE-LM-V05R1-PARSER-AUGMENT_20261208_145755.svg`; initial gate failure raw/partial `results/raw/M09-EDRN-PARSER-TRANSFER-DIAGNOSTIC_seed69201.json` and `results/raw/M09-EDRN-BYTE-LM-V05-CROSS-DOMAIN_PARTIAL_20261208_144240.json`; parser diagnostic `results/raw/M09-EDRN-PARSER-TRANSFER-DIAGNOSTIC_seed69301.json`; configs `experiment_configs/m09_edrn_domain_c.json`, `experiment_configs/m09_edrn_byte_lm_v05_cross_domain.json`, `experiment_configs/m09_edrn_byte_lm_v05r1_parser_augment.json`.

## 2026-12-08 — M09 EDRN stability-confidence routing and fresh-seed reproduction

**Representation/interface change:** The packed EDRN V0.4 state remains unchanged. At query time, a deterministic uncertainty feature is derived from its state: `c=1` when a stable value exists with no live pending revision, `c=0.5` when a live contradictory candidate is pending, and no copy hint when no value exists. The decoder learns a confidence-conditioned copy bias `α(c)=softplus(w₀+w₁·logit(clip(c, ε, 1−ε)))`, added only to the retrieved answer-byte logit. This is a two-level heuristic, not a calibrated probability. The global-copy EDRN V0.4 route is preserved as the matched control. Memory retrieval itself is identical in both EDRN conditions.

**Discovery run:** Five paired seeds (69001–69029), same parser/episode/byte-decoder protocol as M09 V03. The confidence route reached 29.6% ± 8.0% exact candidate answer selection, versus EDRN-global 2.9% ± 1.6% and BRN-confidence 22.3% ± 4.6%. Paired improvement over EDRN-global was +26.67 ± 8.38 pp, positive on 5/5 seeds; versus BRN-confidence +7.29 ± 4.70 pp, positive on 5/5. State was 1,426 B, equal to EDRN-global. Mean Shakespeare byte perplexity was 11.60 ± 0.13 vs 12.21 ± 0.24 EDRN-global.

**Fresh-seed reproduction:** Five untouched seeds (69101–69129), same task/domain/template protocol. EDRN confidence achieved 24.8% ± 8.9%, vs EDRN-global 5.0% ± 3.0% and BRN-confidence 24.3% ± 8.4%. Gain vs EDRN-global was +19.84 ± 8.29 pp, positive on 5/5. Gain vs BRN-confidence was only +0.53 ± 1.20 pp, positive on 3/5; this reproduces a strong improvement over the EDRN control but not a decisive advantage over BRN on this independent seed set. Mean prose byte PPL ratio to EDRN-global was 0.947. Parser mean exact field accuracy was 96.19%; one seed was 91.72%, and its weak parser coincided with 17.6% EDRN retrieval accuracy and only 10.2% exact answer selection. Do not hide this seed. State remained 1,426 B.

**Combined interpretation:** Across the ten paired seeds from discovery and reproduction, EDRN stability-confidence averaged 27.2% ± 8.4% exact accuracy vs 23.3% ± 6.4% BRN-confidence, paired gain +3.91 ± 4.81 pp (wins 8/10). The positive direction is promising, but the five-seed reproduction against BRN was effectively a tie, and both runs reused the same synthetic domain and held-out template family. The stable/pending signal helps the decoder decide when to trust a retrieved value; this is evidence for a useful memory-to-decoder interface in this controlled setting, not proof of a superior general neuron or language model. The model still ranks 48 synthetic candidate answers; it does not generate open-ended language.

**Decision / next:** Keep EDRN V0.4 plus stability-confidence routing as the current research leader for the next transfer test; preserve EDRN-global and BRN-confidence. Next use a new fact domain and new query templates while holding parser capacity, decoder budget, and seeds matched. Only after transfer holds, test unconstrained continuation and factual consistency.

**Artifacts:** Discovery `experiments/milestone_08/M09-EDRN-BYTE-LM-V04-STABILITY-CONFIDENCE_20261208_133648.md`, `results/raw/M09-EDRN-BYTE-LM-V04-STABILITY-CONFIDENCE_20261208_133648.json`, `results/plots/M09-EDRN-BYTE-LM-V04-STABILITY-CONFIDENCE_20261208_133648.svg`; reproduction `experiments/milestone_08/M09-EDRN-BYTE-LM-V04R1-FRESH-SEEDS_20261208_140659.md`, `results/raw/M09-EDRN-BYTE-LM-V04R1-FRESH-SEEDS_20261208_140659.json`, `results/plots/M09-EDRN-BYTE-LM-V04R1-FRESH-SEEDS_20261208_140659.svg`; implementation/config `scripts/run_m09_edrn_byte_lm_v01.py`, `experiment_configs/m09_edrn_byte_lm_v04_stability_confidence.json`, `experiment_configs/m09_edrn_byte_lm_v04r1_fresh_seeds.json`.

## 2026-12-08 — M09 EDRN/BRN integration with a byte decoder

**Question and hypothesis:** Does parser-derived EDRN V0.4 improve delayed fact answering through a causal byte decoder at low memory cost, while retaining ordinary prose prediction? BRN confidence routing remained the strongest prior reference. The predeclared EDRN gate required exact answer selection within 3 pp of BRN-confidence with lower memory state and parser field accuracy ≥95%.

**Protocol:** Five fresh paired seeds (69001, 69007, 69013, 69019, 69029); identical decoder, parser outputs, generated episodes, optimizer budget (250 paired QA/Shakespeare updates), and evaluation. Compared direct/no memory, last-write, BRN global, BRN confidence-conditioned, and EDRN V0.4 global. Parser field accuracy averaged 97.69%. The QA task ranks 48 candidate answers; Tiny Shakespeare byte perplexity is reported separately as prose prediction, not merged with QA.

**Results:** Exact candidate accuracy (mean ± sample SD): direct 2.1% ± 0.2%; last-write 3.3% ± 2.2%; BRN-global 3.2% ± 1.9%; BRN-confidence 22.3% ± 4.6%; EDRN V0.4 2.9% ± 1.6%. BRN-confidence improved over BRN-global by 19.10 ± 4.70 pp and was positive on all five seeds, meeting its replication criterion. EDRN was 19.37 ± 4.55 pp below BRN-confidence, so the EDRN integration gate failed. EDRN state was smallest (1,426 B vs 2,370 B BRN); this storage saving did not translate into answer quality. EDRN versus no-memory was only +0.83 ± 1.45 pp, positive on 2/5 seeds. BRN confidence achieved Tiny Shakespeare byte PPL 11.97 ± 0.16; this is descriptive evidence from the shared short training run, not a claim of LM superiority. Training time was ~29.9 s/seed for BRN-confidence and ~29.8 s/seed for EDRN; no clear total efficiency win follows, especially with the shared parser cost.

**Interpretation / decision:** The useful measured capability is confidence-conditioned memory routing in closed-vocabulary synthetic QA. EDRN's compact representation currently omits a decoder-usable confidence signal and retrieves the correct value less often (45.19% vs BRN's 52.20%). Keep EDRN as a compact research candidate, but do not claim that it beats BRN or improves language generation. Next test a calibrated EDRN confidence route derived from its stable/candidate/pending relation state, with the current EDRN binary-hint route preserved as an ablation. Use the same byte decoder and paired protocol. If it fails to recover QA utility, direct language-memory development toward BRN while investigating EDRN's lost retrieval information.

**Artifacts:** `experiments/milestone_08/M09-EDRN-BYTE-LM-V03-INDEPENDENT-DOMAIN_20261208_131046.md`, `results/raw/M09-EDRN-BYTE-LM-V03-INDEPENDENT-DOMAIN_20261208_131046.json`, `results/plots/M09-EDRN-BYTE-LM-V03-INDEPENDENT-DOMAIN_20261208_131046.svg`, `experiment_configs/m09_edrn_byte_lm_v03.json`, `scripts/run_m09_edrn_byte_lm_v01.py`.

## 2026-12-02 — Lab initialization

- Environment inspected: Python 3.13.4, NumPy/pandas/scikit-learn available; PyTorch/Matplotlib absent. Intel CPU, 8 logical processors, 15.79 GiB RAM (3.50 GiB available at inspection); GPU tooling unavailable.
- Initial diagnostic experiment: independent synthetic sequence-copy data with a first-order Markov baseline. Results are appended after execution.
- M00-MARKOV-NEXT-V1 executed with seeds 11, 23, 47; mean token accuracy 0.1260645, sample SD 0.0018293, versus uniform reference 0.125. Timing varied between preserved executions, so raw run files remain authoritative. Hypothesis that Markov has no useful predictive advantage on independent tokens was supported. No established neural baseline was beaten. See `experiments/milestone_00/` and `results/raw/`.
- Literature scan noted fast-weight associative updates and learned test-time memory as promising mechanisms to isolate later; see `docs/literature_notes.md`. Literature claims are not treated as lab results.
- M01 random key-value recall (three seeds, clean queries): Hebbian v1 scored 1.000 at 8, 0.9792 ± 0.0180 at 32, and 0.5938 ± 0.0406 at 128 bindings. Delta v1 scored 0.9583 ± 0.0722, 0.8646 ± 0.0180, and 0.2917 ± 0.0316. The hypothesis that full-strength correction helps as interference grows failed.
- M01 delta damping sweep: eta=0.1 scored 0.6094 ± 0.0488 at N=128, above eta=1.0's 0.2917 ± 0.0316. This supports the local hypothesis that smaller updates mitigate overwriting. At N=128 it was only 0.0156 higher than Hebbian v1 (0.5938); 3 seeds do not establish superiority. All raw runs preserved in results/raw; experiment reports in experiments/milestone_02.
- Decision: keep damped delta as an experimental variant, not a winner. Next use fresh seeds, reversed binding order, and noisy queries; compare against a cost-accounted exact lookup reference. Neural baselines remain unavailable and no established baseline has been beaten.
- Installed official CPU PyTorch wheel in isolated `.venv` after confirming Python 3.13 Windows support and adequate disk space; recorded exact version and requirements files. No global Python packages were changed.
- M00 delayed-copy baseline suite: equal epochs/data/optimizer. Initial 12-epoch run showed Transformer 1.000 accuracy but had 52,232 params vs recurrent models 2,696–9,032. This was not a fair parameter comparison; retained raw record and correction note.
- Corrected M00 matched-parameter run (fresh seeds 401/503/607; 40 epochs): RNN 13,736 params, token 0.7293 ± 0.0464; GRU 13,808, 0.5596 ± 0.0035; LSTM 13,848, 0.5871 ± 0.0037; Transformer 13,832, 1.000. Transformer solved this task; gated recurrence lagged vanilla RNN, indicating a possible training/representation issue. Only one short synthetic task; no architecture-wide inference.
- Fresh-seed M01 order/noise follow-up: Hebbian is order-invariant; at N=128 clean-query scores are 0.6458 ± 0.0239 Hebbian, 0.3438 ± 0.0406 full-step delta, and 0.6250 ± 0.0391 damped delta forward. Damped delta reversed order scored 0.6536 ± 0.0369. At query noise 0.2, Hebbian and damped delta both 0.3932. Exact lookup scored 0.9740 at noise 0.2 and stores more state. None beats an established neural baseline.
- Next decision: improve/evaluate longer-context recurrent training before adding more candidate mechanisms; add MLP baseline for feedforward tasks and memory measurement. Raw JSON and dated reports preserved.
- M00 length extrapolation (train L=8, evaluate L=12, matched-size variants, three seeds): RNN 0.1230 ± 0.0173, GRU 0.1750 ± 0.0362, LSTM 0.2432 ± 0.0045, learned-absolute Transformer 0.1644 ± 0.0358; exact sequence accuracy was 0 for all. Models fit the train-length task (Transformer train-batch loss ~1.9e-5) but did not extrapolate. This is a clear length-generalization failure, not a solved capability.
- Follow-up positional hypothesis: fixed sinusoidal positions raised Transformer token accuracy from 0.1644 to 0.1933 at L=12, still near the 0.125 random reference; clipped relative-position bias scored 0.1292. The sinusoidal improvement is small and not operationally useful; relative-bias hypothesis failed in this setup. Preserve the Transformer baseline versions. New runner samples process RSS and aggregates separate benchmark plots/tables from raw JSON.
- Repeated the parameter-matched L=8 baseline run with per-seed checkpoints and sampled RSS. Accuracy metrics were identical across the fixed seeds; wall-clock measurements varied as expected under shared CPU load. Checkpoints are under `checkpoints/M00-DELAYED-COPY-MATCHED-PARAMS-V3/`; baseline leaderboard and SVGs were rebuilt from raw records.
- M02 XOR baseline: MLP (162 parameters) 0.9941 ± 0.0020 accuracy; linear reference (6 parameters) 0.4818 ± 0.0669 over three seeds. Expected capacity gap observed. First execution wrote raw metrics but its report failed on the Windows cp1252 encoding of a subscript; failure is documented, then UTF-8 output was fixed and the experiment rerun. No raw result was removed.
- User supplied unverified RSN v0.1 results and proposed event-driven relational neurons. Reimplemented the summarized RSN v0.1 design and implemented EDRN v0.2 (novel relation stored; repeats suppressed; relationship revision requires immediate duplicate confirmation; queries clear unconfirmed candidates). Literature scan and exact design are documented in `docs/literature_notes.md` and architecture code.
- Full CPU run (3,000 episodes, 36 updates, 12 epochs) was stopped before first checkpoint after >9 accumulated process CPU minutes; no results collected. See `experiments/milestone_03/M03-EDRN-RESOURCE-STOP.md`.
- Reduced pilot (512 episodes, 12 updates, 8 epochs, 3 seeds) completed, but used immediate query-after-update records. Review found recency leakage. Its raw metrics are retained, and correction is in `experiments/milestone_03/M03-EDRN-CPU-V02_BENCHMARK-CORRECTION.md`; do not use it to claim EDRN superiority.
- Corrected delayed-query V03 run with fresh seeds completed as the stop request arrived; no process remains active. EDRN accuracy 1.000 ± 0.000; last-write 0.934 ± 0.002; RNN 0.091 ± 0.006; GRU 0.100 ± 0.001; RSN v0.1 reimplementation 0.084 ± 0.002. EDRN writes on 77.0% of observations but its approximate state (4,705 B) was larger than last-write (4,480 B), and online time (0.0449 s) slower than last-write (0.0345 s). High performance is specific to duplicated true revisions and isolated single-observation noise. The exact raw record/report are listed in CURRENT_STATUS.md.
- Next experiment for later: test a single-observation true revision (remove the confirmation cue), sweep noise frequency, and measure relation retention after conflicting and reverted updates. Do not use the pilot V02 results as evidence.
- M03 V04 completed the planned single-event revision/noise stress test (five seeds; 256 episodes per seed per noise setting; noise 0.05/0.15/0.25/0.35; fixed true revision rate 0.35; delayed queries). EDRN v0.2 overall accuracy was 0.7540/0.7524/0.7564/0.7575; revision-query accuracy only 0.0116–0.0141. Last-write scored 0.9721/0.9176/0.8628/0.8059, accepting true revisions but failing all immediate noise queries. Last-write beat EDRN overall in every condition. EDRN committed 36/72 writes but had a larger state estimate and slower processing. The repeated-confirmation hypothesis failed when true changes were single events. There is no neural-baseline comparison in this focused test. Raw data/report are under the V04 experiment ID. Next: test a bounded-evidence/confidence update with multiple independent observations over a configurable horizon, measuring latency and evidence cost against v0.2 and last-write.
- M03 V05 implemented EDRN v0.3, separating stable relation memory from provisional candidate evidence. On a repeated-evidence stream (three seeds), v0.3 threshold 2/window 12 reached 0.4321±0.0068 vs v0.2 0.3759±0.0063 and last-write 0.6710±0.0046. It used an estimated 9,907 B vs 5,648 B and 4,480 B. Same-task RNN/GRU/LSTM scored 0.0828/0.0841/0.0853 (near chance), flagging a learned-baseline training-capacity issue rather than an EDRN victory.
- M03 V06 tuned v0.3 using five validation seeds only. Threshold 2/window 24 led at 0.4728±0.0021; threshold 3 or 4 degraded sharply. The selection requires fresh-seed confirmation.
- M03 V07 confirmed threshold 2/window 24 on five fresh seeds: v0.3 0.4729±0.0065, v0.2 0.3778±0.0040, last-write 0.6651±0.0051. RNN/GRU/LSTM remained near 1/12 chance despite identical training data/splits/budget. v0.3 wrote 42.5/144 observations and estimated 9,701 B; last-write wrote 144 and estimated 4,480 B. Stream processing was 0.000134 vs 0.000075 sec/episode. Conclusion: confidence state consistently improves on v0.2 in accuracy but does not beat last-write or efficiency; do not declare superiority. Fresh report/raw/SVG are recorded in CURRENT_STATUS.md. Next investigate evidence-state compression or better recurrent training on this task, with a held-out evaluation.
- M03 V08 added packed-array EDRN v0.4 and replayed exactly the five V07 held-out streams. It matched v0.3's 0.4729±0.0065 accuracy and 42.46 writes/episode, reducing estimated state from 9,701 B to 562 B (~94%). Processing was 0.000091 s/episode vs v0.3 0.000084 and last-write 0.000050. Last-write remained more accurate (0.6651±0.0051) at 4,480 B. This improves one axis while preserving accuracy; no overall win, and fixed slot/value constraints remain. See V08 artifacts. Next investigate sparse allocation for larger key spaces and vectorized event processing.
- M03 V09 implemented categorical Bayesian belief updates using the exact known generator probabilities. On paired held-out 35% noise/35% revision streams, accuracy 0.66517±0.00230 vs last-write 0.66515±0.00507 (tie), with 14,416 B estimated state and 0.001147 s/episode vs 4,480 B and 0.000055 s/episode. No advantage on the balanced condition.
- M03 V10 noise sweep (five fresh seeds; 256 episodes each; revision fixed 0.35; exact rates supplied to Bayesian model): Bayes vs last-write accuracy was 0.9516 vs 0.9516 at 5% noise, 0.8595 vs 0.8595 at 15%, 0.6671 vs 0.6643 at 35%, and 0.5601±0.0071 vs 0.5262±0.0040 at 50%. This is a +3.40 pp accuracy result at high noise, paid for with ~14.4 KB state and ~1 ms/episode vs ~4.5 KB and ~0.05 ms for last-write. Conditional known-prior win only; no neural baselines rerun in this sweep. Next compress belief state and later test online rate estimation.
- Measurement correction: BRN V05 double-counted NumPy array bytes (`sys.getsizeof` plus `nbytes`). Historical raw files retained; corrected reruns V09 at `...235358` and V10 at `...235412` show 10,960 B, not 14,416 B. Packed float32 V06 state is 1,949 B with identical predictions. Full correction note under M03.
- M03 V11 reran the noise sweep with packed float32 BRN. Accuracy matched float64 exactly; at 50% noise, 0.5601±0.0071 vs last-write 0.5262±0.0040. State 1,949 B vs 4,480 B, but processing 0.001004 s/episode vs 0.000052 s. Higher accuracy and lower state at that condition, slower execution.
- M03 V12 tested online noise-rate estimation with a 0.05→0.50 shift after 108 updates. Adaptive estimate ended at 0.359 and accuracy was 0.5984 vs last-write 0.6012. RNN/GRU/LSTM with 20 epochs remained near chance (0.0776/0.0811/0.0812). Sparse repeated evidence and current supervised baseline setup remain weaknesses.
- M03 V13 tuned forgetting on five validation seeds with 720 updates; forgetting 0.02 selected, final estimated noise 0.486, validation accuracy 0.5071 vs last-write 0.5004. Vectorizing candidate updates reduced adaptive time from 0.156 to 0.0264 s/episode.
- M03 V14 fresh confirmation (five seeds, 128 episodes each, 720 updates): adaptive estimate 0.4812±0.0037; accuracy 0.5066±0.0038 vs last-write 0.5017±0.0049; paired difference +0.0049±0.0037, not decisive. State/time 11,037 B/0.02795 s vs last-write 4,480 B/0.000280 s. Adaptation works, but current accuracy gain is uncertain and compute is ~100x higher. Keep as experimental; next seek O(1) online rate estimator and avoid broad superiority claims.
- M03 V15 replaced the six-filter ensemble with a single categorical belief and score-gradient noise-rate update. Validation selected step 0.002; accuracy 0.5075 vs last-write 0.5078 on the same validation episodes, final noise estimate 0.479, state 1,973 B vs 4,480 B, time 0.0125 vs 0.00022 s/episode.
- M03 V16 fresh confirmation (five seeds, 128 episodes each, 720 updates): score-gradient accuracy 0.5056±0.0053, last-write 0.5042±0.0082; paired difference +0.00139±0.00351 (uncertain). Score-gradient estimated final noise 0.4820±0.0017, state 1,973 B, time 0.01191 s. Six-filter ensemble scored 0.5069±0.0056 but cost 11,037 B and 0.02872 s. Single-state gradient cuts ensemble state ~82% and time ~59%, but remains ~28x slower than last-write. Packed EDRN scored 0.1813 with 562 B/0.000587 s. Next optimize the O(V) belief update or test a compact sufficient-statistic approximation; still no reliable accuracy win over last-write.
# 2026-12-03 — M03-BRN-CONSTANT-TIME-MEMORY-V17

- **Question:** Can a constant-time event-driven candidate memory adapt to a midstream noise shift while using less state than Bayesian relational memory?
- **Hypothesis:** A packed stable/candidate rule plus global persistence-vs-reversion evidence can preserve most of Bayesian accuracy at last-write-like speed.
- **Change:** Added AEM v0.9 with per-slot stable/candidate values, support, last-evidence time, and global decayed revision/noise evidence. Full implementation: `architectures/experimental/event_driven_relational_v02.py`; architecture description: `architectures/experimental/adaptive_event_memory_v09.md`.
- **Protocol:** Five fixed seeds, 128 episodes per seed, 720 updates per episode, 36 relation slots, 12 values, revision probability 0.35, noise shifts 0.05→0.50 halfway. Same episodes replayed for each method. PyTorch CPU environment documented in `CURRENT_STATUS.md`; this experiment uses Python/NumPy implementations.
- **Results (mean ± sample SD across five seeds):** AEM 0.50313 ± 0.00863 accuracy, 551 B estimated state, 0.000498 s/episode. Last-write 0.50421 ± 0.00818, 4,480 B, 0.000321 s. Score-gradient Bayesian 0.50560 ± 0.00531, 1,973 B, 0.01455 s. Six-rate ensemble 0.50686 ± 0.00563, 11,037 B, 0.03638 s. Known-mean Bayesian 0.50421 ± 0.00818, 1,949 B, 0.00897 s. Packed EDRN 0.18125 ± 0.00308, 562 B, 0.000625 s.
- **Paired result:** AEM minus last-write accuracy -0.00109 ± 0.00149 across seeds. The gap is small and consistently negative in this sample; AEM does not beat last-write.
- **Interpretation:** The compact representation reduced the estimated state but did not improve accuracy or runtime. Its final noise estimate was 0.333 ± 0.004 rather than tracking the 0.50 late phase. The rule's two-observation confirmation is poorly matched to single-observation revisions in this benchmark. The result falsifies the broad claim that this simple candidate rule preserves Bayesian accuracy on the shifting-noise stream.
- **Limitations:** Synthetic fixed-slot stream; five seeds; state figures estimate model data structures, not process RSS; timing is Python CPU wall time; no recurrent model was run on this exact stream. The benchmark contains single-observation revisions, which this rule handles weakly.
- **Decision:** Keep v0.9 as a negative-result baseline; do not tune it on confirmation data. The next candidate is a sparse top-two posterior with uniform residual mass, tested against exact categorical Bayesian memory and last-write on both the existing shift stream and a separately defined corroborated-change stream.
- **Artifacts:** Report `experiments/milestone_03/M03-BRN-CONSTANT-TIME-MEMORY-V17_20261203_114000.md`; raw `results/raw/M03-BRN-CONSTANT-TIME-MEMORY-V17_20261203_114000.json`; graph `results/plots/M03-BRN-CONSTANT-TIME-MEMORY-V17_20261203_114000.svg`.

# 2026-12-03 — M03-BRN-SPARSE-POSTERIOR-V18

- **Question:** Can a sparse categorical posterior replace the full per-relation probability vector while retaining its predictions at lower cost?
- **Hypothesis:** A top-two posterior plus uniform residual mass will preserve the Bayesian decision while reducing state and update work.
- **Change:** Added BRN v0.10 (`SparseBayesianRelationalNeuronV10`) using two explicit values and probabilities with a residual bucket. Update/query cost is O(K), K=2, per fixed slot. It uses the mean noise rate 0.275 as a fixed prior.
- **Protocol:** Seven-way paired comparison on five seeds × 128 episodes, 720 events, 36 slots, 12 values, revision 0.35, noise shift 0.05→0.50. The same seed streams as V16 were reused for paired evaluation, so these are not fresh-seed replication. Recurrent networks were not run on this protocol.
- **Results (mean ± sample SD across five seeds):** Sparse BRN 0.504210 ± 0.008177 accuracy, 858 B estimated state, 0.002634 s/episode. Full known-mean BRN 0.504210 ± 0.008177, 1,949 B, 0.007244 s. Last-write 0.504210 ± 0.008177, 4,480 B, 0.000299 s. Score-gradient BRN 0.505599 ± 0.005306, 1,973 B, 0.013269 s. Ensemble BRN 0.506858 ± 0.005631, 11,037 B, 0.031890 s. AEM v0.9 0.503125 ± 0.008632, 551 B, 0.000494 s. Packed EDRN 0.181250 ± 0.003078, 562 B, 0.000652 s.
- **Interpretation:** Sparse BRN reduced model-state estimate by 56% and processing time by 64% versus full known-mean BRN with no accuracy change at reported precision. It remained roughly 8.8× slower than last-write and did not beat it on accuracy. It demonstrates a useful compression/compute tradeoff inside the Bayesian family, not a superior overall neuron.
- **Limitations:** The uniform residual can erase distinctions among untracked values; only 12 values and 36 slots were used; this candidate is given the average noise prior and cannot adapt to the changing rate; timings are Python CPU wall time; estimated state is not process RSS.
- **Decision:** Keep sparse BRN as a promising efficiency candidate. Before adding complexity, test larger vocabularies and more relation slots using fresh seeds, with the exact Bayesian implementation and last-write as controls.
- **Artifacts:** Report `experiments/milestone_03/M03-BRN-SPARSE-POSTERIOR-V18_20261203_114517.md`; raw `results/raw/M03-BRN-SPARSE-POSTERIOR-V18_20261203_114517.json`; plot `results/plots/M03-BRN-SPARSE-POSTERIOR-V18_20261203_114517.svg`.

# 2026-12-03 — M03-BRN-SPARSE-SCALE-V19

- **Question:** Do the V18 sparse-posterior efficiency gains hold at a larger slot and value count?
- **Hypothesis:** The K=2 state should scale with relation slots rather than vocabulary size, reducing Bayesian state and update cost at 32 values.
- **Protocol:** Five fresh seeds [13107, 13203, 13301, 13401, 13511], 64 episodes per seed, 144 relation slots, 32 values, 720 updates, revision 0.35 and noise shift 0.05→0.50. Eight methods were compared.
- **Results (mean ± sample SD):** Sparse-known 0.536437 ± 0.003679 accuracy, 2,370 B, 0.003994 s/episode; full known-mean Bayesian 0.536437 ± 0.003679, 18,761 B, 0.010402 s; last-write 0.536437 ± 0.003679, 17,936 B, 0.000573 s; score-gradient BRN 0.559635 ± 0.002659, 18,785 B, 0.018169 s; ensemble 0.553776 ± 0.004391, 111,369 B, 0.040239 s.
- **Interpretation:** Sparse state remained 87% smaller than full categorical BRN and processing was 62% faster, but the fixed average noise prior did not improve accuracy over overwrite memory on this shifted stream. Score-gradient adaptation supplied the accuracy gain.
- **Decision:** Add a scalar online rate estimator to sparse BRN and confirm on a separate fresh seed set (V20).
- **Artifacts:** Report `experiments/milestone_03/M03-BRN-SPARSE-SCALE-V19_20261203_114904.md`; raw `results/raw/M03-BRN-SPARSE-SCALE-V19_20261203_114904.json`; plot `results/plots/M03-BRN-SPARSE-SCALE-V19_20261203_114904.svg`.

# 2026-12-03 — M03-BRN-SPARSE-ADAPTIVE-V20

- **Question:** Can online noise adaptation recover the accuracy gain of full score-gradient BRN while preserving sparse posterior efficiency?
- **Hypothesis:** A shared score-gradient noise estimator can adapt the top-two posterior with no full per-value state.
- **Change:** Added BRN v0.11 (`AdaptiveSparseBayesianRelationalNeuronV11`), combining a K=2 sparse posterior and scalar score-gradient noise adaptation.
- **Protocol:** Five fresh seeds [14107, 14203, 14301, 14401, 14511], 64 episodes each, 144 relation slots, 32 values, 720 updates, noise shift 0.05→0.50, revision rate 0.35. V20 was preceded by V19 scale-up on another fresh seed set. Compared eight methods including full Bayesian online/fixed-rate, sparse fixed/online, AEM v0.9, packed EDRN and last-write.
- **Results (mean ± sample SD across five seeds):** Sparse-online 0.558268 ± 0.005949 accuracy, 2,370 B estimated state, 0.004277 s/episode; full score-gradient BRN 0.558464 ± 0.006027, 18,785 B, 0.015114 s; last-write 0.533984 ± 0.004646, 17,936 B, 0.000383 s; six-rate ensemble 0.551975 ± 0.007585, 111,369 B, 0.032954 s.
- **Paired results:** Sparse-online minus full score-gradient accuracy -0.000195 ± 0.001661; sparse-online minus last-write +0.024284 ± 0.002747; sparse-online minus ensemble +0.006293 ± 0.005660.
- **Interpretation:** Sparse-online nearly matches the full score-gradient model on this sample, while reducing estimated state by about 87% and processing time by about 72%. It exceeds last-write accuracy by 2.43 percentage points and uses far less estimated state, but is about 11× slower. This is a strong Pareto tradeoff on a synthetic relational memory benchmark, not a universal superiority claim.
- **Hypotheses:** Supported: sparse representation retains the online noise estimator's observed accuracy on this scale. Not supported: matching last-write runtime; the Python sparse update remains much slower than direct dictionary overwrite.
- **Limitations:** Five seeds; synthetic fixed-slot task; state estimate excludes common runtime overhead and is not RSS; Python CPU timings; no RNN/GRU/LSTM comparison on this exact event-stream task; no evidence yet for language modeling.
- **Decision:** Promote v0.11 as the current Pareto candidate for relational memory. Independently reproduce on a separately generated stream and fresh seeds, then test much larger value counts and noisy keys.
- **Artifacts:** Report `experiments/milestone_03/M03-BRN-SPARSE-ADAPTIVE-V20_20261203_115056.md`; raw `results/raw/M03-BRN-SPARSE-ADAPTIVE-V20_20261203_115056.json`; plot `results/plots/M03-BRN-SPARSE-ADAPTIVE-V20_20261203_115056.svg`.

# 2026-12-03 — M03-BRN-SPARSE-SHIFT-GENERALIZATION-V21

- **Question:** Does the v0.11 tradeoff persist with another fresh seed set and a changed relation/noise schedule?
- **Hypothesis:** The sparse posterior's state and compute reduction should persist; online noise adaptation should retain most accuracy gain over overwrite memory.
- **Change:** No architecture change. Changed revision rate from 0.35 to 0.25, noise schedule from 0.05→0.50 to 0.20→0.45, and used five new seeds [15107, 15203, 15301, 15401, 15511]. Kept 32 values, 144 slots, 64 episodes per seed, and 720 updates.
- **Results (mean ± sample SD across seeds):** Sparse-online 0.628733 ± 0.005671 accuracy, 2,370 B estimated state, 0.003707 s/episode. Full score-gradient 0.633681 ± 0.005600, 18,785 B, 0.012975 s. Last-write 0.572374 ± 0.006150, 17,936 B, 0.000381 s. Six-rate ensemble 0.630013 ± 0.004300, 111,369 B, 0.031844 s. Sparse fixed-rate scored 0.628060 ± 0.004704; adaptive candidate memory scored 0.563845 ± 0.005615; packed EDRN scored 0.356641 ± 0.005797.
- **Paired results:** Sparse-online minus full score-gradient -0.004948 ± 0.001403; sparse-online minus last-write +0.056359 ± 0.005200; sparse-online minus ensemble -0.001280 ± 0.001759.
- **Interpretation:** The accuracy/state advantage over last-write generalized to this changed schedule. Sparse-online stayed about 87% smaller and 71% faster than full score-gradient, while improving accuracy over last-write by 5.64 percentage points. It was consistently 0.49 percentage points below full score-gradient on five seeds. The accuracy parity from V20 is therefore not universal, but the compact tradeoff is repeatable across two schedules.
- **Decision:** Keep v0.11 as the leading Pareto candidate for relational memory. The next experiment should use a separately generated task with more than 32 values and noisy relation keys. No language-model claim is warranted.
- **Artifacts:** Report `experiments/milestone_03/M03-BRN-SPARSE-SHIFT-GENERALIZATION-V21_20261203_115533.md`; raw `results/raw/M03-BRN-SPARSE-SHIFT-GENERALIZATION-V21_20261203_115533.json`; plot `results/plots/M03-BRN-SPARSE-SHIFT-GENERALIZATION-V21_20261203_115533.svg`.

## Finding note — RF-M03-01

Added `docs/research_finding_sparse_brn_v0_11.md` as a reusable summary of the sparse BRN finding. It specifies the stored state, score and posterior equations, residual-bucket approximation, update recipe, V20/V21 paired measurements, reproduction commands, prior-work context, and the next evaluation. The current conclusion is a repeatable accuracy/state tradeoff against last-write and a strong compute/state advantage over full score-gradient BRN; exact accuracy parity with the full model does not hold on every schedule.

# 2026-12-03 — M03-BRN-NOISY-KEY-STRESS-V22

- **Question:** Does sparse-online BRN retain its accuracy/state tradeoff when relation identifiers are occasionally corrupted?
- **Hypothesis:** Bayesian value beliefs will suppress some misaddressed contradictory observations better than direct overwrite, while the top-two state stays smaller than a full categorical model.
- **Protocol:** Five fresh seeds [16103, 16211, 16301, 16427, 16501], 64 episodes each, 64 values, 144 slots, 720 updates, revision 0.25, noise shift 0.15→0.40. Each context, subject and relation key field on update observations was independently corrupted with p=0.05; initial bindings and final query keys stayed clean. The realized field error rate was 5.001%; 14.28% of updates had at least one corrupted field. Eight memory methods received identical streams.
- **Results (mean ± sample SD):** Sparse-online 0.584158 ± 0.001887 accuracy, 2,370 B, 0.003765 s/episode. Full score-gradient 0.591276 ± 0.002551, 37,217 B, 0.013948 s. Six-rate ensemble 0.594119 ± 0.003095, 221,961 B, 0.030547 s. Fixed-mean Bayesian 0.582357 ± 0.003093, 37,193 B, 0.007752 s. Last-write 0.513715 ± 0.005267, 17,936 B, 0.000356 s. Candidate AEM 0.498025 ± 0.006903; packed EDRN 0.341970 ± 0.002595.
- **Paired results:** Sparse-online minus last-write +0.070443 ± 0.004857; sparse-online minus full score-gradient -0.007118 ± 0.001250; sparse-online minus ensemble -0.009961 ± 0.003165.
- **Interpretation:** Sparse BRN gained 7.04 points over last-write on these noisy update keys and used 93.6% less estimated state than full score-gradient BRN, processing about 73% faster than it. It remained about 10.6× slower than last-write and slightly less accurate than the full Bayesian models.
- **Limitations:** The key universe is known and finite; initial bindings and final query keys are clean; no neural baseline was included; memory bytes are estimates, not RSS.
- **Decision:** Retain the result as evidence of update-key noise tolerance under this specific protocol. Next train RNN/GRU/LSTM on identical event encodings and test episodes, then test noisy initial bindings and noisy queries. Existing literature on noisy associative retrieval is relevant, so no novelty claim is made.
- **Artifacts:** Report `experiments/milestone_03/M03-BRN-NOISY-KEY-STRESS-V22_20261203_121301.md`; raw `results/raw/M03-BRN-NOISY-KEY-STRESS-V22_20261203_121301.json`; plot `results/plots/M03-BRN-NOISY-KEY-STRESS-V22_20261203_121301.svg`.



## 2026-12-03 — M03-NOISY-KEY-NEURAL-BASELINES-V23/V24

- **Question:** Can trainable RNN, GRU and LSTM baselines learn the V22 delayed relational recall stream?
- **Protocol correction:** V23 initially used held-out seeds with a +500,000 offset and therefore did not reproduce V22's exact test episodes. The run is retained as an exploratory same-distribution result; it is not presented as a V22 reproduction. V24 reserves that offset for neural training and evaluates on V22's exact episode seeds and corruption RNG. Its sparse BRN control reproduces V22 accuracy to reported precision.
- **V24 training:** Five paired seeds; 128 independent training episodes per seed; 12 epochs; AdamW at 0.003; batch 16; hidden sizes RNN 128, GRU 96, LSTM 80. Test episodes contain 144 initial relations, 720 updates and only final delayed queries. 64 possible values gives chance accuracy 1/64 = 1.5625%.
- **Results (mean ± sample SD):** RNN 1.513% ± 0.158 (35,776 parameters; 32.59 s training/seed); GRU 1.606% ± 0.132 (58,912 parameters; 71.37 s/seed); LSTM 1.495% ± 0.127 (58,624 parameters; 40.90 s/seed). Their final training losses remain near log(64), consistent with no useful learned recall. Sparse BRN reached 58.416% ± 0.189, full score-gradient BRN 59.128% ± 0.255, and last-write 51.372% ± 0.527 on these identical held-out episodes.
- **Decision:** The learning hypothesis failed under this finite-data, terminal-supervision setup. Do not claim a win over established recurrent architectures: they did not learn the task here. Sparse BRN clearly exceeds the observed trained models and last-write on this narrow synthetic protocol, but does not exceed full score-gradient BRN; the comparison also differs in online state learning versus between-episode gradient training.
- **Next:** Investigate why recurrent training fails before making architecture claims. Keep the held-out benchmark fixed; compare terminal-only supervision with an auxiliary training curriculum that periodically probes current relations, then test whether learned recall transfers to the original unprobed evaluation stream. Include a capacity/training-budget ablation if the probe curriculum helps.
- **Artifacts:** V24 report `experiments/milestone_03/M03-NOISY-KEY-NEURAL-BASELINES-V24_20261203_123005.md`, raw `results/raw/M03-NOISY-KEY-NEURAL-BASELINES-V24_20261203_123005.json`, graph `results/plots/M03-NOISY-KEY-NEURAL-BASELINES-V24_20261203_123005.svg`; V23 retained with split correction in its report.

## 2026-12-03 — Research foundation document

Created `research.md` as the readable technical foundation for Sparse BRN v0.11. It documents the implemented representation and equations, synthetic benchmark protocol, V20–V24 measurements, the V23 split correction, commands for reproduction, known limitations, and the next steps toward a controlled Transformer-plus-memory experiment. Added a pointer from the README and current resume status.


## 2026-12-03 — M08 synthetic text-to-memory V01

- **Question:** Can a learned text parser route short fact/query statements into relational memory, including on unseen templates?
- **Hypothesis:** BRN's gain may persist on familiar wording; held-out phrasing may reveal the text interface as a bottleneck. The first part failed in this low-update-density, low-noise regime.
- **Protocol:** Three seeds; per seed, 12,000 parser utterances, 10 epochs, 35,662-parameter bidirectional GRU; 48 test episodes, 64 relations, 160 updates, 32 values, revision 0.25, noise 0.15. Four training/familiar templates and two unseen paraphrases. Compare exact parsing reference and learned parsing, each paired with identical last-write or sparse BRN v0.11 memories.
- **Results:** Familiar parser field accuracy was 1.000. Last-write reached 0.7802 +/- 0.0025 and sparse BRN 0.7398 +/- 0.0075; paired BRN-minus-last-write -0.04036 +/- 0.00524. BRN state estimate was 1,250 B vs 7,666 B but per-episode processing 0.00153 s vs 0.00041 s. Held-out-template neural parsing reached 0.9153 +/- 0.0206 field accuracy; last-write accuracy 0.4590 +/- 0.0866, BRN 0.4117 +/- 0.0790; paired difference -0.04731 +/- 0.00863.
- **Interpretation:** The parser can map familiar controlled text, but the BRN did not beat the simple memory control. Held-out wording causes cascading errors. This 160-update pilot has only about 2.5 observations per relation, unlike the 720-update shifting-noise work.
- **Decision:** Preserve as a negative text-bridge result. Next repeat at V20/V22 stream density/noise shift, include full BRN, and increase phrasing diversity. Then compare against a small Transformer text baseline.
- **Artifacts:** report `experiments/milestone_08/M08-SYNTHETIC-TEXT-MEMORY-V01_20261203_135156.md`; raw `results/raw/M08-SYNTHETIC-TEXT-MEMORY-V01_20261203_135156.json`; graph `results/plots/M08-SYNTHETIC-TEXT-MEMORY-V01_20261203_135156.svg`; config `experiment_configs/m08_synthetic_text_memory_v01.json`; leaderboard `results/leaderboard/language_bridge.csv`.


## 2026-12-03 — M08 synthetic text bridge V02

- **Question:** Does BRN's accuracy/state tradeoff survive when the relation stream is expressed as text and the task has enough observations plus changing noise? Does more parser phrase coverage help on held-out wording?
- **Protocol:** Three seeds; 32 episodes/seed; 144 relations, 64 values, 720 updates, revision 0.25, noise 0.15→0.40 at halfway; 16,000 training utterances/seed, 10 epochs, 41,507 parser parameters; parser trained on six fact and six query forms, then tested on two different held-out templates. Compared last-write, sparse BRN v0.11 and full score-gradient BRN v0.8. Exact parse is an upper reference.
- **Results on familiar templates:** Field accuracy 1.000. Last-write 0.61661 ± 0.00296; sparse BRN 0.65278 ± 0.00832; full BRN 0.65379 ± 0.00810. Paired sparse-minus-last-write +0.03617 ± 0.00651; full-minus-sparse +0.00101 ± 0.00098. State: 17,850 B last-write, 2,370 B sparse, 37,217 B full. Processing: 0.00172, 0.00739, 0.02069 s/episode respectively.
- **Held-out learned parser:** Field accuracy 0.95840 ± 0.01550; answer accuracy last-write 0.38788 ± 0.00479, sparse 0.41131 ± 0.00861, full 0.41175 ± 0.00888. Paired sparse-minus-last-write +0.02344 ± 0.00604; full-minus-sparse +0.00043 ± 0.00038.
- **Interpretation:** At V02 density and noise shift, BRN regained an accuracy advantage over last-write and used substantially less estimated state, but remained slower. Sparse/full accuracy is nearly tied at this sample size; no broad efficiency win is claimed. Small parser errors compound across 144 delayed queries. V02 held-out templates differ from V01, so cross-version parser-accuracy comparison is not causal.
- **Decision:** Continue with a Transformer transcript-only vs Transformer-plus-extraction/BRN comparison on identical text streams. Keep last-write/full BRN controls and separate extraction from retrieval.
- **Artifacts:** report `experiments/milestone_08/M08-SYNTHETIC-TEXT-MEMORY-V02_20261203_140558.md`; raw `results/raw/M08-SYNTHETIC-TEXT-MEMORY-V02_20261203_140558.json`; graph `results/plots/M08-SYNTHETIC-TEXT-MEMORY-V02_20261203_140558.svg`; config `experiment_configs/m08_synthetic_text_memory_v02.json`; cumulative board `results/leaderboard/language_bridge.csv`.


## 2026-12-03 — M08 Transformer text/memory V01

- **Question:** Can a small Transformer read generated text directly for delayed relational QA, and how does that compare with a Transformer extractor feeding BRN memory?
- **Protocol:** 3 seeds; 144 relation slots, 64 values, 720 updates, revision 0.25 and noise 0.15→0.40. The direct QA Transformer sees only the latest 96 fact statements and is trained on 12 episodes × 24 questions for six epochs; the Transformer sentence parser gets 12k labeled utterances and feeds all events to last-write, sparse BRN, or full score-gradient BRN. Eight test episodes and 24 paired queries/episode/wording. A full-144-query run was stopped before results because repeated CPU attention was too expensive; the reported reduced-sample run is complete.
- **Familiar results:** Corrected fact-field parse accuracy 0.99996 and query-key accuracy 1.000. Last-write 0.60590 ± 0.02460; sparse BRN 0.66493 ± 0.02101; full BRN 0.66840 ± 0.02407. Paired sparse-minus-last-write +0.05903 ± 0.04178; full-minus-sparse +0.00347 ± 0.00301. State estimates 17,836 / 2,370 / 37,217 B and processing times 0.0008 / 0.0073 / 0.0232 s per episode (last-write / sparse / full).
- **Held-out results:** Corrected relevant parse accuracy 0.89877 ± 0.05800 (fact fields 0.90068 ± 0.05828; query keys 0.82234 ± 0.05743). Last-write 0.24653 ± 0.10417; sparse 0.24826 ± 0.11215; full 0.25347 ± 0.11215. Paired sparse-minus-last-write +0.00174 ± 0.01311, no material evidence of a gain.
- **Direct QA Transformer:** About 140k parameters, 218–248 train seconds/seed, final loss 4.05–4.08; accuracy 0.02083 ± 0.03608 vs chance 0.015625. Window-oracle latest-value accuracy 0.27778. It did not learn useful recall under this budget. Comparison is unequal-context: direct QA gets 96 updates; memory systems process all 720. Not a capable Transformer baseline and not evidence of general BRN superiority. Repeated context attention was CPU-expensive.
- **Decision:** Cache/reuse context encoding across episode queries, increase QA training data and test seeds before interpreting direct model results. Keep held-out parsing as a separate problem.
- **Artifacts:** report `experiments/milestone_08/M08-TRANSFORMER-TEXT-MEMORY-V01_20261203_145120.md`; raw `results/raw/M08-TRANSFORMER-TEXT-MEMORY-V01_20261203_145120.json`; graph `results/plots/M08-TRANSFORMER-TEXT-MEMORY-V01_20261203_145120.svg`; config `experiment_configs/m08_transformer_memory_v01.json`; leaderboard `results/leaderboard/language_bridge_transformer.csv`.


### M08 Transformer V01 parser metric clarification

Post-run parser diagnostics now score fact context/subject/relation/value and query context/subject/relation, excluding query value because it is undefined. This re-evaluation did not change any answer or memory results. Familiar fact parsing 0.99996 +/- 0.00004, query-key parsing 1.000. Held-out fact parsing 0.90068 +/- 0.05828, query-key parsing 0.82234 +/- 0.05743, combined 0.89877 +/- 0.05800. Raw JSON records this definition and per-episode scores.


## 2026-12-03 — M08 full-context reader follow-ups V02–V04

- **Question:** Can a fair full-history Transformer reader learn delayed relational recall, and does structured event input help compared with pooled sentence embeddings?
- **Changes:** V02 cached/reused all 720 sentence-event representations rather than limiting direct QA to a 96-update window. V03 raised reader training to 128 episodes × 96 queries per episode (12,288 supervised questions/seed). V04 retained that budget but represented each parser-predicted event as context/subject/relation/value IDs plus event order; the query attends across the full 720-event history. V04 parser predictions were shared with memory controls; evaluator labels were not supplied.
- **V02/V03 outcome:** The direct reader remained near 1/64 chance. V03 accuracy was 1.736% ± 1.040% familiar and 1.505% ± 0.804% held-out. Training loss decreased only modestly and validation stayed near chance; more examples alone did not resolve learning.
- **V04 outcome:** Across three seeds, the structured reader reached 1.852% ± 0.723% familiar and 1.736% ± 0.919% held-out, against 1.5625% chance. Familiar parser fields were 99.944% accurate, so parser errors do not explain the reader's familiar-template failure. Held-out query-key field accuracy was 77.35% and relevant parser accuracy 89.16%. Training loss fell 4.278→3.430 on the first seed, but best validation stayed around 2.0–2.1%.
- **Matched memory controls (V04):** Familiar accuracy: last-write 64.81% ± 2.44%, sparse BRN 65.39% ± 0.87%, full score-gradient BRN 65.97% ± 0.92%. Held-out accuracy: 22.34% ± 10.59%, 20.37% ± 12.33%, 20.25% ± 12.71%, respectively. Sparse BRN's 2,370 B estimated state was smaller than last-write's 17,864 B, but its update took 0.00633 vs 0.00116 s/episode. Full BRN used 37,217 B and 0.01734 s/episode. This compares a learned reader with fixed online memory rules; it is not evidence BRN beats a capable trained Transformer.
- **Hypothesis result:** Structured predicted fields did not make the learned attention reader useful. The current encoding and episode-level supervision are insufficient under the tested training budget. Reader: 97,088 parameters, about 11.5–12.3 seconds/seed; parser: 34,499 parameters, about 7.3–10.2 seconds/seed; feature caching: about 5.0–5.2 seconds/seed.
- **Decision / next:** Keep V04 as a negative result. Diagnose optimization/supervision before another direct-reader representation change. Compare terminal-only training with interleaved auxiliary probes while keeping the final delayed-query evaluation streams untouched and label-free; validate the Transformer on a conventional synthetic grammar/QA task. Do not interpret recurrent underlearning as an architectural verdict.
- **Artifacts:** V02 stem `M08-TRANSFORMER-TEXT-MEMORY-V02_20261203_152716`; V03 stem `M08-TRANSFORMER-TEXT-MEMORY-V03_20261203_153008`; V04 report `experiments/milestone_08/M08-TRANSFORMER-STRUCTURED-MEMORY-V04_20261203_153415.md`, raw `results/raw/M08-TRANSFORMER-STRUCTURED-MEMORY-V04_20261203_153415.json`, plot `results/plots/M08-TRANSFORMER-STRUCTURED-MEMORY-V04_20261203_153415.svg`; architecture note `architectures/experimental/structured_event_transformer_v01.md`.


## 2026-12-03 — M08 recurrent probe curriculum V01/V02

- **Question:** Does intermediate query supervision teach the 96-hidden GRU to retain relational facts better than final-only supervision?
- **V01 protocol correction:** The initial pilot accidentally used 24 question labels per terminal-only training episode and 96 labels in the four-snapshot probe condition. Both raw results and its report are preserved, now marked as an unequal-budget pilot. It cannot answer the supervision-timing question.
- **Corrected V02:** Three seeds [26101, 26117, 26129], 96 training episodes/seed, 8 epochs, 720 events/episode, exactly 96 labels/episode in both conditions. Terminal-only asks all 96 after the final event. Probe training asks 24 at each of 180/360/540/720 events. Validation and held-out testing are final-only; test episodes have no probes. The 71,904-parameter GRU trains about 75.14 ± 5.79 seconds/seed terminal-only and 73.76 ± 7.26 seconds/seed with probes.
- **Outcome:** Both schedules scored 1.736% exact accuracy (terminal SD 0.601 points; probe SD 0.347 points) versus 1.5625% chance. Paired probe-minus-terminal difference was 0.0000 ± 0.0092. The curriculum hypothesis has no supporting signal in this run. Last-write scored 61.00% ± 4.11%; sparse BRN 63.77% ± 3.65%; full score-gradient BRN 63.89% ± 2.62%. Their online memory learning procedures differ from the GRU training budget, so these are reference controls, not compute-normalized architecture wins.
- **Decision:** Do not infer general RNN weakness or GRU/BRN superiority from this synthetic benchmark. The simplest explanation to test next is the representational bottleneck: a 96-dimensional hidden vector is compressing 144 independent relations after 720 events. Compare explicit addressable state against the learned hidden state under parameter, state-byte, and update-cost accounting.
- **Artifacts:** Corrected report/raw/plot `M08-RECURRENT-PROBE-CURRICULUM-V02_20261203_155756`; config `experiment_configs/m08_recurrent_probe_v02.json`; runner `scripts/run_m08_recurrent_probe_v02.py`; architecture note `architectures/experimental/probe_supervised_recurrent_v01.md`. V01 exploratory artifacts use stem `M08-RECURRENT-PROBE-CURRICULUM-V01_20261203_154911`.


## 2026-12-03 — M08 learned addressable memory V01/V02

- **Goal:** Test whether learned relation-addressable recurrent state improves delayed relational recall over a GRU with the same synthetic event streams, supervised questions, optimizer, episode budget, epochs, validation rule, and test episodes. Predeclared success: at least +10 percentage points average addressable-minus-GRU accuracy and positive differences on every seed.
- **Protocol:** 144 known relation addresses, 64 values, 720 events/episode, revision probability 0.25, observation noise shift 0.15→0.40. Both trainable models use 96 training episodes/seed, 96 final-state labels/episode, eight epochs, AdamW lr 0.001. Test is 12 untouched episodes/seed × 24 delayed queries. Last-write, sparse BRN and full score-gradient BRN run on the same test streams as online references; BRN has its 0.275 mean-noise prior.
- **V01:** Original paired seeds [26101, 26117, 26129]. GRU reached 1.967% ± 0.723%; addressable recurrent slots reached 57.176% ± 3.872%. Paired gain +55.208 ± 3.867 percentage points, positive on all three seeds; predeclared criterion passed. Memory references: last-write 60.995%, sparse BRN 63.773%, full score-gradient 63.889%.
- **Fresh-seed V02 reproduction:** New seeds [27103, 27109, 27127] and independently generated streams. GRU 1.273% ± 0.530%; addressable 57.870% ± 3.825%; paired gain +56.597 ± 3.348 points, positive on all fresh seeds; criterion passed again. Last-write 60.532%, sparse BRN 65.046%, full score-gradient 64.468%.
- **Combined six-seed description:** Addressable 57.523% ± 3.463%; GRU 1.620% ± 0.683%; last-write 60.764% ± 2.846%; sparse BRN 64.410% ± 3.519%; full score-gradient BRN 64.178% ± 3.297%. Addressable's six-seed paired gap: -3.241 ± 1.885 points vs last-write, -6.887 ± 1.707 vs sparse BRN, -6.655 ± 2.018 vs full BRN.
- **Costs:** Addressable has 11,552 parameters, 18,432 B episode state, 118–120 training seconds/seed, and 0.186–0.194 inference seconds/episode. GRU has 71,904 parameters, 384 B hidden state, 77–81 training seconds/seed, and about 0.039–0.041 seconds/episode. Sparse BRN uses 2,370 B and about 0.0060–0.0061 seconds/episode. Addressable's Python write loop is slow; it does not dominate the accuracy/memory/runtime frontier.
- **Interpretation:** The targeted representation hypothesis replicated on fresh seeds: learned addressable state greatly outperformed this matched GRU baseline on the synthetic delayed-recall task. It did not beat the online memory controls in accuracy, and it uses more state and inference time than sparse BRN. Do not generalize this as a broad neuron or LLM result.
- **Execution record:** Two initial V01 invocations stopped before writing metrics: first a missing generator snapshot setting, then an adapter event-format mismatch. A lightweight preflight caught the memory-control return format before the successful V01 run. No failed invocation contributes benchmark data; the final run completed and wrote all raw records.
- **Decision / next:** Keep the representation as a promising candidate. Optimize indexed slot updates without changing predictions, then test larger key/value universes and noisy key fields. Preserve current versions, and add neural addressable-memory baselines before any broad comparison.
- **Artifacts:** V01 report/raw/plot `M08-ADDRESSABLE-MEMORY-V01_20261203_163919`; fresh-seed V02 report/raw/plot `M08-ADDRESSABLE-MEMORY-V02-FRESH-SEEDS_20261203_165036`; configs `experiment_configs/m08_addressable_memory_v01.json` and `_v02.json`; implementation `architectures/experimental/addressable_gru_memory_v01.py`; design/results note `architectures/experimental/addressable_gru_memory_v01.md`; cumulative board `results/leaderboard/language_bridge_addressable.csv`.


## 2026-12-03 — M08 addressable training-scale V03 and analysis correction

- **Question:** Does the addressable model's remaining accuracy gap to sparse BRN close if training increases from 8 to 24 epochs?
- **Protocol:** Fresh seeds [28103, 28109, 28127], 96 training episodes × 96 final questions/episode, 24 epochs for both 71,904-parameter GRU and 11,552-parameter addressable model; same optimizer, checkpoint rule, 12 validation episodes, and 12 final-only test episodes/seed ×24 queries. Sparse BRN, full score-gradient BRN, and last-write are online reference controls on identical test streams.
- **Results:** Addressable 59.03% ± 4.00%; GRU 1.27% ± 0.20%; last-write 59.26% ± 2.46%; sparse BRN 64.70% ± 2.56%; full score-gradient BRN 65.51% ± 1.78%. Addressable minus sparse BRN was -5.67 ± 2.89 points, negative on all three paired seeds. Addressable was nearly tied with last-write in mean accuracy (-0.23 ± 3.28 points paired), with mixed per-seed outcomes. The primary criterion of beating sparse BRN in mean and on each seed was not met.
- **Costs / learning curve:** Addressable trained about 350.20 s/seed at 24 epochs, vs GRU 258.71 s. Addressable inference was 0.1851 s/episode and state estimate 18,432 B; sparse BRN 0.00596 s and 2,370 B. Addressable validation accuracy averaged 65.16% ± 5.06%, above its 59.03% test result; longer training alone did not close the BRN gap on held-out episodes.
- **Analysis correction:** The first report-generation code set the primary success flag against GRU even though V03 had predeclared sparse BRN as the comparator. We corrected the raw analysis and report: primary flag is false. The initially emitted raw JSON is preserved as `_AS_REPORTED_BEFORE_CORRECTION.json`; episode measurements are unchanged. The runner now computes all paired comparisons and uses the config-selected primary baseline.
- **Decision:** Do not keep extending epochs as the next move. BRN remains the leader on this benchmark. Retain addressable memory as a learned representation that beats the matched GRU, but pursue it only where its trainability or other capabilities matter. Next, test noisy/corrupted relation keys and unknown or newly introduced relations—conditions that probe capabilities beyond this known-clean-key benchmark—while keeping BRN and last-write controls.
- **Artifacts:** report/raw/plot `M08-ADDRESSABLE-MEMORY-V03-TRAINING-SCALE_20261203_173142`; preserved pre-correction raw `results/raw/M08-ADDRESSABLE-MEMORY-V03-TRAINING-SCALE_20261203_173142_AS_REPORTED_BEFORE_CORRECTION.json`; config `experiment_configs/m08_addressable_memory_v03_training_scale.json`; cumulative board `results/leaderboard/language_bridge_addressable.csv`.


## 2026-12-03 — BRN + causal decoder bridge V01/V02

V01 represented each fact with five tokens (487 positions); the CPU run continued several minutes without completing a seed or saving a checkpoint. Stopped for resource cost. No accuracy result is reported from this attempt.

V02 compressed each fact into one compositional embedding (102 positions) and compared a shared 19,264-parameter causal decoder with direct input, last-write value hints, or sparse-BRN value hints. Across three paired seeds, accuracy was 4.05% ± 1.78 pp, 15.97% ± 13.77 pp, and 15.39% ± 14.57 pp. Chance for 32 values is 3.125%. BRN-minus-direct was +7.64, 0.00, +26.39 pp (mean +11.34 ± 13.58 pp); the criterion requiring a positive gain for all seeds failed. BRN-minus-last-write averaged -0.58 pp. Retrieval accuracy was 57.52% BRN and 56.94% last-write. Estimated state: 858 B BRN, 4,237 B last-write; memory processing: 0.000513 s vs 0.000067 s per episode. High variance and the weak direct decoder limit interpretation.

Decision: report as a synthetic feasibility test, not LLM evidence or BRN superiority. Next validate decoder learning on an easier contextual pattern, then test decoder-requested BRN vs last-write lookup on fresh paired seeds. Report, raw data, and graph are under `M08-BRN-LANGUAGE-BRIDGE-V02_20261203_175857`; runner `scripts/run_m08_brn_language_bridge_v02.py`; design `architectures/experimental/brn_causal_decoder_bridge_v02.md`.

## 2026-12-03 — Decoder copy-path result, independently confirmed

- **Hypothesis:** the first bridge failed because the decoder did not reliably route a retrieved categorical value to its answer logits.
- **Change:** add one learned scalar alpha to the answer logit corresponding to the retrieved value; add zero when no value is present. No changes to BRN, last-write, event encoding, Transformer body, data, labels, or loss.
- **Results:** On the original five-seed block, BRN+copy minus plain BRN was +10.49 pp mean and positive on all five. The disjoint fresh-seed confirmation was +22.36 pp mean and positive on all five. Combined ten-seed gain was +16.42 ± 12.44 pp, positive on all ten. Last-write+copy improved over plain last-write by +15.45 ± 11.51 pp, positive on all ten.
- **Baseline comparison:** direct 3.23% ± 0.90%; last-write 35.49% ± 20.31%; BRN 33.58% ± 19.86%; last-write+copy 50.94% ± 10.26%; BRN+copy 50.00% ± 10.69%. BRN+copy minus last-write+copy was -0.94 ± 5.88 pp paired. Thus the copy route is a general interface improvement; it does not show BRN beats last-write. BRN state is smaller (858 B vs ~4,260 B estimated) but processing is ~7.3× slower.
- **Decision:** keep the path as the new decoder-memory interface baseline. It is a replicated synthetic recall improvement, not an LLM result. Next add retrieval confidence and test confidence-conditioned routing.
- **Artifacts:** reader report `docs/reports/2026-12-03_Learning-to-Copy-from-Relational-Memory.md`; design note `architectures/experimental/decoder_memory_copy_path_v01.md`; aggregate `results/processed/M08-BRN-COPY-GATE-10SEED-AGGREGATE.json`; plot `results/plots/M08-BRN-COPY-GATE-10SEED-20261203.svg`.

## 2026-12-03 — Why BRN+copy does not lead last-write+copy

Audited all 2,880 held-out queries by replaying the BRN state; replay matched every saved BRN retrieval exactly. BRN's retrieved value was correct on 62.22% of queries vs last-write's 60.90%. However, conditioned on a correct retrieval, the decoder answer was correct 80.08% with BRN and 83.01% with last-write; conditioned on a wrong retrieval, answer accuracy was only 0.46% and 0.98%, respectively. The overall BRN+copy minus last-write+copy gap is just -0.94 ± 5.88 pp paired (5 seed wins each), so this is not a stable BRN loss. The decoder's conversion of a correct BRN hint is the clearest measured gap.

BRN top-value posterior confidence has signal: above 0.9 (1,279 queries), retrieval accuracy was 87.33%; between 0.5 and 0.6 (1,024 queries), it was 49.12%. Ten-bin binary ECE was 0.072. Next, test query-level confidence-conditioned copy strength directly against the fixed copy path and last-write+copy. Do not move to text until the same-task BRN vs last-write question is answered.

Diagnostic code `scripts/analyze_m08_brn_copy_gate_confidence.py`; output `results/processed/M08-BRN-COPY-GATE-CONFIDENCE-DIAGNOSTIC.json`; explanation added to `docs/reports/2026-12-03_Learning-to-Copy-from-Relational-Memory.md`.



## 2026-12-04 — Confidence-aware BRN routing, fresh-seed confirmation

Tested whether BRN posterior confidence should modulate copy strength. Ten-seed discovery was positive; disjoint five-seed confirmation averaged 60.07% confidence BRN, 47.22% global-copy BRN, and 48.19% last-write+copy. Paired gains were +12.85 pp vs global BRN (4/5 positive), +11.88 pp vs last-write (5/5); both predeclared fresh criteria passed. Across 15 seeds: confidence BRN 59.63% ± 3.44 pp; global BRN 49.07% ± 11.28; last-write 50.02% ± 10.06; plain BRN 32.06% ± 20.83; direct 3.19% ± 0.90. Combined confidence gains: +10.56 ± 9.48 pp vs global BRN (13/15) and +9.61 ± 8.78 pp vs last-write (13/15).

Correction: runner used 10-seed discovery win-counts on five-seed confirmation. Recomputed with configured 4/5 fresh thresholds; corrected confirmation passes. Prior analysis preserved separately; measured scores unchanged.

Interpretation: a confirmed, task-specific advantage over last-write+global-copy, not a language-model result. Next test a second memory-task family, then learned text parsing.

Artifacts: `docs/reports/2026-12-04_Confidence-Aware-Relational-Memory-Routing.md`; graph `results/plots/M08-BRN-CONFIDENCE-COPY-15SEED-20261204.svg`; aggregate `results/processed/M08-BRN-CONFIDENCE-COPY-15SEED-AGGREGATE.json`; design `architectures/experimental/brn_confidence_copy_path_v01.md`.


### Associative retrieval failure anatomy (replay-only diagnostic)

On 2,880 test queries: unseen keys (n=623), both memories retrieved 0%; seen/no revision/clean final (n=806), BRN 93.1% vs last-write 100%; revised/clean final (n=763), BRN 68.9% vs last-write 100%; noisy final observation (n=688), BRN 35.8% vs last-write 0%. BRN's robustness to transient corruption comes with stale-state errors on clean revisions. High BRN confidence >0.9 yielded 80.3% accuracy, and 0.5–0.6 confidence 43.6%; confidence separation is weaker than on the relational stream. Next test persistent revision confirmation against one-off corruption.

Diagnostic `scripts/analyze_m08_associative_retrieval_failures.py`; output `results/processed/M08-BRN-ASSOCIATIVE-RETRIEVAL-DIAGNOSTIC.json`; category graph `results/plots/M08-BRN-ASSOCIATIVE-RETRIEVAL-DIAGNOSTIC_20261204.svg`.


## 2026-12-04 — Event confirmation rule fails broadly; favorable niche at slow revision

Compared packed stable-plus-provisional memory at thresholds 2/3 and AEM V09 against BRN V11 and last-write on a five-seed, five-profile associative benchmark (64 keys, 16 values, 512 updates, 40 episodes/seed/profile). Threshold 2: 73.28% in low-noise balanced revision vs last-write/BRN 94.80%; high-noise balanced revision 47.53% vs last-write 60.87%, BRN 63.65%. It failed the preset criterion (-13.34 pp vs last-write, negative all five). Threshold 3 worse. AEM tied last-write at low/moderate noise; high-noise balanced 59.84%, still below BRN. At high noise but slow revision, threshold 2 beat last-write +10.59 pp (70.34 vs59.76) but remained below BRN 75.56%.

The fixed support rule rejects some transient corruptions but delays true updates. It is useful only in the slow-revision/high-noise niche in these tests. Keep as a negative result; next use a revision-aware sequential evidence model with revisit timing. Full profile/category results are in the dated report, raw JSON, SVG, and cumulative leaderboard.


## 2026-12-04 — M08 per-key revision evidence V0.1 (failed criterion)

Implemented packed stable/provisional memory that accumulates log-likelihood evidence at candidate reappearance and evidence for return to stable. Compared odds thresholds 1/3/10 with last-write, sparse BRN V11, fixed event confirmation 2, and AEM V09 across five profiles, 5 seeds × 40 episodes/profile. Odds-3 matched fixed confirmation on the predeclared high-noise/slow-revision profile: 70.34% ± 0.81%, 0.00 pp paired gain, 0/5 positive seeds; it trailed BRN (75.56% ± 0.76%) by 5.22 pp. At high noise/balanced revisions it reached 47.53%, behind last-write 60.87% and BRN 63.65%. Odds 1/3 reproduced the fixed two-hit behavior; odds 10 incurred revision delays. Hypothesis that a simple per-key likelihood threshold improves the provisional memory was not supported. Next validate the likelihood model and use revisit-conditioned evidence on fresh seeds. Detailed report/raw/SVG and leaderboard rows are retained.


## 2026-12-04 — Exact event-posterior memory V0.1

Implemented full per-key categorical Bayes filtering with separate exact latent revision and observation corruption steps. Five fresh seeds, 40 episodes/profile, five profiles. Primary criterion (+2 pp vs known-rate sparse BRN at high-noise balanced) failed: 64.09% ± 0.78% vs 63.69% ± 0.80%; paired +0.40 pp, positive all five. The low-noise guard tied. Secondary high-noise/slow-revision condition reached 77.90% ± 0.83% vs BRN 74.79% ± 1.12% (+3.11 pp, 5/5 paired gains). At high-noise balanced, exact posterior used 4,297 B/3.15 ms per episode vs BRN 1,250 B/2.06 ms and last-write 8,149 B/0.26 ms. Accuracy signal is real in this paired block; efficiency tradeoff is unfavorable. Next fresh-seed confirm the slow-revision case and validate against an independent exact recurrence before compression research.


## 2026-12-04 — Exact event-posterior fresh confirmation and top-K compression

Fresh five-seed block confirmed exact filter's slow-revision/high-noise gain: 78.60% ± 2.06 vs known-rate sparse BRN 75.91% ± 1.79 (+2.70 pp; positive all five). Across two paired blocks/10 seeds: +2.90 ± 0.57 pp, 10/10 positive. Independent matrix recurrence agreed within 2e-6. Top-4 compressed posterior achieved 78.55% ± 2.04, 1,874 B vs dense exact 4,297 B, but 7.13 ms vs 5.52 ms. Top-2 was 76.88%, 1,234 B; small +0.19 pp vs BRN, inconclusive. An initial timing run included posterior-mass verification inside the measured loop; preserved but excluded from efficiency conclusions. Corrected run separates checks and timing. Finding is replicated for this synthetic profile; no language or recurrent-neural comparison. Next optimize kernels and compare equal-state/equal-time.


## 2026-12-04 — Low-allocation compressed posterior V0.3

Algebraically reduced top-K update to K retained candidates plus observed value, avoiding V-wide scans and temporary dict/set structures. On 5 fresh paired seeds, V0.3 predictions matched V0.2 exactly over 300-event replay and benchmark seed accuracies. Top-2 update time 3.66 vs 5.31 ms/episode (-31.1%), identical 76.27% accuracy/state. Top-4 4.81 vs 6.72 ms (-28.4%), identical 78.04%. Both exceeded the 25% optimization target. BRN V10: 75.55%, 1,250 B, 3.34 ms; exact: 78.13%, 4,297 B, 4.99 ms; last-write 60.47%, 8,151 B, 0.44 ms. Optimization retained but does not make memory faster than last-write; top-4 still slower than BRN. Next equal-time/equal-state comparison across profiles.


## 2026-12-04 — Top-2 matched-budget result passes

Fresh test: 10 seeds × 30 episodes/profile, two noise/revision profiles, 3 interleaved timing passes. Top-2 V0.3 vs known-rate BRN on high-noise/slow revision: 76.13% ± 0.79 vs 75.12% ± 1.01, paired +1.005 ± 0.476 pp, positive 10/10. Balanced guard +0.125 pp. State 1,234 vs 1,250 B; median update 3.185 vs 3.014 ms (1.057×). All predeclared accuracy, guard, memory, and runtime thresholds pass. Top-4 has +2.73 pp vs BRN on slow revisions, 10/10, but above budget. This is a scoped win on a synthetic associative setting; no language model or recurrent neural baseline. Next confirm with fresh seeds and altered key sampling, then remove oracle rate inputs.


## 2026-12-04 — Top-2 V0.3 Zipf-skew confirmation

Changed key sampling to Zipf α=1.1 and used 10 fresh seeds × 30 episodes/profile, two noise/revision profiles, 512 events. Same predeclared matched-budget criteria. Top-2 vs sparse BRN: +2.53 ± 1.14 pp slow revision, positive 10/10; +2.62 ± 0.75 pp balanced. State 1,234 vs 1,250 B; median update ratio 1.041× (2.820 vs 2.708 ms). Coverage ~91%; seen-key accuracy top-2 68.76/61.88% vs BRN 66.01/59.00%. Criteria passed. This corroborates the targeted memory result under uniform and skewed access, not language/LM superiority; rates remain known. Next unknown-rate calibration on independent training streams.


## 2026-12-04 — Generator/model mismatch found; corrected unknown-rate result

Audit: generator revision/corruption are mutually exclusive, whereas full posterior V0.1 and top-2 V0.3 treated transition and corruption as independent. Historical scores are preserved but V0.1 is not an exact filter for those evaluations. Unknown-rate V01 moment estimator, derived under the wrong independent model, failed rates (noise estimate up to 0.488 for true 0.40); preserve the failed raw. Corrected to joint edge-emission model. Unlabeled lag-1/lag-2 estimator fitted true rates within max error 0.020 over four access/profile conditions; explicit matrix check error <1e-10. Fresh 10-seed evaluation: estimated-rate joint top-2 never more than 0.063 pp below oracle top-2 (maximum absolute difference 0.071 pp), state 1,234 B and runtime within the 1.2× BRN limit. Criteria passed. Prior top-2 empirical comparisons stand as measurements but require replication with corrected joint model before causal interpretation. Next test calibration-data efficiency, new Zipf skew, and rate shifts.


## 2026-12-04 — Calibration-data sweep and stronger Zipf skew

Swept 1, 2, 4, 8 calibration episodes per seed on uniform, Zipf 1.1, Zipf 1.5, each with slow/balanced revision profiles; independent eval seeds/episodes reused across calibration sizes. N=1 passed 5/6, failed uniform balanced with rate error .066. N=2 passed all 6, max rate error .028, max one-sided loss vs oracle joint top2 .18 pp, state 1,234 B. N=4/8 also passed. α1.5 key coverage ~69.4–69.8%, lowering all-key accuracy; seen-key diagnostics preserved. Runtime descriptive only. Next introduce post-calibration rate shifts and compare frozen/online/oracle methods.


## 2026-12-04 — Post-calibration rate shifts, corrected run

Online top-2 rate refitting across four controlled rate changes and uniform/Zipf 1.5 access: final all-key accuracy 79.20% across conditions. Paired gains: +4.95 ± 0.66 pp vs frozen top-2, +5.10 ± 0.70 pp vs BRN V11, +5.85 ± 1.03 pp vs last-write, each 10/10 seeds positive; −0.80 ± 0.37 pp vs phase-oracle top-2; −1.60 ± 0.37 pp vs dense exact phase oracle. Criteria passed 7/8 near phase oracle, 7/8 meaningful gain, 8/8 final post-rate estimates within tolerance; pre-shift delta −0.64 pp. Mean update time online ~28 ms vs frozen top-2 ~6 ms, with similar ~1.23 kB state.

A first raw run is preserved but excluded because lag-pair calibration crossed independent episode boundaries. Corrected run resets lag statistics at each calibration episode. One earlier execution failed before saving due missing threshold keys; it supplied no data. Full artifacts in M08-POST-CALIBRATION-RATE-SHIFT-V01. Finding is scoped to synthetic associative memory, with a clear update-cost penalty and no RNN/GRU/LLM evaluation.


## 2026-12-04 — Repeated shifts and rate-adaptation compute tradeoff

Sweep compared five rolling windows/refresh intervals plus Beta-Binomial BOCPD. At first-shift+512, window512/64 73.27%, 512/128 73.10%, BOCPD73.00%, oracle75.20%; frozen top-2 67.46%; BRN V11 67.32%; last-write66.84%. 512/64 paired gains vs frozen/BRN/last-write were+5.81/+5.95/+6.44pp, all10/10 seeds, but required233.71ms/episode vs125.78ms for512/128. Thus512/128 is current balance. BOCPD recovered rates within0.05 in4/4, yet accuracy within2pp oracle only2/4 (predeclared failure), using4.30× top-2 state. Return phase restores original rates so frozen baseline recovers. See full report/raw/plot/config/runner and leaderboard.

Timing label audit: final repeated-shift raw uses direct elapsed episode time. Previous single-shift raw was per event despite per-episode label; original preserved, corrected derivation now used in report and leaderboard. Intermediate aggregation failures did not save result files and are documented. Next improve BOCPD feature likelihood before another comparison.


## 2026-12-04 — Exact event-likelihood bank, repeated-shift comparison

A candidate bank of27 exact exclusive-event filters used discounted Bayesian predictive evidence. Single-candidate posterior matched dense reference within2e-6. On fresh10-seed repeated-shift evaluation, decay.999 at first-shift+512 scored75.68% vs moment BOCPD73.09%, 512/12872.92%, oracle75.21%; paired gains+2.60±1.67pp and+2.76±1.18pp, positive10/10. Primary criterion failed because ≥1pp BOCPD gain occurred in2/4 conditions, although all4 were within2pp oracle and state111,577B<150kB. It ran85.38ms/episode, faster than window/BOCPD (~110–114ms) but slower than frozen top-2 (13.29ms); ~90× its state. Decay.995 recovered faster after return. Candidate grid includes tested rates; off-grid generalization untested. Next candidate pruning/state compression under≤10× top-2 budget. Full report/raw/graph/config/implementation/leaderboard are M08-EXACT-LIKELIHOOD-ADAPTATION-V01.

## 2026-12-04 — M08 collapsed shared-memory likelihood bank V01

Tested candidate event-rate hypotheses over one shared top-2 categorical memory to reduce per-hypothesis state. Compact likelihood passed direct enumeration (`2.78e-17` absolute error). Off-grid repeated-shift benchmark used six access/shift conditions, separate calibration, and 10 fresh evaluation seeds ×3 episodes/condition. At shift+512, collapsed .995 averaged 68.13%, vs 69.74% window and 71.61% full exact bank. Paired seed-level differences were −1.61±1.00 pp vs window and −3.48±1.18 pp vs full bank. State was 2,386 B (1.93× frozen top-2); runtime was 150.58 ms/episode vs 150.54 ms for window. Predeclared criteria failed (3/6 within3pp full; 1/6 gains ≥1pp window; state pass; worst-case runtime ratio 1.018×). Likely weakness: candidate models do not maintain separate latent histories. See dated report/raw/graph. Next: compare 1/2/4 change-triggered memory experts with all controls and profile update overhead.

## 2026-12-04 — M08 surprise-triggered memory experts V01

Tested a calibrated adjacent-window predictive-loss trigger that branches a copy of the selected top-2 relational memory. Primary two-expert method scored 66.35% at shift+512 versus 66.68% collapsed, 68.88% window, 71.02% full bank, 71.01% phase oracle, 66.05% BRN V11, and 64.99% last-write. Paired primary differences: −0.32±0.70 pp vs collapsed (3/10 seeds positive), −2.53±1.27 pp vs window (0/10), −4.67±0.80 pp vs full exact bank (0/10). State 4,944 B /4.24× frozen top-2; runtime267.05 ms/episode /1.85× window; pre-shift branch count .083 per episode. Composite criteria failed (accuracy and runtime); state and false-trigger threshold passed. Global snapshots did not justify duplicated scoring.

Execution audit: the first raw is preserved but excluded due one-expert decay mismatch; corrected rerun passed one-expert 256-event equivalence validation. See report and raw. Next cycle tests sparse per-key snapshots with one shared rate model.

## 2026-12-04 — M08 surprise-triggered memory experts V01

Tested a calibrated adjacent-window predictive-loss trigger that branches a copy of the selected top-2 relational memory. Primary two-expert method scored 66.35% at shift+512 versus 66.68% collapsed, 68.88% window, 71.02% full bank, 71.01% phase oracle, 66.05% BRN V11, and 64.99% last-write. Paired primary differences: −0.32±0.70 pp vs collapsed (3/10 seeds positive), −2.53±1.27 pp vs window (0/10), −4.67±0.80 pp vs full exact bank (0/10). State 4,944 B /4.24× frozen top-2; runtime267.05 ms/episode /1.85× window; pre-shift branch count .083 per episode. Composite criteria failed (accuracy and runtime); state and false-trigger threshold passed. Global snapshots did not justify duplicated scoring.

Execution audit: the first raw is preserved but excluded due one-expert decay mismatch; corrected rerun passed one-expert 256-event equivalence validation. See report and raw. Next cycle tests sparse per-key snapshots with one shared rate model.

## 2026-12-04 — M08 confirmed-relation memory V01

Hypothesis: delay writes of out-of-support per-key values until recurrence to reject one-off noise while retaining genuine revisions. Tested thresholds 2/3, separate rate posterior updates every event, and timeout 8, on six off-grid shift/access conditions and ten fresh seeds ×3 streams per condition. Stationary equivalence passed (zero rate error and query mismatches). At first shift+512, threshold 2 gained +3.70/+3.49 pp vs collapsed on the two noise cells, but lost −14.90/−9.32 pp on revision cells; across all six cells it averaged 60.44% vs 66.85% collapsed and paired −6.41±1.75 pp (0/10 seeds positive). Threshold 3 averaged45.10%. Threshold2 met state (2.81× frozen top-2) and runtime (1.006× collapsed) caps, but failed accuracy criterion. Recurrence alone does not distinguish noise from real revision; gating blocks timely adaptation. Preserve as a negative result. Next test an immediately queryable provisional belief with bounded evidence accumulation. Full result: `experiments/milestone_08/M08-CONFIRMED-RELATION-MEMORY-V01_20261204_182203.md`.

## 2026-12-04 — M08 queryable provisional relation V02

V02 replaced hard confirmation with one immediately queryable provisional candidate whose log odds used estimated global revision/noise rates and decay λ=.90. Stationary equivalence passed. Full benchmark (six cells, ten fresh seeds ×3 streams/cell) averaged52.23% at first-shift+512 vs collapsed66.85%, window68.89%, full exact71.19%, BRN65.82%, phase oracle71.23%; paired vs collapsed−14.62±1.36 pp (0/10 positive). Lost across all six conditions and final was74.93% vs86.45% collapsed. State/time limits passed, accuracy criterion failed. The one-candidate confidence score was not a calibrated posterior over relation histories. Preserve as negative result. Next implement a proper per-key categorical posterior with competing relation hypotheses, test known-rate oracle first, then estimated rates; prioritize compressing the exact-likelihood memory frontier. Full report: `experiments/milestone_08/M08-QUERYABLE-PROVISIONAL-RELATION-MEMORY-V02_20261204_182933.md`.

## 2026-12-04 — M08 per-key Bayesian relation state V01

Implemented a factorized exact categorical posterior per key with separate revision transition and observation-noise emission. Direct brute-force filter validation error1.8e-8. On six repeated-shift/access cells (10 fresh seeds ×3 streams/cell), known-phase-rate HMM scored72.24% at shift+512 vs phase-oracle top-2 71.23% and exact event bank71.19%; paired +1.01±0.28 pp and+1.05±0.32 pp (10/10 positive). This uses true rates by phase, so it is an oracle representation diagnostic, not deployable superiority. Frozen calibrated-rate HMM scored67.01% vs frozen top-2 66.69%; +0.31±1.25 pp, only5/10 positive. State4265B/3.46× top-2; runtime41.77ms/episode vs15.50ms phase-oracle top-2; faster than exact bank103.52ms. Final accuracy ~86.7%. Next compress posterior with float16/adaptive sparse state, preserve oracle/learned-rate distinction, then add online rate hypotheses. Full report: `experiments/milestone_08/M08-PER-KEY-RELATION-HMM-V01_20261204_234552.md`.

## 2026-12-04 — M08 per-key HMM posterior compression V02

Float32/float16/top8/top4 were compared under known phase rates on six conditions and ten fresh seeds. At shift+512, float32=72.24%, float16=72.24%, top8=72.24%, top4=72.22%; paired top4−float32−0.017±0.055 pp (1/10 positive). State savings: float16−48% (4265→2217B), top8−30% (→2985B), top4−60% (→1705B). Top-m sparse update is slower (~110ms vs dense float32~39.5ms) due reconstruct/prune; float16 no speedup. Remains larger than compressed top-2 (1234B); all use privileged known rates. This is a useful storage representation result with a CPU implementation penalty, not an overall win. A prior smoke run had dense top-m and is excluded; corrected sparse full run is `M08-PER-KEY-RELATION-HMM-COMPRESSION-V02_20261204_235115`. Next derive direct sparse top-m updates / compiled vectorization, then test learned rates without oracle schedule.

## 2026-12-05 — M08 direct sparse HMM updates V03

Direct top-4 sparse update matched reconstruct/prune across1,200 changing-rate events (max posterior error8.94e-8, zero query mismatches), and full benchmark accuracy matched at72.22%. State1,705B. Runtime hypothesis failed:123.57ms/episode vs reconstruct/prune102.93ms, dense float3237.47ms, float1637.72ms, top-2 14.13ms. Small V=16 favors dense vector math over Python sparse bookkeeping. Float16 remains compact HMM choice (2,217B,72.24%) under privileged true rates, not an overall win. Two failed smoke attempts are preserved and excluded (`...235926`, `...000004`); final raw `M08-PER-KEY-RELATION-HMM-DIRECT-SPARSE-V03_20261205_000138`. Next batch/compile updates at larger scale; then estimate rates online without oracle schedule. Language generation remains the long-term objective; no corpus LM tested.

## 2026-12-05 — Audit correction: exclusive event semantics

Critical correction: HMM V01–V03 treated relation revision and observation noise as sequential independent channels, while the generator chooses exactly one of revision/noise/stable observation. Those previous HMM results do not validate the intended data-generating process and are superseded (raw data preserved, reports and architecture notes labeled). Corrected V04 uses `w_y=p_y(1-r-n)+(1-p_y)r/(V-1)` and `w_z=p_z n/(V-1)` for z≠y. Dense filter matched exact reference over600 events with zero error; sparse top4 matched reconstruction to2.98e-7. Full run on six conditions/10 seeds: dense known-schedule72.39%, top2 phase oracle71.23%, exact rate bank71.19%; paired +1.15±0.55pp vs phase top2 (10/10). Sparse top472.34%, state1,817B but runtime204.73ms. Frozen calibrated dense66.70% vs frozen top2 66.69%, effectively tied. This is an oracle-rate representation signal, not a practical efficiency or language result. Corrected report `experiments/milestone_08/M08-EXCLUSIVE-PER-KEY-POSTERIOR-V04_20261205_113159.md`.

## 2026-12-05 — M08 batched exclusive posterior V05

At K64/V16 (3,072 updates/phase), ten seeds×three profiles: serial and batched dense-f32 both81.04% first-shift and92.19% final; batch625,450 events/s vs serial130,961 (4.77×). At K256/V64 (8,192/phase): both83.76% first-shift,91.78% final; batch1,094,427 eps vs serial143,924 (7.86×). Serial/batch posterior was exactly equal across3,900-event validation and benchmark accuracy exactly matched. Float16 halved state but was slower than batch float32. Sparse top4 cut state but ran~890ms/episode; top2 4,114B and~129ms; dense batch65,897B and~23ms. All methods had oracle per-phase rates. This is an execution speed improvement for fixed-rate independent-key updates, not rate learning, memory reduction, or language result. Full report/raw/graph/leaderboard/config/runner under M08-BATCHED-EXCLUSIVE-POSTERIOR-V05. Next implement online rate estimation without phase access; batch only between periodic updates and report lag against exact/window/oracle/top2 controls.


## Latest cycle — 2026-12-05 — First real-text byte LM baseline (M09)

Moved from synthetic-only evaluation to next-byte training on Tiny Shakespeare. Ran vanilla RNN (13,792 parameters), GRU (13,056), LSTM (12,244), and causal Transformer (13,808) on a shared chronological 90/10 split, 250 AdamW updates ×16×127 targets = 508,000 target bytes/run, and three seeds. Python 3.11.18 / PyTorch 2.15.0+cpu, Intel i7-8665U (4 cores/8 logical), CPU only.

Mean validation cross-entropy (nats/byte): RNN 3.105 ± 0.059; GRU 3.183 ± 0.060; LSTM 3.305 ± 0.015; Transformer 3.028 ± 0.029. Transformer had best validation loss; LSTM trained fastest and had highest inference throughput. All samples remained mostly garbled at this budget. No BRN/relational memory was included, so this is a language-model feasibility baseline, not a win for our method. The first v02 attempt failed at LSTM dispatch and was rerun after fixing the runner; the failed attempt is documented in the report.

Report: `experiments/milestone_08/M09-TINY-SHAKESPEARE-BYTE-LM-V02_20261205_115856.md`; raw: `results/raw/M09-TINY-SHAKESPEARE-BYTE-LM-V02_20261205_115856.json`; graph: `results/plots/M09-TINY-SHAKESPEARE-BYTE-LM-V02_20261205_115856.svg`; config and runner `experiment_configs/m09_tiny_shakespeare_byte_lm_v02.json`, `scripts/run_m09_tiny_shakespeare_byte_lm_v02.py`; leaderboard `results/leaderboard/language_model_byte.csv`.

Next: add Markov-1/2/3 context baselines and extend training curves, then compare the best plain decoder against decoder+learned relational memory and decoder+simple key-value memory under identical text and structured retention tests.

## 2026-12-05 — Roadmap focus reset

The byte-level baseline is complete as a decoder reference. Next research effort is BRN-first: learn relation extraction from controlled text, route parser outputs into confidence-aware BRN, and answer delayed questions through a decoder. Keep no-memory and last-write as paired controls on the same streams; do not expand the standalone architecture leaderboard in the next cycle. Gate on parser exact match, end-to-end recall, held-out paraphrases, memory state, and compute. Full staged plan: `docs/ROADMAP_TO_LANGUAGE_GENERATION.md`.

## 2026-12-05 — BRN naturalized text interface V01

Trained a bidirectional-GRU parser on 20,000 controlled English fact/query utterances per seed (10 epochs), then passed only parser-predicted relation fields into online memory. Five paired seeds, each with 720 observations over 144 independent keys and 16 episodes per split. Wording tests use unseen sentence templates with familiar vocabulary; revision probability 0.25 and observation noise shifts 0.15→0.40.

On held-out templates, parser field exact match was 99.70%±0.20%. Sparse BRN V0.11 achieved 65.14%±0.91% query accuracy vs last-write 61.21%±0.97%; paired +3.93±1.07 pp, positive in 5/5 seeds. BRN state averaged2,370 B vs17,842 B for last-write. Score-online BRN V0.8 reached65.43%±0.91% query accuracy, only+0.29±0.20 pp over sparse BRN while using28,001 B and more episode time. The BRN-memory result is promising for this controlled text-mediated relation task. This run had no answer decoder and no free-form generation; numeric gains were exploratory, not preregistered.

Report/raw/graph: `experiments/milestone_08/M09-BRN-TEXT-RELATION-MEMORY-V01_20261205_122430.md`, `results/raw/M09-BRN-TEXT-RELATION-MEMORY-V01_20261205_122430.json`, `results/plots/M09-BRN-TEXT-RELATION-MEMORY-V01_20261205_122430.svg`. Config/runner: `experiment_configs/m09_brn_text_relation_memory_v01.json`, `scripts/run_m09_brn_text_relation_memory_v01.py`.

Next: attach the existing confidence-aware memory-to-logit gate to a trainable text-question decoder. Compare no-memory, last-write, plain BRN, and confidence-aware BRN on paired text streams; measure answer accuracy and all three components' runtime/state separately. Do not broaden the standalone baseline sweep.


## 2026-12-05 — BRN text decoder V01 matched-initialization confirmation

A corrected five-seed run reset each decoder's shared parameters to an identical initialization before training. Confidence-routed BRN reached 55.19% ± 2.99% exact answer accuracy on held-out controlled relation-question templates. BRN global-copy reached 31.34% ± 6.18%, last-write 29.24% ± 6.05%, and the direct/no-memory decoder 5.82% ± 0.87%. Confidence BRN paired gains were +23.85 ± 3.52 percentage points over BRN global-copy and +25.95 ± 3.34 points over last-write, positive on all five seeds; parser field accuracy was 99.99%. The preregistered threshold passed. This is a significant controlled relational-QA result, not evidence of byte-language-model gains or free-form generation. The standalone answer perplexity has a 48-value categorical vocabulary and is not comparable to byte perplexity.

State estimate: BRN 2,370 B vs last-write 17,856 B. Total parser+decoder parameters: 76,629 for confidence BRN. Decoder-only inference was 0.083 s per 1,152 queries; parser/memory preparation is additional, and BRN processing was slower than last-write, so no total speed win is claimed. Process peak RSS was not isolated by condition.

Report: `experiments/milestone_08/M09-BRN-TEXT-DECODER-V01_20261205_124807.md`; raw record: `results/raw/M09-BRN-TEXT-DECODER-V01_20261205_124807.json`; graph: `results/plots/M09-BRN-TEXT-DECODER-V01_20261205_124807.svg`; config/runner: `experiment_configs/m09_brn_text_decoder_v01.json`, `scripts/run_m09_brn_text_decoder_v01.py`; architecture: `architectures/experimental/brn_text_decoder_v01.md`. A prior completed unequal-initialization attempt is excluded by audit, not erased.

Next experiment: connect confidence BRN to a causal byte decoder and evaluate byte cross-entropy/perplexity and fact recall separately, with decoder-only, last-write, BRN global-copy, and confidence BRN on identical data and budgets.


## 2026-12-07 — BRN byte-language interface V01

A paired five-seed run connected the learned text parser and sparse BRN to a causal byte GRU trained on the same Tiny Shakespeare bytes plus controlled relational QA byte streams. At every seed, all four treatments shared parser predictions, training episodes, byte windows, decoder initialization and update counts. Evaluation used held-out query templates and 864 queries/seed; exact answer selection ranked the 48 canonical values by length-normalized byte-sequence likelihood.

Confidence BRN exact selection was 30.83% ± 4.59%; BRN-global 4.28% ± 1.52%; last-write 4.33% ± 1.57%; direct decoder 2.20% ± 0.69%. Paired confidence gains were +26.55 ± 3.67 pp vs BRN-global and +26.50 ± 3.55 pp vs last-write, positive 5/5; the preregistered gate passed. Parser field match was 99.96% ± 0.05%. BRN retrieval was 64.35% ± 1.28%, identical between BRN routing variants; the strong effect therefore isolates the confidence-conditioned byte-logit route. BRN-global itself did not beat last-write on exact QA.

Ordinary Shakespeare perplexity was 12.31 ± 0.20 for confidence BRN vs 12.53 ± 0.21 for BRN-global; paired delta -0.224 ± 0.031 is descriptive and was not preregistered. Confidence routing cost 38.6 s/seed to train vs 31.5 s for BRN-global, and 4.13 s/test set to rank candidate answers vs 3.69 s; no speed win. Estimated state was 2,370 B vs 17,850 B last-write. RSS numbers are periodic process samples during training, not isolated peak memory. Historical Tiny Shakespeare models had fewer parameters and different target-byte budgets, so are not matched external comparisons. The result is a closed-vocabulary relational text QA win, not general language-generation evidence.

Artifacts: `experiments/milestone_08/M09-BRN-BYTE-LM-V01_20261207_114116.md`, `results/raw/M09-BRN-BYTE-LM-V01_20261207_114116.json`, `results/plots/M09-BRN-BYTE-LM-V01_20261207_114116.svg`, `results/leaderboard/brn_byte_lm.csv`, config/runner `experiment_configs/m09_brn_byte_lm_v01.json`, `scripts/run_m09_brn_byte_lm_v01.py`, architecture `architectures/experimental/brn_byte_lm_v01.md`. Two resource-stopped runs and all plumbing pilots are documented and excluded from evidence.

Next: independent replication with fresh seeds and a separately generated relation-text domain, new held-out templates/entities, and the same decoder controls. If replicated, proceed to sequential multi-document learning and forgetting.


Reader-facing brief created on 2026-12-07: `output/pdf/BRN_Confidence_Routed_Memory_Research_Brief.pdf`. It explains the M09-BRN-BYTE-LM-V01 result, experiment controls, metrics, costs, limitations, and reproduction references for readers new to this project. Rendered and visually checked at five pages.


## 2026-12-07 — BRN confidence-route independent-domain replication V02

**Question:** Does the confidence-conditioned answer route survive a separately generated relational domain, new held-out wording, and five fresh seeds?

**Change from V01:** New people, contexts, relation labels (`assigned instrument`, `shift weekday`, `delivery method`) and 48 values; ledger-style held-out templates; fresh seeds 62003, 62011, 62017, 62023, 62029. The decoder, four treatment conditions, Shakespeare byte split, parser-data budget, optimization budget, and preregistered 3 pp / 4-of-5 / 95% parser gate were held consistent. The undertrained one-seed plumbing pilot is kept as a separate pilot artifact and excluded from benchmark results.

The plumbing pilot used one seed, 256 parser examples, one parser epoch, two decoder updates and one evaluation batch. Its parser field accuracy was 30.97%, as expected for this deliberately tiny run. It is not benchmark evidence. Pilot artifacts: `experiments/milestone_08/M09-BRN-BYTE-LM-V02-INDEPENDENT-DOMAIN-PILOT_20261207_121833.md`, `results/raw/M09-BRN-BYTE-LM-V02-INDEPENDENT-DOMAIN-PILOT_20261207_121833.json`, and `results/plots/M09-BRN-BYTE-LM-V02-INDEPENDENT-DOMAIN-PILOT_20261207_121833.svg`.

**Results:** Confidence BRN reached 24.61% ± 8.47% exact candidate selection vs 3.98% ± 1.50% BRN-global, 3.87% ± 1.13% last-write and 2.18% ± 0.25% direct/no memory. Its paired gains were +20.62 ± 7.47 pp over BRN-global and +20.74 ± 7.83 pp over last-write, positive in all five seeds. Preregistered gate passed. Mean parser field accuracy was 97.46%, but seed 62011 fell to 92.67%; this variance is an issue to diagnose. BRN retrieval accuracy averaged 52.64%. The benefit therefore comes primarily from confidence-conditioned routing of the memory read to candidate-byte logits, not from more accurate BRN reads.

**Costs and comparisons:** Estimated memory state was 2,370 B for BRN vs 17,669 B for last-write. Decoder training averaged 31.2 s/seed for confidence BRN vs 32.1 s BRN-global; candidate ranking averaged 4.31 s/test set vs 3.67 s. The memory state is smaller, but measured candidate inference is slower; no overall efficiency win. Ordinary prose byte perplexity was 11.99 ± 0.22 vs 12.22 ± 0.23 for BRN-global, a descriptive metric rather than a preregistered claim. This benchmark compares memory-routing treatments on the same GRU decoder; it is not a matched comparison against standalone RNN/GRU/LSTM/Transformer architectures.

**Decision:** Keep the confidence route as a validated controlled-answer capability and advance to sequential multi-document updates, conflict/revision, and forgetting. Investigate seed-level parser variability. Do not generalize this result to free-form language generation.

**Artifacts:** report `experiments/milestone_08/M09-BRN-BYTE-LM-V02-INDEPENDENT-DOMAIN_20261207_121846.md`; raw data `results/raw/M09-BRN-BYTE-LM-V02-INDEPENDENT-DOMAIN_20261207_121846.json`; graph `results/plots/M09-BRN-BYTE-LM-V02-INDEPENDENT-DOMAIN_20261207_121846.svg`; leaderboard `results/leaderboard/brn_byte_lm_m09_brn_byte_lm_v02_independent_domain.csv`; run config `experiment_configs/m09_brn_byte_lm_v02_independent.json`; independent domain `experiment_configs/m09_brn_domain_b.json`.


## 2026-12-07 — BRN and EDRN continual-document comparison M03-BRN-CONTINUAL-DOCUMENTS-V01

**Question and hypothesis:** Test whether adaptive-noise BRN V0.11 improves over fixed-noise BRN V0.10 in a persistent document stream containing revisions and one-off noise, while retaining unchanged relationships. Predeclared gate: at least +3 pp late (documents 4–5) exact query accuracy, positive on at least 4/5 seeds, and parser field accuracy ≥95%.

**Protocol:** Five fresh seeds (63001, 63007, 63013, 63019, 63029), six sequential documents, 144 relation keys. Each document after the first revises 20% of keys; each such revision appears as the previous assertion followed by two consecutive new-value confirmations. Ten percent of keys/document receive one isolated contradictory assertion. One parser is trained per seed and the same predicted observations/query addresses are supplied to last-write, BRN V0.10, adaptive BRN V0.11, EDRN V0.3 and packed EDRN V0.4. Gold labels are used for scoring only.

**Results:** Observation parser field accuracy was 100% across seeds. BRN V0.11 and V0.10 produced identical recall: late-doc accuracy 95.28% ± 0.84%, paired delta 0 pp on all five seeds. The preregistered adaptive-noise hypothesis failed. Last-write matched the BRNs. EDRN V0.3/V0.4 reached 96.67% ± 1.17%, +1.39 ± 1.37 pp over V0.11, positive in 4/5 seeds. Stable-key accuracy averaged 95.39% for EDRN vs 93.75% for BRN; revised-key accuracy was 97.93% vs 96.97%. Online noise estimation varied (0.001–0.156 during the stream) but never changed V0.11's predicted answer relative to V0.10 in this run.

**Representation and efficiency:** EDRN V0.4 matched V0.3 accuracy with 1,426 B estimated state vs V0.3's 20,532 B; it was also smaller than BRN (2,370 B) and last-write (17,936 B). Mean memory update time/document: packed EDRN 0.000324 s, BRN V0.11 0.002147 s, last-write 0.000166 s. Mean read time/document: packed EDRN 0.000272 s, BRN V0.11 0.000515 s, last-write 0.000241 s. Timings are local and exclude parser inference, which is shared. Estimated state and Python timing are implementation-specific.

**Interpretation and limitation:** Packed event-driven revision performed best on this controlled stream, but the protocol deliberately gives EDRN two adjacent confirmations for each real revision and a single observation for each noisy contradiction. That alignment can favor its confirmation rule. This result warrants a robustness sweep over confirmation counts, spacing, delayed revisions, and clustered corruption before choosing it as the general continual-learning primitive. This is synthetic memory evidence, not a language-model comparison.

The undertrained one-seed pilot used 256 parser examples and one epoch; parser field accuracy was 32.03%, so it is excluded from the benchmark. Pilot report/raw: `experiments/milestone_03/M03-BRN-CONTINUAL-DOCUMENTS-V01-PILOT_20261207_131422.md`, `results/raw/M03-BRN-CONTINUAL-DOCUMENTS-V01-PILOT_20261207_131422.json`. An earlier pilot reached raw output but the report generator crashed on a plotting key-type issue; it is preserved as `results/raw/M03-BRN-CONTINUAL-DOCUMENTS-V01-PILOT_20261207_131336.json` and excluded. Other setup-only pilot failures (missing dimensions and class lookup) were fixed before the complete run and did not produce benchmark results.

**Decision:** Keep BRN V0.11 as a matched Bayesian baseline, do not claim adaptive-noise gain, and carry packed EDRN V0.4 to a preregistered robustness sweep. Report, raw, graph, config, runner: `experiments/milestone_03/M03-BRN-CONTINUAL-DOCUMENTS-V01_20261207_131431.md`, `results/raw/M03-BRN-CONTINUAL-DOCUMENTS-V01_20261207_131431.json`, `results/plots/M03-BRN-CONTINUAL-DOCUMENTS-V01_20261207_131431.svg`, `experiment_configs/m03_brn_continual_documents_v01.json`, `scripts/run_m03_brn_continual_documents_v01.py`.


## 2026-12-08 — EDRN revision and noise robustness sweep M03-EDRN-REVISION-ROBUSTNESS-V01

**Question:** Does packed EDRN V0.4 retain an advantage when revision evidence changes from the adjacent duplicate format, and when wrong observations are correlated? Five fresh paired seeds compared exact last-write, adaptive BRN V0.11, and packed EDRN V0.4 over four synthetic text protocols. One learned parser per seed was shared across the three memory systems; observation parser exact-field match was 100% on this generated text.

**Protocols:** (1) one new-value observation per revision, (2) two adjacent confirmations, (3) two confirmations separated by shuffled true statements about unrelated keys, and (4) two adjacent copies of the same wrong value as a burst. Each protocol uses 20% revised keys/document and 10% noisy keys/document; five documents are run, with metrics summarized over documents 4–5. See raw config for exact generator details.

**Results:**

| Protocol | Last-write | BRN V0.11 | Packed EDRN V0.4 | EDRN − BRN |
|---|---:|---:|---:|---:|
| Single confirmation | 90.28% | 90.28% | 79.86% | −10.42 pp |
| Adjacent confirmation | 90.28% | 90.28% | 100.00% | +9.72 pp |
| Spaced confirmation | 90.28% | 90.28% | 100.00% | +9.72 pp |
| Clustered noise | 90.28% | 90.28% | 83.06% ± 0.83% | −7.22 ± 0.83 pp |

Paired differences were consistent on all five seeds for single-confirmation (−10.42 pp each), adjacent (+9.72 pp each), and spaced (+9.72 pp each) protocols. Clustered-noise differences ranged −6.25 to −8.33 pp; EDRN lost on all five seeds. On single-confirmation revisions, EDRN revised none of the changed keys but retained unmodified keys at 100%; late aggregate accuracy was ~80% because approximately 20% of current facts had changed. On adjacent/spaced updates it revised 100% and retained 100% of stable facts while rejecting isolated noise. With repeated identical noise, it committed the wrong value; current noisy-key wrong-answer rate was 100%. BRN and last-write also answered the final corrupted value for noisy keys in this deliberately adversarial construction, while EDRN suffered additional accumulated stable-key errors after past bursts.

**Costs:** Packed EDRN used 1,426 B estimated state; BRN V0.11 2,370 B; last-write 17,936 B. Approximate per-document memory update times were 0.4–0.6 ms EDRN, 2.4–4.0 ms BRN, and 0.25–0.42 ms last-write. Per-document read times were ~0.3 ms EDRN, 0.5–0.7 ms BRN, and 0.25–0.37 ms last-write. These local Python timings exclude parser inference and are implementation-specific.

**Decision:** Cross-protocol robustness gate failed. EDRN is strong for repeated independent confirmation (including confirmations separated by unrelated events), and compact. Its fixed two-support threshold misses genuine one-shot changes and is vulnerable to repeated correlated noise. BRN is more flexible on these patterns but incurs more state and update time. Keep both as distinct baselines; test EDRN V0.5 with evidence provenance so repetitions within one document/source do not masquerade as independent support, and consider a separate high-confidence single-event path.

**Audit trail:** The first full run (`20261208_115645`) advanced one shared event clock once per model and effectively shrunk EDRN's evidence window; preserved but invalid. The second run (`20261208_120154`) inserted old-value repeats for the same key as “spacing” fillers, which correctly canceled EDRN pending evidence; preserved but not an unrelated-delay test. Final run (`20261208_120625`) uses independent model clocks and fillers from unrelated keys only. Tiny pilot runs used one epoch and 256 parser examples and are excluded. The initial report criterion field was false by default; the final raw record was audited against the explicit conjunctive thresholds and confirmed false.

Artifacts: report `experiments/milestone_03/M03-EDRN-REVISION-ROBUSTNESS-V01_20261208_120625.md`; raw `results/raw/M03-EDRN-REVISION-ROBUSTNESS-V01_20261208_120625.json`; graph `results/plots/M03-EDRN-REVISION-ROBUSTNESS-V01_20261208_120625.svg`; leaderboard `results/leaderboard/edrn_robustness.csv`; config `experiment_configs/m03_edrn_robustness_v01.json`; runner `scripts/run_m03_edrn_robustness_v01.py`.


## 2026-12-08 — Provenance-aware event-driven memory EDRN V0.5

**Question:** Can evidence provenance distinguish repeated claims from one source from corroboration by independent sources, while an explicitly trusted source supports one-shot revision?

**Architecture change:** New packed EDRN V0.5 stores the stable value, pending candidate, first pending source ID, event time, and support flag. The first contradictory observation creates a pending candidate. A repeated candidate from the same source does not increase support. A matching candidate from a different source commits the revision. A supplied `trusted=true` event commits immediately. Existing V0.4 remains unchanged. Source IDs and trust flags are external metadata: the parser does not infer either property from text.

**Experiment:** Five fresh paired seeds; identical generated fact utterances and learned-parser predictions went to last-write, adaptive BRN V0.11, packed EDRN V0.4, and EDRN V0.5. Six cases tested untrusted one-shot changes, two same-source repetitions, same-document independent-source corroboration, delayed corroboration from a second source after unrelated observations, trusted one-shot changes, and two independent sources agreeing on a false value. Dataset had 144 keys, 20% changed keys and 10% corrupted keys. Parser field accuracy was 100% on all seeds.

**Results:**

| Protocol | BRN V0.11 accuracy | EDRN V0.4 accuracy | EDRN V0.5 accuracy | V0.5 revised-key accuracy | V0.5 noise rejection |
|---|---:|---:|---:|---:|---:|
| Untrusted one-shot | 88.7% ± 2.5% | 79.9% | 79.9% | 0% | 100% |
| Same-source repeats | 90.3% | 90.3% | 79.9% | 0% | 100% |
| Independent-source pair | 90.3% | 90.3% | 100% | 100% | 100% |
| Delayed independent source | 90.3% | 90.3% | 100% | 100% | 100% |
| Trusted one-shot | 90.1% ± 0.3% | 70.1% | 100% | 100% | 100% |
| Independent-source coordinated noise | 90.3% | 90.3% | 90.3% | 100% | 0% |

The preregistered criterion passed: ≥95% revision accuracy for independent, delayed-independent and trusted updates; ≥95% same-source-noise rejection; no more than 2 pp below V0.4 on the independent revision cases; parser ≥95%. V0.5 and V0.4 tied on the two protocols requiring independent-source revisions. V0.5 rejected repeated same-source noise while V0.4 committed it. On independent-source coordinated noise, V0.5 accepted the false fact: provenance establishes distinct sources, not source truth or independence of their underlying information.

**Costs:** V0.5 estimated state was 2,082 B, a 656 B increase over V0.4 (1,426 B), below BRN V0.11 (2,370 B) and last-write (17,936 B). Mean memory update time was about 0.13–0.54 ms for V0.5 depending on protocol; query time about 0.35–0.49 ms. Local timing is implementation- and hardware-specific. Parser training averaged 44.1 seconds/seed and is shared across systems; reader-level report includes per-condition update and query timing.

**Interpretation:** V0.5 can support three explicit policies: wait for a different source on ordinary revisions, treat same-source repetition as one evidence source, or accept a trusted one-shot update. The capability is metadata-conditioned and was tested on controlled text templates. It does not validate automatic source extraction, long-run multi-document learning, or free-form language generation. The 0% result for untrusted one-shot changes is intentional under the current rule; trusted-source correctness and false-update risk need calibration.

**Decision:** Keep V0.5 as a candidate alongside BRN and V0.4; do not replace BRN. Next test multiple sequential documents with changing source reliability, trusted-source corruption, delayed/contradictory updates, then integrate V0.5 with the existing byte decoder under identical streams.

**Failed execution audit:** A first full execution completed its evaluations but crashed during criterion aggregation due to looking up a protocol-level summary field under a model-level record; it saved no per-condition data and is excluded. Audit: `experiments/milestone_03/M03-EDRN-PROVENANCE-V01_REPORT_FAILURE_20261208.md`. The corrected rerun saved per-seed checkpoints and is the sole result reported here.

Artifacts: report `experiments/milestone_03/M03-EDRN-PROVENANCE-V01_20261208_122433.md`; raw `results/raw/M03-EDRN-PROVENANCE-V01_20261208_122433.json`; graph `results/plots/M03-EDRN-PROVENANCE-V01_20261208_122433.svg`; leaderboard `results/leaderboard/edrn_provenance.csv`; architecture `architectures/experimental/event_driven_relational_v05_provenance.py`; config/runner `experiment_configs/m03_edrn_provenance_v01.json`, `scripts/run_m03_edrn_provenance_v01.py`.

## 2026-12-08 — Sequential reliability shift M03-EDRN-PROVENANCE-V02

**Question and hypothesis:** Does source-aware memory remain useful when a source marked trusted later becomes unreliable? We expected one-shot trust to help while metadata was correct, to cause false updates once stale, and to permit recovery after later independent reports. A trust-disabled V0.5 ablation should resist false trusted updates but learn more slowly.

**Protocol:** Five seeds, 144 relation keys and six ordered documents. Document 1 initializes truth. Document 2 delivers correct trusted revisions for 20% of keys. Document 3 repeats these current values and adds one-off wrong observations for 10% of previously stable keys. Document 4 deliberately leaves the same source marked trusted after its reliability shifts: it asserts those 10% wrong values as trusted, while two independent sources report 20% additional correct revisions. Document 5 brings two independent correct reports for the trusted-error keys. Document 6 audits final memory. This is a pre-parsed tuple experiment; source/trust metadata is supplied, not inferred. Five systems got identical events.

**Results:** During good trusted updates at document 2, last-write, BRN V0.11, and trust-enabled EDRN V0.5 reached 100% exact accuracy; EDRN V0.4 and trust-disabled V0.5 stayed at 79.9% because a single contradictory report remains provisional. At document 3, last-write and BRN fell to 90.3% under the one-off noise, while both EDRN V0.4 and trust-enabled V0.5 scored 100%; trust-disabled V0.5 remained at 79.9%. At the document 4 reliability shift, all trust-enabled systems accepted every wrong trusted update and fell to 90.3%; trust-disabled V0.5 rejected all of them but remained at 79.9%. Following the independent correct reports, last-write, BRN, EDRN V0.4 and V0.5 trust-on all returned to 100%. At final audit, these four tied at 100% (SD 0 across five deterministic rule runs); trust-off remained 79.9% (SD 0). The 0 SD reflects deterministic update rules and fixed event proportions, not broad uncertainty coverage.

**Costs and comparison:** Final estimated states: EDRN V0.4 1,426 B, EDRN V0.5 2,082 B, BRN V0.11 2,370 B, last-write 17,936 B. Cumulative update timing over the stream: approximately 0.4 ms for V0.4, 0.5 ms for either V0.5 policy, 2.0 ms BRN, and 0.2 ms last-write. These are local Python timings for 144 keys and exclude parsing; timing is not a comparable hardware-independent efficiency claim. V0.5 does not beat established baselines in final accuracy. It offers an explicit source-conditioned update policy with compact state, but static trust is unsafe under drift.

**Decision / next experiment:** Reject fixed `trusted` flags as a reliable long-run policy unless an external process maintains them. Test a bounded source-reputation mechanism that learns reliability online, with drift, honest recovery, and colluding sources. Compare against V0.5 trust-on/off, V0.4, BRN and last-write; include delayed revisions and score transient false updates. Do this before decoder integration.

**Audit:** Run `123708` completed the experiment and wrote raw/report/plot, then failed during CSV export due to an extra output column. The issue was fixed and the full five-seed run repeated at `123727`; this latter record is the canonical result. The earlier artifacts are retained and not used for the result table.

Artifacts: `experiments/milestone_03/M03-EDRN-PROVENANCE-V02-RELIABILITY-SHIFT_20261208_123727.md`, `results/raw/M03-EDRN-PROVENANCE-V02-RELIABILITY-SHIFT_20261208_123727.json`, `results/plots/M03-EDRN-PROVENANCE-V02-RELIABILITY-SHIFT_20261208_123727.svg`, `results/leaderboard/edrn_provenance_reliability_shift.csv`, `experiment_configs/m03_edrn_provenance_v02_reliability_shift.json`, `scripts/run_m03_edrn_provenance_v02_reliability_shift.py`.

## 2026-12-08 — EDRN V0.6 source-reputation drift study

**Representation change:** V0.6 ignores static `trusted` labels. It tracks a decaying Beta-style score per encountered source, grants a one-shot update only after at least three effective adjudications and score ≥0.80, and otherwise requires a different source to corroborate a candidate. Independent corrections penalize the previous candidate/stable source; corroborated candidate sources gain evidence. Exact equations, state, and complexity are in `architectures/experimental/event_driven_relational_v06_reputation.md`.

**Test:** Five seeds, 144 relation keys, seven ordered documents: initialization; 12 source-21/source-22 bootstrap revisions; 24 source-21 one-shot revisions; 12 false source-21 trusted claims after a reliability shift; independent corrections and 12 correct low-confidence one-shot probes; 42 fresh-source corroborated revisions; and 12 correct one-shot probes after source-21 reliability recovers. Six matched systems saw identical pre-parsed tuples: last-write, BRN V0.11, EDRN V0.4, V0.5 trust-on/off, and V0.6. Trust is ignored by V0.6; ground truth is used only to score.

**Results:** Source-21 reputation rose from neutral 0.50 to 0.83 after bootstrap and V0.6 correctly applied 24 single-source updates (doc 3 accuracy 100%, matching last-write, BRN, and V0.5 trust-on; V0.4 and V0.5 trust-off scored 83.3%). On first drift, V0.6 accepted all 12 false claims before any contradictory evidence, just like trust-on V0.5 and last-write; its accuracy was 91.7%. After independent corrections, the score fell to 0.25. V0.6 then withheld 12 factually correct but uncorroborated updates and scored 91.7%, against 100% last-write and trust-on V0.5; BRN scored 97.9%, V0.4 and V0.5 trust-off 75.0%. Following 42 fresh, independently corroborated successes, source reputation recovered to 0.83 and V0.6 returned to 100%. Final audit: V0.6, last-write, and V0.5 trust-on were 100%; BRN was 91.7%; V0.4 and trust-off were 75.0%.

**Costs / decision:** V0.6 used 15,639 B estimated state, vs V0.5 2,082 B, V0.4 1,426 B, BRN 2,370 B, and last-write 17,936 B. Most added memory comes from Python dictionary records for numerous source IDs (the protocol intentionally uses fresh corroborators). Update time was ~3.2 ms total for V0.6 vs ~1.3 ms V0.5 trust-on and ~5.9 ms BRN in this short stream; absolute timing is local and small. The behavior hypothesis is supported: reputation adjusts after adjudicated contradictions and recovers with new evidence. It cannot predict unseen drift and has a meaningful false-rejection delay after the source becomes good again. It ties rather than beats the best final-accuracy baselines and is much larger than V0.5. No collusion trial was included. Keep it as a research candidate, not a replacement.

**Audit trail:** `124612` counted read-only queries in the reputation clock, prematurely decaying evidence. `124652` and `124828` were intermediate stream revisions with probe-order / competing-source issues. `124928` applied the probe gold label one document late. These artifacts are preserved and excluded. The canonical runner now advances time on observations only, places drift feedback before the confidence probe, uses fresh corroborators during reputation recovery, and aligns the truth timeline. Canonical result is `124959`.

**Next:** test colluding sources and reduce source-state overhead with bounded, quantized reputation slots. Compare against all current baselines under drift, honest recovery, and adversarial agreement before byte-decoder integration.

Artifacts: `experiments/milestone_03/M03-EDRN-PROVENANCE-V03-DRIFT-REPUTATION_20261208_124959.md`, `results/raw/M03-EDRN-PROVENANCE-V03-DRIFT-REPUTATION_20261208_124959.json`, `results/plots/M03-EDRN-PROVENANCE-V03-DRIFT-REPUTATION_20261208_124959.svg`, `results/leaderboard/edrn_provenance_drift_reputation.csv`, `experiment_configs/m03_edrn_provenance_v03_drift_reputation.json`, `scripts/run_m03_edrn_provenance_v03_drift_reputation.py`.

## 2026-12-08 — Collusion and bounded source cache M03-EDRN-PROVENANCE-V04

**Question:** Can a 16-slot, quantized reputation cache retain V0.6's useful behavior under source churn, and does source-diverse confirmation prevent two-source collusion? Five seeds, 144 relational keys, eight sequential documents; seven matched systems: last-write, BRN V0.11, EDRN V0.4, V0.5 trust-on/off, full V0.6, and bounded V0.6b. All systems received identical tuples. Reputation variants ignored `trusted`; evaluation ground truth was not available to update rules.

**Collusion finding:** At the attack document, all seven systems accepted 100% of the 12 coordinated false facts from two distinct source IDs. This is a direct failure of independent-source corroboration as a truth test. After fresh independent sources supplied corrections, the systems no longer returned those false values. The result agrees with V0.5's earlier coordinated-noise limitation; it is not a surprise strength.

**Bounded-cache result:** The full V0.6 used 18,031 B estimated state at final audit. V0.6b capped source reputation at 16 records with 1/8-precision evidence, using 3,235 B (82% less). The bounded model averaged 66 LRU evictions in the high-churn stream. It was slower over this short run (4.9 ms cumulative update time vs 3.3 ms full V0.6); linear lookup over cache slots costs time despite fixed storage. V0.6b final accuracy was 91.7%, within this stream close to full V0.6 (91.5% ± 0.3%), but below last-write and V0.5 trust-on (100%); above BRN (89.6%) and V0.4/V0.5 trust-off (66.7%). Thus V0.6b reduces storage relative to full V0.6 but does not beat the strongest baselines or beat V0.5 on memory.

**Decision:** Keep V0.6b as a compacted research candidate only. The 16-entry cap is already causing many evictions and increasing update time. Both source-reputation variants remain vulnerable to coordinated reports. Before any decoder integration, test alternatives that model corroboration groups or preserve uncertainty for contested facts, and measure whether the added complexity improves downstream language tasks.

**Implementation audit:** A first version of the report used final collusion accuracy after correction (0%) in a field that could be misread as attack rejection. The final report labels attack acceptance explicitly and reports it as 100% for every system. The bounded reputation probe was also made read-only so score measurement cannot reinsert an evicted source or affect later cache state. `130008` is the canonical run.

Artifacts: `experiments/milestone_03/M03-EDRN-PROVENANCE-V04-COLLUSION-CACHE_20261208_130008.md`, `results/raw/M03-EDRN-PROVENANCE-V04-COLLUSION-CACHE_20261208_130008.json`, `results/plots/M03-EDRN-PROVENANCE-V04-COLLUSION-CACHE_20261208_130008.svg`, `results/leaderboard/edrn_provenance_collusion_cache.csv`, `experiment_configs/m03_edrn_provenance_v04_collusion_cache.json`, `scripts/run_m03_edrn_provenance_v04_collusion_cache.py`.


## 2026-12-10 — M13 BRN calibrated confidence gate V01

- **Question/hypothesis:** Does confidence calibrated to observed retrieval correctness on held-out training episodes improve byte-decoder answers?
- **Design:** Three paired seeds (70501, 70507, 70513); 12 training episodes, with the final three episodes reserved for ten-bin, Beta(1,1)-smoothed calibration; decoder training on the other nine episodes. Four conditions: raw BRN confidence, 25% intentionally wrong value IDs marked confidence 0.05 (with oracle target IDs on the other 75% of training rows), empirical calibrated confidence, and a hard binary threshold of the calibrated score. Equal decoder examples across routes. Held-out domain D ledger queries; same Shakespeare prose task. CPU-only PyTorch 2.15.0+cpu, NumPy 2.4.6, Python 3.11.18, Windows 10, four threads; Intel Core i7-8665U per project environment record.
- **Results (mean ± sample SD):** raw confidence 14.70 ± 2.62% exact; marked corruption 31.98 ± 2.04%; calibrated 12.65 ± 0.82%; hard gate 7.45 ± 4.08%. Paired calibrated-minus-raw −2.04 ± 1.80 pp (3/3 negative); hard-minus-raw −7.25 ± 6.21 pp. The marked-corruption-minus-raw +17.28 pp is confounded by the oracle clean-value supervision; the relevant earlier matched marked-vs-unmarked corruption gain was +6.25 pp with high variance. Prose PPL: 11.48, 11.60, 11.49, and 11.98 respectively. Retrieval accuracy 62.8%; decoder 77,568 parameters, parser 40,195; state 2,370 B. No established neural baseline was beaten: comparison is among BRN decoder training routes on a synthetic QA task.
- **Conclusion:** Calibration and hard gating failed the hypothesis. The marked-corruption result is confounded by oracle clean target IDs on 75% of training rows; its fair comparison is the earlier marked-vs-unmarked 25% corruption contrast (+6.25 pp, high variance), which needs replication. Sparse calibration bins and synthetic data bound the inference. Do not claim overall architecture superiority.
- **Failures:** Initial pilot with one episode had no independent calibration split and is debugging-only. First full runner attempt completed seed 70501 but crashed when generic finalization hard-coded unavailable comparison routes; it is archived, excluded, and was rerun with configured paired contrasts.
- **Artifacts:** report `experiments/milestone_08/M13-BRN-CALIBRATED-CONFIDENCE-GATE-V01_20261210_112701.md`; raw/plot with matching stem; runner `scripts/run_m13_brn_supervised_relational_byte_generation_v01.py`; config `experiment_configs/m13_brn_calibrated_confidence_gate_v01.json`.
- **Next:** fresh-seed, second-domain replication of the incremental uncertainty-marker effect over unmarked corruption, with identical clean-target/retrieved-value proportions in both conditions; do not compare oracle-clean-heavy corruption training directly against actual-retrieval-only training.


## 2026-12-10 — M13 uncertainty marker replication V01

- **Question/hypothesis:** Does marking corrupted values low-confidence help when marked/unmarked decoder training has exactly the same value IDs and clean-target proportion, in another domain and wording family?
- **Design:** Three fresh paired seeds (70601, 70607, 70613), Domain E, held-out `fieldnotes_v04`; same generated training rows for both arms, 75% correct target IDs and 25% wrong IDs. Marked arm assigns confidence 0.05 on corrupted rows; unmarked arm keeps confidence 1.0. Both evaluated with actual BRN confidence retrieval; raw actual-retrieval route also included as context. 12 episodes; decoder 250 QA and 250 prose steps, batch 32, context 128, hidden 64, Adam lr .001, weight decay .01. Parser mean 98.23%, minimum 95.45%. CPU-only PyTorch 2.15.0+cpu, NumPy 2.4.6, Python 3.11.18, four threads; hardware profile inherited from project environment is Intel Core i7-8665U.
- **Results (mean ± sample SD):** marked 24.04 ± 1.81% exact, unmarked 11.69 ± 1.33%, raw BRN confidence 9.72 ± 4.05%. Paired marked-minus-unmarked +12.35 ± 0.57 pp, positive 3/3. Shakespeare PPL 11.344 vs 11.176 unmarked (ratio 1.015). Predeclared screen (+3pp, all seeds positive, <=2% PPL regression) passed. Decoder 77,568 parameters; parser 40,195; BRN state 2,370 B.
- **Interpretation:** The confidence marker helps within this matched oracle-heavy corruption design. Both experimental arms receive target-correct IDs on 75% of training rows. This is not evidence of benefit without oracle clean values, a natural text gain, or superiority over RNN/GRU/LSTM/Transformer baselines. The actual-retrieval route is only contextual; the causal comparison is marked vs unmarked. Three seeds remain a small screen.
- **Failures:** Pilot plumbing run used tiny training budgets and is excluded. Full training completed all three seeds and wrote partial JSON, then plot generation errored because condition colors were missing. Fixed runner mapping; finalized report/raw/plot/leaderboard from saved records without rerunning. Both debug logs and the original partial data are retained.
- **Artifacts:** report `experiments/milestone_08/M13-BRN-UNCERTAINTY-MARKER-REPLICATION-V01_20261210_114332.md`; raw/plot/leaderboard with matching stem; source partial JSON; runner `scripts/run_m13_brn_supervised_relational_byte_generation_v01.py`; config `experiment_configs/m13_brn_uncertainty_marker_replication_v01.json`; finalizer `scripts/finalize_m13_marker_replication_v01.py`.
- **Next:** fresh-domain/template paired test with no oracle clean target IDs: use actual retrieved values on uncorrupted training rows; perturb the exact same 25% of examples in both arms and vary only confidence on those corrupted values. Compare against actual-retrieval-only training.


## 2026-12-10 — M13 explicit reliability feature channel V01

- **Question:** Does a separate learned confidence feature channel help beyond scaling a relation-value embedding by confidence?
- **Design:** Domain F, held-out `dispatch_v05`, three paired seeds (70701, 70707, 70713), CPU PyTorch; 25% actual BRN retrievals replaced by incorrect IDs, with no target-clean IDs injected. Compare actual retrieval, matched marked/unmarked synthetic corruption, and a reliability projection of `[c, c², has_value]` added to the memory embedding. Explicit channel adds 256 parameters at hidden size 64.
- **Results:** Exact answers raw retrieval 6.60 ± 3.43%; corrupt unmarked 1.27 ± 0.72%; corrupt marked 2.43 ± 0.35%; corrupt marked plus explicit channel 0.62 ± 0.64%. Marker effect +1.16 ± 0.87 pp (3/3 positive, below 2 pp threshold). Explicit channel minus scalar marked −1.81 ± 0.29 pp (3/3 negative). Prose PPL 10.80 explicit vs 11.66 scalar marked, but factual answers declined. Parser accuracy 99.26% mean. No baseline beaten.
- **Decision:** Reject additive confidence projection for factual generation at this budget; lower prose PPL does not compensate for worse fact answers. Keep negative result.
- **Artifacts:** `experiments/milestone_08/M13-BRN-EXPLICIT-RELIABILITY-CHANNEL-V01_20261210_120159.md`, matching raw/plot, `architectures/experimental/brn_explicit_reliability_channel_v01.md`, config `experiment_configs/m13_brn_explicit_reliability_channel_v01.json`.

## 2026-12-10 — M13 late memory injection V01

- **Question:** Does the decoder benefit if it reads the query without memory context and receives the retrieved value only at the answer boundary?
- **Design:** Domain F / `dispatch_v05`; three fresh paired seeds (70801, 70807, 70813); static vs late context routing on raw actual retrieval and on identical 25% marked synthetic corruption. Same GRU parameter count (77,568 decoder; 40,195 parser); answer-position mask matches training and free generation.
- **Results:** Actual retrieval exact answers: late 7.99 ± 3.76% vs static 6.67 ± 4.12%, paired +1.31 ± 0.81 pp. Corrupted-marked: late 4.48 ± 3.65% vs static 4.82 ± 2.96%, paired −0.35 ± 1.01 pp. Predeclared primary improvement criterion failed. Late PPL was nearly tied in both comparisons. No established baseline beaten.
- **Decision:** Do not keep as a general improvement; timing alone did not fix robustness.
- **Artifacts:** `experiments/milestone_08/M13-BRN-LATE-MEMORY-INJECTION-V01_20261210_121756.md`, matching raw/plot, `architectures/experimental/brn_late_memory_injection_v01.md`, config `experiment_configs/m13_brn_late_memory_injection_v01.json`.

## Literature note informing next direction

Retrieval quality is a meaningful control variable: the kNN-LM analysis “You Can’t Pick Your Neighbors, or Can You?” proposes assigning the interpolation coefficient using retrieval quality ([Findings of EMNLP 2022](https://aclanthology.org/2022.findings-emnlp.218/)). RETRO conditions on retrieved text chunks through a separate retrieval pathway ([ICML 2022](https://proceedings.mlr.press/v162/borgeaud22a)). These works motivate testing text-chunk retrieval with a learned quality gate, but do not validate our design. The earlier natural-text 4-byte cache logit bias degraded a matched GRU, so the next experiment should inject retrieved continuation representations into the hidden state and let a gate suppress poor matches.


## 2026-12-10 — Natural-text retrieval LM transfer on Alice V01

- **Question:** Does training-only causal byte retrieval transfer from Tiny Shakespeare to a second prose source, and does a learned interpolation gate beat fixed weights?
- **Dataset:** Project Gutenberg ebook #11, *Alice’s Adventures in Wonderland*, UTF-8 body with wrapper lines removed; local provenance and licensing note in `datasets/generated/alice_byte/README.md`. Chronological 90/10 split; training-only order-4 index. Five fresh paired seeds (1801, 1807, 1813, 1819, 1821), same 24-hidden GRU and 120-step schedule as the Shakespeare screen. Evaluated 40 validation batches = 3,800 bytes per seed; the full held-out tail is about 15,110 bytes and was not evaluated.
- **Results (mean ± sample SD):** no retrieval NLL 3.2691 ± 0.0197, PPL 26.29, byte accuracy 15.72%; fixed λ=.20 NLL 2.2780 ± 0.0012; fixed λ=.93 NLL 1.5558 ± 0.0015; learned gate NLL 1.5433 ± 0.0047. Fixed .93 minus no retrieval −1.71331 ± 0.02083 nats/byte, 5/5 seeds. Learned gate minus fixed .93 −0.01250 ± 0.00532, 5/5. Retrieval coverage 94.8%, top-1 63.0%.
- **Cost:** mean train time 4.98s plain vs 25.66s fixed .93 (~5.2×); validation throughput 29,146.6 vs 7,508.3 bytes/s (~3.9× slower); order-4 index 139,021 observations, 17,548 contexts, measured RSS delta 7.16 MB (allocator-dependent). The retrieval routes improve NLL but lose efficiency at this scale.
- **Hypothesis status:** broad retrieval benefit transferred. Learned gate outcome is corpus-sensitive: it was marginally worse than fixed .93 on Shakespeare V02 (+0.00306 ± 0.00236) but modestly better here. Do not treat five seeds or the partial validation slice as a general result. No new computational neuron was demonstrated; the measured GRU-with-external-memory beats the plain GRU on NLL for this setup, not on end-to-end efficiency or established language-model benchmarks.
- **Failure and recovery:** first runner completed all 20 trainings and saved checkpoints, then stopped at report generation because config omitted the primary paired route. Added the missing pair; reevaluated all saved checkpoints, retained training durations from run output, and finalized raw/report/plot. No training was rerun. Runner should validate paired keys before costly training and append rather than overwrite its leaderboard.
- **Artifacts:** report `experiments/milestone_08/NATURAL-TEXT-RETRIEVAL-LM-ALICE-TRANSFER-V01_20261210_130456.md`; raw and plot with matching stem; config `experiment_configs/natural_text_retrieval_lm_alice_transfer_v01.json`; dataset notes in `datasets/generated/alice_byte/README.md`.
- **Next:** preflight runner configs, make leaderboard cumulative, evaluate full validation and another corpus, then test a variable-order/backoff index with identical fixed/gated routes and full lookup cost accounting.


## 2026-12-10 — Full Alice holdout and Frankenstein transfer V01

- **Question:** Does retrieval hold up over the complete Alice validation tail, and does the learned gate advantage transfer to a third prose source?
- **Alice full-holdout check:** evaluation-only; reused the five checkpoints from Alice transfer V01 (not independent training). Scored 15,200 of 15,448 held-out bytes/seed (98.4%); the evaluator emits 95 targets per 96-byte stride, skipping boundary bytes and the final remainder. Plain GRU NLL 3.2567 ± 0.0194; fixed λ=.93 1.6439 ± 0.0019; learned gate 1.6256 ± 0.0056. Fixed .93 minus plain −1.61282 ± 0.02093; learned minus fixed .93 −0.01836 ± 0.00652, both in all 5 seeds. Compared with the earlier partial slice, the retrieval gain is smaller over the full tail but remains large; the learned-gate margin remains modest.
- **Frankenstein corpus:** Project Gutenberg ebook #84; UTF-8 cleaned body, chronological 90/10 split, training-only order-4 memory, 42,370 of 42,890 validation bytes/seed (98.8%; the stride skips boundary bytes and the final remainder); see `datasets/generated/frankenstein_byte/README.md`. Five new seeds (1901, 1907, 1913, 1919, 1921), 24-unit GRU, 120 steps, batch 16, context 96, lr .001.
- **Results (mean ± sample SD):** plain GRU NLL 3.1535 ± 0.0255; fixed λ=.20 2.2762 ± 0.0116; fixed λ=.93 1.5358 ± 0.0008; learned gate 1.5390 ± 0.0023. Fixed .93 vs plain paired −1.61768 ± 0.02601 (5/5). Learned minus fixed .93 +0.00321 ± 0.00247 (worse 5/5). Retrieval coverage 97.9%; top-1 56.8%.
- **Hypothesis status:** retrieval NLL improvement transfers again to a third small prose corpus, now with the full holdout evaluated. Learned gating did not generalize: it beat fixed .93 on full Alice checkpoints but lost on Shakespeare V02 and all Frankenstein seeds. Mean gates stayed near .92-.93; no reliable quality-aware suppression is established.
- **Efficiency:** Frankenstein fixed .93 averaged 41.26s training vs 6.74s plain GRU (~6.1×), validation throughput 4,514 vs 19,211 bytes/s (~4.3× slower), and measured index RSS delta 11.32 MB. The learned gate was slower still in this run. Retrieval improves NLL but not end-to-end efficiency at this scale. Timing has CPU run-to-run variability; use as measured single-run context, not a hardware-general claim.
- **Artifacts:** Alice full-validation report/raw/plot `NATURAL-TEXT-RETRIEVAL-LM-ALICE-FULL-VALIDATION-V01_20261210_132443`; Frankenstein report/raw/plot `NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-TRANSFER-V01_20261210_132508`; new config `experiment_configs/natural_text_retrieval_lm_frankenstein_transfer_v01.json`; Frankenstein corpus provenance in its dataset README.
- **Next:** fix evaluation stride to score every byte, then investigate variable-order/backoff retrieval and faster data structures under exhaustive holdouts. Primary criterion should include NLL and end-to-end throughput/RAM; if retrieval gains remain only by spending 4–7× compute, it is not an efficiency improvement.
## 2026-12-11 — Natural-text retrieval exhaustive-holdout recheck V01

- **Question:** Did the retrieval NLL result persist after fixing the validation window stride to score every byte?
- **Method:** Reused saved five-seed Alice and Frankenstein checkpoints from their original runs; no training was repeated. Changed validation starts to stride by 95 targets for a 96-byte input window. Adjusted final partial windows so input and target sequences have equal lengths. Rebuilt each order-4 index from training bytes only and preserved causal validation prefixes. Scored every target except the first validation byte, which has no preceding validation context.
- **Results:** Alice evaluated 15,447/15,447 scorable bytes per seed. Fixed λ=.93 NLL 1.6467 ± 0.0021 vs no-retrieval 3.2602 ± 0.0185; paired gain −1.61348 ± 0.02004 nats/byte, 5/5. Learned gate was 1.6280 ± 0.0058, beating fixed .93 by 0.01876 ± 0.00654, 5/5. Frankenstein evaluated 42,889/42,889 bytes per seed. Fixed .93 NLL 1.5351 ± 0.0007 vs no-retrieval 3.1536 ± 0.0257; paired gain −1.61851 ± 0.02621, 5/5. Learned gate was 1.5384 ± 0.0023, losing to fixed .93 by 0.00323 ± 0.00245, 5/5.
- **Efficiency:** Alice full-tail validation throughput averaged 15,863 B/s without retrieval and 5,580 B/s fixed .93. Frankenstein averaged 21,317 B/s without retrieval and 4,931 B/s fixed .93. Single evaluation passes have timing noise, but the several-fold slowdown remains. No established language-model baseline was beaten on efficiency; this compares a GRU to the same GRU with external retrieval.
- **Interpretation:** Exhaustive scoring did not remove the large NLL advantage on either corpus. The learned gate remains inconsistent across corpora. This is a corrected reanalysis of existing seeds, not an independent replication. It is neither a neuron result nor an efficiency improvement.
- **Failure/fix:** The first exhaustive pass exposed unequal input/target lengths in the last partial window and failed before completing. Updated the shared window helper to align partial inputs and targets; rerun completed all 40 route/seed evaluations. The stride fix in the runner was already present as a workspace change and was preserved.
- **Artifacts:** `experiments/milestone_08/NATURAL-TEXT-RETRIEVAL-LM-EXHAUSTIVE-HOLDOUT-RECHECK-V01.md`; raw records in matching `results/raw/`; re-evaluator `scripts/reevaluate_natural_text_retrieval_full_holdouts_v01.py`; shared runner/window helper `scripts/run_natural_text_gated_retrieval_lm_v01.py`.
- **Next:** profile exact order-4 lookup; remove avoidable per-position copies and conversion overhead or implement a packed-key/cache layout. Compare on the fixed Frankenstein split and same five seeds/routes. Require lower NLL to remain while end-to-end time and RSS improve. Test variable-order/backoff after profiling, since exact-order coverage is already 98% and backoff may increase cost without enough quality gain.

## 2026-12-11 — Packed exact retrieval index, fresh-seed confirmation V01

- **Question/hypothesis:** Can packed four-byte context keys and NumPy feature writes preserve exact retrieval behavior while reducing lookup/training/evaluation time and memory?
- **Implementation:** Added `PackedNgramIndex` alongside the preserved tuple/Counter implementation. It encodes order-4 keys into a 32-bit Python integer, subtracts the current training target without copying the `Counter`, computes the same normalized next-byte distribution and four retrieval statistics, and fills NumPy arrays before conversion to Torch tensors. Feature parity was checked on the exact same 1,520 query positions: distributions and statistics matched within `rtol=1e-6`, `atol=1e-7`. Five timing repeats averaged 0.2394 ± 0.0337 s for tuple/Counter and 0.01562 ± 0.00127 s packed/NumPy (about 15.3× for this feature batch). The one index build took 0.237s tuple and 0.721s packed in the isolated benchmark; process RSS deltas were 10.36 and 6.67 MB respectively (allocator-sensitive).
- **Discovery run:** Same Frankenstein split and prior five seeds [1901, 1907, 1913, 1919, 1921], same model/schedule/routes and exhaustive holdout. NLL was unchanged from prior run. Fixed .93 averaged 7.94s model training plus 0.65s index build, 16,367 B/s, 3.77 MB estimated index payload, and 10.05 MB RSS delta. The tuple baseline had 41.26s training, 4,514 B/s, 4.48 MB estimated payload and 11.32 MB RSS delta. These discovery timings were encouraging but required new seeds.
- **Fresh paired confirmation:** Five seeds [2003, 2009, 2011, 2017, 2027], paired tuple and packed runs, identical 90/10 chronological split, hidden-24 GRU, 120 steps, batch 16, context 96, routes, optimizer, and exhaustive 42,889-byte holdout. Fixed .93 NLL was exactly identical at 1.53486 ± 0.00071 for both implementations, all five paired differences exactly zero. Including index build, training was 34.11s tuple vs 8.70s packed (3.92× faster). Validation throughput was 4,975 ± 446 vs 16,329 ± 1,091 B/s (3.28×). Estimated index size was 4.48 vs 3.77 MB (16% smaller); measured RSS delta was 11.44 vs 10.09 MB (~12% smaller, allocator effects apply). On these seeds learned gate minus fixed .93 was +0.00220 ± 0.00256 nats/byte, worse on four of five seeds, again not a general gate gain.
- **Hypothesis status:** Supported on Frankenstein CPU runs. Packed keys and NumPy writes preserve all measured outputs and produce a large end-to-end speedup; index construction is a little slower but negligible relative to original lookup/training cost. The lower memory estimate is partly formula-based; measured RSS delta improvement is modest and allocator-dependent. This is an index implementation optimization, not a new neuron representation. Fixed retrieval improves NLL over plain GRU but still uses external memory. No cross-corpus efficiency claim yet.
- **Next:** fresh paired Alice comparison to check transfer of speed/memory advantage with a different context distribution. If it holds, set packed index as default and then test variable-order/backoff while tracking NLL and cost.
- **Artifacts:** feature profile `scripts/benchmark_natural_text_index_implementations_v01.py`; runners/configs `scripts/run_natural_text_gated_retrieval_lm_v01.py`, `experiment_configs/natural_text_retrieval_lm_frankenstein_{tuple_index_fresh,packed_index_fresh}_v01.json`; report `experiments/milestone_08/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-PACKED-INDEX-CONFIRM-V01.md`; discovery report/raw/plot at matching `PACKED-INDEX-V01_20261211_111701` stem; paired fresh raw records at tuple `...TUPLE-INDEX-FRESH-V01_20261211_112137` and packed `...PACKED-INDEX-FRESH-V01_20261211_113319`.

## 2026-12-11 — Packed exact retrieval index transfer to Alice V01

- **Question:** Does the packed-key index cost reduction observed on Frankenstein transfer to a second corpus with a shorter training split and different context distribution?
- **Design:** Five fresh paired seeds [2101, 2107, 2111, 2113, 2129]; identical Alice chronological 90/10 split, byte-GRU (hidden 24), 120-step schedule, context 96, training and exhaustive 15,447-byte holdout. Compared no retrieval and fixed λ=.93 using tuple/Counter versus packed integer/NumPy lookup. No learned gate; it had failed to transfer consistently in the previous corpus study.
- **Results:** NLL was exactly equal between index representations for each route/seed. Fixed .93: 1.64874 ± 0.00038 for both, paired differences zero 5/5; no-retrieval: 3.28881 ± 0.02562 for both. Fixed retrieval beat no retrieval within both implementations, mean NLL difference −1.64007 nats/byte, 5/5 (identical paired task outputs).
- **Efficiency:** Fixed .93 mean training was 31.02s tuple vs 8.80s packed; including build (0.086s vs 0.171s) gives 31.10s vs 8.97s, 3.47× faster. Full-tail throughput was 5,334 ± 825 vs 15,633 ± 3,659 B/s (2.93×; CPU timing varies). Estimated index payload declined 2.79 to 2.30 MB (17.7%); measured RSS delta declined 7.09 to 6.14 MB (~13%, allocator-dependent).
- **Interpretation:** Confirms on Alice that packed key/feature construction preserves exact model predictions and lowers cost. Along with the Frankenstein fresh-seed comparison, the implementation improvement transfers across two small prose corpora on CPU. This is an external-index implementation optimization, not a new neuron or a general LM win. The retrieval-augmented GRU still trades extra index memory and compute for lower NLL than the matched plain GRU.
- **Next:** test variable-order/backoff against packed exact-order retrieval on Frankenstein with full holdout and five seeds; include plain GRU, and retain backoff only if quality improves without losing the end-to-end cost benefit.
- **Artifacts:** configs `experiment_configs/natural_text_retrieval_lm_alice_{tuple_index_fresh,packed_index_fresh}_v01.json`; individual reports/raw/plots `NATURAL-TEXT-RETRIEVAL-LM-ALICE-{TUPLE,PACKED}-INDEX-FRESH-V01`; paired report/raw `experiments/milestone_08/NATURAL-TEXT-RETRIEVAL-LM-ALICE-PACKED-INDEX-CONFIRM-V01.md`, `results/raw/NATURAL-TEXT-RETRIEVAL-LM-ALICE-PACKED-INDEX-CONFIRM-V01.json`; comparison runner `scripts/compare_natural_text_index_alice_fresh_v01.py`.

## 2026-12-11 — Packed variable-order byte-context fallback, three-corpus screen

- **Question/hypothesis:** When no four-byte-context evidence remains, will falling back to the longest available 3-, 2-, then 1-byte context improve next-byte probabilities while keeping the packed-index cost usable?
- **Implementation:** Added `PackedBackoffNgramIndex`, retaining the exact order-4 table and adding separate packed tables for orders 1–3. At training positions, the current target occurrence is subtracted at each candidate order; the first context with residual support is used. Validation remains causal and indexes training bytes only. The byte GRU and fixed interpolation weight λ=.93 are unchanged. Fallback use is recorded separately.
- **Frankenstein:** five fresh paired seeds [2201, 2203, 2207, 2213, 2221]; full 42,889-byte holdout/seed. Backoff minus exact-order NLL = −0.03121 ± 0.00061 nats/byte, 5/5; means 1.50380 ± 0.00040 vs 1.53501 ± 0.00094. Backoff used 2.05% of validation positions and raised retrieval coverage from 97.95% to 100%. Index build 1.56s, estimated payload 5.43 MB, measured RSS delta 13.28 MB. Backoff throughput 15,899 B/s vs exact route in the same run 14,986 B/s; timing is noisy and both routes share the larger built index.
- **Alice transfer:** five fresh paired seeds [2301, 2303, 2309, 2311, 2317]; full 15,447-byte holdout/seed. Paired gain −0.06899 ± 0.00128, 5/5; means 1.57865 ± 0.00058 vs 1.64764 ± 0.00130. Fallback used 5.85%; coverage rose 94.15%→100%. Index build 0.53s, estimated payload 3.59 MB, RSS delta 8.82 MB. Backoff throughput was 17,122 B/s vs 12,415 exact route within the run, with substantial CPU timing variation.
- **Tiny Shakespeare third-corpus screen:** five fresh paired seeds [2401, 2407, 2411, 2417, 2423]; full 111,539-byte holdout/seed. Paired gain −0.03201 ± 0.00059, 5/5; means 1.73413 ± 0.00146 vs 1.76614 ± 0.00200. Fallback used 4.20%; coverage rose 95.80%→100%. Index build 5.47s, estimated payload 10.38 MB, RSS delta 24.07 MB. Throughput was lower for backoff than exact in this run (12,607 vs 14,004 B/s); training also ran slower (11.85 vs 10.15 s), showing the cost is corpus/run dependent.
- **Interpretation:** Quality gain transferred to all three corpora with consistent seed-paired effects; exact-match top-1 accuracy can dip slightly while NLL improves because fallback probability is better calibrated for the missing-context positions. This is a promising retrieval policy improvement over the matched exact-order GRU+index route. It is not a neuron architecture result or a measured efficiency improvement over plain GRU. Backoff adds storage: measured index RSS deltas 8.82–24.07 MB across these corpora, and timing gains were mixed. The tuple→packed index speedup remains a separate implementation result confirmed on Frankenstein and Alice.
- **Hypotheses that failed/limitations:** The expectation that fallback would have negligible cost is not established; Shakespeare showed lower throughput and higher training time than the exact route. The learned quality gate remains unsupported as a general improvement. All corpora are small books with chronological splits; no external-domain language-model comparison or GPU measurement was run.
- **Next:** fresh-seed order-3-only ablation against full 4→3→2→1 fallback on Frankenstein. Preserve exact order-4 and plain-GRU controls. Test whether shorter orders 2 and 1 add enough NLL improvement to justify their build/memory cost.
- **Artifacts:** Frankenstein report/config/raw/plot with ID `NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-PACKED-BACKOFF-V01_20261211_114932`; Alice `...ALICE-PACKED-BACKOFF-V01_20261211_115331`; Shakespeare `...SHAKESPEARE-PACKED-BACKOFF-V01_20261211_115659`; runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`.

## 2026-12-11 — Order-3-only backoff ablation V01

- **Question/hypothesis:** Does the order-3 fallback table capture most of the 4→3→2→1 quality gain, making order-2 and order-1 tables unnecessary?
- **Design:** Two packed-index configurations on identical fresh Frankenstein seeds [2601, 2603, 2607, 2611, 2617]. Both used plain GRU, exact order-4 λ=.93, and fallback λ=.93 routes; same 90/10 chronological split, hidden size 24, 120 updates, batch 16, context 96, and exhaustive 42,889-byte holdout. Full route stores orders 1–3; ablation stores only order 3. Results were aggregated by seed from preserved raw records.
- **Quality:** Full backoff NLL 1.50398 ± 0.00057; order-3-only 1.50894 ± 0.00032. Paired order3-minus-full +0.00497 ± 0.00033 nats/byte, worse on all five seeds. Exact order-4 control was 1.53526 in both runs. Order-3-only retains 84.1% of the full backoff paired gain over exact order-4 (−0.02631 vs −0.03128). Coverage: 99.71% order-3-only vs 100% full; fallback usage 1.75% vs 2.05%.
- **Cost:** Order-3-only index build 1.06s vs 3.17s full; estimated payload 5.07 vs 5.43 MB; measured RSS delta 12.48 vs 12.89 MB (~0.41 MB reduction, allocator-dependent). Including build time, the backoff route was about 10% faster end-to-end under these runs; full-holdout throughput was similar (15,490 vs 15,217 B/s). Run ordering/system load affects timing.
- **Decision:** Keep full order-4→3→2→1 backoff as the quality-focused candidate. Keep order-3-only as a compact, faster-build alternative with a small but consistent NLL penalty. The order-2 and order-1 tables deliver a measurable 0.005 nats/byte in this corpus for modest extra index bytes. This remains an external-memory language-model result, not a new neuron architecture.
- **Next:** replicate full versus order-3-only on Alice with five fresh seeds, where the backoff route covers more validation positions (5.85% in prior runs). Retain full-holdout, exact order-4, and plain GRU controls.
- **Artifacts:** configs `experiment_configs/natural_text_retrieval_lm_frankenstein_backoff_{full_fresh,order3_fresh}_v01.json`; source runs `NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-BACKOFF-FULL-FRESH-V01_20261211_121105` and `...BACKOFF-ORDER3-FRESH-V01_20261211_121353`; report/raw `experiments/milestone_08/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-BACKOFF-ORDER3-ABLATION-V01.md`, `results/raw/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-BACKOFF-ORDER3-ABLATION-V01.json`; comparison script `scripts/compare_natural_text_backoff_order_ablation_v01.py`.

## 2026-12-11 — Order-3-only fallback transfer to Alice V01

- **Question:** Does order-3-only fallback retain full 4→3→2→1 fallback quality and memory/build savings on a second corpus with more missing exact-order contexts?
- **Design:** Fresh paired seeds [2701, 2707, 2711, 2713, 2719], Alice chronological split, same small GRU, training schedule, λ=.93, full validation tail, and plain/exact/backoff routes. Compared full lower-order tables against order-3 only.
- **Results:** Full fallback NLL 1.57679 ± 0.00135; order-3-only 1.59140 ± 0.00193. Paired order3-minus-full +0.01462 ± 0.00069 nats/byte, worse 5/5. Order-3-only retained 78.9% of full's gain over exact order-4 (−0.05450 vs −0.06911). Coverage was 98.56% order-3-only vs 100% full; fallback use 4.42% vs 5.85%.
- **Cost:** Order-3-only build 0.382s vs 0.623s full; estimated payload 3.27 vs 3.59 MB (8.8% smaller); measured RSS delta 8.20 vs 8.57 MB (allocator-sensitive). Validation throughput varied: mean 14,444 B/s order-3-only vs 15,631 B/s full. Across five seeds the measured performance cost was not stable enough for a strong speed claim.
- **Decision:** Along with Frankenstein (order-3-only NLL penalty +0.00497), Alice confirms that orders 2 and 1 matter for NLL, especially where exact contexts are missing more often. The 0.37 MB measured RSS reduction and 0.32 MB estimated payload reduction are small relative to the quality penalty. Keep full backoff as the quality candidate; do not globally replace with order-3-only.
- **Next:** compact the full set of lower-order counts instead of dropping orders. Compare a flat sparse byte/count array representation against the Counter tables with feature parity, then measure build, throughput and RSS on these two corpora.
- **Artifacts:** configs `experiment_configs/natural_text_retrieval_lm_alice_backoff_{full_fresh,order3_fresh}_v01.json`; run IDs `NATURAL-TEXT-RETRIEVAL-LM-ALICE-BACKOFF-FULL-FRESH-V01_20261211_121917` and `...BACKOFF-ORDER3-FRESH-V01_20261211_122142`; comparison report/raw `experiments/milestone_08/NATURAL-TEXT-RETRIEVAL-LM-ALICE-BACKOFF-ORDER3-ABLATION-V01.md`, matching raw JSON; aggregation script `scripts/compare_natural_text_backoff_order_alice_v01.py`.



## 2026-12-11 — Flat sparse full-backoff representation V01

- **Question/hypothesis:** Can byte/count arrays and packed context keys retain full order 4→3→2→1 retrieval quality while reducing index cost?
- **Design:** Counter-backed reference vs `PackedFlatBackoffIndex` on Frankenstein and Alice, identical five-seed sets, same routes and exhaustive holdouts. Feature parity checked with backoff and target-exclusion on/off.
- **Result:** Feature tensors matched exactly (max absolute difference 0); all five per-seed NLLs and coverage values matched on both corpora.
- **Cost:** Estimated payload Frankenstein 5.43→5.01 MB (−7.7%), Alice 3.59→3.79 MB (+5.4%). RSS delta Frankenstein 13.11→18.08 MB and Alice 8.57→13.28 MB. Build time Frankenstein 1.780→1.603s (−9.9%); Alice .623→.625s (unchanged). Throughput is inconclusive because of run-order/system-load variation. The temporary all-orders Counter build likely raised peak RSS.
- **Decision:** Do not claim flat V01 as a memory optimization. Keep Counter as reference and preserve flat prototype. Exact functionality hypothesis supported; storage efficiency hypothesis failed.
- **Next:** implement order-by-order streaming construction and scalar packed metadata, then compare peak RSS in fresh subprocesses and isolated lookup throughput before full training.
- **Artifacts:** configs `experiment_configs/flat_frankenstein_v01.json`, `experiment_configs/flat_alice_v01.json`; paired raw runs `NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-FLAT-BACKOFF-PAIRED-V01_20261211_123307` and `...ALICE-FLAT-BACKOFF-PAIRED-V01_20261211_123616`; comparison `experiments/milestone_08/NATURAL-TEXT-RETRIEVAL-LM-FLAT-BACKOFF-REPRESENTATION-COMPARE-V01.md` and matching raw JSON.


## 2026-12-11 — Flat-index accounting correction and V02 screen

- **Correction:** runner added shorter-order metadata twice when an index exposed `estimated_payload_bytes`. Corrected flat V01 payload estimates are 3.624 MB (Frankenstein) and 2.585 MB (Alice), down 33.3% and 28.0% vs Counter estimates. Historical raw JSON fields and leaderboard entries were corrected with explicit `data_correction` notes; model metrics, timings, and RSS were untouched.
- **V02 change:** preserve V01; V02 builds each n-gram order independently, drops temporary Counters, and packs (offset, length, total) into one integer. Runner now avoids double-counting lower tables for indexes that report their own payload.
- **Index-only screen:** one fresh subprocess per corpus/index, RSS sampled every 5ms. Counter vs V02 peak RSS delta was 13.32 vs 14.24 MB on Frankenstein and 9.15 vs 9.13 MB on Alice. Payload estimates were 5.43 vs 4.03 MB and 3.59 vs 2.88 MB. V02 matched Counter features and backoff hit counts on sampled Frankenstein positions across exact/backoff and exclusion on/off. Timing is exploratory due sampler overhead and one sample per condition.
- **Decision:** V02 merits isolated lookup benchmarking, not a general efficiency claim. Repeat memory/build measurements and alternate lookup timing before full model training.
- **Artifacts:** `scripts/benchmark_flat_backoff_indexes_v02.py`; raw `results/raw/NATURAL-TEXT-RETRIEVAL-LM-FLAT-BACKOFF-INDEX-SCREEN-V02.json`; comparison report `experiments/milestone_08/NATURAL-TEXT-RETRIEVAL-LM-FLAT-BACKOFF-REPRESENTATION-COMPARE-V01.md`.


## 2026-12-11 — Repeated V02 build and alternating lookup benchmark

- **Question:** Does order-by-order flat V02 reproducibly reduce index memory without unacceptable lookup regression?
- **Design:** Three fresh-process builds per corpus/index, 20 ms peak RSS sampling, plus six warmed deterministic shuffled-order lookup repeats at 1,200 positions per corpus. Feature parity checked for exact/backoff with exclusion on/off.
- **Results:** V02 peak RSS delta was 13.52 MB vs Counter 13.41 MB on Frankenstein and 9.12 vs 9.14 MB on Alice. Estimated payload was 4.03 vs 5.43 MB and 2.88 vs 3.59 MB. V02 build averaged 1.438±0.119 vs 2.024±0.678s on Frankenstein; Alice .689±.081 vs .525±.009s. V02 backoff throughput was 10.3% lower on Frankenstein and 13.4% lower on Alice; exact-only was 6.0% and 11.4% lower. Feature outputs matched exactly in all checks.
- **Decision:** V02 improves payload accounting and keeps peak RSS near baseline, but its slower lookup prevents an efficiency claim. Defer Alice LM training.
- **Next:** profile feature generation and try a count-slice optimization; repeat alternating lookup before model-level evaluation.
- **Artifacts:** `scripts/repeat_benchmark_flat_backoff_v02.py`, `results/raw/NATURAL-TEXT-RETRIEVAL-LM-FLAT-BACKOFF-INDEX-REPEAT-V02.json`, and `experiments/milestone_08/NATURAL-TEXT-RETRIEVAL-LM-FLAT-BACKOFF-INDEX-REPEAT-V02.md`.


## 2026-12-11 — V02 feature-generation profile

- **Question:** Why is the flat V02 lookup path slower despite comparable memory and identical features?
- **Method:** cProfile on three calls over 5,000 Frankenstein positions, Counter reference then V02; warm-up call excluded from profile.
- **Observation:** Counter took 0.219s cumulative (0.073s/call), V02 0.227s (0.076s/call) under the profiler. Both spent nearly all time inside per-position feature generation. Across 15,000 positions, `max` ran 118,239 times, `math.log` 115,878 times, and packed key generation 15,000 times. Profile overhead makes absolute times unsuitable, but the dominant work is the same for both indices; flat storage does not remove the inner-loop entropy/top-1 calculations.
- **Hypothesis for next cycle:** Precomputing entropy and top-1 share per context could reduce validation lookup work, while the training path with target exclusion must continue computing adjusted statistics dynamically. Measure added index memory against lookup speed and verify feature/NLL parity.
- **Decision:** Do not launch Alice LM training with V02 yet; its lookup regression remains and there is no LM-level question that requires another run at this stage.
## 2026-12-11 — Cached validation entropy/top-1 statistics V01

- **Question/hypothesis:** Can cached per-context entropy and top-1 share remove repeated scalar calculations during validation lookup while retaining exact training-time target exclusion?
- **Implementation:** Added `PackedFlatBackoffIndexV03` over V02. Build caches `(entropy, top1_share)` by context for each order. No-exclusion lookup uses cached statistics; `exclude_current=True` delegates to V02's dynamic path.
- **Design:** Seven alternating timing repeats over 4,000 evenly spaced validation positions per corpus, on Frankenstein and Alice, with exact order-4 and 4→3→2→1 backoff. Compared V02 and V03. Also checked 1,500 sampled training positions/corpus with target exclusion.
- **Results:** Distributions and statistics matched exactly (max absolute error 0) for all validation routes; target-exclusion features also matched exactly. V03 throughput was 1.35–1.38× V02 across the four corpus/route combinations. Build overhead was ~0.04–0.06 s. Estimated additional payload was 1.19 MB Alice and 1.64 MB Frankenstein, assuming 48 bytes per cached context.
- **Hypothesis status:** Lookup-speed hypothesis supported in isolated feature-generation timing on both corpora. Actual RSS and end-to-end language-model performance remain unmeasured. Python dictionary overhead may make the payload estimate optimistic.
- **Decision:** Keep V03 experimental; do not switch default until fresh-process peak RSS and model-level inference cost are measured.
- **Next:** repeated fresh-process RSS comparison V02/V03. Continue to full-tail inference evaluation only if memory impact is acceptable.
- **Artifacts:** implementation in `scripts/run_natural_text_gated_retrieval_lm_v01.py`; runner `scripts/benchmark_cached_validation_stats_v01.py`; report `experiments/milestone_08/NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-STATS-V01.md`; raw result `results/raw/NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-STATS-V01.json`.

## 2026-12-11 — Cached validation statistics: fresh-process RSS and exhaustive holdout

- **Question:** Does V03's lookup speedup persist on full held-out tails, and what measured process-memory cost does its metadata add?
- **RSS design:** Five fresh subprocesses per corpus/index; module and source data loaded before baseline; 5 ms RSS sampling during build.
- **RSS results (mean ± SD):** Frankenstein V02 11.05 ± 0.73 MB peak RSS delta, V03 13.20 ± 0.62 MB (+2.15 MB); Alice V02 7.66 ± 0.78 MB, V03 8.53 ± 0.08 MB (+0.86 MB). Build time: Frankenstein 1.034 vs 1.044 s; Alice 0.398 vs 0.482 s.
- **Full-tail design:** Seven alternating repeats, all 42,886 eligible Frankenstein and 15,444 Alice validation positions; exact order-4 and full backoff routes.
- **Full-tail results:** V03/V02 speed ratios were 1.46× and 1.44× on Frankenstein exact/backoff, and 1.36× and 1.39× on Alice. Feature distributions and statistics matched exactly across all held-out positions.
- **Interpretation:** Cached metadata reduces isolated index feature time with a modest but measurable RSS increase on both corpora. It is not yet an end-to-end LM efficiency result. Project's default Python 3.13 lacks PyTorch, preventing model/checkpoint evaluation; do not claim NLL parity beyond feature parity or switch the default index.
- **Next:** locate/use a project interpreter with PyTorch and compare V02/V03 with identical trained checkpoints, exhaustive heldout NLL, end-to-end throughput, and process RSS. If unavailable, configure the documented CPU environment before proceeding.
- **Artifacts:** runners `scripts/benchmark_cached_validation_rss_v01.py` and `scripts/benchmark_cached_validation_fulltail_v01.py`; raw JSON under matching experiment IDs; reports `experiments/milestone_08/NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-STATS-RSS-V01.md` and `...CACHED-VALIDATION-FULLTAIL-V01.md`.

## 2026-12-11 — Cached validation statistics V03, matched model-level evaluation

- **Question:** Does the index-only lookup improvement survive complete GRU evaluation?
- **Design:** Reused five saved fixed λ=.93 GRU checkpoints per corpus (Frankenstein seeds 2003–2027; Alice seeds 2101–2129). Compared V02/V03 on every eligible validation byte, exact order-4 and 4→3→2→1 backoff. Three alternating repeats per condition; no training. PyTorch 2.15.0+cpu, Python 3.11.18, 2 threads.
- **Results:** NLL was exactly identical per seed for V02 and V03 in all four corpus/route combinations. Mean paired throughput ratios V03/V02: Frankenstein exact 1.030 ± 0.091 (3/5 faster), Frankenstein backoff 1.069 ± 0.029 (5/5), Alice exact 1.070 ± 0.053 (5/5), Alice backoff 1.080 ± 0.108 (4/5). This is smaller than the 1.36–1.46× isolated feature-generation speedup. Separate fresh-process index-build RSS deltas: +2.15 MB Frankenstein, +0.86 MB Alice; end-to-end peak RSS not isolated in this run.
- **Interpretation:** Feature cache preserves outputs and modestly improves model-level evaluation speed in these reused checkpoint runs. Throughput is variable, especially exact Frankenstein and Alice backoff. The speed increase does not establish total system efficiency over plain GRU after index construction and RAM are included.
- **Decision:** Keep V03 experimental; V02 remains reference. Do not promote to default on these timings alone.
- **Next:** one independent fresh-process model-level timing/RSS reproduction with alternating implementation order; then stop micro-optimizing this retrieval index unless speed scales to matter. Return to representation research.
- **Artifacts:** runner `scripts/evaluate_cached_validation_model_v01.py`; raw `results/raw/NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-MODEL-V01.json`; report `experiments/milestone_08/NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-MODEL-V01.md`.

## 2026-12-11 — Cached validation statistics V03, independent-process reproduction

- **Question:** Does the V03 end-to-end speed effect reproduce when index construction and full model evaluation run in fresh isolated processes?
- **Design:** Three fresh-process paired replicates per corpus; index order alternated. Each process sampled RSS through build and full-tail evaluation, using five reused checkpoint seeds and three timing repeats per seed/route. Exact λ=.93 and 4→3→2→1 backoff λ=.93. CPU PyTorch 2.15.0+cpu, two threads; no training.
- **NLL:** V03 minus V02 was exactly zero on all 15 paired seed/runtime evaluations in each of four route/corpus combinations.
- **Throughput:** Frankenstein exact 1.121 ± 0.143 V03/V02, 14/15 faster; Frankenstein backoff 1.114 ± 0.102, 15/15; Alice exact 1.072 ± 0.073, 13/15; Alice backoff 1.060 ± 0.096, 12/15.
- **Peak RSS:** Full process delta V02→V03 was 20.27→21.84 MB Frankenstein (+1.58 MB) and 17.08→18.39 MB Alice (+1.31 MB). Mean build time increased 0.120 s and 0.060 s, respectively.
- **Decision:** Promote V03 as optional `packed_flat_backoff_v03` in the runner; keep V02 as default/reference. The evidence supports a modest, reproducible inference-speed tradeoff for extra process memory/build time. This is still external retrieval implementation work, not a new neuron representation or efficiency win over plain GRU.
- **Next:** Return to architecture research, prioritizing continual learning under distribution shift with matched recurrent/replay baselines; avoid further index micro-optimization unless a concrete bottleneck warrants it.
- **Artifacts:** runner `scripts/repeat_cached_validation_model_freshproc_v01.py`; raw result `results/raw/NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-MODEL-FRESH-PROC-V01.json`; report `experiments/milestone_08/NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-MODEL-FRESH-PROC-V01.md`.

## 2026-12-11 — M03 shifted relational replay V01

- **Question:** Under sequential changes to a shared key→value map, which online update method adapts to confirmed revisions while retaining unchanged facts under one-off conflicts?
- **Design:** Five seeds; six stages; 32 symbolic keys/12 values. Stage 1 introduces all keys with three noisy repeated observations. Each later stage revises 25% of keys with three observations and injects one contradictory observation into 10% of unchanged keys. Compare packed EDRN V0.4 (support 2), last-write, packed BRN V0.6 (.70/.20/.10 event priors), online one-hot MLP, and reservoir-replay MLP (128 examples). Exact symbolic keys isolate memory/update behavior from parser errors. Both MLPs take one optimizer step per event; replay includes one extra stored example in each update after buffer fill.
- **Results (late stages 4–6 first averaged within seed, mean ± sample SD across five seeds):** EDRN 95.2 ± 2.5% overall, 95.8 ± 3.3% stable retention, 93.3 ± 3.7% revision accuracy, ~530 B state. Last-write and BRN tied at 78.5 ± 4.3% overall, 73.3 ± 5.6% stable, 94.2 ± 2.3% revised. Online MLP 67.9 ± 3.1% overall; replay MLP 74.6 ± 5.4% overall, 73.1 ± 7.5% stable, 79.2 ± 5.1% revised. Replay increased stable retention over online MLP but was less accurate on revisions; it also used ~19.8 KB estimated model+buffer state and more examples/update.
- **Paired effect:** EDRN minus replay MLP late overall accuracy +20.6 ± 3.9 pp, positive 5/5. EDRN stable retention gain +22.8 ± 5.1 pp; revision accuracy +14.2 ± 7.6 pp, positive 5/5. Against last-write, EDRN gains 16.7 ± 3.6 pp overall and 22.5 ± 6.2 pp stable, while revised-key accuracy is essentially tied (−0.8 ± 4.6 pp).
- **Hypotheses:** Replay MLP improved late overall accuracy over online MLP, but its revision accuracy dropped as stale replay examples opposed new labels. EDRN's retention hypothesis is supported for this protocol. However, threshold 2 is aligned with the generated two/three-repeat revisions, so the main candidate gain may be protocol-specific. BRN V0.6 did not improve over last-write in this setting.
- **Correction/limitation:** Initial summary mistakenly treated 15 task×seed late observations as independent. Raw results are preserved; corrected processed data/report average stages within each seed and calculate SD across five seed means. This avoids pseudoreplication. The benchmark uses symbolic inputs, one task family, five seeds, and more examples per update for replay; it is not a standard public benchmark or language task.
- **Next:** vary valid revision support (single vs repeated confirmations), temporal spacing/interleaving, and noise to test whether EDRN's gain survives update schedules that do not match its support threshold. Keep matched model/data streams and fresh seeds.
- **Literature rationale:** Experience replay is an established continual-learning control for reducing forgetting ([NeurIPS 2019 paper](https://proceedings.neurips.cc/paper_files/paper/2019/hash/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Abstract.html)).
- **Artifacts:** runner `scripts/run_m03_shifted_relational_replay_v01.py`; analysis `scripts/analyze_m03_shifted_relational_replay_v01.py`; report `experiments/milestone_03/M03-SHIFTED-RELATIONAL-REPLAY-V01_V01.md`; raw and processed results under matching paths in `results/`.

## 2026-12-11 — M03 EDRN revision-confirmation and evidence-window sensitivity V01

- **Question:** Does packed EDRN's advantage survive changes to valid-revision evidence amount and temporal spacing?
- **Design:** Four matched schedule conditions, five seeds each, same per-seed underlying mapping trajectories/revision key sets and one-off conflict selections. EDRN support threshold 2; conditions were 1 confirmation/window 512, 2/window 512, 4/window 512, and 2/window 8. Same last-write, BRN V0.6, online MLP, and 128-sample reservoir replay controls; each model received the same event stream within a condition/seed. Late metrics aggregate stages 4–6 within seed, then across seeds.
- **Results:** With one confirmation, EDRN scored 35.0 ± 8.0% overall vs 81.7 ± 2.8% last-write/BRN (paired −46.7 ± 7.1 pp, 0/5 wins); revised-key accuracy was 9.2% vs 98.3%. With two confirmations/window 512, EDRN 91.5 ± 6.3% vs 77.7 ± 2.8% last-write/BRN (+13.7 ± 4.3 pp, 5/5). With four confirmations, EDRN 98.8 ± 1.7% vs 81.0 ± 3.9% (+17.7 ± 2.4 pp, 5/5). Two confirmations/window 8 reduced EDRN to 71.7 ± 12.5% vs 77.7 ± 2.8% (−6.0 ± 11.5 pp, 2/5 wins); compared to window 512, its EDRN score fell ~19.8 pp.
- **Hypothesis status:** EDRN's stable-write protection works when corroborating evidence is available within its window, but fixed support 2 creates severe plasticity failure when a true change is observed once and evidence-window sensitivity under interleaving. The V01 gain was schedule-dependent; no general continual-learning advantage established. The BRN and last-write controls tied on these streams. No literature-standard benchmark was run.
- **Decision:** Do not generalize the previous EDRN advantage. Treat fixed threshold/window as a tradeoff between noise resistance and adaptation speed.
- **Next:** design a reliability-aware evidence rule that can revise after a single high-confidence update but require corroboration for ambiguous/conflicting updates. Evaluate on these same matched schedules, add a confidence/likelihood ablation and fresh seeds, and account for compute/state. This tests a concrete architectural hypothesis rather than merely tuning the threshold per schedule.
- **Artifacts:** runner `scripts/run_m03_revision_confirmation_sweep_v01.py`; report `experiments/milestone_03/M03-REVISION-CONFIRMATION-SWEEP-V01_V01.md`; raw `results/raw/M03-REVISION-CONFIRMATION-SWEEP-V01_V01.json`; plot `results/plots/M03-REVISION-CONFIRMATION-SWEEP-V01_V01.svg`.

## 2026-12-11 — M03 EDRN V0.7 two-hypothesis posterior V01

- **Question:** Can a compact stable/candidate posterior retain uncertainty after an ambiguous single conflict while approaching full BRN forecasts at lower memory cost?
- **Representation:** V07 stores one stable value, one candidate, support, and first-candidate time per key. It reports `P(candidate)` from fixed odds: prior revision .25 vs false candidate .075, then multiplies by repeat likelihood .95 / false-repeat likelihood .05/11 for each additional matching event. It commits at posterior ≥.95. The confidence values are assumptions, not learned estimates.
- **Design:** Five paired seeds over four previous shift schedules (one, two, four confirmations; two confirmations/window 8). Shared per-seed streams. Compare V07 probabilities against BRN V0.6 full categorical beliefs, plus hard EDRN V0.4 and last-write. Score accuracy, Brier, NLL, 10-bin ECE, update time, and state. Late metrics average stages 4–6 inside seed before cross-seed summaries.
- **One-confirmation results:** V07 and last-write/BRN accuracy all 79.4%. V07 Brier 0.348 ± 0.069 vs BRN 0.323 ± 0.060 (paired V07−BRN +0.025 ± 0.013, worse 5/5); NLL 3.05 vs 1.31; ECE 0.061 vs 0.063. Against hard EDRN V0.4, V07's Brier improved −0.852 ± 0.063 (5/5), and ECE 0.061 vs 0.600. V07's soft candidate output captures uncertainty that hard EDRN discards, but it does not improve MAP accuracy over last-write/BRN.
- **Repeated-evidence results:** V07 Brier exceeded full BRN by +0.063 ± 0.016 for two confirmations, +0.055 ± 0.017 for four, and +0.091 ± 0.022 for window 8; worse in all five seeds for each. It had lower accuracy/Brier than hard EDRN on the two/four confirmation schedules when that threshold matched revisions. NLL also remained worse than full BRN.
- **Cost:** V07 state estimate 626 B vs BRN V0.6 1,753 B (~64% lower), and slightly above V0.4's 530 B. Lower categorical state trades away probability quality; no general dominance/Pareto win established.
- **Hypothesis status:** Partially supported against hard EDRN for single-observation ambiguity; failed against full BRN's forecast quality and failed under repeated evidence relative to hard EDRN. Fixed priors and false-candidate recurrence likely explain overconfident errors. This is a small symbolic benchmark, not language or broad continual-learning evidence.
- **Decision:** Keep V07 as an experimental compressed forecast candidate, not a replacement. Don't claim it matches full Bayesian beliefs.
- **Next:** test prior mismatch and recurring-noise schedules; measure whether performance degrades sharply when the hardcoded rates are wrong. If so, explore data-adaptive odds/decay, preserving the full posterior baseline.
- **Literature:** Probabilistic change-point methods maintain uncertainty over possible change times ([Adams & MacKay, 2007](https://www.cs.princeton.edu/~rpa/pubs/adams2007changepoint.pdf)); recent continual-learning calibration work treats forecast calibration as separate from accuracy ([CVPRW 2024](https://openaccess.thecvf.com/content/CVPR2024W/CLVISION/papers/Li_Calibration_of_Continual_Learning_Models_CVPRW_2024_paper.pdf)). V07 is a much simpler two-state approximation.
- **Artifacts:** architecture `architectures/experimental/event_driven_relational_v07_two_hypothesis.py` and `.md`; runner `scripts/run_m03_two_hypothesis_posterior_v01.py`; plot generator `scripts/plot_m03_two_hypothesis_posterior_v01.py`; report/raw/plot under matching `M03-TWO-HYPOTHESIS-POSTERIOR-V01_V01` names.



## 2026-12-12 — M03 V0.7 prior-shift sensitivity V02

- **Question:** Does the compact two-hypothesis posterior remain calibrated when the global revision rate changes or false reports recur?
- **Correction:** Initial V01 had no observations introducing the starting map. Its stable-key predictions therefore included uninitialized keys; preserve it as an invalid pilot and do not interpret its accuracy as memory performance. V02 initializes all 32 key/value pairs with one clean observation in task 1, before five revision/noise stages.
- **Design:** Five seeds; revision rates .10/.25/.40; independent stable-key noise or the base revision rate with three persistent false-report keys selected only among keys never revised. One observation per true revision; all methods receive identical events. Compare last-write, hard EDRN V0.4, rate-matched BRN V0.6, V0.7 fixed priors, and V0.7 with scenario-matched priors. Late-stage measures average tasks 4–6 within seed; report mean ± sample SD across five seeds.
- **Results:** Last-write, BRN, and both V0.7 versions have the same MAP accuracy within each scenario: 74.4% at low revision, 84.8% at base, 87.9% at high, and 90.6% for recurring noise. V0.7 rate matching improves Brier on low revision from .356 to .308 (paired −.047 ± .020, 5/5) and high revision from .263 to .232 (−.031 ± .005, 5/5), but BRN remains better (.301 and .214 respectively). At base, BRN Brier/NLL .253/.44; V0.7 .275/1.96. Under recurring noise, last-write Brier .188, BRN .251, V0.7 .256; BRN NLL 1.58 vs V0.7 2.76. V0.7 and BRN state estimates are ~626 B and ~1,753 B. Hard EDRN V0.4's fixed two-event threshold fails single-observation revisions.
- **Hypothesis status:** Partially supports that matching the revision prior sharpens V0.7's forecasts under rate shift. It does not beat the full BRN; repeated false evidence causes V0.7 to promote a false candidate. No established baseline beaten.
- **Decision and next:** keep V0.7 exploratory, not a replacement. Try V0.8 with online shared rate estimation and specifically guard against repeated reports that do not imply independent evidence. Compare against fixed V0.7, last-write, and the rate-matched BRN oracle on fresh seeds; no language claim.
- **Artifacts:** runner `scripts/run_m03_two_hypothesis_prior_shift_v02.py`; report/raw/plot under matching `M03-TWO-HYPOTHESIS-PRIOR-SHIFT-V02_V01` names. V01 pilot files remain preserved.


## 2026-12-12 — M03 online reliability transfer V01 (sparse conflict stream)

- **Question:** Do existing online-noise estimators and adaptive event memory transfer to V0.7 prior-shift cases?
- **Design:** Five fresh seeds; low/base/high change and independent/recurring noise cases; corrected startup mapping; all methods share events. Compared last-write, EDRN V0.4, BRN V0.6 fixed and oracle, BRN V0.7 noise grid, BRN V0.8 score-gradient, AEM V0.9, and EDRN V0.7 fixed/oracle. Adaptive Bayesian controls were given the true revision hazard and estimated noise.
- **Results:** On the conflict-only stream, grid BRN inferred noise near .55 across independent schedules while score-gradient inferred about .38–.43, far above generator rates. Both were much worse than rate-oracle BRN proper scores; AEM did not beat last-write. EDRN V0.7 fixed prior beat last-write Brier on low changes (paired −.196 ± .018, 5/5) and narrowly on base changes (−.017 ± .018, 4/5), with state 626 B vs 4,112 B; full BRN remained better.
- **Interpretation/limitation:** The stream only emitted revisions and noise after initialization, without ordinary stable observations. It did not contain enough repeat evidence for the adaptive noise models to identify their event mixture. This is a sampling limitation for rate adaptation, not a clean failure of the estimators.
- **Artifacts:** `scripts/run_m03_online_reliability_transfer_v01.py`; report/raw/plot `M03-ONLINE-RELIABILITY-TRANSFER-V01_V01`.

## 2026-12-12 — M03 online reliability transfer V02 (full coverage)

- **Change:** Repeated the adaptive model comparison on fresh seeds with one observation per key per stage, so stable keys provide ordinary redundant observations. No architecture changes.
- **Results:** BRN V0.7 noise grid estimated base independent noise .076 ± .003 vs generated .075, and matched oracle BRN Brier (.100 vs .100). At low change it matched oracle Brier (.092); at high change it trailed slightly (.115 vs .113). The grid method cost ~11.4 KB and ~0.0138 s per stream vs oracle BRN 1.75 KB and ~0.0019 s. Gradient BRN tracked noise but had worse base/high proper scores.
- **Candidate comparison:** Fixed-prior EDRN V0.7 beat last-write Brier on low and base independent-noise streams (paired −.067 ± .001 and −.021 ± .002, 5/5), with equal MAP accuracy and ~626 B vs ~4,112 B state; update/query time was about twice as high. Full BRN remained better on proper scores. EDRN V0.7 failed to improve high-change Brier, and recurring false reports remained difficult. AEM V0.9 did not outperform the established controls.
- **Decision:** A narrow proper-score/state advantage over last-write is reproducible on low/base schedules, but there is no overall baseline win. Continue as an experimental representation and challenge it with source-pattern variation and repeated-versus-independent corroboration.
- **Artifacts:** `scripts/run_m03_online_reliability_transfer_v02.py`, `scripts/plot_m03_online_reliability_transfer_v02.py`; report/raw/SVG under `M03-ONLINE-RELIABILITY-TRANSFER-V02_V01`.


## 2026-12-12 — M03 source-pattern transfer V01–V03

- **V01 question/design:** Test source-aware EDRN V0.5/V0.6 on the full-coverage stream with one-shot revisions; source 1 supplies stable facts, true revisions have a fresh source, independent noise has fresh IDs, persistent false reports use source 2. Five fresh seeds across low/base/high changes and recurrence.
- **V01 result:** Source-aware models had near-zero immediate revised-key accuracy because they correctly waited for a distinct corroborating source. This exposes latency under one-shot changes; it is not evidence that provenance helps immediate adaptation. The runner/report/raw/plot are preserved under `M03-SOURCE-PATTERN-TRANSFER-V01_V01`.
- **V02 design/result:** Added a second independent source confirmation to true revisions. Provenance V0.5 and reputation V0.6 reached 100% late accuracy and zero Brier under one-source persistent false reports, vs last-write/source-blind 90.6% and .188, 5/5 seeds. V0.5 used ~738 B; V0.6 used ~6–13 KB and showed no accuracy gain over V0.5. This result is conditional on the source pattern.
- **V03 collusion test:** Two identities alternated the same false value. Both V0.5 and V0.6 were fooled and fell to the same 90.6%/.188 as last-write. Different-source confirmation alone is insufficient; reputation's corroboration path also accepts unknown identities.
- **Hypothesis:** Source metadata helps under explicitly distinct reliable/false source patterns, but unweighted cross-source corroboration is vulnerable to collusion. No source IDs were inferred from content.
- **Artifacts:** V01/V02/V03 reports/raw/SVG and corresponding runners under `M03-SOURCE-PATTERN-TRANSFER-V0x_V01`; shared plotter `scripts/plot_m03_source_pattern_transfer.py`.

## 2026-12-12 — M03 trusted-source corroboration V07/V08

- **Hypothesis:** Requiring an established source to confirm a candidate will block colluding unknown IDs while retaining true changes confirmed by the established stable source.
- **V07 gate result:** Five fresh seeds; perfect late score across one-source recurrence and two-source collusion, plus low/base/high independent schedules. It stopped unknown identities from mutually confirming, but its reputation map stored transient source IDs, using roughly 5.9–11.9 KB.
- **V08 compact change:** Keep reputation only for IDs attached to stable relation slots; transient candidate sources cannot create trust records. This reduces memory growth to active stable sources.
- **V08 result:** Matched the V07 gate's 100% accuracy/zero Brier across every tested scenario, including collusion. State was ~1.6 KB vs ~6–12 KB for V07 gate and ~4.1 KB last-write. Runtime was ~0.0016 s vs ~0.00025 s for last-write, so it is still slower despite compact state. V0.5 remains smaller/faster but fails collusion.
- **Decision/limits:** Keep V0.8 as a source-aware candidate, not a general winner. It assumes explicit source IDs and that the established source remains reliable; source reversal has not been tested. The pattern supplies a known trusted source for true revisions and unknown sources for attacks.
- **Next:** Test reliability reversal/source turnover, including how many contradictory trusted confirmations are required to stop trusting a formerly reliable source. Preserve V0.5/V0.7/V0.8 and BRN/last-write controls.
- **Artifacts:** Architecture `architectures/experimental/edrn_source_reputation_v07_trusted_corroboration.py` and `...v08_compact_registry.py` with matching docs. Runners `scripts/run_m03_source_pattern_transfer_v04.py` and `_v05.py`; reports/raw/SVG under matching `M03-SOURCE-PATTERN-TRANSFER-V04/V05_V01` names.
## 2026-12-12 — M03 SGTM byte-generation V04 lexical bridge

**Question/hypothesis:** The byte decoder may fail to spell retrieved values because its learned memory-value embedding is not aligned with byte spelling. V04 initialized each value embedding as the mean of the corresponding answer-byte embeddings; random initialization was the matched control. Five fresh seeds compared direct, EDRN-random, SGTM-random, EDRN-lexical, and SGTM-lexical. Parser training and routes used matched data and 120 decoder updates per condition; generated answers had no answer-byte hints.

**Result:** Exact free-generation answer rates were 0.0% direct, 0.0% EDRN-random, 0.5% ± 1.12% SGTM-random, 0.0% EDRN-lexical, and 0.0% SGTM-lexical. The lone SGTM-random success was 2.5% on one seed; its paired lexical route scored zero. Lexical initialization changed mean answer NLL from 1.3421 to 1.3331 for EDRN and 1.3259 to 1.3259 for SGTM, with inconsistent per-seed effects and no exact-generation improvement. Prose perplexity was a side metric and does not show an LM gain. Each decoder had 77,568 parameters; peak process RSS was roughly 309–339 MB. Reported training wall time varies by route due CPU scheduling and is not treated as a compute-matched claim; update counts were matched.

**Hypothesis outcome:** Reject the mean lexical-embedding warm-start as a solution. It did not improve free generation and did not consistently improve teacher-forced NLL. The binding problem may be optimization/sample exposure or a weak memory-to-decoder conditioning path. V02/V03's repeated teacher-forced NLL effect still does not translate into useful generation: combined over ten seeds, SGTM-vs-EDRN answer NLL improves by 0.0213 ± 0.0081 nats/byte, while exact generation improves only 0.15 ± 0.34 pp (2/10 positive).

**Decision and next:** Preserve V04 as a negative result. Run a matched decoder training-dose sweep at 120/480/1200 updates for direct, EDRN-random, and SGTM-random, then diagnose whether exact answers emerge with more optimization. If a dose increase improves all routes similarly, improve the value-conditioned decoding interface; if only SGTM scales better, reproduce on fresh seeds before integration. No established baseline beaten on exact generation; no LM roadmap credit. Current estimate remains **41.5% (~42%) complete; 58.5% (~59%) remains**.

**Artifacts:** `scripts/run_m03_sgtm_byte_generation_v04.py`; `experiment_configs/m03_sgtm_byte_generation_v04.json`; `experiments/milestone_03/M03-SGTM-BYTE-GENERATION-V04_20261212_140749.md`; `results/raw/M03-SGTM-BYTE-GENERATION-V04_20261212_140749.json`.

## 2026-12-12 — M03 SGTM byte-generation V05 training-dose escalation

**Question:** Does the near-zero free generation at 120 updates reflect undertraining, and does SGTM's retrieved value route benefit from additional decoder optimization? Compared direct, EDRN V1.1, and SGTM V0.2 under identical 480-update decoder budgets on five paired seeds. Each route uses the same generated text facts/queries, trained fact/query parser, train/test episodes, answer and Tiny Shakespeare prose batches, and unconstrained greedy answer decoding without byte hints. Decoder size was 77,568 parameters.

**Results:** exact generated-answer rate was direct **7.0% ± 1.5%**, EDRN **16.1% ± 5.7%**, and SGTM **30.7% ± 5.5%**. SGTM beat EDRN on all five seeds; paired SGTM-minus-EDRN exact gain averaged **+14.6 pp** (range +5.5 to +22.0 pp). SGTM answer-byte NLL was **0.4026 ± 0.0193** vs EDRN **0.4226 ± 0.0128**, paired improvement 0.0200 nats/byte (positive all five seeds). Prose PPL was SGTM **9.043 ± 0.165**, EDRN **8.991 ± 0.171**, and direct **9.477 ± 0.150**: the memory-route difference is small and slightly favors EDRN, so this does not show improved general language modeling. Mean decoder training time was 80.5 s SGTM, 80.3 s EDRN, 70.3 s direct; update count, not wall time, was controlled. No explicit memory-byte accounting was captured.

**Interpretation:** Higher training dose resolves much of the earlier generation failure, so the 120-step null was substantially an undertraining artifact. At 480 updates, SGTM's selected retrieved value is more useful to this decoder than EDRN's on the tested synthetic stale-evidence workload. This is a strong controlled-task result and the first exact-generation improvement in this SGTM byte-generation sequence, but it is not yet independently replicated, and parser/date/source assumptions plus a finite value set limit scope.

**Decision/next:** Preserve and replicate with five fresh seeds at the same 480-update budget (V06). If it confirms, proceed to held-out lexical value spellings and query patterns, then test a natural-text LM integration; make no LM-roadmap increase based solely on synthetic answer slots. Current estimate remains **41.5% (~42%) complete; 58.5% (~59%) remains**.

**Artifacts:** `scripts/run_m03_sgtm_byte_generation_v05.py`; `experiment_configs/m03_sgtm_byte_generation_v05.json`; report/raw `experiments/milestone_03/M03-SGTM-BYTE-GENERATION-V05_20261212_142149.md` and `results/raw/M03-SGTM-BYTE-GENERATION-V05_20261212_142149.json`.

## 2026-12-12 — M03 SGTM byte-generation V06 fresh-seed replication

V06 independently repeated the V05 480-update comparison with five new seeds. Exact free-generation accuracy was direct **6.0% ± 1.2%**, EDRN V1.1 **17.4% ± 1.4%**, and SGTM V0.2 **28.6% ± 5.9%**. SGTM won all 5 paired seeds. Answer-byte NLL was 0.3996 ± 0.0122 SGTM vs 0.4162 ± 0.0095 EDRN. Prose PPL remained similar (9.031 SGTM vs 9.005 EDRN). Same 77,568 decoder parameters and 480 updates; mean route training time 63.2 sec SGTM and 66.0 sec EDRN on CPU; timings are variable, not a speed claim.

**Combined V05+V06 (10 independent seeds):** direct 6.5%, EDRN 16.8%, SGTM 29.7% mean exact answers. SGTM paired exact-generation improvement over EDRN **+12.90 ± 5.82 pp**, positive **10/10 seeds**; paired answer-NLL improvement **0.0183 ± 0.0115 nats/byte**, positive 10/10. Paired exact-generation gain over direct was +23.15 ± 6.13 pp. This is a replicated controlled synthetic memory-conditioned byte-generation breakthrough and a real win over EDRN and direct routes on this benchmark. It does not show open-ended language improvement: SGTM prose PPL 9.031 vs EDRN 8.998 across both blocks, slightly favoring EDRN. The workload uses a trained text parser, hand-extracted source/date metadata, and a finite vocabulary.

**Decision/next:** accept as a breakthrough within the synthetic answer-generation benchmark; do not increase language-model roadmap percentage. Next challenge held-out value spellings and query phrasings, diagnosing parser/retriever/decoder independently. If robust, test a natural-text integration. Roadmap **41.5% complete (~42%); 58.5% remains (~59%)**.

**Artifacts:** V06 runner/config/report/raw under `scripts/run_m03_sgtm_byte_generation_v06.py`, `experiment_configs/m03_sgtm_byte_generation_v06.json`, `experiments/milestone_03/M03-SGTM-BYTE-GENERATION-V06_20261212_144521.md`, and `results/raw/M03-SGTM-BYTE-GENERATION-V06_20261212_144521.json`. Combined report/processed JSON/plot/leaderboard: `experiments/milestone_03/M03-SGTM-BYTE-GENERATION-480STEP-COMBINED_V01.md`, `results/processed/M03-SGTM-BYTE-GENERATION-480STEP-COMBINED_V01.json`, `results/plots/M03-SGTM-BYTE-GENERATION-480STEP-COMBINED_V01.svg`, `results/leaderboard/m03_sgtm_byte_generation_480step.csv`.

## 2026-12-12 — M03 SGTM held-out query wording transfer V07

**Question:** Does SGTM's byte-generation advantage depend on familiar query phrasing? Five fresh seeds used familiar query forms during parser/decoder training. Each test episode included 200 familiar queries and 200 queries from two unseen forms: “Could you provide the status for … at …?” and “At …, report … status.” The trained parser did not see these query forms. Facts, source/date handling, decoder budget (480 updates), and routes (direct, EDRN V1.1, SGTM V0.2) otherwise matched the prior task.

**Results:** subject parse accuracy was **91.7% ± 9.3%** on familiar and **92.0% ± 7.9%** on held-out wording. EDRN retrieval accuracy was **30.0% ± 3.2%** vs **30.8% ± 2.7%**; SGTM retrieval accuracy was **38.4% ± 5.1%** vs **39.5% ± 4.4%**. Exact generated-answer accuracy: direct **6.8% vs 6.6%**, EDRN **21.1% vs 20.1%**, SGTM **33.2% ± 7.4% vs 32.4% ± 9.0%** (familiar vs held-out). Paired SGTM held-out-minus-familiar generation delta was **−0.8 ± 2.1 pp**; all five seed-level SGTM-vs-EDRN comparisons remained positive on both sets (about +12 pp mean). The held-out parser accuracy difference was +0.3 pp, so no parsing degradation appeared for these forms.

**Hypothesis outcome:** these two query paraphrases do not meaningfully disrupt the result. This supports narrow query-form robustness, not open-domain language understanding: subjects and relation vocabulary stayed fixed, the forms are only two hand-authored templates, source/date extraction is rule-based, and value spellings remain from a closed set. No natural-text LM gate changed.

**Decision/next:** retain SGTM as the leading controlled answer-generation route. The more substantial unresolved generalization gap is unseen value strings, where the existing categorical value head and decoder embeddings cannot simply recognize new spellings. Prototype a byte-compositional memory-to-decoder path with explicit value-string extraction, and compare against the existing category-ID route while keeping parser/memory/decoder metrics separate. Roadmap remains **41.5% complete (~42%); 58.5% remains (~59%)**.

**Artifacts:** runner/config `scripts/run_m03_sgtm_byte_generation_v07.py`, `experiment_configs/m03_sgtm_byte_generation_v07.json`; report/raw `experiments/milestone_03/M03-SGTM-BYTE-GENERATION-V07_20261212_180420.md`, `results/raw/M03-SGTM-BYTE-GENERATION-V07_20261212_180420.json`; plot `results/plots/M03-SGTM-BYTE-GENERATION-V07-QUERY-TRANSFER.svg`; leaderboard `results/leaderboard/m03_sgtm_query_transfer.csv`.

## 2026-12-12 — M03 held-out spelling transfer V08/V09

**V08 design:** Can a decoder spell value strings that were never target outputs during training when SGTM/EDRN returns a retrieved category? Twelve of 16 words appeared in decoder training; four were reserved for half the test episodes. Five fresh seeds, 480 updates, direct/EDRN-ID/SGTM-ID and EDRN/SGTM byte-GRU pooled spelling encoder. All routes had 118,976 parameters; ID controls carried an unused encoder. A fixed lexicon extracted value IDs from facts to isolate spelling output and bypass unseen-word parsing; subject parsing remained learned.

**V08 results:** On seen spellings exact generation was direct 9.4%, EDRN-ID 20.4%, SGTM-ID 35.0%, EDRN-byte 7.7%, SGTM-byte 14.0%. On four held-out spellings every route was **0% exact generation**, including direct and byte-encoded memory routes. SGTM retrieval was **38.8% ± 1.8%** correct for held-out categories, versus EDRN 27.1% ± 2.2%; subject parsing was 94.1%. Pooled byte encoding also harmed seen-value generation. Report/raw/plot: `experiments/milestone_03/M03-SGTM-BYTE-GENERATION-V08_20261212_195342.md`, `results/raw/M03-SGTM-BYTE-GENERATION-V08_20261212_195342.json`, `results/plots/M03-SGTM-BYTE-GENERATION-V08-OOD-SPELLINGS.svg`.

**V09 hypothesis/design:** A single pooled spelling vector may discard sequence detail; attention-based copy/generation over retrieved bytes may transfer spelling. Three-seed screen, same 12/4 split and 480 updates; matched 125,185 parameters across direct, EDRN-ID/SGTM-ID and EDRN-copy/SGTM-copy routes. Copy head attends over value bytes and uses a learned gate.

**V09 results:** Held-out exact generation remained **0% for every route**, with SGTM retrieval 40.6% ± 2.3%, EDRN 26.5% ± 1.3%, and 100% subject parsing. On seen spellings, SGTM-copy reached 43.1% vs 39.6% SGTM-ID; EDRN-copy 23.3% vs 15.0% EDRN-ID. Copy inference was slower (about 115 vs 360 queries/s for SGTM); V09 is a three-seed screen, not a confirmatory replication. The generated report's stale “five seeds” header/description was corrected; raw config and run records both show three seeds. Report/raw/plot/leaderboard: `experiments/milestone_03/M03-SGTM-BYTE-GENERATION-V09_20261212_202141.md`, `results/raw/M03-SGTM-BYTE-GENERATION-V09_20261212_202141.json`, `results/plots/M03-SGTM-BYTE-GENERATION-V09-OOD-SPELLINGS.svg`, `results/leaderboard/m03_sgtm_unseen_spelling.csv`.

**Decision/next:** Reject pooled byte-GRU conditioning for this task and do not claim learned pointer copy solved OOD spelling. The readout from retrieved representation to output bytes remains the bottleneck. Next implement byte-string payload storage and a deterministic copy diagnostic to measure the retrieval-limited ceiling, including state bytes, wall time, and exact output. No LM roadmap credit; **41.5% complete (~42%), 58.5% remains (~59%)**.

## 2026-12-12 — M03 byte-payload copy readout V10/V10R1

**Question:** Can exact byte copying from committed relational memory solve unseen-value spelling errors, and what does it cost in state? Replayed the held-out spelling stress episodes with ID-valued EDRN/SGTM and a per-slot UTF-8 payload sidecar. Five seeds, eight test episodes per seed, 40 keys, split evenly between seen and four decoder-held-out values. No answer decoder was trained. The parser predicts subject/query fields; a fixed lexicon extracts the synthetic value from generated facts. Source/date extraction is still rule-based.

**V10 implementation audit:** the first wrapper referenced shared byte objects from the static lexicon. Its payload state estimator counted those objects repeatedly, and therefore did not measure independent per-slot payload storage. Its raw/report are retained but superseded for storage claims. A postprocessing bug also reported per-query Bernoulli SD instead of seed-level SD; V10R1 corrected the aggregation.

**V10R1 corrected result:** on held-out spellings, SGTM retrieval was **39.4% ± 2.4%** and exact payload-copy output was **39.4% ± 2.4%**, identical on each seed. EDRN was **25.1% ± 2.5%**, also matching retrieval. Subject parsing was 100% on this fresh block. SGTM state estimate: 2,833 B ID memory vs 4,820 B with independent per-slot byte payloads (+1,987 B, about +70%). EDRN: 2,433→4,420 B (+1,987 B, about +82%). Shared static schema estimate: 1,820 B. Readout timing was around 0.4 µs/query in a Python microbenchmark and is too small/noisy to call a system-level speed result.

**Interpretation:** Byte copying completely closes the spelling-output gap conditional on correct retrieval, but does not improve the retriever's 39.4% accuracy and uses more state. This is a memory readout capability, not a learned LM or a neural spelling generalizer. It suggests storing arbitrary value bytes through online interning instead of a fixed vocabulary table or per-slot duplicates.

**Decision/next:** retain `BytePayloadMemoryV01` as an exact-copy sidecar control. Next replace fixed lexicon lookup with online byte-string interning and compare shared payload-table vs per-slot byte storage under arbitrary new values; measure output exactness, unique-value scaling, state, and runtime. No language-roadmap credit; **41.5% complete (~42%), 58.5% remains (~59%)**.

**Artifacts:** architecture and note `architectures/experimental/source_gated_byte_payload_memory_v01.py` and `architectures/experimental/SOURCE_GATED_BYTE_PAYLOAD_MEMORY_V01.md`; runner/config `scripts/run_m03_sgtm_byte_payload_memory_v10r1.py` and `experiment_configs/m03_sgtm_byte_payload_memory_v10r1.json`; corrected report/raw/plot/leaderboard at `experiments/milestone_03/M03-SGTM-BYTE-PAYLOAD-MEMORY-V10R1_20261212_205600.md`, `results/raw/M03-SGTM-BYTE-PAYLOAD-MEMORY-V10R1_20261212_205600.json`, `results/plots/M03-SGTM-BYTE-PAYLOAD-MEMORY-V10R1.svg`, and `results/leaderboard/m03_sgtm_byte_payload_memory.csv`.

## 2026-12-14 — M13 factorized span-copy integrated with payload memory V01

**Question/hypothesis:** Does the factorized byte start/end parser with deterministic contiguous copying retain enough unseen value payloads for useful relational retrieval when facts include confirmed revisions and isolated noisy writes?

**Protocol:** Three seeds `[73601, 73607, 73613]`; each span model trained on 1,200 generated facts for 16 epochs, 18 lexical combinations and six templates. The 48-slot stream used 18 unseen combinations, nine two-observation revisions, and five isolated conflicting writes. Entity key and query key were oracle-controlled to isolate value-span extraction and the memory policy. Compared learned span + last-write, learned span + two-confirmation, oracle span versions of both, and a fixed-ID vocabulary. Raw write/event and final-slot records are preserved.

**Results:** On unseen combinations, exact final retrieval was fixed-ID **0.0% ± 0.0%**, learned + last-write **75.0% ± 19.1%**, learned + confirmation **81.9% ± 21.4%**, oracle + last-write **88.9% ± 2.4%**, and oracle + confirmation **100.0% ± 0.0%**. Across all slots, learned confirmation reached **91.0% ± 10.7%**. Parser exactness on writes was 73.9–95.8% across seeds; model training took 23.0–23.7 seconds/seed on CPU. The learned confirmation result's seed spread is wide, so the mean alone overstates reliability. Oracle confirmation shows the memory rule can pass this stream when spans are exact; learned-span errors are material. The fixed-ID baseline's 0% unseen result follows directly from its closed value vocabulary.

**Interpretation/decision:** This closes the specific component-integration question, not compositional reasoning: the raw spelling is present in each source fact and copied. Confirmation improves mean learned retrieval versus last-write, while still falling 18.1 pp below its oracle-span ceiling on held-out combinations. No established neural baseline or language-model criterion was beaten. Preserve the architecture as a diagnostic, then investigate boundary/parser error types and learned slot-key extraction together only if tied to a held-out natural-document retrieval-to-prose test. Do not spend another cycle only tuning this generated-template parser.

**Artifacts:** report `experiments/milestone_08/M13-FACTORIZED-PAYLOAD-MEMORY-V01_20261214_114848.md`; raw `results/raw/M13-FACTORIZED-PAYLOAD-MEMORY-V01_20261214_114848.json`; runner `scripts/run_m13_factorized_payload_memory_v01.py`.

**Next:** start the delayed M10 natural-document-context-to-prose experiment with no-memory, last-write, BRN/EDRN memory, and a simple byte n-gram control; build memory from training documents only, score ordinary held-out byte loss separately from fact-conditioned continuation and exact recall, and make the parser operate on document text rather than the six synthetic templates. Roadmap stays **41.5% complete; 58.5% remains**.

## 2026-12-14 — M10 relational hints in controlled narrative continuation V01

**Question:** Does retrieval help a causal byte-GRU produce short prose continuations whose opening detail depends on a remembered relation, beyond a synthetic answer-string task?

**Protocol:** Three paired seeds `[73701, 73707, 73713]`, same Tiny Shakespeare chronological split, 64-unit GRU, parser, generated fact episodes, and optimizer schedule across direct/no-memory, last-write, BRN-global, and BRN-confidence. Each training step combined a relational target batch and an ordinary Shakespeare next-byte batch. The relational output was converted to short narrative prompts/continuations; retrieved bytes were injected only at continuation target positions. The task uses templated facts and a controlled mapping from query slots to prose prompts; it is not open-domain narrative understanding. 120 updates/route/seed; parser training 12,000 examples × 8 epochs.

**Results:** BRN-confidence lowered continuation byte NLL vs direct by **0.0641 ± 0.0062 nats/byte**, positive on 3/3 seeds. Last-write and BRN-global gains were **0.0146 ± 0.0027** and **0.0149 ± 0.0017**, also positive on 3/3. Mean ordinary Shakespeare PPL was 14.41–14.42 across routes, with <0.1% paired change. Yet full continuation teacher-forced token-argmax exactness was **0/3 on every route**. Parser field accuracy averaged 96.57%, min 94.67%; BRN-confidence retrieval accuracy averaged **44.91%**. Each route had about 97.5k total parameters; decoder training about 15.7–16.2 s/seed on CPU. This is a screening signal for confidence-weighted value hints under a generated task; it does not demonstrate fluent text generation. No EDRN or n-gram baseline was included.

**Hypothesis status:** Partial support for lower teacher-forced continuation loss with confidence routing; failed for exact full continuations. Parser/memory quality remains weak and the controlled task lacks document-level natural-language evidence. No established baseline beaten and no roadmap credit.

**Decision/next:** Do not call this natural-document-to-prose completion. First instrument value-prefix exactness and free-running continuation for this saved task, including per-example target/retrieved value agreement; then add EDRN and a simple nearest-neighbor/n-gram control before fresh-seed replication. In parallel recover the actual document-context integration design; the generated synthetic domain is only a component bridge. Roadmap remains **41.5% complete; 58.5% remains**.

**Artifacts:** `experiments/milestone_08/M10-BRN-NARRATIVE-CONTINUATION-V01_20261214_115503.md`; raw `results/raw/M10-BRN-NARRATIVE-CONTINUATION-V01_20261214_115503.json`; plot `results/plots/M10-BRN-NARRATIVE-CONTINUATION-V01_20261214_115503.svg`; runner `scripts/run_m10_brn_prose_continuation_v01.py`; config `experiment_configs/m10_brn_prose_continuation_v01.json`.

## 2026-12-14 — M10 narrative-continuation V01 protocol correction

Post-run audit found context omission in two relation-specific prompts: the memory target varied by context, while city and hobby prose prefixes did not expose context. Different slots could therefore map to identical prompts and incompatible targets. V01's NLL and exactness comparison is invalid for the intended keyed task. Preserve its measured output as a protocol failure; V02 repairs this by exposing context in every prompt and separately measures exact value-prefix accuracy. No V01 evidence claim or roadmap credit.

## 2026-12-14 — M10 narrative-continuation V02, complete-key prompts

**Question:** With context, subject and relation all present in the prose prefix, can memory improve a causal byte model's fact-conditioned continuation while preserving ordinary prose loss?

**Protocol:** Three paired seeds `[73701, 73707, 73713]`, four matched routes (direct, last-write, BRN-global, BRN-confidence), 120 updates/route, 64-unit GRU, same parser/fact episodes and Tiny Shakespeare bytes. Every generated narrative prompt includes its full context/subject/relation key. Relational targets begin with the remembered value, then a short suffix. Reported exact metrics use teacher-forced per-position argmax, not free-running generation.

**Results:** BRN-confidence reduced continuation NLL by **0.0641 ± 0.0062 nats/byte** vs direct (3/3), while last-write and BRN-global gained 0.0146 ± 0.0027 and 0.0149 ± 0.0017. Ordinary Shakespeare PPL averaged 14.41–14.42 across routes. Critically, exact value-prefix and exact full-continuation accuracy were **0% on all routes and seeds**. Parser field accuracy averaged 96.57% (minimum 94.67%); BRN-confidence memory retrieval accuracy averaged **44.91%**. The small NLL gain does not translate into emitting the remembered value, and the model generated no exact target continuation.

**Decision:** The test fixes V01's prompt-key flaw but is still only controlled generated prose; no EDRN or n-gram baseline, no free-running-generation metric. There is a narrow loss signal without content generation. No established baseline or language gate beaten; roadmap remains **41.5% complete / 58.5% remains**. Next isolate the decoder interface with a deterministic copy control and per-example retrieval correctness; if the copy ceiling is limited by 45% retrieval, improve memory first. Any learned copy gain must be checked on fresh seeds, free generation and held-out prose before replication.

**Artifacts:** report `experiments/milestone_08/M10-BRN-NARRATIVE-CONTINUATION-V02_20261214_120236.md`; raw `results/raw/M10-BRN-NARRATIVE-CONTINUATION-V02_20261214_120236.json`; plot `results/plots/M10-BRN-NARRATIVE-CONTINUATION-V02_20261214_120236.svg`; runner `scripts/run_m10_brn_prose_continuation_v02.py`; config `experiment_configs/m10_brn_prose_continuation_v02.json`.

## 2026-12-14 — M10 deterministic memory-copy interface V03

**Question:** Is the zero exact value-prefix rate caused by inaccurate retrieval or by the soft learned byte-hint route failing to emit retrieved values?

**Protocol:** Same controlled complete-key narrative task, three seeds `[73701, 73707, 73713]`, 120 updates, parser, BRN-confidence route and test examples. Added a hard-copy evaluation intervention that forces the retrieved byte at each hinted target position. The copy route reuses an independently trained BRN-confidence decoder; the model was trained with soft confidence routing and only its evaluation path was overridden. This is an inference interface ceiling, not a trained new model. Hard-override likelihood is uncalibrated and excluded from comparison.

**Results:** Soft BRN-confidence exact value-prefix accuracy remained 0/3. Hard-copy prefix exactness was **44.91% ± 1.12%** across seeds, identical to memory exact retrieval on each seed: `[44.10%, 44.44%, 46.18%]`. Exact full continuations remained zero because the suffix is generated by the unmodified neural decoder. Ordinary Shakespeare PPL was unchanged from the corresponding confidence route. The forced-copy route is slower in this tiny screen's timing, but timings are noisy and no efficiency claim is made. Full continuation generation was not free-running.

**Interpretation:** This isolates two consecutive bottlenecks: current BRN retrieves the full correct value only about 45% of the time, and a soft additive logit bias is insufficient to copy even correctly retrieved values under this budget. A hard intervention repairs the prefix exactly when the memory is correct, confirming the decoder path rather than memory update as the immediate cause of the 0% prefix. No language-model breakthrough or roadmap credit.

**Execution failures:** Two initial V03 attempts failed before writing complete raw results: the hard-copy scatter used integer source logits (dtype mismatch), then a successful forced-copy loss overflowed during perplexity exponentiation. Both implementation issues were corrected; the final run completed all 15 route-seed records and saved the full raw JSON/report/plot. Preserve this note; failed attempts did not produce benchmark results.

**Next:** improve the retrieval side with an EDRN and a non-neural count/nearest-neighbor reference under the exact same stream; separately train a copy-capable decoder and evaluate free-running continuations. Use fresh seeds before claiming a stable effect. The task remains generated controlled text; actual held-out documents still need a separate design. Roadmap remains **41.5% complete; 58.5% remains**.

**Artifacts:** `experiments/milestone_08/M10-BRN-CONTINUATION-COPY-INTERFACE-V03_20261214_121631.md`; raw `results/raw/M10-BRN-CONTINUATION-COPY-INTERFACE-V03_20261214_121631.json`; plot `results/plots/M10-BRN-CONTINUATION-COPY-INTERFACE-V03_20261214_121631.svg`; runner `scripts/run_m10_brn_prose_continuation_v03.py`; config `experiment_configs/m10_brn_prose_continuation_v03.json`.

## 2026-12-14 — M10 natural-document memory corpus readiness audit V01

**Question:** Which existing local corpus can support a leakage-controlled source-grounded generation bridge without first depending on an unvalidated open-text fact extractor?

**Method:** Reproducible corpus-format scan over Tiny Shakespeare and Alice. Tiny Shakespeare speaker-tagged rows were counted using chronological 80/20 and 90/10 boundaries. Alice dialogue spans (curly quotes, 8–400 chars) were counted over chronological 80/10/10; a training-derived frequent-capitalized-token list was used only as a rough local-name ambiguity proxy. No model was trained, no labels were generated for scoring, and this is not a benchmark result.

**Results:** Under Tiny Shakespeare's 90/10 split, 872 tagged lines appear in the tail and 555 (63.65%) use a speaker label seen in training; 317 lines are cold-start. Only 11 of the 30 test speaker types overlap with train. Under 80/20, only 407/1,510 (26.95%) test speaker-tagged lines are known-speaker rows because source order groups plays. Alice's test split has 105 quote spans; 46 have exactly one frequent candidate name in a ±110-character window and 44 have multiple candidate names. The latter heuristic has no measured precision and is unsuitable as an answer parser.

**Decision:** Start the first real-source memory bridge with Tiny Shakespeare speaker metadata and the established chronological 90/10 split. Build memory from the training region only; report known-speaker and cold-start sets separately. Compare matched byte-GRU no-memory and memory routes, and keep literal copy as a ceiling. This is still a narrow source-grounded retrieval task, not open-domain language understanding. No roadmap credit.

**Next:** train/evaluate the paired source-grounded byte-GRU query/answer bridge, with five seeds, full held-out language loss, exact utterance recall, free-running generations, and resource costs. Then test learned entity extraction on ordinary prose.

**Artifacts:** `experiments/milestone_08/M10-DOCUMENT-MEMORY-CORPUS-READINESS-AUDIT-V01_20261214.md`; runner `scripts/audit_document_memory_corpora_v01.py`.

**Correction:** V01's speaker scan did not match the actual corpus format. An uppercase-only label expression missed mixed-case tags; broadening it to any colon-containing line admitted ordinary verse. Do not use V01's 872/555/317 counts. The corrected standalone-tag plus next-nonempty-line parser in V01R1 finds 917 tagged utterances in the 90/10 test tail, 552 known-speaker and 365 cold-start rows. Corrected 80/20 known-speaker coverage is 492/1,654 (29.75%). The corrected audit is `experiments/milestone_08/M10-DOCUMENT-MEMORY-CORPUS-READINESS-AUDIT-V01R1_20261214.md`.

## 2026-12-14 — M10 document-grounded speaker-memory byte-GRU V01R1

**Question/hypothesis:** Does a soft memory hint let a byte-GRU reproduce variable-length utterances extracted from real source text under held-out query phrasings? A literal-copy ceiling distinguishes memory correctness from neural readout.

**Protocol:** five paired seeds `[82001, 82003, 82007, 82009, 82013]`; Tiny Shakespeare chronological 90/10 byte split; 58,049-parameter GRUs, 180 optimizer updates, 4 source-query training templates and 2 held-out templates. Speaker keys and payload utterances were built only from standalone speaker labels and the next nonempty line in the first 90%. The test asks about each known speaker's last training-source utterance. Known-speaker test set: 13 identities × 2 paraphrases = 26 rows; 365 tagged source utterances for 26 cold-start roles are not answerable and reported as coverage, not included in exact QA accuracy. No learned parser. No-memory and learned-hint route share architecture/parameter budget; literal copy is a non-neural exact-payload ceiling.

**Results:** no-memory exact free-running answer generation was **0/26 on each of five seeds**. Learned soft-hint exact generation was also **0/26 on each seed**. Its teacher-forced answer NLL was **1.68831 ± 0.02132** vs **2.27066 ± 0.02660 nats/byte** for no-memory; paired improvement **0.58235 ± 0.00552**, 5/5 seeds. Ordinary held-out text NLL was **2.39985 ± 0.02041** with hint vs **2.39693 ± 0.02054** without; paired change **+0.00291 ± 0.00116 nats/byte**, slightly worse 5/5. Literal copy was **26/26** by construction. Both neural routes had 58,049 parameters; mean training time 24.44 s no-memory, 26.52 s learned hint. Stored payload bytes totalled 10,482; peak RSS was logged. Per-query inference latency was not separately instrumented.

**Interpretation/decision:** The additive byte-logit hint improves teacher-forced likelihood but does not yield any exact free-running source answer. Generated samples repeat common fragments (“the”) and fail to terminate. Thus the bridge reproduces the retrieval-to-decoder routing failure on real text. No established language baseline was beaten; no roadmap credit. Literal copy only proves source payload availability. The 26-query, 13-entity set is small and repeated across two templates, so it cannot support an architecture claim.

**Execution failures:** first pass had two implementation flaws before a complete result: parser assumptions missed the mixed-case standalone tags, and the hint tensor was one byte short. A second broader regex also counted colon-ended verse as labels; its complete raw output is retained as `M10-DOCUMENT-SPEAKER-MEMORY-V01_20261214_125118.json` but is superseded and not benchmark evidence. V01R1 requires standalone title/uppercase labels, captures next nonempty line, and completed all 10 route-seed records.

**Next:** test an explicitly trained pointer/copy gate over training-document payload bytes, preserving no-memory and literal-copy controls. Require held-out query-form free-running exactness on fresh seeds before attempting broader document continuation. Keep the corrected cold-start split statistics.

**Artifacts:** report `experiments/milestone_08/M10-DOCUMENT-SPEAKER-MEMORY-V01R1_20261214_130407.md`; raw `results/raw/M10-DOCUMENT-SPEAKER-MEMORY-V01R1_20261214_130407.json`; plot `results/plots/M10-DOCUMENT-SPEAKER-MEMORY-V01R1_20261214_130407.svg`; runner/config `scripts/run_m10_document_speaker_memory_v01.py`, `experiment_configs/m10_document_speaker_memory_v01.json`.



## 2026-12-14 — M10 learned document pointer and objective follow-ups V02–V05

**Question:** Can an explicitly trained byte pointer turn real document memory into exact source-text generation, and can objective changes avoid harming ordinary text prediction?

**Protocol:** Tiny Shakespeare UTF-8 chronological 90/10 split; 64-unit byte-GRU, 58,113 parameters, CPU PyTorch, four threads. Five paired seeds per variant; training-only source payloads. The evaluation supplies one of 13 known speaker labels and asks for its stored utterance using two held-out query templates (26 rows, repeated across five seeds). No-memory is the parameter-matched control. This is a narrow retrieval/copy diagnostic; the answer payload is explicitly present in memory.

**V02 result:** learned pointer exact 26/26 on each seed vs 0/26 no-memory (paired +100 pp). Answer NLL 0.0047 ± 0.0005 vs 2.2755 ± 0.0184. Ordinary held-out byte NLL was worse by +0.0757 ± 0.0260. Keep as a narrow interface demonstration; it does not beat an established language model. Report `experiments/milestone_08/M10-DOCUMENT-POINTER-GENERATION-V02_20261214_180301.md`.

**V03 result / rejected hypothesis:** limiting QA gradients to the copy gate preserved exact copying, but held-out byte NLL worsened +0.2006 ± 0.0069. The local gate-only gradient-isolation hypothesis failed. Report `experiments/milestone_08/M10-DOCUMENT-POINTER-LOCAL-V03_20261214_181437.md`.

**V04 result:** joint pointer-mixture and raw-vocabulary loss (auxiliary weight 1.0) maintained 130/130 exact answers across five seeds. NLL worsened +0.0158 ± 0.0107 in all five paired seeds; training +3.27 ± 1.25 seconds; peak RSS +20.6 MB. The auxiliary loss reduced but did not remove the language-loss regression. Report `experiments/milestone_08/M10-DOCUMENT-POINTER-AUX-V04_20261214_182348.md`.

**V05 result:** predeclared follow-up doubled the auxiliary weight to 2.0 on five fresh paired seeds `[82401,82403,82407,82409,82413]`. Exact output remained 130/130; mean copy gate 0.9895 ± 0.0015; answer NLL 0.0076 ± 0.0010. Ordinary held-out byte NLL: pointer 2.4438 ± 0.0085 vs no-memory 2.4146 ± 0.0154; paired delta +0.0292 ± 0.0081, worse on 5/5. Byte accuracy delta −0.00198 ± 0.00317. Training cost +2.85 ± 1.82 seconds; peak RSS +21.7 MB. Increasing auxiliary weight did not repair the tradeoff, so stop scalar tuning. Report/raw/config/runner: `experiments/milestone_08/M10-DOCUMENT-POINTER-AUX-V05_20261214_183319.md`, `results/raw/M10-DOCUMENT-POINTER-AUX-V05_20261214_183319.json`, `experiment_configs/m10_document_pointer_aux_v05.json`, `scripts/run_m10_document_pointer_aux_v05.py`.

**Scientific interpretation:** The copy interface is a replicated component-level success for exact retrieval from a supplied, explicit key and a small memory (13 unique keys; 10,482 payload bytes). QA rows are repeated templates and the right target string is directly available in memory. This does not establish document understanding, robust retrieval, novel answer generation, fluency, continual learning, or improved language modeling. No established LM baseline was beaten. Failed V03–V05 tradeoff mitigation is retained.

**Roadmap decision:** award only 0.5 percentage point partial evidence credit for real-text exact copying: 42.0% complete, 58.0% remains. The open natural-text quality gate remains unpassed.

**Next experiment:** stop adjusting the loss weight. Evaluate retrieval-conditioned generation with multiple candidate utterances, wrong/shuffled-memory and abstention controls, and a genuinely held-out document/corpus; report ordinary byte NLL, retrieval accuracy, exact answer generation and free-running samples separately. Require no text-quality regression and generalization before additional roadmap credit.


## 2026-12-14 — M10 learned retrieval selection V06R1/V07

**Question:** Can a learned selector choose the correct stored source utterance among 13 candidates from a held-out natural-language query, allowing the copy decoder to use more than a single supplied answer?

**V06 implementation correction:** The initial V06 forward pass broadcast all payload byte positions into every output position. This invalidated the copy mixture and its likelihood; preserve `M10-DOCUMENT-RETRIEVAL-SELECTOR-V06_20261214_201032` as superseded, with no benchmark claims. Corrected V06R1 uses position-aligned candidate bytes and proper gathered token likelihood.

**V06R1 protocol/results:** 3 paired seeds `[82511,82513,82517]`, Tiny Shakespeare chronological 90/10, 13 training-only last utterances as candidate payloads, 66,305 parameters. Mean-pooled query-to-payload retrieval with 0.2 auxiliary retrieval CE. Held-out retrieval was 0/13 in every seed; exact answers 0%. Held-out text NLL was 2.41973 ± 0.01693 vs 2.40795 ± 0.01017 no-memory; paired change +0.01178 ± 0.01107, worse all 3. The route required 45.32 ± 4.53 s vs 26.24 ± 2.41 s. Corrected report/raw/config/runner: `experiments/milestone_08/M10-DOCUMENT-RETRIEVAL-SELECTOR-V06R1_20261214_201508.md`, `results/raw/M10-DOCUMENT-RETRIEVAL-SELECTOR-V06R1_20261214_201508.json`, `experiment_configs/m10_document_retrieval_selector_v06r1.json`, `scripts/run_m10_document_retrieval_selector_v06r1.py`.

**V07 hypothesis:** explicit key/value addressing (speaker-name key paired to utterance payload) would provide an address signal absent from direct question-to-content matching. Three fresh seeds `[82601,82603,82607]`; same corpus, candidate count, compute schedule and parameter count. Held-out retrieval stayed 0/13 in each seed; exact answer remained 0%. Wrong-memory exact was 3.85 ± 3.85% (occasional coincidental matching). Held-out text NLL 2.42446 ± 0.00925 vs 2.40068 ± 0.01671 no-memory; paired delta +0.02379 ± 0.00838, worse all 3. Training 37.73 ± 0.59 s vs 21.35 ± 1.05. Report/raw/config/runner: `experiments/milestone_08/M10-DOCUMENT-KEY-VALUE-RETRIEVAL-V07_20261214_201910.md`, `results/raw/M10-DOCUMENT-KEY-VALUE-RETRIEVAL-V07_20261214_201910.json`, `experiment_configs/m10_document_key_value_retrieval_v07.json`, `scripts/run_m10_document_key_value_retrieval_v07.py`.

**Interpretation:** The interface is not dead, but current mean-pooled addressing is not learning retrieval under this training budget. The V02 result presupposed the correct payload, and neither selector generalizes to held-out templates. No LM baseline is beaten. No roadmap credit is added; remain 42.0% / 58.0% remaining.

**Next experiment:** replace mean pooling with shared token-level question/key encoders plus cross-attention, and train candidate ranking directly with retrieval loss. Add train and held-out retrieval metrics, exact-key oracle, shuffled-key control, and verify chance baseline. Gate: held-out candidate accuracy above chance (1/13) in each of at least 3 seeds before attaching copy generation; evaluate byte NLL and compute separately.


## 2026-12-14 — M10 token-level cross-attention retrieval V08 and protocol correction

**Candidate-count correction:** V06R1/V07 runners passed `sorted(memory)`, which contains 274 training speaker keys, rather than restricting candidates to the 13 speakers present in the held-out tail. Their retrieval accuracy is over 26 held-out prompts per seed; chance is 1/274 = 0.36%, not 1/13. V06R1/V07 text-NLL/runtime results remain valid for their actual 274-key protocol, but their reports are annotated. The V06 initial broadcast bug remains a separate invalid implementation and should not be interpreted.

**V08:** replaced mean pooling with token-level bi-GRU cross-attention and trained direct candidate ranking. Three seeds `[82701,82703,82707]`, 600 updates, 274 training keys, four training and two held-out query templates. Train retrieval was 18.1%, 87.3%, and 88.2%; held-out retrieval 3/26 (11.5%), 20/26 (76.9%), and 16/26 (61.5%), mean 50.0% ± 34.2%. Each seed exceeds uniform chance 1/274, but sample size is only 26 repeated held-out prompts (13 identities × two templates), and seed variability is very high. Shuffled-key exact retrieval was 1/26, 2/26, and 0/26. This is a promising learned-address signal, not an LM result: no copy decoder, byte NLL, open-ended text, cold-start entity, or fresh-seed replication is included. Training took 267–322 seconds/seed; peak RSS varied 431–662 MB. Report/raw/config/runner: `experiments/milestone_08/M10-TOKEN-LEVEL-RETRIEVAL-V08_20261214_205923.md`, `results/raw/M10-TOKEN-LEVEL-RETRIEVAL-V08_20261214_205923.json`, `experiment_configs/m10_token_level_retrieval_v08.json`, `scripts/run_m10_token_level_retrieval_v08.py`.

**Decision/next:** predeclared retrieval gate (above chance in all three seeds) passed, but high variance and only 26 repeated test rows require fresh-seed reproduction before pointer integration. V08R1 is the same protocol on three new seeds. If replicated, attach the copy decoder and include no-memory plus shuffled/wrong-key controls; evaluate ordinary byte NLL separately. No roadmap credit yet.


## 2026-12-14 — M10 token-level retrieval fresh-seed replication V08R1

Three fresh seeds `[82801,82803,82807]` used the same 274-candidate memory and 600-step token-level bi-GRU cross-attention protocol. Train retrieval was 26.6%, 56.1%, and 9.5%; held-out query retrieval was 2/26 (7.7%), 4/26 (15.4%), and 1/26 (3.8%), mean 9.0% ± 5.9%. Shuffled-key control: 2/26, 1/26, and 0/26 (3.8% ± 3.8%). Training 251–274 seconds/seed, peak RSS ~643–667 MB. All seed scores exceed uniform chance 1/274, but the high V08 effect did not reproduce: initial mean 50.0% ± 34.2%, replication mean 9.0% ± 5.9%. The difference from shuffled mapping is modest, and only 26 prompts/seed from 13 identities are evaluated. No copy decoder or language loss was measured. Report/raw/config/runner: `experiments/milestone_08/M10-TOKEN-LEVEL-RETRIEVAL-V08R1_20261214_211421.md`, `results/raw/M10-TOKEN-LEVEL-RETRIEVAL-V08R1_20261214_211421.json`, `experiment_configs/m10_token_level_retrieval_v08r1.json`, `scripts/run_m10_token_level_retrieval_v08r1.py`.

**Decision:** do not reattach the copy decoder and do not award roadmap credit. V08 is a high-variance pilot, not a replicated retrieval result. **Next:** diagnose initialization/training sensitivity with a retrieval-only budget sweep and broader held-out query phrasings/identity split; compare train vs test retrieval and a lexical key-match oracle. Require a stable gain over shuffled-key and chance baselines across fresh seeds before testing language-model integration.


## 2026-12-14 — M10 supplied-key lexical oracle V01

A deterministic case-insensitive whole-token matcher over the actual 274 candidate speaker names recovered the supplied key in 26/26 held-out prompts, with zero ambiguous or unmatched rows. This confirms all question strings explicitly reveal the target key; the neural model's low V08R1 retrieval is an address-encoding/optimization failure, not missing information. This is an oracle diagnostic, not a learned architecture result. Report/raw: `experiments/milestone_08/M10-QUERY-KEY-LEXICAL-ORACLE-V01.md`, `results/processed/M10-QUERY-KEY-LEXICAL-ORACLE-V01.json`. Next compare a lightweight learned key classifier to candidate scoring, with broader held-out phrasings and the lexical lookup as a ceiling; require robust performance and efficiency before language integration.


## 2026-12-14 — M10 character-CNN address and selected-copy integration V10/V11/V11R1

**V10:** A byte-character CNN with global max pooling predicted one of 274 known speaker keys from a prompt. Three seeds, 600 updates: training accuracy 95.5–96.8%; held-out prompt-template accuracy 26/26, 22/26, and 22/26 (100%, 84.6%, 84.6%; mean 90.4% ± 8.9%). Runtime was 4.3–6.8 seconds/seed. This is a closed-set class predictor, not dynamic key-value retrieval; a deterministic lexical oracle also reaches 26/26. Report/raw/config/runner: `experiments/milestone_08/M10-CHARACTER-CNN-KEY-CLASSIFIER-V10_20261214_222410.md`, `results/raw/M10-CHARACTER-CNN-KEY-CLASSIFIER-V10_20261214_222410.json`, `experiment_configs/m10_character_cnn_key_classifier_v10.json`, `scripts/run_m10_character_cnn_key_classifier_v10.py`.

**V11 copy integration:** byte-GRU plus CNN address module, 118,195 total parameters, five? Three paired seeds `[83101,83103,83107]`; no-memory route physically parameter-matched. Each route had 180 QA and 180 corpus-next-byte updates. CNN probabilities formed a differentiable byte-copy mixture; exact evaluation copied the utterance from the argmax selected slot. Held-out exact answers 38.5%, 30.8%, 23.1% (mean 30.8% ± 7.7%) vs 0% no-memory. Held-out byte NLL improved over paired no-memory by 0.02263, 0.01497, and 0.02855 nats/byte (mean -0.02205 ± 0.00680; all three better). Mean training time 40.10 sec vs 22.38 sec. Wrong-memory exact output 0/26. Report/raw/config/runner: `experiments/milestone_08/M10-CNN-SELECTED-COPY-GENERATION-V11_20261214_223200.md`, `results/raw/M10-CNN-SELECTED-COPY-GENERATION-V11_20261214_223200.json`, matching `m10_cnn_selected_copy_generation_v11` config and script.

**V11R1 fresh-seed replication:** seeds `[83201,83203,83207]`; exact answers 15.4%, 30.8%, 7.7% (mean 17.9% ± 11.8%), again 0% no-memory. Paired held-out byte NLL improved by 0.02340, 0.03048, and 0.00906 (mean -0.02098 ± 0.01091; all 3 better). Combined over six paired seeds, exact copy was 38/156 (24.4%); paired NLL change was -0.02151 ± 0.00815 nats/byte, better 6/6 seeds. Runtime remains roughly 1.9× no-memory, parameters same at 118,195, but no active-parameter-matched larger GRU control or second-corpus replication. Reports: `experiments/milestone_08/M10-CNN-SELECTED-COPY-GENERATION-V11R1_20261214_223824.md`; raw `results/raw/M10-CNN-SELECTED-COPY-GENERATION-V11R1_20261214_223824.json`; config/runner `experiment_configs/m10_cnn_selected_copy_generation_v11r1.json`, `scripts/run_m10_cnn_selected_copy_generation_v11r1.py`.

**Decision:** This is a replicated same-corpus, component-level bridge: learned address classification plus literal memory copy improved held-out byte NLL against the same-size no-memory architecture and answered some source queries. It does not demonstrate open-ended language generation or beat an established LM baseline. Exact question identities are supplied and target utterances are stored; ordinary prose samples and cold-start names were not evaluated. Partial roadmap credit +0.5 (42.0→42.5%) records the replicated natural-text NLL signal, with compute cost and narrow task explicitly retained.

**Next:** compare to a stronger byte-GRU with active parameters matched, then validate on another document source and broader query set. Measure free-running prose and all cost metrics. Remove the architectural interpretation if these controls eliminate the gain.


**V11 implementation attempts:** two invocations stopped before a complete seed because the new config omitted `context_length`, then `generation_max_bytes`; no complete results were generated from those attempts. Both fields were added from the prior protocol, and V11/V11R1 completed with the saved configs/raw outputs.


## 2026-12-14 — M10 active-parameter-matched GRU V12 and roadmap correction

**Question:** Did the V11/V11R1 byte-NLL improvement survive comparison with a conventional LM that actively uses the same parameter budget?

**Protocol:** 104-unit byte-GRU, 119,129 parameters, compared against six paired V11/V11R1 seeds using identical Tiny Shakespeare chronological 90/10 data, QA examples, 180 QA and 180 text updates, optimizer and evaluation. CNN-pointer has 118,195 parameters. This is a parameter match (0.8% difference), not equal wall-clock compute.

**Results:** active GRU held-out byte NLL **2.22322 ± 0.00846**, pointer **2.38179 ± 0.00676**; pointer-minus-GRU **+0.15857 ± 0.01307 nats/byte**, worse on 6/6 seeds. GRU training **27.14 ± 1.98 sec**, pointer **43.96 ± 6.22 sec**. Exact query answers: GRU **0/156**, pointer **38/156 (24.4%)**. This falsifies the interpretation that CNN-pointer improved general LM quality; its NLL gain was against a smaller decoder with inactive CNN capacity. The copy path retains a separate answer-retrieval capability. Report/raw/config/runner: `experiments/milestone_08/M10-ACTIVE-PARAMETER-MATCHED-GRU-V12_20261214_225025.md`, `results/raw/M10-ACTIVE-PARAMETER-MATCHED-GRU-V12_20261214_225025.json`, `experiment_configs/m10_active_parameter_matched_gru_v12.json`, `scripts/run_m10_active_parameter_matched_gru_v12.py`.

**Roadmap:** withdraw the additional 0.5 point for NLL and return 42.5→**42.0% complete / 58.0% remains**. Retain 0.5 partial credit for exact source copying on real text. This correction follows the predeclared fair-comparison rule.

**Next:** compare active GRU with 300 iterations (approximate pointer's wall time) against pointer's 180, using three paired seeds. Measure both byte NLL and exact answer generation. If the active GRU still fails exact memory recall, treat copy as a specialized sidecar and continue only if the utility justifies its cost. Then test a second corpus.


## 2026-12-14 — M10 approximate equal-wall-clock GRU V13

To compare at similar measured time, the active 104-unit GRU received 300 QA/text iterations (600 optimizer steps) while pointer V11 received 180 iterations (360 optimizer steps), using three paired seeds `[83101,83103,83107]`. Average measured training time was 42.97 ± 1.40 sec for the larger GRU and 40.10 ± 0.53 sec for pointer. GRU held-out byte NLL was 2.09614 ± 0.00446 vs pointer 2.37917 ± 0.00967, lower on all three seeds; exact stored answers were 0/78 vs 24/78 pointer. Thus at roughly equal wall time the standard GRU models prose better, while the pointer offers narrow exact memory recall. This confirms the tradeoff and rejects a general LM quality claim. Report/raw/config/runner: `experiments/milestone_08/M10-WALLCLOCK-MATCHED-GRU-V13_20261214_225726.md`, `results/raw/M10-WALLCLOCK-MATCHED-GRU-V13_20261214_225726.json`, `experiment_configs/m10_wallclock_matched_gru_v13.json`, `scripts/run_m10_wallclock_matched_gru_v13.py`.

**Next:** test whether more address training improves exact recall enough to justify its quality/compute tradeoff, then examine transfer on a second source. Roadmap remains 42.0%; no further credit.


## 2026-12-15 — M10 full-budget CNN-selected copy V14

**Question:** Does the CNN address/copy route's low answer accuracy at 180 iterations reflect undertraining, and does more training improve source recall without beating an active parameter-matched GRU on language loss?

**Protocol:** five fresh paired seeds `[83401,83403,83407,83409,83413]`; 600 QA and 600 corpus next-byte optimizer updates per route; Tiny Shakespeare chronological 90/10; 274 training-only key/value candidates; 64-unit byte-GRU + CNN address (118,195 parameters) vs active 104-unit byte-GRU (119,129 parameters). Evaluation: 13 known speaker identities × ten held-out question templates (130 rows/seed); full held-out chronological tail, each byte scored once with context128/stride64. CPU four threads.

**Results:** CNN pointer exact copy/retrieval **93.3846% ± 5.0617%** (607/650 total; five seeds 89.2%,93.1%,87.7%,99.2%,97.7%); active GRU autoregressive exact answers **0/650**. Wrong-memory pointer exact mean 3.08% ± 3.88%. Full-tail byte NLL pointer **2.04648 ± 0.00990**, GRU **1.95831 ± 0.00112**; paired delta +0.08817 ± 0.00997 nats/byte, worse pointer on 5/5 seeds. Full-tail byte accuracy pointer 40.11% vs GRU42.42%. Training time pointer 134.86 ± 6.25 sec vs GRU91.33 ± 1.61 sec (~1.48x); peak RSS ~375 vs373 MB. Therefore 600-step integration fixes most known-key exact recall but does not improve ordinary language modeling and costs more compute. No roadmap credit; remain 42.0%.

**Integrity notes:** First implementation attempt failed in full-tail evaluation because the evaluator expected two outputs from the GRU; no result was written. Corrected attempt completed all ten route-seed records and saved the raw JSON. The first report-generation pass then hit a summary-helper type error after the raw result had been written; report was regenerated from the saved raw records and the runner helper corrected. No training was rerun after report correction. Artifacts: `experiments/milestone_08/M10-FULL-BUDGET-COPY-V14_20261215_010737.md`, `results/raw/M10-FULL-BUDGET-COPY-V14_20261215_010737.json`, `experiment_configs/m10_full_budget_copy_v14.json`, `scripts/run_m10_full_budget_copy_v14.py`.

**Decision/next:** retain as a narrow source-copy capability result, not a better LM. Next test leave-identity-out retrieval: held-out key/value pairs remain in memory, but their query/answer examples are excluded from training. Use learned candidate matching, ten unseen phrasings, lexical oracle and shuffled-key control. This tests extensible key matching rather than closed-set class memorization. Preserve full seed count and complete evaluation despite CPU runtime.


## 2026-12-15 — M10 leave-identity-out retrieval V15

**Question:** Does the token-level cross-attention candidate matcher learn transferable key addressing, or only a closed set of speaker classes?

**Protocol:** Tiny Shakespeare training text only; 274 key/value memory entries; fixed split of 219 QA-trained identities and 55 identities excluded from all QA training but retained in candidate memory. Five seeds `[83501,83503,83507,83509,83513]`; 600 updates/model; batch 16; hidden size 32; AdamW 0.001, weight decay 0.0001, clip 1.0; four QA train templates and ten distinct held-out templates per identity. Compare token-level cross-attention candidate matcher, closed-set character CNN, exact lexical key oracle, and shuffled candidate-key control. All 2,740 test queries scored per seed. CPU only, 4 threads.

**Results:** Dynamic matcher seen-ID held-out-template accuracy **41.68% ± 19.73%**, unseen-ID accuracy **18.00% ± 12.60%** (uniform chance 0.365%), shuffled-key unseen accuracy **1.49% ± 0.90%**, training accuracy **84.04% ± 22.36%**. Unseen per-seed scores were 30.00%, 9.45%, 2.00%, 30.73%, and 17.82%; every seed was above uniform chance, but one was near chance and variation is large. Closed-set CNN scored **93.92% ± 1.46%** on seen IDs/new prompts and 0% on unseen IDs by construction. Lexical oracle scored 98.18% with 100 ambiguous queries. Dynamic matcher training took 192.10 ± 4.59 s/model vs 4.85 ± 0.26 s for CNN; dynamic model had 33,249 parameters vs CNN 52,987. Peak RSS was about 0.64–0.66 GiB.

**Interpretation / hypothesis:** Evidence supports a weak transferable address signal beyond random and shuffled keys. It does not support robust generalization: prompt-template accuracy is low, seen-ID held-out prompt accuracy is highly variable, and unseen-ID accuracy remains poor in absolute terms. The fixed class baseline is strong only for seen identities and cannot emit unseen ones. No copy decoder or language metric was evaluated, and no established LM baseline was beaten. No roadmap credit; retain **42.0% complete / 58.0% remaining**.

**Integrity note:** Runner completed all ten five-seed model trainings and wrote raw records. The generated report initially contained literal braces in its protocol sentence; the report was regenerated directly from saved raw JSON and the runner's formatting was corrected. No model training was rerun.

Artifacts: `experiments/milestone_08/M10-LEAVE-IDENTITY-OUT-RETRIEVAL-V15_20261215_014446.md`; `results/raw/M10-LEAVE-IDENTITY-OUT-RETRIEVAL-V15_20261215_014446.json`; `experiment_configs/m10_leave_identity_out_retrieval_v15.json`; `scripts/run_m10_leave_identity_out_retrieval_v15.py`.

**Next:** test explicit compositional query/key alignment against current cross-attention and lexical matching. Keep the identity holdout, shuffled-key control, five seeds, full query coverage, and report per-template results. Only attach copying after stable unseen-key and prompt generalization.


**Research grounding for V16:** Entity-linking literature treats candidate generation and candidate ranking as separate stages; zero-shot work commonly represents candidate descriptions independently and scores them against the mention/query. This suggests replacing one large full-pool classifier with a direct candidate-generation diagnostic (exact/normalized key match) plus a shared query–candidate ranker, and measuring their separate failure modes. See the [neural entity-linking survey](https://journals.sagepub.com/doi/full/10.3233/SW-222986) and [Read-and-Select for zero-shot entity linking](https://aclanthology.org/2023.findings-emnlp.912/). This is a methodological lead, not evidence that our model will improve.


## 2026-12-15 — M10 leave-identity-out dual encoder V16

**Question:** Does a shared query/key encoder transfer address matching more reliably and efficiently than V15's token-level cross-attention?

**Protocol:** Identical V15 split and data: 274 training-text key/value candidates; fixed 219 QA-trained and 55 held-out identities; five shared seeds `[83501,83503,83507,83509,83513]`; 600 updates; batch 16; hidden size 32; AdamW lr 0.001, weight decay 0.0001, clip 1.0; four train templates and ten held-out templates; all 2,740 rows per seed. A shared byte/character BiGRU encodes each prompt and key separately, pools masked mean and max states, projects/normalizes both, and trains full-candidate softmax contrastive retrieval. Compared to V15 dynamic cross-attention and deterministic exact lexical matching. CPU, four threads.

**Results:** Dual encoder seen-ID/new-template retrieval **72.70% ± 2.81%**; unseen-ID retrieval **58.44% ± 7.72%**; shuffled-key unseen **2.29% ± 1.00%**; train retrieval **99.13% ± 0.24%**. Same-seed paired unseen-ID improvement vs V15 was **+40.44 ± 12.99 percentage points (5/5)**. Runtime **59.83 ± 3.45 sec** vs V15 **192.10 ± 4.59 sec**, ~3.2x faster; 37,409 vs 33,249 parameters; peak RSS ~319–322 MiB. Per-template unseen accuracy ranged 25.5–82.2%. Deterministic lexical baseline scored **98.18%** (100 ambiguous rows resolved by earliest-longest candidate, no target-aware tie selection).

**Hypothesis / interpretation:** Shared independent query/key representations substantially reduce the generalization/optimization problem seen in V15 and improve runtime. However, lexical matching is better, the prompt contains the exact identity string, and transfer across question forms varies. This is a useful addressing component improvement, not evidence of better language modeling or a breakthrough neuron. It did not test copy generation, byte NLL, free prose, or continual learning. No established LM baseline beaten; no roadmap credit. Remain **42.0% complete / 58.0% remaining**.

**Integrity note:** The first report pass used an invalid lexical tie rule that selected the target if it appeared among tied candidates. This was caught before reporting; the baseline was recomputed with deterministic earliest-longest tie-breaking, yielding 98.1752%. The raw file and report were corrected; no model training rerun. Runner was also fixed to use the valid deterministic tie rule.

Artifacts: `experiments/milestone_08/M10-LEAVE-IDENTITY-OUT-DUAL-ENCODER-V16_20261215_090900.md`; `results/raw/M10-LEAVE-IDENTITY-OUT-DUAL-ENCODER-V16_20261215_090900.json`; `experiment_configs/m10_leave_identity_out_dual_encoder_v16.json`; `scripts/run_m10_leave_identity_out_dual_encoder_v16.py`.

**Next:** remove the identity string from the prompt. Use a different utterance by that speaker as a content address, retrieve the speaker's latest utterance, and hold out identities from QA training. Compare dual encoder, V15 cross-attention or suitable lexical controls, and shuffled memory; evaluate retrieval and copied-answer accuracy separately. Data feasibility check: 6,115 usable tagged utterances across 274 speakers; 228 have at least two utterances, with 5,841 non-final candidates.

Research lead: zero-shot entity linking treats candidate-context matching as a query-to-entity ranking task; see [Read-and-Select](https://aclanthology.org/2023.findings-emnlp.912/) and the [neural entity-linking survey](https://journals.sagepub.com/doi/full/10.3233/SW-222986). This motivates name-free content addressing but does not establish a result for this project.


## 2026-12-15 — M10 name-free quote-address lexical baseline V17

**Question:** Can a system identify a speaker from an earlier utterance when the speaker name and exact query quote are absent from all candidate profiles? This first tests task feasibility with established lexical retrieval before training another model.

**Data/protocol:** Tiny Shakespeare chronological training partition only. Parsed 6,115 usable tagged utterances across 274 speakers; 228 speakers have at least two utterances. Every non-final tagged utterance is used as a query (5,841 rows). Candidate profile for each speaker sums TF-IDF vectors of their training utterances; for each query, every exact duplicate of that utterance is removed from every candidate profile. Candidate target is the speaker whose latest training-text utterance is separately available as payload. Fixed identity split 219 seen /55 held out, five shuffled-profile permutations. CPU only. Deterministic character 3–5-gram and word unigram/bigram TF-IDF baselines.

**Results:** Character TF-IDF accuracy **6.61% overall**, **6.59% seen**, **6.67% held out**, identity-macro 6.55%. Word TF-IDF **5.41% overall**, **5.45% seen**, **5.22% held out**, macro 5.57%. Uniform candidate chance is 0.365%. Five shuffled-profile controls averaged **0.407% ± 0.178%** (character) and **0.387% ± 0.113%** (word). Runtime 4.43 sec, peak RSS 374.3 MiB. This is about 18x chance, yet low absolute accuracy. A selected speaker's stored last utterance can be copied exactly, but that output is mechanically determined by retrieval and is not a separate generation result.

**Interpretation:** A modest content/style overlap signal remains after exact query lines are excluded and identities are held out. This supports a learned metric experiment, not a breakthrough. There is no neural result or LM evaluation. Roadmap remains **42.0% / 58.0%**.

**Integrity note:** First run failed because SciPy sparse stacking received 1-D blocks; no metrics were written. Fixed each aggregate as CSR before stacking. During report inspection, found the identity split had been seeded with 0 rather than configured 20261215; fixed and reran the deterministic baseline. No trained model was run. The exact quote was removed from all profiles by matching raw utterance bytes.

Artifacts: `experiments/milestone_08/M10-NAME-FREE-QUOTE-ADDRESS-LEXICAL-V17_20261215_092745.md`; `results/raw/M10-NAME-FREE-QUOTE-ADDRESS-LEXICAL-V17_20261215_092745.json`; `experiment_configs/m10_name_free_quote_address_lexical_v17.json`; `scripts/run_m10_name_free_quote_address_lexical_v17.py`.

**Next:** fit a low-rank query-to-profile metric over the same 5,841 rows and fixed identity holdout, against character/word TF-IDF and shuffled profiles. Use fresh seeds and per-template reporting; only attach exact-copy generation if it reliably beats the lexical control on held-out identities.


## 2026-12-15 — M10 name-free quote-address low-rank metric V18

**Question:** Can a compact learned query-to-profile metric improve name-free speaker retrieval beyond the lexical controls?

**Protocol:** All 5,841 non-final utterances from 228 speakers; all exact duplicates of the query line excluded from every speaker profile; 274 candidate identities; 219/55 fixed identity split; four train and ten held-out prompt templates, yielding 58,410 test prompts. Character 3–5gram TF-IDF vectors were projected to 128 SVD dimensions; two learned 128→64 projections plus a learned temperature formed the 16,385-parameter metric. Five fresh seeds `[83701,83703,83707,83709,83713]`; 600 updates, batch16, identity-balanced sampling; CPU/four threads. Controls: full-prompt and quote-only frozen LSA, V17 char/word TF-IDF, five shuffled-profile permutations.

**Results:** Learned held-out identity accuracy **0.141% ± 0.085%** (below 0.365% chance in all five seeds); seen-ID accuracy **6.30% ± 0.30%**; training retrieval ~8.5%; shuffled-profile heldout mean ~0.52%. Frozen full-prompt LSA scored **2.04%** held out; quote-only LSA 1.45%; V17 char TF-IDF 6.67%; V17 word TF-IDF 5.22%. Training averaged **5.70 ± 0.08 sec/seed**, 16,385 parameters; peak RSS ~946 MiB. Per-template heldout results stayed near/below chance across all ten forms.

**Decision:** The low-rank metric hypothesis failed: dimensionality reduction and supervised metric learning erased the already-small cross-identity lexical signal. Reject this representation; do not integrate answer copying. No language model or generation was tested; no baseline was beaten and roadmap remains **42.0% / 58.0%**.

**Integrity notes:** Initial script stopped before any update because a strict byte comparison treated parsed line endings differently; corrected by comparing normalized lines. The next attempt stopped before an optimizer update because 1-utterance identities had no eligible query; sampler now draws only from identities with query rows while retaining all 274 candidate profiles. Final five-seed run completed. No results from failed attempts were reported.

Artifacts: `experiments/milestone_08/M10-NAME-FREE-QUOTE-ADDRESS-LOWRANK-V18_20261215_094147.md`; `results/raw/M10-NAME-FREE-QUOTE-ADDRESS-LOWRANK-V18_20261215_094147.json`; `experiment_configs/m10_name_free_quote_address_lowrank_v18.json`; `scripts/run_m10_name_free_quote_address_lowrank_v18.py`.

**Next:** test an event-level index that retains each utterance as a distinct address, excludes exact query matches, and ranks speaker-level targets by max/top-k query-to-event similarity. Compare with V17 TF-IDF and shuffled-profile controls under full query coverage and fresh seeds.
# 2026-12-15 — BRN focus reset, full experiment audit, roadmap revision

**User direction:** return the primary architecture work to BRN and target lower training/adaptation cost, continuous learning, and lightweight local inference. The goal is a practical language generator; it does not have to outperform Transformers on general LM quality.

**Audit:** added `docs/BRN_EXPERIMENT_AUDIT.md`, covering M03 BRN V01–V22 and continual-documents V01; M08 copy bridge V01–V03; M09 decoder/byte-LM/text-memory runs and fairness correction; M10 side channel/narrative continuation/copy interface; and M13 supervised generation, corruption/confidence, calibration/reliability, late-injection and byte-payload/parser variants. The audit preserves failed and invalidated attempts, and distinguishes candidate selection, payload copy, teacher-forced loss, and free-running language generation.

**Decision:** active candidate is sparse Bayesian BRN V0.11 with confidence-aware retrieval beside a modest causal decoder. EDRN/SGTM stay controls rather than active candidates. BRN's controlled answer-retrieval result is meaningful and replicated; its continual-document adaptive-noise test tied fixed BRN and last-write, and no full-system training/inference cost win has been demonstrated. Do not claim BRN is a working language model yet.

**Roadmap:** replaced the generic roadmap with `RESEARCH_ROADMAP.md`, detailed gates for BRN reproduction, continual learning, parser/open-vocabulary extraction, generation, fair adaptation-cost comparisons, local CPU inference, optimization, language evaluation, and independent replication. New evidence-weighted score is **31% complete / 69% remaining**, with explicit category points. This weighting replaces the prior broad-goal 42% score and is not directly comparable; prior logs remain unchanged.

**Research note:** continually learning language models are commonly evaluated using sequential fine-tuning, replay, regularization, and parameter-efficient updates; replay is a necessary practical control, not a straw baseline. Adafactor is a defensible optimizer-state memory comparison but does not promise faster CPU training or convergence. See [LLM continual-learning survey](https://arxiv.org/abs/2404.16789), [InsCL (NAACL 2024)](https://aclanthology.org/2024.naacl-long.37/), and [Adafactor](https://proceedings.mlr.press/v80/shazeer18a/shazeer18a.pdf). These sources inform baselines, not claims about BRN.

**Next experiment design:** build a no-oracle, sequential natural-document BRN benchmark. Compare BRN confidence, BRN no-gate, last-write, replay-GRU, and sequentially fine-tuned GRU on identical streams/seeds. Reserve new entities/forms; score old/new/revised/conflicting knowledge, forgetting, calibration/abstention, ordinary byte loss, end-to-end update wall time, inference latency, persistent bytes and process peak RSS. Use at least five paired seeds. Do not begin until data/stream leakage, training and evaluation protocol, and exact cost boundaries are fixed in config. No run started during this documentation cycle.

# 2026-12-15 — M03-BRN-CONTINUAL-STREAM-V02

**Question:** Can current sparse BRN learn a shifting, noisy stream while preserving stable relations at lower update and serving cost than online and replay-trained neural controls?

**Protocol/config:** Five paired seeds `[92101, 92107, 92111, 92117, 92123]`; 256 keys × 128 values over 12 stages. Twenty percent of keys are revised each stage, with one or three observations per revision selected per key. Ten percent of currently stable keys receive a one-off wrong claim. Per-observation noise shifts from 0.05 to 0.35 midway. Compared fixed sparse BRN V0.10, adaptive sparse BRN V0.11, last-write, online AdamW MLP, and reservoir-replay AdamW MLP. Both neural learners share initialization and take one optimizer step per event; replay adds up to eight reservoir examples per update (about 9× online examples processed). No parser or oracle correction labels are used; observed values only update memory/models, and gold mappings are used only for scoring. CPU-only, four Torch threads, Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0. Full config and runner: `experiment_configs/m03_brn_continual_stream_v02.json`, `scripts/run_m03_brn_continual_stream_v02.py`.

**Results (late stages 7–12, mean ± sample SD across seeds):** Adaptive BRN accuracy 51.3% ± 3.4%; fixed BRN 54.2% ± 2.1%; last-write 52.5% ± 1.8%; online MLP 39.2% ± 1.8%; replay MLP 32.0% ± 0.6%. Adaptive BRN was +12.16 ± 3.77 pp vs online MLP (5/5 seeds) and +19.34 ± 3.09 pp vs replay MLP (5/5), but −1.16 ± 2.81 pp vs last-write and −2.93 ± 3.46 pp vs fixed BRN. Adaptive BRN's current stable-key accuracy was 53.5% ± 3.6%, and never-revised retention across the full stream 82.8% ± 2.2%, versus last-write 48.9% and 41.5%, respectively. Its late revision accuracy was only 42.4% ± 3.1%, versus 64.2% fixed BRN and 66.8% last-write.

**Hypothesis status:** The present adaptive-noise rule failed: its global noise estimate rose to 0.652–0.692 by stage 12 even though configured per-observation corruption peaked at 0.35. The estimate appears to confuse actual revisions and stable-key contradictions with noise. Adaptive BRN underperformed fixed V0.10 by 21.83 ± 3.83 pp on late revisions (5/5 seeds). Keep the sparse BRN representation; reject the current V0.11 global score-gradient estimator for this stream. Replay's lower revision accuracy reflects stale labels competing with revised facts; its never-revised retention (68.8%) exceeded online MLP (8.3%), illustrating the stability/plasticity tradeoff, not a general replay failure.

**Efficiency:** Adaptive BRN update time was 0.050–0.058 s per full stream (about 0.054 s mean), versus 5.50–6.04 s (about 5.83 s) for online AdamW MLP: ~109× lower measured update time in this parser-free structured task. Last-write was still about 7× faster than BRN. BRN state estimate was 3,938 B; MLP weights were 394,752 B plus 789,520 B AdamW state; replay buffer was ~32,888 B. Shared-process peak RSS averaged 305.6 MB and cannot be attributed to a route. The runner did not separately record total experiment wall-clock time. This is not a Transformer training-time or end-to-end language inference claim.

**Decision and next:** Preserve BRN as a compact stable-fact store, but change the noise estimator before decoder integration. Next test a damped/calibrated global noise update and a revision-aware variant that tracks per-key conflicting candidates, on this protocol with fresh seeds and fixed V0.10/last-write controls. Measure estimator bias, revision latency/accuracy, stable retention, update time and memory; do not tune on these five evaluation seeds. Use V02 as the locked reference. Predeclared Pareto gate was **not met** because revision improvement over last-write failed, despite the update-time target.

**Artifacts:** report `experiments/milestone_03/M03-BRN-CONTINUAL-STREAM-V02_20261215_113543.md`; raw `results/raw/M03-BRN-CONTINUAL-STREAM-V02_20261215_113543.json`; plot `results/plots/M03-BRN-CONTINUAL-STREAM-V02_20261215_113543.svg`; leaderboard `results/leaderboard/brn_continual_stream.csv`.

# 2026-12-15 — M03-BRN-CONTINUAL-STREAM-V03 and V0.12 candidate diagnostic

**Architecture change:** V0.12 retained the fixed sparse posterior and added one pending conflicting value, support count, and last-event index per key. Two matching conflicts within a 512-event window commit the candidate with probability .85; isolated conflicts remain provisional. Unlike V0.11, V0.12 does not update the global noise rate. Full design: `architectures/experimental/brn_v12_revision_aware.md` and `architectures/experimental/brn_v12_revision_aware.py`.

**Experiment:** Five fresh seeds `[93101,93107,93111,93117,93123]`, same 256-key/128-value, 12-stage stream definition as V02; fixed BRN V0.10, adaptive V0.11, revision-aware V0.12, last-write, online AdamW MLP and replay AdamW MLP. Since V0.12 was designed after viewing V02's results, this is a fresh-seed screen, not an independent blind confirmation. Config/runner: `experiment_configs/m03_brn_continual_stream_v03.json`, `scripts/run_m03_brn_continual_stream_v02.py`.

**Results (late stages 7–12, mean ± sample SD):** V0.12 and fixed V0.10 had identical per-seed late accuracy (**53.62% ± 1.84%**), current stable accuracy (**51.11% ± 1.80%**), revision accuracy (**63.73% ± 2.16%**), never-revised retention (**84.63% ± 2.11%**), and all stage-end MAP query decisions. Both improved late total accuracy over last-write by **1.77 ± 1.36 pp (4/5 seeds)** and retained never-revised facts at 84.6% vs 54.7%. However, their revision accuracy trailed last-write by 2.42 ± 0.72 pp (V0.12), and BRN update took 0.066 s/stream for V0.10 vs last-write 0.0067 s. V0.12 estimated state was 5,668 B vs V0.10 3,938 B (+44%). Its one-run lower timing (0.036 s/stream) is not treated as a measured improvement because all MAP decisions were identical and the timing is sensitive to run order.

**Post-hoc mechanism diagnostic:** deterministic replay on the exact V03 streams found 60–78 candidate commits per seed, but zero stage-end MAP changes vs V0.10. The base posterior already selected the same values; the added register was redundant for the evaluated readout. Processed diagnostic: `results/processed/M03-BRN-V12-COMMIT-EFFECTS-V01.json`; reproducible analysis: `scripts/analyze_m03_brn_v12_commit_effects_v01.py`.

**Hypotheses/decision:** V0.12 failed to improve BRN revision accuracy or stable retention; reject its extra candidate register for the current MAP-answer task. V0.11 remains harmful: its global noise estimate overfit revision/conflict events and suppressed real updates. Keep V0.10 as active sparse BRN baseline; its accuracy/state tradeoff vs last-write is the useful result. Neither BRN candidate beats an established language-model baseline; AdamW MLP controls here are narrow synthetic online learners, not LM comparisons.

**Next:** stop adding per-key registers that do not change useful decisions. The next BRN experiment should focus on uncertainty calibration of V0.10's existing sparse posterior and its confidence-routed decoder: separate answer selection from ordinary text prediction, then test on an unseen lexical/value set without clean categorical target IDs. Continue only if calibrated confidence improves held-out factual answer utility without a prose quality regression. Natural-text parsing and full process cost remain separate gates.

**Artifacts:** report `experiments/milestone_03/M03-BRN-CONTINUAL-STREAM-V03_20261215_114651.md`; raw `results/raw/M03-BRN-CONTINUAL-STREAM-V03_20261215_114651.json`; plot `results/plots/M03-BRN-CONTINUAL-STREAM-V03_20261215_114651.svg`; leaderboard `results/leaderboard/brn_continual_stream.csv`.

