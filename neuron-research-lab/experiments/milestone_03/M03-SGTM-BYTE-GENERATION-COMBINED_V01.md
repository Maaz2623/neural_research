# M03 SGTM byte generation — two fresh-seed blocks

- **Method:** Two independent five-seed blocks; four matched routes; 120 decoder updates per route; 77,568 decoder parameters plus a shared 39,082-parameter trained parser. Generated finite-vocabulary facts use rule-based source/date metadata extraction. Decoder receives a learned value embedding, with no answer-byte hints. Each route receives identical Tiny Shakespeare prose batches.

| Route | Exact free generation | Teacher-forced answer-byte NLL | Prose perplexity |
|---|---:|---:|---:|
| direct | 0.000 ± 0.000 | 1.492 ± 0.076 | 17.72 ± 0.47 |
| last_write | 0.002 ± 0.005 | 1.340 ± 0.045 | 15.46 ± 0.34 |
| edrn_v11 | 0.005 ± 0.011 | 1.329 ± 0.050 | 15.45 ± 0.33 |
| sgtm_v02 | 0.007 ± 0.014 | 1.308 ± 0.054 | 15.45 ± 0.35 |

Paired SGTM minus EDRN: answer-NLL improvement **0.021 ± 0.008 nats/byte**, positive on **10/10 seeds**. Exact-generation gain **+0.15 ± 0.34 pp**, positive on **2/10 seeds**. Paired prose-PPL delta +0.002 ± 0.092.

**Interpretation:** SGTM consistently improves teacher-forced answer likelihood, but exact free-generation remains near zero. This does not demonstrate a usable generation gain. The 250-step V01 CPU pilot was stopped after two routes and is preserved separately.

**Limitations:** Controlled generated facts; source/date parser is rule-based; no open-domain generation. Structured memory state bytes were not captured in this decoder runner; see prior stress reports. The byte-GRU routes use matched steps and prose batches.

**Decision:** Keep the conditional-likelihood signal as a hypothesis, but do not call this a byte-generation breakthrough. Next improve decoder learning/conditioning and require nontrivial exact free generation before claiming text-generation progress.

Combined raw summary: `results/processed/M03-SGTM-BYTE-GENERATION-COMBINED_V01.json`; per-block raw files: `results/raw/M03-SGTM-BYTE-GENERATION-V02_20261212_134148.json` and `...V03_20261212_135309.json`.
