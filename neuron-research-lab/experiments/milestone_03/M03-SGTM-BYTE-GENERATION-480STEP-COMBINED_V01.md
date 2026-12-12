# SGTM byte-generation confirmation — 480 updates, two fresh-seed blocks

- **Design:** V05 and independent fresh-seed V06; 10 paired seeds total, with direct, EDRN V1.1, and SGTM V0.2 routes. Each decoder had 77,568 parameters and received 480 updates. A shared 39,082-parameter text parser was trained per seed. Answers were greedily generated as bytes without target-byte hints. Source/date extraction remained rule-based; data were controlled finite-vocabulary synthetic facts. The same Tiny Shakespeare prose side objective was used for each route.

| Route | Exact free-generation match | Answer-byte NLL | Prose PPL | Train sec/seed |
|---|---:|---:|---:|---:|
| direct | 0.065 ± 0.014 | 0.4491 ± 0.0118 | 9.471 ± 0.187 | 63.2 ± 9.0 |
| edrn_random | 0.168 ± 0.040 | 0.4194 ± 0.0112 | 8.998 ± 0.146 | 73.1 ± 15.9 |
| sgtm_random | 0.296 ± 0.055 | 0.4011 ± 0.0153 | 9.037 ± 0.149 | 71.9 ± 13.5 |

Across the ten paired seeds, SGTM's exact-generation advantage over EDRN was **12.90 ± 5.82 percentage points**, positive on **10/10**. Answer-byte NLL improved by **0.0183 ± 0.0115 nats/byte**, positive on 10/10. SGTM beat direct exact generation by 23.15 ± 6.13 pp.

**Finding:** independent replication supports a real, useful SGTM-conditioned free-generation gain on this controlled synthetic answer task. The result is a breakthrough within this benchmark family. SGTM prose PPL is 9.037 vs EDRN 8.998, so open-ended language quality did not improve. The gain relies on a trained parser, explicit rule-extracted date/source fields, and a finite label/value space. No language-roadmap credit is earned.

**Next:** test held-out spellings and query wording, with parser, memory, and decoder evaluated separately; preserve the 480-step matched budget and compare EDRN and direct routes. If successful, test real-text memory integration.

**Artifacts:** per-block reports/raw V05 and V06; combined raw summary `results/processed/M03-SGTM-BYTE-GENERATION-480STEP-COMBINED_V01.json`; leaderboard `results/leaderboard/m03_sgtm_byte_generation_480step.csv`.
