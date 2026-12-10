# M13 clean-to-noisy exposure V02

Five fresh paired seeds tested BRN decoder exposure to 80% clean target IDs and 20% actual retrieved IDs. Controls include 50/50 mixed and clean-only warmstart, standard retrieved BRN, BRN confidence, EDRN, last-write, direct. Every BRN variant evaluated with actual BRN retrieval. Same templates/data schedule and decoder budget.

## Results

| Route | Exact free answers | Train seconds/seed | Prose PPL |
|---|---:|---:|---:|
| Clean-value warmstart | 54.93% ± 3.69% | 41.3 | 11.13 |
| 80% clean / 20% retrieved | 48.84% ± 3.35% | 41.8 | 11.23 |
| 50/50 clean/retrieved | 39.38% ± 4.48% | 41.2 | 11.33 |
| Standard BRN retrieved | 19.91% ± 3.10% | 41.3 | 11.42 |
| Last-write | 15.60% ± 3.26% | 40.9 | 11.48 |
| BRN confidence | 15.88% ± 4.34% | 39.8 | 11.53 |
| EDRN stability-confidence | 7.94% ± 1.21% | 41.6 | 11.58 |
| Direct | 0.00% | 35.2 | 12.49 |

80/20 exceeded 50/50 by 9.47 ± 3.11 pp; inspect seed results in raw JSON. It did not exceed clean-only, so gradual noisy exposure does not replace clean warmstart. The clean supervision is still a privileged training signal and needs an application-realistic route. This is synthetic QA, not open-ended LM evidence.

Raw: `results/raw/M13-BRN-CLEAN-TO-NOISY-MIX-V02_20261209_125026.json`; config `experiment_configs/m13_brn_clean_to_noisy_mix_v02.json`; runner `scripts/run_m13_brn_supervised_relational_byte_generation_v01.py`. The runner completed all seeds and raw output but exited during SVG generation because the new condition lacked a chart color entry; historical raw records are preserved and this report is reconstructed.
