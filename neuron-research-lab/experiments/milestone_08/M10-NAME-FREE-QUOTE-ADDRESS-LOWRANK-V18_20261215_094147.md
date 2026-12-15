# M10-NAME-FREE-QUOTE-ADDRESS-LOWRANK-V18

Five seeds [83701, 83703, 83707, 83709, 83713]; full 5841-query coverage; 274 candidate profiles; exact query quotes removed from each profile. 219/55 identity holdout; train prompts use four templates and evaluation uses ten held-out templates. CPU, 600 updates/seed.

| Method | Seen identities | Held-out identities | Shuffled held-out profiles | Train seconds | Params |
|---|---:|---:|---:|---:|---:|
| Learned low-rank metric | 0.0630 ± 0.0030 | 0.0014 ± 0.0009 | 0.0052 ± 0.0003 | 5.6954 ± 0.0842 | 16,385 |
| Frozen LSA cosine, full prompt | 0.0382 | 0.0204 | n/a | 0 train | 0 learned |
| Frozen LSA cosine, quote only | 0.0208 | 0.0145 | n/a | 0 train | 0 learned |

Per-template mean held-out accuracy (mean ± sample SD across seeds):

| Template | All | Seen | Held out |
|---:|---:|---:|---:|
| 0 | 0.0494 ± 0.0076 | 0.0596 ± 0.0090 | 0.0021 ± 0.0037 |
| 1 | 0.0512 ± 0.0031 | 0.0620 ± 0.0037 | 0.0010 ± 0.0007 |
| 2 | 0.0588 ± 0.0044 | 0.0710 ± 0.0052 | 0.0023 ± 0.0015 |
| 3 | 0.0447 ± 0.0035 | 0.0539 ± 0.0042 | 0.0019 ± 0.0028 |
| 4 | 0.0479 ± 0.0046 | 0.0580 ± 0.0055 | 0.0010 ± 0.0017 |
| 5 | 0.0443 ± 0.0077 | 0.0533 ± 0.0094 | 0.0025 ± 0.0025 |
| 6 | 0.0595 ± 0.0056 | 0.0721 ± 0.0068 | 0.0010 ± 0.0017 |
| 7 | 0.0593 ± 0.0034 | 0.0719 ± 0.0040 | 0.0008 ± 0.0013 |
| 8 | 0.0605 ± 0.0031 | 0.0733 ± 0.0036 | 0.0012 ± 0.0008 |
| 9 | 0.0449 ± 0.0067 | 0.0544 ± 0.0082 | 0.0004 ± 0.0005 |

V17 fixed character and word TF-IDF held-out controls were 0.0667 and 0.0522; shuffled-profile controls were 0.0041 and 0.0039. Uniform candidate chance is 0.3650%. Copying the selected identity's stored latest line is a deterministic consequence of retrieval, not independent generation evidence.

Decision: the learned metric does not beat its fixed LSA control on every seed; retain the simpler retrieval baseline and diagnose.

Raw: `D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/raw/M10-NAME-FREE-QUOTE-ADDRESS-LOWRANK-V18_20261215_094147.json`
Runner/config: `scripts/run_m10_name_free_quote_address_lowrank_v18.py`, `experiment_configs/m10_name_free_quote_address_lowrank_v18.json`
