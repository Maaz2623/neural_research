# M03-DYNAMIC-BYTE-INTERN-CONFLICTS-V13 — cardinality and stale-conflict stress

Five seeds per point; 160 slots; 25% receive a two-source newer revision followed by two stale reports. Initial unique strings vary from shared to one per slot. All routes receive identical events. Shared interning keeps one reverse spelling table; per-slot readout uses the input symbol map and its own committed slot payload, without an unnecessary reverse table.

| Initial unique values | Route | Overall exact | Revised slots | Stable slots | State bytes |
|---:|---|---:|---:|---:|---:|
| 16 | edrn_intern | 0.750 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 10936 ± 583 |
| 16 | edrn_perslot | 0.750 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 19000 ± 583 |
| 16 | sgtm_intern | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 12296 ± 583 |
| 16 | sgtm_perslot | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 20360 ± 583 |
| 80 | edrn_intern | 0.750 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 18612 ± 126 |
| 80 | edrn_perslot | 0.750 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 26228 ± 126 |
| 80 | sgtm_intern | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 19972 ± 126 |
| 80 | sgtm_perslot | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 27588 ± 126 |
| 160 | edrn_intern | 0.750 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 29877 ± 137 |
| 160 | edrn_perslot | 0.750 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 36757 ± 137 |
| 160 | sgtm_intern | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 31237 ± 137 |
| 160 | sgtm_perslot | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 38117 ± 137 |

**Interpretation rule:** a storage win must preserve exact output against the paired route at the same cardinality; memory-policy accuracy is reported separately. This is not a language-model result.

Raw: `results/raw/M03-DYNAMIC-BYTE-INTERN-CONFLICTS-V13_20261212_212406.json`