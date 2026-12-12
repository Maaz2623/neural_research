# M03-DYNAMIC-BYTE-INTERN-CONFLICTS-V13 — cardinality and stale-conflict stress

Five seeds per point; 160 slots; 25% receive a two-source newer revision followed by two stale reports. Initial unique strings vary from shared to one per slot. All routes receive identical events. Intern/per-slot comparisons share the same online symbol map; per-slot additionally stores a byte copy for every committed slot.

| Initial unique values | Route | Overall exact | Revised slots | Stable slots | State bytes |
|---:|---|---:|---:|---:|---:|
| 16 | edrn_intern | 0.750 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 10936 ± 583 |
| 16 | edrn_perslot | 0.750 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 19472 ± 583 |
| 16 | sgtm_intern | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 12296 ± 583 |
| 16 | sgtm_perslot | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 20832 ± 583 |
| 80 | edrn_intern | 0.750 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 18612 ± 126 |
| 80 | edrn_perslot | 0.750 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 27148 ± 126 |
| 80 | sgtm_intern | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 19972 ± 126 |
| 80 | sgtm_perslot | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 28508 ± 126 |
| 160 | edrn_intern | 0.750 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 29877 ± 137 |
| 160 | edrn_perslot | 0.750 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 38413 ± 137 |
| 160 | sgtm_intern | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 31237 ± 137 |
| 160 | sgtm_perslot | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 39773 ± 137 |

**Interpretation rule:** a storage win must preserve exact output against the paired route at the same cardinality; memory-policy accuracy is reported separately. This is not a language-model result.

Raw: `results/raw/M03-DYNAMIC-BYTE-INTERN-CONFLICTS-V13_20261212_212257.json`