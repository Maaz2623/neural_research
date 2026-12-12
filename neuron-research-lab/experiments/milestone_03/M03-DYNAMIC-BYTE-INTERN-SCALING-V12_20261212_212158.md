# M03-DYNAMIC-BYTE-INTERN-SCALING-V12 — dynamic byte intern-table break-even

Five seeds per point; 16 arbitrary spellings repeated over increasing fact-slot counts. Every policy receives identical facts and query order. Intern and per-slot routes both include the online spelling→ID map and ID→bytes table; per-slot additionally owns a UTF-8 copy for each committed fact.

| Slots | EDRN intern bytes | EDRN per-slot bytes | SGTM intern bytes | SGTM per-slot bytes | Exact accuracy |
|---:|---:|---:|---:|---:|---:|
| 40 | 4206 ± 75 | 6120 ± 74 | 4606 ± 75 | 6520 ± 74 | 1.000 |
| 160 | 7073 ± 2 | 14564 ± 20 | 8433 ± 2 | 15924 ± 20 | 1.000 |
| 640 | 18113 ± 2 | 47909 ± 74 | 23313 ± 2 | 53109 ± 74 | 1.000 |

**Decision rule:** shared interning is a storage improvement only when its complete estimated state is below per-slot copying while preserving exact answers. This experiment isolates storage scaling; it does not establish language learning.

Raw: `results/raw/M03-DYNAMIC-BYTE-INTERN-SCALING-V12_20261212_212158.json`