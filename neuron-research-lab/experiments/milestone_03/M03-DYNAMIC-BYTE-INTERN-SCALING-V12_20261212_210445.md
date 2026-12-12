# M03-DYNAMIC-BYTE-INTERN-SCALING-V12 — dynamic byte intern-table break-even

Five seeds per point; 16 arbitrary spellings repeated over increasing fact-slot counts. Every policy receives identical facts and query order. Intern and per-slot routes both include the online spelling→ID map and ID→bytes table; per-slot additionally owns a UTF-8 copy for each committed fact.

| Slots | EDRN intern bytes | EDRN per-slot bytes | SGTM intern bytes | SGTM per-slot bytes | Exact accuracy |
|---:|---:|---:|---:|---:|---:|
| 40 | 4761 ± 118 | 6674 ± 117 | 5161 ± 118 | 7074 ± 117 | 1.000 |
| 160 | 7689 ± 3 | 15179 ± 22 | 9049 ± 3 | 16539 ± 22 | 1.000 |
| 640 | 18729 ± 3 | 48525 ± 76 | 23929 ± 3 | 53725 ± 76 | 1.000 |

**Decision rule:** shared interning is a storage improvement only when its complete estimated state is below per-slot copying while preserving exact answers. This experiment isolates storage scaling; it does not establish language learning.

Raw: `results/raw/M03-DYNAMIC-BYTE-INTERN-SCALING-V12_20261212_210445.json`