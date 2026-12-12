# M03-DYNAMIC-BYTE-INTERN-SCALING-V12 — dynamic byte intern-table break-even

Five seeds per point; 16 arbitrary spellings repeated over increasing fact-slot counts. Every policy receives identical facts and query order. Shared interning stores one spelling table for output; per-slot storage uses only the spelling→ID input map plus one UTF-8 copy for each committed slot (it does not retain an unnecessary reverse table).

| Slots | EDRN intern bytes | EDRN per-slot bytes | SGTM intern bytes | SGTM per-slot bytes | Exact accuracy |
|---:|---:|---:|---:|---:|---:|
| 40 | 4206 ± 75 | 5936 ± 74 | 4606 ± 75 | 6336 ± 74 | 1.000 |
| 160 | 7073 ± 2 | 14380 ± 20 | 8433 ± 2 | 15740 ± 20 | 1.000 |
| 640 | 18113 ± 2 | 47725 ± 74 | 23313 ± 2 | 52925 ± 74 | 1.000 |

**Decision rule:** shared interning is a storage improvement only when its complete estimated state is below per-slot copying while preserving exact answers. This experiment isolates storage scaling; it does not establish language learning.

Raw: `results/raw/M03-DYNAMIC-BYTE-INTERN-SCALING-V12_20261212_212406.json`