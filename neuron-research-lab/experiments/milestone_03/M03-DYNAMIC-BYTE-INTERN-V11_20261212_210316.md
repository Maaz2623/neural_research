# M03-DYNAMIC-BYTE-INTERN-V11 — online byte-string interning

Five fresh seeds; 40 fact slots, 16 arbitrary generated spellings per seed; same event stream and temporal policy for each paired route. Strings are interned on first observation, then memory slots store dynamic IDs; query output resolves the ID through a shared bytes table.

| Route | Exact answer / byte copy | State bytes | Query time (μs) |
|---|---:|---:|---:|
| edrn_dynamic | 0.200 ± 0.000 | 4929 ± 2 | 2.24 ± 0.22 |
| edrn_ids | 0.200 ± 0.000 | 2433 ± 0 | 1.55 ± 0.03 |
| sgtm_dynamic | 0.400 ± 0.000 | 5329 ± 2 | 3.14 ± 0.34 |
| sgtm_ids | 0.400 ± 0.000 | 2833 ± 0 | 2.69 ± 0.76 |

Each seed interned 16 unique spellings across 352 observations. This measures online symbol-table storage and retrieval, not learned spelling generation. Python object byte counts are approximate; microsecond timings are noisy and CPU-specific.

**Decision:** assess whether shared byte interning is a viable storage representation, then test whether a byte-valued core can remove category arbitration state without losing evidence behavior. No natural-language roadmap credit.

Raw: `results/raw/M03-DYNAMIC-BYTE-INTERN-V11_20261212_210316.json`