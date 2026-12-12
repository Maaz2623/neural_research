# M03-COMPACT-BYTE-ARENA-LINEAR-V15 — packed linear byte arena

Five paired seeds at 160 slots; 16/80/160 initial unique spellings; 25% newer revisions followed by stale reports. The packed arena stores spelling bytes once and uses array-backed 64-bit hashes plus 32-bit offsets/lengths. Hash matches are verified against exact bytes. A constant hash deliberately exercises collision handling.

| Initial uniques | Route | Exact overall | Revisions | State (B) | Query (μs) | Update (μs/event) |
|---:|---|---:|---:|---:|---:|---:|
| 16 | edrn_arena64 | 0.750 ± 0.000 | 0.000 ± 0.000 | 15329 ± 347 | 15.459 ± 14.061 | 26.399 ± 2.262 |
| 16 | edrn_intern | 0.750 ± 0.000 | 0.000 ± 0.000 | 11156 ± 131 | 4.814 ± 0.610 | 17.924 ± 1.450 |
| 16 | edrn_linear64 | 0.750 ± 0.000 | 0.000 ± 0.000 | 6819 ± 113 | 7.143 ± 2.073 | 31.625 ± 6.609 |
| 16 | edrn_linear_collision | 0.750 ± 0.000 | 0.000 ± 0.000 | 6819 ± 113 | 7.578 ± 2.155 | 32.365 ± 4.103 |
| 16 | edrn_perslot | 0.750 ± 0.000 | 0.000 ± 0.000 | 19220 ± 131 | 13.423 ± 11.792 | 20.783 ± 2.301 |
| 16 | sgtm_arena64 | 1.000 ± 0.000 | 1.000 ± 0.000 | 16689 ± 347 | 9.772 ± 3.270 | 28.960 ± 4.845 |
| 16 | sgtm_intern | 1.000 ± 0.000 | 1.000 ± 0.000 | 12516 ± 131 | 8.633 ± 3.829 | 20.640 ± 3.246 |
| 16 | sgtm_linear64 | 1.000 ± 0.000 | 1.000 ± 0.000 | 8179 ± 113 | 7.898 ± 0.797 | 33.486 ± 8.369 |
| 16 | sgtm_linear_collision | 1.000 ± 0.000 | 1.000 ± 0.000 | 8179 ± 113 | 8.851 ± 2.181 | 35.333 ± 5.721 |
| 16 | sgtm_perslot | 1.000 ± 0.000 | 1.000 ± 0.000 | 20580 ± 131 | 8.512 ± 2.427 | 23.983 ± 5.369 |
| 80 | edrn_arena64 | 0.750 ± 0.000 | 0.000 ± 0.000 | 28719 ± 166 | 5.230 ± 1.191 | 18.577 ± 3.347 |
| 80 | edrn_intern | 0.750 ± 0.000 | 0.000 ± 0.000 | 18673 ± 146 | 3.582 ± 0.947 | 13.269 ± 2.433 |
| 80 | edrn_linear64 | 0.750 ± 0.000 | 0.000 ± 0.000 | 8741 ± 0 | 4.230 ± 1.203 | 27.857 ± 4.795 |
| 80 | edrn_linear_collision | 0.750 ± 0.000 | 0.000 ± 0.000 | 8741 ± 0 | 4.028 ± 1.119 | 52.203 ± 8.082 |
| 80 | edrn_perslot | 0.750 ± 0.000 | 0.000 ± 0.000 | 26257 ± 83 | 3.702 ± 1.172 | 14.932 ± 2.711 |
| 80 | sgtm_arena64 | 1.000 ± 0.000 | 1.000 ± 0.000 | 30079 ± 166 | 5.040 ± 0.856 | 20.681 ± 3.998 |
| 80 | sgtm_intern | 1.000 ± 0.000 | 1.000 ± 0.000 | 20033 ± 146 | 4.444 ± 1.371 | 14.399 ± 2.412 |
| 80 | sgtm_linear64 | 1.000 ± 0.000 | 1.000 ± 0.000 | 10101 ± 0 | 6.153 ± 0.981 | 29.411 ± 5.395 |
| 80 | sgtm_linear_collision | 1.000 ± 0.000 | 1.000 ± 0.000 | 10101 ± 0 | 5.628 ± 2.100 | 54.318 ± 8.318 |
| 80 | sgtm_perslot | 1.000 ± 0.000 | 1.000 ± 0.000 | 27617 ± 83 | 4.198 ± 1.190 | 16.175 ± 2.795 |
| 160 | edrn_arena64 | 0.750 ± 0.000 | 0.000 ± 0.000 | 47106 ± 169 | 3.396 ± 1.203 | 14.445 ± 8.355 |
| 160 | edrn_intern | 0.750 ± 0.000 | 0.000 ± 0.000 | 29848 ± 83 | 3.049 ± 1.091 | 10.206 ± 5.179 |
| 160 | edrn_linear64 | 0.750 ± 0.000 | 0.000 ± 0.000 | 11019 ± 0 | 3.852 ± 2.060 | 28.711 ± 13.340 |
| 160 | edrn_linear_collision | 0.750 ± 0.000 | 0.000 ± 0.000 | 11019 ± 0 | 3.490 ± 1.450 | 69.363 ± 26.587 |
| 160 | edrn_perslot | 0.750 ± 0.000 | 0.000 ± 0.000 | 36728 ± 83 | 3.307 ± 1.178 | 11.227 ± 5.273 |
| 160 | sgtm_arena64 | 1.000 ± 0.000 | 1.000 ± 0.000 | 48466 ± 169 | 3.803 ± 0.488 | 14.747 ± 6.924 |
| 160 | sgtm_intern | 1.000 ± 0.000 | 1.000 ± 0.000 | 31208 ± 83 | 3.522 ± 1.369 | 10.969 ± 5.482 |
| 160 | sgtm_linear64 | 1.000 ± 0.000 | 1.000 ± 0.000 | 12379 ± 0 | 4.378 ± 1.668 | 29.963 ± 14.317 |
| 160 | sgtm_linear_collision | 1.000 ± 0.000 | 1.000 ± 0.000 | 12379 ± 0 | 4.257 ± 1.648 | 72.303 ± 29.981 |
| 160 | sgtm_perslot | 1.000 ± 0.000 | 1.000 ± 0.000 | 38088 ± 83 | 3.644 ± 1.438 | 12.155 ± 5.641 |

**Decision rule:** require exact output to match the corrected reference representation; weigh arena memory against the added scan time and collision performance. This is a storage primitive experiment only.

Raw: `results/raw/M03-COMPACT-BYTE-ARENA-LINEAR-V15_20261212_212930.json`