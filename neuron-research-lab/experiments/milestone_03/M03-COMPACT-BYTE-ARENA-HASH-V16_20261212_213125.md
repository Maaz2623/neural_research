# M03-COMPACT-BYTE-ARENA-HASH-V16 — compact open-addressed byte arena

Five paired seeds at 160 slots, 16/80/160 initial unique strings, and the same 25% revision/stale-report schedule as V13–V15. The arena stores each byte string once. A compact open-address table indexes 64-bit hashes; collisions are resolved by exact byte comparison and linear probing. Constant-hash mode forces worst-case collisions.

| Initial uniques | Route | Exact overall | Revisions | State (B) | Query (μs) | Update (μs/event) |
|---:|---|---:|---:|---:|---:|---:|
| 16 | edrn_intern | 0.750 ± 0.000 | 0.000 ± 0.000 | 11156 ± 131 | 1.623 ± 0.070 | 5.227 ± 0.087 |
| 16 | edrn_linear64 | 0.750 ± 0.000 | 0.000 ± 0.000 | 6819 ± 113 | 2.161 ± 0.043 | 8.397 ± 0.194 |
| 16 | edrn_open64 | 0.750 ± 0.000 | 0.000 ± 0.000 | 7590 ± 487 | 2.131 ± 0.036 | 7.693 ± 0.167 |
| 16 | edrn_open_collision | 0.750 ± 0.000 | 0.000 ± 0.000 | 7590 ± 487 | 2.074 ± 0.030 | 12.985 ± 0.420 |
| 16 | edrn_perslot | 0.750 ± 0.000 | 0.000 ± 0.000 | 19220 ± 131 | 1.962 ± 0.372 | 5.956 ± 0.100 |
| 16 | sgtm_intern | 1.000 ± 0.000 | 1.000 ± 0.000 | 12516 ± 131 | 2.304 ± 0.187 | 5.739 ± 0.104 |
| 16 | sgtm_linear64 | 1.000 ± 0.000 | 1.000 ± 0.000 | 8179 ± 113 | 2.686 ± 0.035 | 8.905 ± 0.221 |
| 16 | sgtm_open64 | 1.000 ± 0.000 | 1.000 ± 0.000 | 8950 ± 487 | 2.686 ± 0.072 | 8.159 ± 0.185 |
| 16 | sgtm_open_collision | 1.000 ± 0.000 | 1.000 ± 0.000 | 8950 ± 487 | 2.579 ± 0.054 | 13.725 ± 0.367 |
| 16 | sgtm_perslot | 1.000 ± 0.000 | 1.000 ± 0.000 | 20580 ± 131 | 2.276 ± 0.061 | 6.520 ± 0.167 |
| 80 | edrn_intern | 0.750 ± 0.000 | 0.000 ± 0.000 | 18673 ± 146 | 1.643 ± 0.094 | 5.751 ± 0.686 |
| 80 | edrn_linear64 | 0.750 ± 0.000 | 0.000 ± 0.000 | 8741 ± 0 | 2.234 ± 0.133 | 12.548 ± 1.401 |
| 80 | edrn_open64 | 0.750 ± 0.000 | 0.000 ± 0.000 | 10965 ± 0 | 2.250 ± 0.150 | 8.374 ± 0.936 |
| 80 | edrn_open_collision | 0.750 ± 0.000 | 0.000 ± 0.000 | 10965 ± 0 | 2.156 ± 0.107 | 42.642 ± 4.312 |
| 80 | edrn_perslot | 0.750 ± 0.000 | 0.000 ± 0.000 | 26257 ± 83 | 1.789 ± 0.110 | 6.441 ± 0.729 |
| 80 | sgtm_intern | 1.000 ± 0.000 | 1.000 ± 0.000 | 20033 ± 146 | 2.246 ± 0.105 | 6.159 ± 0.630 |
| 80 | sgtm_linear64 | 1.000 ± 0.000 | 1.000 ± 0.000 | 10101 ± 0 | 2.794 ± 0.137 | 13.088 ± 1.431 |
| 80 | sgtm_open64 | 1.000 ± 0.000 | 1.000 ± 0.000 | 12325 ± 0 | 2.732 ± 0.142 | 8.926 ± 1.000 |
| 80 | sgtm_open_collision | 1.000 ± 0.000 | 1.000 ± 0.000 | 12325 ± 0 | 2.707 ± 0.205 | 43.403 ± 4.327 |
| 80 | sgtm_perslot | 1.000 ± 0.000 | 1.000 ± 0.000 | 27617 ± 83 | 2.436 ± 0.168 | 6.959 ± 0.728 |
| 160 | edrn_intern | 0.750 ± 0.000 | 0.000 ± 0.000 | 29848 ± 83 | 1.707 ± 0.078 | 6.169 ± 0.647 |
| 160 | edrn_linear64 | 0.750 ± 0.000 | 0.000 ± 0.000 | 11019 ± 0 | 2.286 ± 0.100 | 17.434 ± 1.806 |
| 160 | edrn_open64 | 0.750 ± 0.000 | 0.000 ± 0.000 | 15635 ± 0 | 2.206 ± 0.094 | 8.857 ± 1.061 |
| 160 | edrn_open_collision | 0.750 ± 0.000 | 0.000 ± 0.000 | 15635 ± 0 | 2.149 ± 0.093 | 82.091 ± 7.492 |
| 160 | edrn_perslot | 0.750 ± 0.000 | 0.000 ± 0.000 | 36728 ± 83 | 1.909 ± 0.254 | 6.712 ± 0.707 |
| 160 | sgtm_intern | 1.000 ± 0.000 | 1.000 ± 0.000 | 31208 ± 83 | 2.287 ± 0.123 | 6.576 ± 0.675 |
| 160 | sgtm_linear64 | 1.000 ± 0.000 | 1.000 ± 0.000 | 12379 ± 0 | 2.846 ± 0.176 | 18.110 ± 1.886 |
| 160 | sgtm_open64 | 1.000 ± 0.000 | 1.000 ± 0.000 | 16995 ± 0 | 2.750 ± 0.102 | 9.495 ± 1.049 |
| 160 | sgtm_open_collision | 1.000 ± 0.000 | 1.000 ± 0.000 | 16995 ± 0 | 2.692 ± 0.085 | 83.265 ± 7.146 |
| 160 | sgtm_perslot | 1.000 ± 0.000 | 1.000 ± 0.000 | 38088 ± 83 | 2.423 ± 0.118 | 7.289 ± 0.717 |

**Decision rule:** the open-address table should approach linear-arena storage while recovering average-case intern-table update cost; exact output must remain unchanged even in collision stress. No natural-language roadmap credit.

Raw: `results/raw/M03-COMPACT-BYTE-ARENA-HASH-V16_20261212_213125.json`