# M03 SGTM byte generation V01 — aborted pilot

This pilot is preserved but not used as a result. The planned run had five seeds × five routes × 250 decoder updates. CPU training took about 45–52 seconds per route, so it was stopped after two routes for seed 19001 and replaced by a matched lower-budget V02.

| Seed | Route | Exact generation | Answer-byte NLL | Training seconds |
|---:|---|---:|---:|---:|
| 19001 | direct | 0.030 | 0.721 | 44.81 |
| 19001 | last_write | 0.075 | 0.611 | 52.41 |

No comparison or hypothesis decision should be based on these two partial rows. Raw record: `results/raw/M03-SGTM-BYTE-GENERATION-V01_PARTIAL.json`.
