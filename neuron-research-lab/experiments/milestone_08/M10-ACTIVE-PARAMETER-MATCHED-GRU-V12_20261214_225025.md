# M10-ACTIVE-PARAMETER-MATCHED-GRU-V12

Six paired seeds re-use V11/V11R1 seeds and QA/text update schedule. Byte-GRU hidden size 104 has 119,129 parameters vs the CNN-pointer route's 118,195 (0.9% larger); unlike the V11 no-memory route, the larger GRU uses all parameters in language modeling. Both receive 180 QA updates and 180 corpus next-byte updates.

| Metric | 104-unit active GRU | CNN-pointer V11/V11R1 |
|---|---:|---:|
| Held-out byte NLL | 2.22322 ± 0.00846 | 2.38179 ± 0.00676 |
| Exact held-out source answer | 0.00000 ± 0.00000 | 0.24359 ± 0.11323 |
| Training seconds | 27.14120 ± 1.97898 | 43.95663 ± 6.22385 |
| Peak RSS bytes | 345150805.33333 ± 2152198.62710 | 376236032.00000 ± 6902036.74792 |

Paired NLL difference (pointer minus active GRU): **0.15857 ± 0.01307**; pointer lower on 0/6 seeds. Exact-answer output is copied from memory on pointer route; the GRU generates autoregressively. Per-seed pairing: `[{"seed": 83101, "pointer_nll": 2.3902493476867677, "large_gru_nll": 2.228197929263115, "pointer_minus_gru_nll": 0.16205141842365256, "pointer_exact": 0.38461538461538464, "large_gru_exact": 0.0}, {"seed": 83103, "pointer_nll": 2.3748352617025374, "large_gru_nll": 2.222334346175194, "pointer_minus_gru_nll": 0.15250091552734357, "pointer_exact": 0.3076923076923077, "large_gru_exact": 0.0}, {"seed": 83107, "pointer_nll": 2.372427925467491, "large_gru_nll": 2.2371304243803025, "pointer_minus_gru_nll": 0.13529750108718863, "pointer_exact": 0.23076923076923078, "large_gru_exact": 0.0}, {"seed": 83201, "pointer_nll": 2.384495475888252, "large_gru_nll": 2.2159889310598375, "pointer_minus_gru_nll": 0.16850654482841465, "pointer_exact": 0.15384615384615385, "large_gru_exact": 0.0}, {"seed": 83203, "pointer_nll": 2.383736452460289, "large_gru_nll": 2.22162179350853, "pointer_minus_gru_nll": 0.16211465895175925, "pointer_exact": 0.3076923076923077, "large_gru_exact": 0.0}, {"seed": 83207, "pointer_nll": 2.3849729627370833, "large_gru_nll": 2.2140385091304777, "pointer_minus_gru_nll": 0.17093445360660553, "pointer_exact": 0.07692307692307693, "large_gru_exact": 0.0}]`

Limitations: one corpus, 13 known test identities, 26 repeated prompts, supplied speaker names, stored target lines. No open-ended prose comparison or second-corpus result. This addresses parameter capacity, not equal wall-clock compute; report training time separately.

Raw: `results\raw\M10-ACTIVE-PARAMETER-MATCHED-GRU-V12_20261214_225025.json`
Runner/config: `scripts/run_m10_active_parameter_matched_gru_v12.py`, `experiment_configs/m10_active_parameter_matched_gru_v12.json`
