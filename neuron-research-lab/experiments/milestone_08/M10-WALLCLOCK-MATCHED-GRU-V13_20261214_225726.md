# M10-WALLCLOCK-MATCHED-GRU-V13

Three paired seeds re-use V11 seeds. The active GRU has 300 QA/text iterations (600 optimizer steps); CNN-pointer has 180 QA/text iterations (360 optimizer steps). Byte-GRU hidden size 104 has 119,129 parameters vs CNN-pointer 118,195 (0.8% larger), and its updates are set to approximate pointer wall time.

| Metric | 104-unit active GRU | CNN-pointer V11 (paired three-seed block) |
|---|---:|---:|
| Held-out byte NLL | 2.09614 ± 0.00446 | 2.37917 ± 0.00967 |
| Exact held-out source answer | 0.00000 ± 0.00000 | 0.30769 ± 0.07692 |
| Training seconds | 42.96795 ± 1.40479 | 40.09876 ± 0.53302 |
| Peak RSS bytes | 346752341.33333 ± 2610441.99612 | 371190442.66667 ± 105334.38271 |

Paired NLL difference (pointer minus active GRU): **0.28303 ± 0.01077**; pointer lower on 0/3 seeds. Exact-answer output is copied from memory on pointer route; the GRU generates autoregressively. Per-seed pairing: `[{"seed": 83101, "pointer_nll": 2.3902493476867677, "large_gru_nll": 2.096621945500374, "pointer_minus_gru_nll": 0.2936274021863938, "pointer_exact": 0.38461538461538464, "large_gru_exact": 0.0}, {"seed": 83103, "pointer_nll": 2.3748352617025374, "large_gru_nll": 2.0914670020341872, "pointer_minus_gru_nll": 0.2833682596683502, "pointer_exact": 0.3076923076923077, "large_gru_exact": 0.0}, {"seed": 83107, "pointer_nll": 2.372427925467491, "large_gru_nll": 2.1003386080265045, "pointer_minus_gru_nll": 0.27208931744098663, "pointer_exact": 0.23076923076923078, "large_gru_exact": 0.0}]`

Limitations: one corpus, 13 known test identities, 26 repeated prompts, supplied speaker names, stored target lines. No open-ended prose comparison or second-corpus result. Measured mean wall-clock time was 42.97 sec for the larger GRU vs 40.10 sec for the pointer route, so this is approximately compute matched at the run level. No per-step operation count was measured.

Raw: `results\raw\M10-WALLCLOCK-MATCHED-GRU-V13_20261214_225726.json`
Runner/config: `scripts/run_m10_wallclock_matched_gru_v13.py`, `experiment_configs/m10_wallclock_matched_gru_v13.json`
