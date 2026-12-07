# M03-BRN-SCORE-RATE-TUNING-V15

- Started UTC: 2026-12-02T18:50:57.586658+00:00
- Config: `{"experiment_id": "M03-BRN-SCORE-RATE-TUNING-V15", "milestone": 3, "validation_seeds": [11117, 11213, 11311, 11423, 11527], "episodes_per_seed": 64, "contexts": 3, "subjects": 6, "relations": 2, "values": 12, "updates_per_episode": 720, "revision_probability": 0.35, "noise_rates": [0.05, 0.5], "switch_fraction": 0.5, "initial_noise": 0.25, "rate_steps": [0.002, 0.005, 0.01, 0.02, 0.05, 0.1]}`
- Validation-only tuning: selected rate step needs fresh-seed confirmation.
- Single categorical belief vector per relation; one score update changes the noise-rate estimate per observation. Revision rate is supplied.
- Each stream has 720 updates and shifts noise from 0.05 to 0.50 midway; five seeds and 64 episodes per seed.

## Mean ± sample SD across five seeds

- Step 0.002: accuracy 0.5075±0.0821; final noise estimate 0.479; time 0.01254s; state 1973 B.
- Step 0.005: accuracy 0.5056±0.0833; final noise estimate 0.553; time 0.01327s; state 1973 B.
- Step 0.010: accuracy 0.5044±0.0834; final noise estimate 0.544; time 0.01265s; state 1973 B.
- Step 0.020: accuracy 0.4947±0.0870; final noise estimate 0.527; time 0.01311s; state 1973 B.
- Step 0.050: accuracy 0.4824±0.0867; final noise estimate 0.494; time 0.01335s; state 1973 B.
- Step 0.100: accuracy 0.4607±0.0839; final noise estimate 0.470; time 0.01312s; state 1973 B.
- last_write: accuracy 0.5078±0.0806; final noise estimate nan; time 0.00022s; state 4480 B.

- Validation-selected step: 0.002.
- Raw: `results\raw\M03-BRN-SCORE-RATE-TUNING-V15_20261203_002125.json`
