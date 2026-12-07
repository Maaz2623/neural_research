# M03-BRN-SCORE-RATE-TUNING-V15

- Started UTC: 2026-12-02T18:49:25.437218+00:00
- Config: `{"experiment_id": "M03-BRN-SCORE-RATE-TUNING-V15", "milestone": 3, "validation_seeds": [11117, 11213, 11311, 11423, 11527], "episodes_per_seed": 64, "contexts": 3, "subjects": 6, "relations": 2, "values": 12, "updates_per_episode": 720, "revision_probability": 0.35, "noise_rates": [0.05, 0.5], "switch_fraction": 0.5, "initial_noise": 0.25, "rate_steps": [0.002, 0.005, 0.01, 0.02, 0.05, 0.1]}`
- Validation-only tuning: selected rate step needs fresh-seed confirmation.
- Single categorical belief vector per relation; one score update changes the noise-rate estimate per observation. Revision rate is supplied.
- Each stream has 720 updates and shifts noise from 0.05 to 0.50 midway; five seeds and 64 episodes per seed.

## Mean ± sample SD across five seeds

- Step 0.002: accuracy 0.5075±0.0821; final noise estimate 0.479±0.029; time 0.01248s; state 1973 B.
- Step 0.005: accuracy 0.5056±0.0833; final noise estimate 0.553±0.048; time 0.01272s; state 1973 B.
- Step 0.010: accuracy 0.5044±0.0834; final noise estimate 0.544±0.066; time 0.01224s; state 1973 B.
- Step 0.020: accuracy 0.4947±0.0870; final noise estimate 0.527±0.090; time 0.01236s; state 1973 B.
- Step 0.050: accuracy 0.4824±0.0867; final noise estimate 0.494±0.138; time 0.01235s; state 1973 B.
- Step 0.100: accuracy 0.4607±0.0839; final noise estimate 0.470±0.187; time 0.01264s; state 1973 B.

- Validation-selected step: 0.002.
- Raw: `results\raw\M03-BRN-SCORE-RATE-TUNING-V15_20261203_001952.json`
