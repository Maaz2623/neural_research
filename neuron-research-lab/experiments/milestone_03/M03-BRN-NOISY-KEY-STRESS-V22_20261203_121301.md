# M03-BRN-NOISY-KEY-STRESS-V22

- Started UTC: 2026-12-03T06:42:13.299797+00:00
- Config: `{"experiment_id": "M03-BRN-NOISY-KEY-STRESS-V22", "milestone": 3, "validation_source": "M03-BRN-SCORE-RATE-TUNING-V15", "seeds": [16103, 16211, 16301, 16427, 16501], "episodes_per_seed": 64, "contexts": 4, "subjects": 12, "relations": 3, "values": 64, "updates_per_episode": 720, "revision_probability": 0.25, "noise_rates": [0.15, 0.4], "switch_fraction": 0.5, "initial_noise": 0.275, "rate_step": 0.002, "support_threshold": 2, "evidence_window": 24, "key_noise_probability": 0.05}`
- Fresh-seed paired comparison under 5% independent key-field corruption on update observations; initial bindings and final query keys are clean.
- Each method receives the same generated streams per seed. Online methods estimate noise; fixed-rate Bayesian methods use the average rate 0.275; last-write and packed EDRN use event rules.
- 5 seeds, 64 episodes each, 720 updates; noise shifts 0.15→0.4 at midpoint; revision rate 0.25; key corruption 0.05 independently per key field on update observations; final queries use clean keys.

## Mean ± sample SD across five seeds

- **sparse_online**: accuracy 0.5842±0.0019; noise estimate 0.467; state 2370 B; processing 0.00376s/episode.
- **sparse_known**: accuracy 0.5771±0.0022; noise estimate nan; state 2370 B; processing 0.00289s/episode.
- **candidate_online**: accuracy 0.4980±0.0069; noise estimate 0.415; state 1307 B; processing 0.00060s/episode.
- **score_online**: accuracy 0.5913±0.0026; noise estimate 0.468; state 37217 B; processing 0.01395s/episode.
- **ensemble_online**: accuracy 0.5941±0.0031; noise estimate 0.455; state 221961 B; processing 0.03055s/episode.
- **known_mean**: accuracy 0.5824±0.0031; noise estimate nan; state 37193 B; processing 0.00775s/episode.
- **packed_edrn**: accuracy 0.3420±0.0026; noise estimate nan; state 1426 B; processing 0.00063s/episode.
- **last_write**: accuracy 0.5137±0.0053; noise estimate nan; state 17936 B; processing 0.00036s/episode.

- Paired score-online minus last-write difference: 0.0776±0.0045.
- Paired candidate-online minus last-write difference: -0.0157±0.0025.
- Raw: `results\raw\M03-BRN-NOISY-KEY-STRESS-V22_20261203_121301.json`

## Paired accuracy comparisons

- Sparse-online minus full score-gradient BRN: -0.007118 ± 0.001250.
- Sparse-online minus last-write: +0.070443 ± 0.004857.
- Sparse-online minus six-rate ensemble: -0.009961 ± 0.003165.
- Sparse-online minus fixed-mean Bayesian: +0.001801 ± 0.001993.
- Realized key corruption: 34,570 of 691,200 key fields (5.001%); 32,894 of 230,400 update events had at least one corrupted field.

