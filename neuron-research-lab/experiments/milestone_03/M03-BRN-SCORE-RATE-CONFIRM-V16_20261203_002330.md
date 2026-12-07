# M03-BRN-SCORE-RATE-CONFIRM-V16

- Started UTC: 2026-12-02T18:52:25.625545+00:00
- Config: `{"experiment_id": "M03-BRN-SCORE-RATE-CONFIRM-V16", "milestone": 3, "validation_source": "M03-BRN-SCORE-RATE-TUNING-V15", "seeds": [12107, 12203, 12301, 12401, 12511], "episodes_per_seed": 128, "contexts": 3, "subjects": 6, "relations": 2, "values": 12, "updates_per_episode": 720, "revision_probability": 0.35, "noise_rates": [0.05, 0.5], "switch_fraction": 0.5, "initial_noise": 0.25, "rate_step": 0.002, "support_threshold": 2, "evidence_window": 24}`
- Fresh-seed confirmation of the validation-selected score step 0.002.
- Each method receives the same generated streams for each seed. The estimator knows revision rate but learns noise online; known-mean Bayesian receives average noise 0.275; ensemble online uses six candidate rates; last-write and packed EDRN see only events.
- Five seeds, 128 episodes each, 720 updates; noise shifts 0.05→0.50 at midpoint; delayed final queries.

## Mean ± sample SD across five seeds

- **score_online**: accuracy 0.5056±0.0053; noise estimate 0.482; state 1973 B; processing 0.01191s/episode.
- **ensemble_online**: accuracy 0.5069±0.0056; noise estimate 0.485; state 11037 B; processing 0.02872s/episode.
- **known_mean**: accuracy 0.5042±0.0082; noise estimate nan; state 1949 B; processing 0.00760s/episode.
- **packed_edrn**: accuracy 0.1812±0.0031; noise estimate nan; state 562 B; processing 0.00059s/episode.
- **last_write**: accuracy 0.5042±0.0082; noise estimate nan; state 4480 B; processing 0.00043s/episode.

- Paired score-online minus last-write difference: 0.0014±0.0035.
- Raw: `results\raw\M03-BRN-SCORE-RATE-CONFIRM-V16_20261203_002330.json`
