# M03-BRN-SPARSE-SHIFT-GENERALIZATION-V21

- Started UTC: 2026-12-03T06:24:50.579729+00:00
- Config: `{"experiment_id": "M03-BRN-SPARSE-SHIFT-GENERALIZATION-V21", "milestone": 3, "validation_source": "M03-BRN-SCORE-RATE-TUNING-V15", "seeds": [15107, 15203, 15301, 15401, 15511], "episodes_per_seed": 64, "contexts": 4, "subjects": 12, "relations": 3, "values": 32, "updates_per_episode": 720, "revision_probability": 0.25, "noise_rates": [0.2, 0.45], "switch_fraction": 0.5, "initial_noise": 0.3, "rate_step": 0.002, "support_threshold": 2, "evidence_window": 24}`
- Fresh-seed paired comparison of adaptive and sparse relational-memory methods.
- Each method receives the same generated streams per seed. Online methods estimate noise; fixed-rate Bayesian methods use the average rate 0.325; last-write and packed EDRN use event rules.
- 5 seeds, 64 episodes each, 720 updates; noise shifts 0.2→0.45 at midpoint; final queries.

## Mean ± sample SD across five seeds

- **sparse_online**: accuracy 0.6287±0.0057; noise estimate 0.438; state 2370 B; processing 0.00371s/episode.
- **sparse_known**: accuracy 0.6281±0.0047; noise estimate nan; state 2370 B; processing 0.00280s/episode.
- **candidate_online**: accuracy 0.5638±0.0056; noise estimate 0.378; state 1307 B; processing 0.00061s/episode.
- **score_online**: accuracy 0.6337±0.0056; noise estimate 0.439; state 18785 B; processing 0.01298s/episode.
- **ensemble_online**: accuracy 0.6300±0.0043; noise estimate 0.439; state 111369 B; processing 0.03184s/episode.
- **known_mean**: accuracy 0.6311±0.0040; noise estimate nan; state 18761 B; processing 0.00786s/episode.
- **packed_edrn**: accuracy 0.3566±0.0058; noise estimate nan; state 1426 B; processing 0.00070s/episode.
- **last_write**: accuracy 0.5724±0.0062; noise estimate nan; state 17936 B; processing 0.00038s/episode.

- Paired score-online minus last-write difference: 0.0613±0.0056.
- Paired candidate-online minus last-write difference: -0.0085±0.0020.
- Raw: `results\raw\M03-BRN-SPARSE-SHIFT-GENERALIZATION-V21_20261203_115533.json`

## Paired accuracy comparisons

- Sparse-online minus full score-gradient BRN: -0.004948 ± 0.001403.
- Sparse-online minus last-write: +0.056359 ± 0.005200.
- Sparse-online minus the six-rate ensemble: -0.001280 ± 0.001759.
