# M03-BRN-SPARSE-ADAPTIVE-V20

- Started UTC: 2026-12-03T06:20:05.424448+00:00
- Config: `{"experiment_id": "M03-BRN-SPARSE-ADAPTIVE-V20", "milestone": 3, "validation_source": "M03-BRN-SCORE-RATE-TUNING-V15", "seeds": [14107, 14203, 14301, 14401, 14511], "episodes_per_seed": 64, "contexts": 4, "subjects": 12, "relations": 3, "values": 32, "updates_per_episode": 720, "revision_probability": 0.35, "noise_rates": [0.05, 0.5], "switch_fraction": 0.5, "initial_noise": 0.25, "rate_step": 0.002, "support_threshold": 2, "evidence_window": 24}`
- Fresh-seed comparison adding adaptive sparse Bayesian relational memory.
- Each method receives the same generated streams for each seed. Online methods know revision rate and estimate noise; known-mean Bayesian receives average noise 0.275; ensemble online uses six candidate rates; last-write and packed EDRN see only events.
- Five seeds, 64 episodes each, 720 updates; noise shifts 0.05→0.50 at midpoint; delayed final queries.

## Mean ± sample SD across five seeds

- **sparse_online**: accuracy 0.5583±0.0059; noise estimate 0.563; state 2370 B; processing 0.00428s/episode.
- **sparse_known**: accuracy 0.5340±0.0046; noise estimate nan; state 2370 B; processing 0.00333s/episode.
- **candidate_online**: accuracy 0.5340±0.0046; noise estimate 0.206; state 1307 B; processing 0.00069s/episode.
- **score_online**: accuracy 0.5585±0.0060; noise estimate 0.563; state 18785 B; processing 0.01511s/episode.
- **ensemble_online**: accuracy 0.5520±0.0076; noise estimate 0.485; state 111369 B; processing 0.03295s/episode.
- **known_mean**: accuracy 0.5340±0.0046; noise estimate nan; state 18761 B; processing 0.00796s/episode.
- **packed_edrn**: accuracy 0.2396±0.0053; noise estimate nan; state 1426 B; processing 0.00082s/episode.
- **last_write**: accuracy 0.5340±0.0046; noise estimate nan; state 17936 B; processing 0.00038s/episode.

- Paired score-online minus last-write difference: 0.0245±0.0036.
- Paired candidate-online minus last-write difference: 0.0000±0.0000.
- Raw: `results\raw\M03-BRN-SPARSE-ADAPTIVE-V20_20261203_115056.json`

## Paired accuracy comparisons

- Sparse-online minus full score-gradient BRN: -0.000195 ± 0.001661 across the five paired seeds.
- Sparse-online minus last-write: +0.024284 ± 0.002747.
- Sparse-online minus the six-rate ensemble: +0.006293 ± 0.005660.

