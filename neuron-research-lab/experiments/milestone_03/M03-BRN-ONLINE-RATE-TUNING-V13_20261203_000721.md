# M03-BRN-ONLINE-RATE-TUNING-V13

- Start UTC: 2026-12-02T18:33:27.417890+00:00
- Config: `{"experiment_id": "M03-BRN-ONLINE-RATE-TUNING-V13", "milestone": 3, "validation_seeds": [9109, 9203, 9301, 9403, 9503], "episodes_per_seed": 64, "contexts": 3, "subjects": 6, "relations": 2, "values": 12, "updates_per_episode": 720, "revision_probability": 0.35, "noise_rates": [0.05, 0.5], "switch_fraction": 0.5, "noise_candidates": [0.05, 0.15, 0.25, 0.35, 0.45, 0.55], "forgetting_values": [0.02, 0.05, 0.1, 0.2, 0.35], "support_threshold": 2, "evidence_window": 24}`
- Validation only: these results select forgetting strength and are not a held-out claim.
- Each stream has 36 relation slots and 720 updates, giving much denser repeated evidence than V12. Noise shifts from 0.05 to 0.50 at midpoint; revision probability remains 0.35.
- Adaptive filter receives the revision rate and a grid of possible noise rates but not the true noise rate. Candidate model weights use recency forgetting.

## Mean ± sample SD over five validation seeds

- **adaptive_forgetting_0.02**: accuracy 0.5071±0.0131; final estimated noise 0.486; processing 0.15620s/episode.
- **adaptive_forgetting_0.05**: accuracy 0.5062±0.0131; final estimated noise 0.457; processing 0.13507s/episode.
- **adaptive_forgetting_0.1**: accuracy 0.5015±0.0145; final estimated noise 0.424; processing 0.13647s/episode.
- **adaptive_forgetting_0.2**: accuracy 0.4992±0.0156; final estimated noise 0.387; processing 0.14111s/episode.
- **adaptive_forgetting_0.35**: accuracy 0.5002±0.0146; final estimated noise 0.360; processing 0.13983s/episode.
- **known_mean**: accuracy 0.5004±0.0145; final estimated noise nan; processing 0.00773s/episode.
- **edrn_v04**: accuracy 0.1822±0.0031; final estimated noise nan; processing 0.00060s/episode.
- **last_write**: accuracy 0.5004±0.0145; final estimated noise nan; processing 0.00029s/episode.

- Accuracy-selected setting: `adaptive_forgetting_0.02`. Confirm only on fresh seeds.
- Raw: `results\raw\M03-BRN-ONLINE-RATE-TUNING-V13_20261203_000721.json`
