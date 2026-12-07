# M03-EDRN-CONFIDENCE-TUNING-V06

- Started UTC: 2026-12-02T17:39:35.329496+00:00
- Validation config: `{"experiment_id": "M03-EDRN-CONFIDENCE-TUNING-V06", "milestone": 3, "validation_seeds": [4409, 4507, 4603, 4703, 4801], "episodes_per_seed": 256, "contexts": 3, "subjects": 6, "relations": 2, "values": 12, "updates_per_episode": 108, "redundant_probability": 0.3, "revision_probability": 0.35, "noise_probability": 0.35, "support_thresholds": [2, 3, 4], "evidence_windows": [6, 12, 24]}`
- Purpose: tune the v0.3 support threshold and evidence horizon using validation seeds only. These scores must not be reported as a fresh-seed confirmation.
- Identical validation episodes are replayed for all candidate policies. The event stream has 36 initial bindings, 108 updates, then final delayed recall.

## Mean ± sample SD across five validation seeds

- **edrn_v02**: accuracy 0.3814±0.0032; writes 36.4; state 5648 B; processing 0.000082±0.000002s/episode.
- **last_write**: accuracy 0.6663±0.0065; writes 144.0; state 4480 B; processing 0.000051±0.000001s/episode.
- **v03_t2_w6**: accuracy 0.4098±0.0028; writes 38.4; state 10087 B; processing 0.000088±0.000001s/episode.
- **v03_t2_w12**: accuracy 0.4374±0.0034; writes 40.2; state 9887 B; processing 0.000087±0.000002s/episode.
- **v03_t2_w24**: accuracy 0.4728±0.0021; writes 42.4; state 9698 B; processing 0.000087±0.000001s/episode.
- **v03_t3_w6**: accuracy 0.3763±0.0026; writes 36.1; state 10259 B; processing 0.000088±0.000001s/episode.
- **v03_t3_w12**: accuracy 0.3801±0.0023; writes 36.3; state 10240 B; processing 0.000091±0.000013s/episode.
- **v03_t3_w24**: accuracy 0.3884±0.0036; writes 36.8; state 10192 B; processing 0.000087±0.000003s/episode.
- **v03_t4_w6**: accuracy 0.3747±0.0024; writes 36.0; state 10264 B; processing 0.000086±0.000002s/episode.
- **v03_t4_w12**: accuracy 0.3750±0.0023; writes 36.0; state 10264 B; processing 0.000086±0.000002s/episode.
- **v03_t4_w24**: accuracy 0.3765±0.0030; writes 36.1; state 10250 B; processing 0.000089±0.000003s/episode.

- Highest validation accuracy setting: `v03_t2_w24`. This selection is exploratory and requires confirmation on fresh seeds.
- Next: run a held-out seed comparison of the selected v0.3 setting with v0.2, last-write, RNN, GRU, and LSTM; do not retune on that held-out set.
- Raw record: `results\raw\M03-EDRN-CONFIDENCE-TUNING-V06_20261202_230938.json`
