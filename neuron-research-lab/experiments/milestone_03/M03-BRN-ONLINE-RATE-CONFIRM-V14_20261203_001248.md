# M03-BRN-ONLINE-RATE-CONFIRM-V14

- Started UTC: 2026-12-02T18:41:58.748954+00:00
- Config: `{"experiment_id": "M03-BRN-ONLINE-RATE-CONFIRM-V14", "milestone": 3, "validation_source": "M03-BRN-ONLINE-RATE-TUNING-V13", "seeds": [10103, 10211, 10301, 10427, 10501], "episodes_per_seed": 128, "contexts": 3, "subjects": 6, "relations": 2, "values": 12, "updates_per_episode": 720, "revision_probability": 0.35, "noise_rates": [0.05, 0.5], "switch_fraction": 0.5, "noise_candidates": [0.05, 0.15, 0.25, 0.35, 0.45, 0.55], "rate_forgetting": 0.02, "support_threshold": 2, "evidence_window": 24}`
- Fresh-seed confirmation of the validation-selected forgetting factor 0.02.
- The adaptive filter knows revision rate (0.35) but estimates noise online over six hypotheses. It is compared with a Bayesian filter using the average noise rate, packed threshold memory, and last-write.
- Five fresh seeds; 128 episodes per seed; 720 updates; noise changes from 0.05 to 0.50 halfway through each stream; delayed final recall.

## Mean ± sample SD across five seeds

- **adaptive**: accuracy 0.5066±0.0038; state 11037 B; processing 0.02795s/episode; estimated final noise 0.481.
- **known_mean**: accuracy 0.5017±0.0049; state 1949 B; processing 0.00818s/episode; estimated final noise nan.
- **packed_edrn**: accuracy 0.1829±0.0033; state 562 B; processing 0.00057s/episode; estimated final noise nan.
- **last_write**: accuracy 0.5017±0.0049; state 4480 B; processing 0.00028s/episode; estimated final noise nan.

- Paired adaptive-minus-last-write difference across seeds: 0.0049±0.0037.
- No neural baseline is included because this focused confirmation evaluates rate adaptation; the 20-epoch RNN/GRU/LSTM result on the shorter V12 stream is reported separately and is not pooled with these metrics.
- Raw: `results\raw\M03-BRN-ONLINE-RATE-CONFIRM-V14_20261203_001248.json`
