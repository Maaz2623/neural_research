# M03-BRN-PACKED-NOISE-SWEEP-V11

- Started UTC: 2026-12-02T18:25:28.628652+00:00
- Config: `{"experiment_id": "M03-BRN-PACKED-NOISE-SWEEP-V11", "milestone": 3, "benchmark": "continual-relations-noise-rate-sweep-delayed-recall", "seeds": [7103, 7207, 7307, 7411, 7507], "episodes_per_seed": 256, "contexts": 3, "subjects": 6, "relations": 2, "values": 12, "updates_per_episode": 108, "revision_probability": 0.35, "noise_rates": [0.05, 0.15, 0.35, 0.5], "support_threshold": 2, "evidence_window": 24}`
- Environment: `{"python": "3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]", "platform": "Windows-11-10.0.26300-SP0", "numpy": "2.3.0", "device": "cpu"}`
- Question: does Bayesian relational filtering gain accuracy over last-write when noise varies relative to real revisions?
- Bayesian filter receives the exact generator rates (oracle calibration); event labels remain hidden. Other event memories receive only observations.
- Identical fresh test episodes per seed and noise rate are replayed across all four methods. Five seeds, 256 episodes per seed per condition. Revision probability is fixed at 0.35; redundant probability fills the remainder.

## Mean ± sample SD across five seeds

- Noise 0.05, **bayes_v05**: accuracy 0.9516±0.0009; state 10960 B; writes 81.3; processing 0.001033s/episode.
- Noise 0.05, **bayes_v06_packed**: accuracy 0.9516±0.0009; state 1949 B; writes 81.3; processing 0.000943s/episode.
- Noise 0.05, **edrn_v03**: accuracy 0.5748±0.0027; state 7719 B; writes 47.2; processing 0.000080s/episode.
- Noise 0.05, **edrn_v04_packed**: accuracy 0.5748±0.0027; state 562 B; writes 47.2; processing 0.000090s/episode.
- Noise 0.05, **last_write**: accuracy 0.9516±0.0009; state 4480 B; writes 144.0; processing 0.000050s/episode.
- Noise 0.15, **bayes_v05**: accuracy 0.8595±0.0051; state 10960 B; writes 94.9; processing 0.001030s/episode.
- Noise 0.15, **bayes_v06_packed**: accuracy 0.8595±0.0051; state 1949 B; writes 94.9; processing 0.000930s/episode.
- Noise 0.15, **edrn_v03**: accuracy 0.5448±0.0073; state 8210 B; writes 45.6; processing 0.000085s/episode.
- Noise 0.15, **edrn_v04_packed**: accuracy 0.5448±0.0073; state 562 B; writes 45.6; processing 0.000095s/episode.
- Noise 0.15, **last_write**: accuracy 0.8595±0.0051; state 4480 B; writes 144.0; processing 0.000052s/episode.
- Noise 0.35, **bayes_v05**: accuracy 0.6671±0.0036; state 10960 B; writes 101.8; processing 0.001060s/episode.
- Noise 0.35, **bayes_v06_packed**: accuracy 0.6671±0.0036; state 1949 B; writes 101.8; processing 0.000967s/episode.
- Noise 0.35, **edrn_v03**: accuracy 0.4730±0.0051; state 9696 B; writes 42.4; processing 0.000088s/episode.
- Noise 0.35, **edrn_v04_packed**: accuracy 0.4730±0.0051; state 562 B; writes 42.4; processing 0.000097s/episode.
- Noise 0.35, **last_write**: accuracy 0.6643±0.0037; state 4480 B; writes 144.0; processing 0.000058s/episode.
- Noise 0.50, **bayes_v05**: accuracy 0.5601±0.0071; state 10960 B; writes 91.0; processing 0.001111s/episode.
- Noise 0.50, **bayes_v06_packed**: accuracy 0.5601±0.0071; state 1949 B; writes 91.0; processing 0.001004s/episode.
- Noise 0.50, **edrn_v03**: accuracy 0.4194±0.0036; state 10404 B; writes 40.3; processing 0.000095s/episode.
- Noise 0.50, **edrn_v04_packed**: accuracy 0.4194±0.0036; state 562 B; writes 40.3; processing 0.000106s/episode.
- Noise 0.50, **last_write**: accuracy 0.5262±0.0040; state 4480 B; writes 144.0; processing 0.000056s/episode.

- Interpretation: this tests an oracle-calibrated Bayesian mechanism, not online estimation of unknown event rates. Compare accuracy and cost at each noise condition; no cross-condition aggregate is reported.
- Raw record: `results\raw\M03-BRN-PACKED-NOISE-SWEEP-V11_20261202_235547.json`
