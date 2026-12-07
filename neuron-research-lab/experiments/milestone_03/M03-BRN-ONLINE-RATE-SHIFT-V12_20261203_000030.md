# M03-BRN-ONLINE-RATE-SHIFT-V12

- Started UTC: 2026-12-02T18:30:30.492033+00:00
- Config: `{"experiment_id": "M03-BRN-ONLINE-RATE-SHIFT-V12", "milestone": 3, "benchmark": "continual-relations-switching-noise-delayed-recall", "seeds": [8101, 8209, 8303], "train_episodes": 512, "test_episodes": 256, "contexts": 3, "subjects": 6, "relations": 2, "values": 12, "updates_per_episode": 108, "revision_probability": 0.35, "noise_rates": [0.05, 0.5], "switch_fraction": 0.5, "noise_candidates": [0.05, 0.15, 0.25, 0.35, 0.45, 0.55], "rate_forgetting": 0.02, "support_threshold": 2, "evidence_window": 24, "epochs": 20, "batch_size": 64, "learning_rate": 0.003, "hidden_sizes": {"rnn": 32, "gru": 20, "lstm": 20}}`
- Environment: `{"python": "3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]", "platform": "Windows-11-10.0.26300-SP0", "torch": "2.15.0+cpu", "numpy": "2.3.0", "device": "cpu", "threads": 4}`
- Question: can online model averaging adapt its noise-rate estimate after a within-stream distribution shift?
- Adaptive model: six packed categorical filters share a candidate noise-rate grid; posterior model weights update from predictive likelihood, with configured forgetting. It is told the revision rate (0.35), but not the changing noise rate.
- Data: 36 initial relation bindings, 108 updates; noise rate switches from 0.05 to 0.50 at the midpoint; revision probability remains 0.35; redundant rate fills the remainder; final queries occur after all updates.
- RNN/GRU/LSTM train for 20 epochs on the same independent training streams, split, and seeds. Memory methods replay identical held-out streams.

## Mean ± sample SD across three seeds

- **rnn**: accuracy 0.0776±0.0023; params 2284; train 5.43±0.32s; inference 0.027s.
- **gru**: accuracy 0.0811±0.0011; params 3072; train 13.80±0.35s; inference 0.080s.
- **lstm**: accuracy 0.0812±0.0035; params 4012; train 3.70±0.18s; inference 0.040s.
- **adaptive_bayes**: accuracy 0.5984±0.0097; state 11037 B; processing 0.024651s/episode; final estimated noise 0.359.
- **known_mean_bayes**: accuracy 0.6012±0.0059; state 1949 B; processing 0.001314s/episode; final estimated noise nan.
- **edrn_v04_packed**: accuracy 0.4633±0.0060; state 562 B; processing 0.000119s/episode; final estimated noise nan.
- **last_write**: accuracy 0.6012±0.0059; state 4480 B; processing 0.000062s/episode; final estimated noise nan.

- Limit of this cycle: revision probability remains supplied; only noise rate is inferred. Evaluate the estimate and accuracy against fixed-rate last-write and known-mean Bayesian references; do not infer general performance from one shift pattern.
- Raw record: `results\raw\M03-BRN-ONLINE-RATE-SHIFT-V12_20261203_000030.json`
