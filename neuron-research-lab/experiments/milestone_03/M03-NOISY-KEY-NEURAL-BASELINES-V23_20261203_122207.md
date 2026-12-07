# M03-NOISY-KEY-NEURAL-BASELINES-V23

- Start UTC: 2026-12-03T06:52:07.988695+00:00
- End UTC: 2026-12-03T06:57:42.150852+00:00
- Config: `{"experiment_id": "M03-NOISY-KEY-NEURAL-BASELINES-V23", "milestone": 3, "benchmark": "continual-relations-noisy-update-keys-delayed-recall", "source_experiment": "M03-BRN-NOISY-KEY-STRESS-V22_20261203_121301", "seeds": [16103, 16211, 16301, 16427, 16501], "train_episodes_per_seed": 128, "test_episodes_per_seed": 64, "contexts": 4, "subjects": 12, "relations": 3, "values": 64, "updates_per_episode": 720, "revision_probability": 0.25, "noise_rates": [0.15, 0.4], "switch_fraction": 0.5, "key_noise_probability": 0.05, "epochs": 8, "batch_size": 16, "learning_rate": 0.003, "weight_decay": 0.01, "hidden_sizes": {"rnn": 64, "gru": 48, "lstm": 48}, "torch_threads": 4}`
- Hardware/software: `{"python": "3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]", "platform": "Windows-11-10.0.26300-SP0", "torch": "2.15.0+cpu", "numpy": "2.3.0", "device": "cpu", "threads": 4, "cpu": "Intel64 Family 6 Model 142 Stepping 12, GenuineIntel", "logical_cpu_count": 8}`
- Research question: do trainable sequence baselines learn to retain and retrieve noisy relational bindings as effectively as the online BRN memory on the V22 distribution?
- Neural training data are independent generated episodes with the same stream distribution and key corruption; held-out episodes use the same distribution but a different seed offset from V22; the V24 rerun corrects this. Memory methods receive those held-out episodes online. This compares trained sequence learning to per-episode online memory and their resource costs, rather than equal compute budgets.
- Initial bindings and final query keys are clean. Each of the three update key fields is independently corrupted with probability 0.05. Noise shifts from 0.15 to 0.40; revision probability is 0.25. All queries occur after updates.
- Training: 128 episodes/seed, 8 epochs, batch 16, AdamW lr 0.003; hidden sizes {'rnn': 64, 'gru': 48, 'lstm': 48}; seeds [16103, 16211, 16301, 16427, 16501].

## Mean Â± sample SD across five seeds

- **RNN**: final-query accuracy 0.0156 Â± 0.0017; 13824 parameters (55296 B FP32 weights); train 12.41 Â± 1.46 s/seed; inference 0.961 s/seed; final training loss 4.1317 Â± 0.0015.
- **GRU**: final-query accuracy 0.0151 Â± 0.0010; 22576 parameters (90304 B FP32 weights); train 32.07 Â± 1.03 s/seed; inference 2.579 s/seed; final training loss 4.1433 Â± 0.0012.
- **LSTM**: final-query accuracy 0.0160 Â± 0.0010; 29056 parameters (116224 B FP32 weights); train 13.56 Â± 0.85 s/seed; inference 0.267 s/seed; final training loss 4.1448 Â± 0.0016.
- **sparse_online**: final-query accuracy 0.5865 Â± 0.0036; state 2370 B; processing 0.006041 s/episode.
- **score_online**: final-query accuracy 0.5928 Â± 0.0033; state 37217 B; processing 0.015560 s/episode.
- **last_write**: final-query accuracy 0.5107 Â± 0.0038; state 17936 B; processing 0.000362 s/episode.

## Paired differences

- **rnn_minus_gru**: +0.0005 Â± 0.0025 accuracy across paired seeds.
- **rnn_minus_lstm**: -0.0004 Â± 0.0009 accuracy across paired seeds.
- **sparse_online_minus_score_online**: -0.0063 Â± 0.0004 accuracy across paired seeds.
- **sparse_online_minus_last_write**: +0.0757 Â± 0.0056 accuracy across paired seeds.

## Interpretation

- Results are measured on this synthetic distribution only. Neural models receive a finite training set and update weights between episodes; relational rules start fresh and update state online during each test episode. Their state/parameter figures describe different resources and are reported separately.
- Clean initial bindings and clean final query keys leave open the harder test of noisy initialization or ambiguous query keys.

- Raw results: `results\raw\M03-NOISY-KEY-NEURAL-BASELINES-V23_20261203_122207.json`


## Reproducibility correction

This exploratory run used seed×1,000,000+500,000+i for held-out episodes. V22 used seed×1,000,000+i. V23 is preserved as a valid same-distribution diagnostic, but its held-out streams were not identical to V22 and its control scores must not be treated as a reproduction. Corrected exact-stream results are in V24.


Reproducibility correction: this run used the +500,000 seed offset for held-out episodes, while V22 used seed*1,000,000+i. V23 is preserved as an exploratory same-distribution diagnostic, not a V22 reproduction. V24 uses the exact V22 test streams.

Reproduction command: `.venv/Scripts/python scripts/run_noisy_key_neural_baselines_v23_exploratory.py --config experiment_configs/m03_noisy_keys_neural_v23.json` (historical split).
