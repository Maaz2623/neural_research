# M03-NOISY-KEY-NEURAL-BASELINES-V24

- Start UTC: 2026-12-03T07:00:05.211337+00:00
- End UTC: 2026-12-03T07:12:58.657130+00:00
- Config: `{"experiment_id": "M03-NOISY-KEY-NEURAL-BASELINES-V24", "milestone": 3, "benchmark": "continual-relations-noisy-update-keys-delayed-recall", "source_experiment": "M03-BRN-NOISY-KEY-STRESS-V22_20261203_121301", "seeds": [16103, 16211, 16301, 16427, 16501], "train_episodes_per_seed": 128, "test_episodes_per_seed": 64, "contexts": 4, "subjects": 12, "relations": 3, "values": 64, "updates_per_episode": 720, "revision_probability": 0.25, "noise_rates": [0.15, 0.4], "switch_fraction": 0.5, "key_noise_probability": 0.05, "epochs": 12, "batch_size": 16, "learning_rate": 0.003, "weight_decay": 0.01, "hidden_sizes": {"rnn": 128, "gru": 96, "lstm": 80}, "torch_threads": 4}`
- Hardware/software: `{"python": "3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]", "platform": "Windows-11-10.0.26300-SP0", "torch": "2.15.0+cpu", "numpy": "2.3.0", "device": "cpu", "threads": 4, "cpu": "Intel64 Family 6 Model 142 Stepping 12, GenuineIntel", "logical_cpu_count": 8}`
- Research question: do trainable sequence baselines learn to retain and retrieve noisy relational bindings as effectively as the online BRN memory on the V22 distribution?
- Neural training data are independent generated episodes with the same stream distribution and key corruption; held-out episode seeds and key-corruption RNG exactly match V22; the sparse-online BRN control reproduces V22 to reported precision. Memory methods receive those held-out episodes online. This compares trained sequence learning to per-episode online memory and their resource costs, rather than equal compute budgets.
- Initial bindings and final query keys are clean. Each of the three update key fields is independently corrupted with probability 0.05. Noise shifts from 0.15 to 0.40; revision probability is 0.25. All queries occur after updates.
- Training: 128 episodes/seed, 12 epochs, batch 16, AdamW lr 0.003; hidden sizes {'rnn': 128, 'gru': 96, 'lstm': 80}; seeds [16103, 16211, 16301, 16427, 16501].

## Mean +/- sample SD across five seeds

- **RNN**: final-query accuracy 0.0151 +/- 0.0016; 35776 parameters (143104 B FP32 weights); train 32.59 +/- 2.20 s/seed; inference 1.266 s/seed; final training loss 4.1053 +/- 0.0027.
- **GRU**: final-query accuracy 0.0161 +/- 0.0013; 58912 parameters (235648 B FP32 weights); train 71.37 +/- 6.31 s/seed; inference 2.851 s/seed; final training loss 4.1229 +/- 0.0011.
- **LSTM**: final-query accuracy 0.0150 +/- 0.0013; 58624 parameters (234496 B FP32 weights); train 40.90 +/- 4.26 s/seed; inference 0.424 s/seed; final training loss 4.1248 +/- 0.0022.
- **sparse_online**: final-query accuracy 0.5842 +/- 0.0019; state 2370 B; processing 0.006259 s/episode.
- **score_online**: final-query accuracy 0.5913 +/- 0.0026; state 37217 B; processing 0.015879 s/episode.
- **last_write**: final-query accuracy 0.5137 +/- 0.0053; state 17936 B; processing 0.000358 s/episode.

## Paired differences

- **rnn_minus_gru**: -0.0009 +/- 0.0008 accuracy across paired seeds.
- **rnn_minus_lstm**: +0.0002 +/- 0.0021 accuracy across paired seeds.
- **sparse_online_minus_score_online**: -0.0071 +/- 0.0013 accuracy across paired seeds.
- **sparse_online_minus_last_write**: +0.0704 +/- 0.0049 accuracy across paired seeds.
- **sparse_online_minus_rnn**: +0.5690 +/- 0.0012 accuracy across paired seeds.
- **sparse_online_minus_gru**: +0.5681 +/- 0.0014 accuracy across paired seeds.
- **sparse_online_minus_lstm**: +0.5692 +/- 0.0029 accuracy across paired seeds.

## Interpretation

- Results are measured on this synthetic distribution only. Neural models receive a finite training set and update weights between episodes; relational rules start fresh and update state online during each test episode. Their state/parameter figures describe different resources and are reported separately.
- The trainable recurrent models finish at 1.50–1.61% accuracy, effectively the 1.5625% random-guess level for 64 values. Training loss remains near log(64), so this training run did not learn the delayed 144-relation recall task. This is a failed baseline-training result, not evidence that RNN/GRU/LSTM cannot solve it with a stronger training method. Their terminal-only supervision, 128 training episodes and modest hidden-state capacity are likely bottlenecks and need ablation.

- Graph: `results/plots/M03-NOISY-KEY-NEURAL-BASELINES-V24_20261203_123005.svg`.
- Raw results: `results\raw\M03-NOISY-KEY-NEURAL-BASELINES-V24_20261203_123005.json`

Reproduction command: `.venv/Scripts/python scripts/run_noisy_key_neural_baselines_v24.py --config experiment_configs/m03_noisy_keys_neural_v24.json`.
