# NATURAL-TEXT-RETRIEVAL-LM-ALICE-FULL-VALIDATION-V01

- **Question:** Does the retrieval/gating outcome persist when evaluating all of Alice’s chronological held-out tail?
- **Method:** evaluation only; reused five trained checkpoints from `NATURAL-TEXT-RETRIEVAL-LM-ALICE-TRANSFER-V01_20261210_130456`. No training was performed in this experiment. Same order-4 training-only index and causal validation lookup.
- **Data:** 154,473 UTF-8 bytes; 139,025 train and 15,448 validation bytes. Evaluated 15200 positions per seed.
- **Index:** 139,021 observations, 17,548 unique contexts; build 0.16s, RSS increase 6.96 MB.

## Results (mean ± sample SD, 5 seeds)

| Route | Validation NLL | PPL | Byte accuracy | Evaluated bytes | Retrieval coverage | Retrieval top-1 | Parameters | Bytes/sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gru_no_retrieval | 3.2567 ± 0.0194 | 25.97 ± 0.50 | 15.83% | 15200 | 0.0% | 0.0% | 16192 | 16933.7 |
| gru_fixed_retrieval_mix_020 | 2.3118 ± 0.0010 | 10.09 ± 0.01 | 50.40% | 15200 | 94.2% | 61.2% | 16192 | 4176.3 |
| gru_fixed_retrieval_mix_093 | 1.6439 ± 0.0019 | 5.18 ± 0.01 | 58.21% | 15200 | 94.2% | 61.2% | 16192 | 3913.7 |
| gru_learned_quality_gate | 1.6256 ± 0.0056 | 5.08 ± 0.03 | 58.20% | 15200 | 94.2% | 61.2% | 16673 | 4274.9 |

![Full validation NLL](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/NATURAL-TEXT-RETRIEVAL-LM-ALICE-FULL-VALIDATION-V01_20261210_132443.svg)

- Fixed .93 minus plain GRU: -1.61282 ± 0.02093 nats/byte; per seed [-1.6321130973414373, -1.6171984858261914, -1.579573661904586, -1.6073946034280875, -1.6278431566138019].
- Learned minus fixed .93: -0.01836 ± 0.00652; per seed [-0.01656832795394103, -0.02102525560479407, -0.027850446701049858, -0.016007076564588107, -0.010353262048018452].

This extends evaluation coverage only; checkpoint selection and model training are unchanged. It is not an independent retraining replication.

Raw: `results\raw\NATURAL-TEXT-RETRIEVAL-LM-ALICE-FULL-VALIDATION-V01_20261210_132443.json`.
