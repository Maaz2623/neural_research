# NATURAL-TEXT-RETRIEVAL-LM-ALICE-TRANSFER-V01

- Date/time: 20261210_130456; seeds [1801, 1807, 1813, 1819, 1821]; Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6; CPU-only, 2 threads.
- **Question:** Does the fixed high-weight training-only causal byte retrieval gain transfer to a different prose corpus?
- **Data:** `datasets/generated/alice_byte/alice.txt` UTF-8 bytes, chronological 90%/10% split. Project Gutenberg ebook #11 body; see dataset README for provenance. Validation used 3,800 bytes per seed (40 batches); not the entire 15,110-byte held-out tail.
- **Models:** same GRU backbone (hidden 24) and optimizer/update schedule (120 steps, batch 16, context 96, lr 0.001). Routes: gru_no_retrieval, gru_fixed_retrieval_mix_020, gru_fixed_retrieval_mix_093, gru_learned_quality_gate.
- **Index:** order-4 byte context; 139,021 training observations, 17,548 unique contexts; measured process RSS increase 7.16 MB; build 0.09s. RSS delta includes allocator effects.
- **Recovery:** all completed model checkpoints were loaded after a missing paired-contrast key stopped the original report stage; training durations retained from stdout, validation metrics recomputed from checkpoints.

## Results (mean ± sample SD, 5 seeds)

| Route | Validation NLL nats/byte | Perplexity | Byte accuracy | Retrieval coverage | Memory top-1 accuracy | Mean gate on hits | Parameters | Train s | Validation bytes/s | Index RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gru_no_retrieval | 3.2691 ± 0.0197 | 26.29 ± 0.51 | 15.72% | 0.0% | 0.0% | 0.000 | 16192 | 4.98 | 29146.6 | 0.00 |
| gru_fixed_retrieval_mix_020 | 2.2780 ± 0.0012 | 9.76 ± 0.01 | 51.58% | 94.8% | 63.0% | 0.200 | 16192 | 26.88 | 7362.7 | 7.16 |
| gru_fixed_retrieval_mix_093 | 1.5558 ± 0.0015 | 4.74 ± 0.01 | 60.31% | 94.8% | 63.0% | 0.930 | 16192 | 25.66 | 7508.3 | 7.16 |
| gru_learned_quality_gate | 1.5433 ± 0.0047 | 4.68 ± 0.02 | 60.36% | 94.8% | 63.0% | 0.887 | 16673 | 25.81 | 7168.1 | 7.16 |

![Validation NLL comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/NATURAL-TEXT-RETRIEVAL-LM-ALICE-TRANSFER-V01_20261210_130456.svg)

## Paired NLL effects

- gru_learned_quality_gate_minus_gru_fixed_retrieval_mix_093_nll: -0.01250 ± 0.00532; per-seed [-0.01161, -0.01423, -0.02013, -0.01108, -0.00548]
- gru_learned_quality_gate_minus_gru_fixed_retrieval_mix_020_nll: -0.73474 ± 0.00493; per-seed [-0.73579, -0.73812, -0.74043, -0.73036, -0.72898]
- gru_fixed_retrieval_mix_093_minus_gru_fixed_retrieval_mix_020_nll: -0.72223 ± 0.00227; per-seed [-0.72419, -0.72389, -0.7203, -0.71928, -0.7235]
- gru_learned_quality_gate_minus_gru_no_retrieval_nll: -1.72582 ± 0.01714; per-seed [-1.74726, -1.73113, -1.70125, -1.71837, -1.73108]
- gru_fixed_retrieval_mix_093_minus_gru_no_retrieval_nll: -1.71331 ± 0.02083; per-seed [-1.73565, -1.7169, -1.68112, -1.70729, -1.72561]

Primary contrast `gru_fixed_retrieval_mix_093_minus_gru_no_retrieval_nll`: -1.71331 ± 0.02083 nats/byte; lower is better. Criterion met: **True**.

## Interpretation

The high fixed retrieval weight transferred to this second prose corpus on the evaluated slice. The result supports retrieval augmentation for this small byte-LM setting, not a new neuron primitive or an efficient replacement for language models. Retrieval routes took materially longer to train and validate and used an external index. The learned gate beat fixed 0.93 by 0.01250 ± 0.00532 nats/byte on this corpus (5/5 seeds), unlike the Shakespeare V02 run where it lost by 0.00306 ± 0.00236. This corpus-sensitive reversal is a hypothesis to replicate, not proof of robust quality adaptation. Index storage and inference lookup costs are part of the system cost. Limits include one short book, one chronological split, 3,800 evaluated validation bytes, exact 4-byte contexts, and five seeds. Retrieval was about 5.2× slower to train and about 3.9× slower in validation throughput than the plain GRU here, despite lower NLL.

## Reproduction

Config `experiment_configs/natural_text_retrieval_lm_alice_transfer_v01.json`; runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; raw `results\raw\NATURAL-TEXT-RETRIEVAL-LM-ALICE-TRANSFER-V01_20261210_130456.json`.
