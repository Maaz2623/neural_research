# NATURAL-TEXT-RETRIEVAL-LM-ALICE-BACKOFF-ORDER3-ABLATION-V01

## Question and protocol

Does order-3-only fallback retain full 4→3→2→1 fallback quality on Alice, where exact order-4 coverage is lower? Five fresh paired seeds ([2701, 2707, 2711, 2713, 2719]), same 90/10 split, 24-unit byte GRU, training schedule, fixed λ=.93, and exhaustive 15,447-byte holdout per seed. Each index configuration includes plain GRU and exact order-4 controls.

## Results (mean ± sample SD)

| Backoff | NLL | Fallback use | Coverage | Training s | Validation B/s | Build s | Estimated MB | RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Orders 3,2,1 | 1.57679 ± 0.00135 | 5.85% | 100.00% | 8.86 ± 1.61 | 15631.3 ± 2810.0 | 0.623 | 3.590 | 8.57 |
| Order 3 only | 1.59140 ± 0.00193 | 4.42% | 98.56% | 10.13 ± 3.33 | 14444.1 ± 1736.4 | 0.382 | 3.273 | 8.20 |

Order-3-only minus full-backoff NLL: +0.01462 ± 0.00069 nats/byte; per seed [0.014065, 0.013907, 0.014922, 0.014582, 0.015606]. Order-3-only retained 78.9% of full fallback's paired gain versus exact order-4 (-0.05450 vs -0.06911 nats/byte). Exact order-4 NLL was 1.64590 in both configurations.

## Decision

Order-3-only reduces build time and estimated payload but gives back a consistent portion of the NLL improvement. It also leaves 1.44% of targets without retrieval, versus zero with full fallback. Choose it only when the roughly +0.015 nats/byte penalty is acceptable for the smaller index. The quality and coverage gains remain retrieval augmentation over a GRU, not a new neuron result. RSS is allocator-sensitive.

Raw paired comparison: `results/raw/NATURAL-TEXT-RETRIEVAL-LM-ALICE-BACKOFF-ORDER3-ABLATION-V01.json`.
