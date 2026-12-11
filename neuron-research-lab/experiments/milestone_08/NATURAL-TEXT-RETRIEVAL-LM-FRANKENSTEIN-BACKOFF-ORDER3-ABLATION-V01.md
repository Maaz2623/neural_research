# NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-BACKOFF-ORDER3-ABLATION-V01

## Question and protocol

Does order-3-only fallback retain the quality gain of full order-4→3→2→1 fallback while reducing index build and storage costs? Both arms used five fresh paired Frankenstein seeds ([2601, 2603, 2607, 2611, 2617]), the same chronological split, 24-unit GRU, optimizer schedule, fixed λ=.93, and exhaustive 42,889-byte holdout. The full and order-3-only configurations each included plain GRU and exact order-4 routes.

## Results (mean ± sample SD)

| Backoff | NLL | Fallback usage | Coverage | Train s | B/s | Build s | Estimated index MB | RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Orders 3,2,1 | 1.50398 ± 0.00057 | 2.05% | 100.00% | 8.54 ± 0.59 | 15489.9 ± 2814.7 | 3.17 | 5.43 | 12.89 |
| Order 3 only | 1.50894 ± 0.00032 | 1.75% | 99.71% | 9.45 ± 2.54 | 15217.5 ± 1438.7 | 1.06 | 5.07 | 12.48 |

Exact order-4 NLL was 1.53526 in both configurations. Order-3-only minus full-backoff paired NLL was +0.00497 ± 0.00033 nats/byte; per seed [0.005425, 0.00503, 0.005053, 0.004528, 0.004805]. Order-3-only retained 84.1% of full backoff's paired NLL gain over exact order-4 retrieval (-0.02631 vs -0.03128 nats/byte).

## Decision

The order-3-only table reduces index build time and estimated payload, but it does not retain all of the full backoff NLL gain. Compare the paired loss of +0.00497 nats/byte with the saved storage and build time before choosing a default. Measured RSS deltas are allocator-sensitive; the order-3-only table changes RSS by -0.41 MB in this run.

No new neuron architecture is established. This is an external retrieval policy ablation. Raw comparison: `results/raw/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-BACKOFF-ORDER3-ABLATION-V01.json`.
