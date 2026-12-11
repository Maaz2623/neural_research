# NATURAL-TEXT-RETRIEVAL-LM-ALICE-PACKED-INDEX-CONFIRM-V01

## Question and protocol

Does the packed exact order-4 index transfer its cost reduction to Alice while preserving retrieval quality? Five fresh paired seeds were run on the same chronological split with identical 24-unit GRUs, update schedule, and full validation tail. The only intended change is tuple/Counter versus packed integer/NumPy index lookup.

## Results (mean ± sample SD)

| Route | Tuple NLL | Packed NLL | Tuple train s | Packed train s | Tuple B/s | Packed B/s | Tuple index RSS MB | Packed index RSS MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gru_no_retrieval | 3.2888 ± 0.0256 | 3.2888 ± 0.0256 | 6.99 ± 2.21 | 6.12 ± 1.53 | 16778.0 ± 6512.5 | 19453.2 ± 6624.7 | 0.00 | 0.00 |
| gru_fixed_retrieval_mix_093 | 1.6487 ± 0.0004 | 1.6487 ± 0.0004 | 31.02 ± 1.55 | 8.80 ± 2.20 | 5334.0 ± 825.2 | 15632.7 ± 3659.3 | 7.09 | 6.14 |

Paired gru_no_retrieval packed-minus-tuple NLL: +0.000000 ± 0.000000; per seed [0.0, 0.0, 0.0, 0.0, 0.0].
Paired throughput difference: +2675.3 ± 11733.9 B/s.

Paired gru_fixed_retrieval_mix_093 packed-minus-tuple NLL: +0.000000 ± 0.000000; per seed [0.0, 0.0, 0.0, 0.0, 0.0].
Paired throughput difference: +10298.7 ± 4051.6 B/s.

## Interpretation and limits

For fixed λ=.93, NLL is exactly unchanged across all five paired seeds. Including index construction, packed training was 3.47× faster. Validation throughput was 2.93× higher. Estimated index bytes declined from 2.79 to 2.30 MB; measured RSS delta declined from 7.09 to 6.14 MB.

The speed and memory direction transfers from Frankenstein to Alice. This supports packed lookup as the CPU implementation for these two corpora, with allocator and run-order effects limiting precise timing claims. Retrieval still uses external memory and does not change the underlying GRU representation. Next, make the packed index the default implementation and evaluate variable-order/backoff against this faster exact-match baseline.

Raw comparison: `results/raw/NATURAL-TEXT-RETRIEVAL-LM-ALICE-PACKED-INDEX-CONFIRM-V01.json`.
