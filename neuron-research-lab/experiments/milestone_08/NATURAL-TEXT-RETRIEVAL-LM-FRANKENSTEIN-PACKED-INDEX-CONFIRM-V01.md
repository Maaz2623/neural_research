# NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-PACKED-INDEX-CONFIRM-V01

## Question and protocol

Does the exact packed-key retrieval implementation preserve NLL and improve cost on unseen seeds? Both index variants used the same five fresh seeds, Frankenstein split, model, routes, optimizer schedule, and exhaustive holdout. The tuple control ran first; the packed variant followed. Retrieval distributions were checked for feature parity before the full runs.

## Results (mean ± sample SD)

| Route | Tuple NLL | Packed NLL | Tuple train s | Packed train s | Tuple B/s | Packed B/s | Tuple RSS MB | Packed RSS MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gru_fixed_retrieval_mix_020 | 2.2694 ± 0.0170 | 2.2694 ± 0.0170 | 35.14 ± 3.13 | 9.84 ± 2.38 | 5087.8 ± 406.7 | 17045.6 ± 626.3 | 11.44 | 10.09 |
| gru_fixed_retrieval_mix_093 | 1.5349 ± 0.0007 | 1.5349 ± 0.0007 | 33.84 ± 2.17 | 8.14 ± 0.39 | 4975.4 ± 446.0 | 16329.0 ± 1090.6 | 11.44 | 10.09 |
| gru_learned_quality_gate | 1.5371 ± 0.0032 | 1.5371 ± 0.0032 | 32.69 ± 1.51 | 8.57 ± 0.45 | 4741.3 ± 612.9 | 16956.0 ± 618.6 | 11.44 | 10.09 |

### Paired gru_fixed_retrieval_mix_020 effects (packed minus tuple)

- NLL: +0.000000 ± 0.000000; per seed [0.0, 0.0, 0.0, 0.0, 0.0]
- Training seconds: -25.295 ± 3.330; including index build: -25.002 ± 3.330.
- Throughput B/s: +11957.8 ± 834.3.

### Paired gru_fixed_retrieval_mix_093 effects (packed minus tuple)

- NLL: +0.000000 ± 0.000000; per seed [0.0, 0.0, 0.0, 0.0, 0.0]
- Training seconds: -25.707 ± 1.845; including index build: -25.414 ± 1.845.
- Throughput B/s: +11353.6 ± 846.9.

### Paired gru_learned_quality_gate effects (packed minus tuple)

- NLL: +0.000000 ± 0.000000; per seed [0.0, 0.0, 0.0, 0.0, 0.0]
- Training seconds: -24.114 ± 1.805; including index build: -23.821 ± 1.805.
- Throughput B/s: +12214.6 ± 511.0.

## Interpretation and limits

For fixed λ=.93, paired NLL is exactly unchanged across these seeds. Including index build, the packed implementation trained 3.92× faster; full-holdout throughput was 3.28× higher. Estimated payload size was 0.840× the tuple index; measured RSS delta was 0.882×. The per-seed differences are in the raw artifact.

This supports the packed exact-order index as a faster implementation on this CPU and corpus. It does not establish a new neuron, a general language-model improvement, or GPU performance. RSS measurements include allocator effects. The fresh-seed confirmatory runs were executed sequentially, so CPU load and thermal drift can affect timing, although the multi-fold gap is much larger than observed seed-to-seed variation.

The learned gate still has no consistent quality advantage over fixed λ=.93. Next, test the packed index on Alice with fresh paired seeds, then investigate variable-order/backoff only if it can improve retrieval NLL without erasing the measured speed gain.

Raw comparison: `results/raw/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-PACKED-INDEX-CONFIRM-V01.json`.
