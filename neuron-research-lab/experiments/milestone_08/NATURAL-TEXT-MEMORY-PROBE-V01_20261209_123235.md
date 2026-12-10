# Natural text associative-memory probe V01

- Date: 2026-12-09; seeds: [1401, 1409, 1417]; CPU, PyTorch; 120 optimizer steps, batch 16, sequence context 96, GRU hidden 24, AdamW 0.001.
- Dataset: Tiny Shakespeare UTF-8 bytes, chronological 90/10 split. Same GRU architecture and training schedule for both conditions. The memory condition adds a training-only exact 4-byte-context → next-byte frequency cache and log-count bias (capped at 2.0) during validation. Cache built only from training bytes; validation lookups use causal preceding bytes.
- Parameters: 16192 in both conditions. Cache has 133,293 context-next-byte entries.

## Results (mean ± sample SD across 3 seeds)

| Condition | Validation NLL (nats/byte) | Perplexity | Byte accuracy | Training seconds |
|---|---:|---:|---:|---:|
| GRU | 3.3771 ± 0.0101 | 29.29 ± 0.30 | 14.82% ± 0.16 pp | 9.19 ± 4.60 |
| GRU + 4-byte cache | 3.4595 ± 0.0202 | 31.81 ± 0.64 | 10.35% ± 0.09 pp | 6.42 ± 0.78 |

![Validation NLL comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/NATURAL-TEXT-MEMORY-PROBE-V01_20261209_123235.svg)

## Interpretation

The exact cache hurt held-out language quality: paired NLL increased by 0.0824 ± 0.0104 nats/byte and byte accuracy fell by 4.47 ± 0.16 percentage points on all three seeds. Most held-out contexts did not provide useful training-cache matches, so the additive n-gram bias overrode useful neural predictions. The hypothesis that this simple cache improves general prose prediction is rejected for this setup. This is an associative baseline probe, not a BRN architecture and not a language-generation milestone.

The probe is deliberately small and its 120-step budget is insufficient for strong prose generation; it is only a paired integration screen. Raw records: `results/raw/NATURAL-TEXT-MEMORY-PROBE-V01_20261209_123235.json`. Runner: `scripts/run_natural_text_memory_probe_v01.py`. Architecture: `architectures/experimental/causal_ngram_relation_memory_v01.py`.
