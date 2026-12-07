# M09-TINY-SHAKESPEARE-BYTE-LM-V02: first real-text byte-LM baseline

- Date: 2026-12-05
- Milestone: 8 — language feasibility
- Question: can our CPU setup train and evaluate causal next-token predictors on a real text corpus, and how do simple recurrent baselines compare with a small Transformer at a matched budget?
- Hypothesis: a small causal Transformer may learn short-range character/byte patterns more efficiently than RNN/GRU/LSTM at the same token and parameter budget.
- Decision: run a controlled baseline only; no BRN memory integration in this version.

## Design

- Dataset: Tiny Shakespeare raw UTF-8 byte stream, 1,115,394 bytes; source-order 90/10 split (1,003,854 train / 111,540 validation bytes). Source provenance in `datasets/generated/tiny_shakespeare_byte/README.md`.
- Task: causal byte prediction, vocabulary 256; cross entropy at every byte position. No word/subword tokenizer.
- Budget per model/seed: 250 AdamW updates, batch 16, context 128, 508,000 target bytes, lr 0.001, weight decay 0.01, gradient norm clip 1.0; 3 seeds 701/809/907.
- RNN hidden 24; GRU hidden 20; LSTM hidden 18; Transformer width 16, 4 heads, 1 layer. Exact parameter counts are below. Parameters are closely matched (~13k).
- Validation: 80 sampled batches per run. Throughput: 100 forward batches after 5 warmups. Process RSS sampled during training; models share one process, so RSS is not architecture-isolated and can miss short-lived spikes.
- Hardware: Intel Core i7-8665U, 4 cores/8 logical processors, CPU-only (CUDA unavailable), 4 PyTorch threads. Software: Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6.

## Results (mean ± sample SD across seeds)

| Model | Params | Val loss (nats/byte) ↓ | Val perplexity ↓ | Byte accuracy ↑ | Train time (s) | Train throughput (target bytes/s) ↑ | Inference throughput (bytes/s) ↑ | Peak process RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RNN | 13,792 | 3.105 ± 0.059 | 22.34 ± 1.32 | 0.1944 ± 0.0279 | 6.06 ± 0.11 | 83892 ± 1550 | 492587 ± 49415 | 300.4 ± 0.9 |
| GRU | 13,056 | 3.183 ± 0.060 | 24.15 ± 1.48 | 0.1631 ± 0.0086 | 14.37 ± 0.37 | 35376 ± 911 | 191370 ± 22675 | 301.0 ± 0.0 |
| TRANSFORMER | 13,808 | 3.028 ± 0.029 | 20.66 ± 0.59 | 0.2055 ± 0.0096 | 3.96 ± 0.40 | 129058 ± 12650 | 291033 ± 28479 | 314.2 ± 1.2 |
| LSTM | 12,244 | 3.305 ± 0.015 | 27.24 ± 0.41 | 0.1491 ± 0.0003 | 2.35 ± 0.16 | 216670 ± 14599 | 1004992 ± 77533 | 356.0 ± 32.7 |

![M09 baseline graph](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M09-TINY-SHAKESPEARE-BYTE-LM-V02_20261205_115856.svg)

## Interpretation

- Best held-out loss was TRANSFORMER. This identifies the strongest of these four baselines at this short budget; it is not evidence against recurrent models in general.
- LSTM had the shortest training time and highest measured inference throughput in this CPU run; Transformer had the best validation loss. Timing depends on implementation, CPU, threads, and batch shape.
- All four models produced mostly noisy/garbled byte samples after only 250 updates. They learned local byte statistics but are not yet useful language generators.
- Peak RSS is process-level sampled memory. All model/seed runs execute sequentially in one process, so allocator retention and the PyTorch runtime contaminate per-model differences; do not interpret RSS as an architecture memory ranking. No new relational neuron / BRN method was compared; existing structured-memory results use a different task and are not a fair language baseline.
- This is a tiny causal byte-level LM experiment, not a modern LLM: corpus is small, vocabulary is raw bytes, models have ~12–14k parameters, and only ~0.5M target bytes were trained per seed.

## What was tested / learned

1. Ran RNN, GRU, LSTM, and causal Transformer with identical corpus, chronological split, seeds, update count, target-byte count, context, optimizer, and batch size.
2. Parameter counts were closely matched (12,244–13,808).
3. Transformer had the lowest mean held-out loss; LSTM trained fastest and had the highest inference throughput. GRU had the highest loss and was the slowest recurrent model on this CPU.
4. No continual learning or relational memory was tested. There is no win claim for our method versus these models.
5. The first v02 attempt stopped at LSTM dispatch because the runner routed only RNN and GRU to recurrent cells; it produced no aggregate raw result and is excluded. The dispatch was fixed and the full matched run was repeated; partial checkpoints remain under their original timestamp.

## Reproduction and artifacts

- Config: `experiment_configs/m09_tiny_shakespeare_byte_lm_v02.json`
- Runner: `scripts/run_m09_tiny_shakespeare_byte_lm_v02.py`
- Raw per-seed metrics and generated samples: `results/raw/M09-TINY-SHAKESPEARE-BYTE-LM-V02_20261205_115856.json`
- Graph: `results/plots/M09-TINY-SHAKESPEARE-BYTE-LM-V02_20261205_115856.svg`
- Leaderboard: `results/leaderboard/language_model_byte.csv`
- Checkpoints: `checkpoints/M09-TINY-SHAKESPEARE-BYTE-LM-V02/20261205_115856/`
- Re-run: `.venv\Scripts\python.exe scripts\run_m09_tiny_shakespeare_byte_lm_v02.py`

## Limitations / next decision

- Validation uses random overlapping contexts from the final chronological tenth; it is not an independent source or domain test.
- Three seeds are a small initial sample; the 250-update budget is intentionally a feasibility run.
- Full-sequence long-context behavior, calibration, decoding quality, and robust text generalization are untested.
- Next: add a fixed validation stream and extend training curves to 1k/5k updates; then integrate a learned byte-to-relation memory route with a learned byte-to-relation memory route and compare same-budget Transformer-only, Transformer+BRN, and Transformer+simple key-value memory. Pre-register the memory-task data split and measure language loss, retention, tokens/s, parameter count, and memory in isolated runs.
