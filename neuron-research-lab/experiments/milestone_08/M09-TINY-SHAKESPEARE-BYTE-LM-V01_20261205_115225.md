# M09-TINY-SHAKESPEARE-BYTE-LM-V01: first real-text byte-LM baseline

- Date: 2026-12-05
- Milestone: 8 — language feasibility
- Question: can our CPU setup train and evaluate causal next-token predictors on a real text corpus, and how do simple recurrent baselines compare with a small Transformer at a matched budget?
- Hypothesis: a small causal Transformer may learn short-range character/byte patterns more efficiently than RNN/GRU at the same token and parameter budget.
- Decision: run a controlled baseline only; no BRN memory integration in this version.

## Design

- Dataset: Tiny Shakespeare raw UTF-8 byte stream, 1,115,394 bytes; source-order 90/10 split (1,003,854 train / 111,540 validation bytes). Source provenance in `datasets/generated/tiny_shakespeare_byte/README.md`.
- Task: causal byte prediction, vocabulary 256; cross entropy at every byte position. No word/subword tokenizer.
- Budget per model/seed: 250 AdamW updates, batch 16, context 128, 508,000 target bytes, lr 0.001, weight decay 0.01, gradient norm clip 1.0; 3 seeds 701/809/907.
- RNN hidden 24; GRU hidden 20; Transformer width 16, 4 heads, 1 layer. Exact parameter counts are below. Parameters are closely matched (~13k).
- Validation: 80 sampled batches per run. Throughput: 100 forward batches after 5 warmups. Process RSS sampled during training; peak can miss short-lived spikes.
- Hardware: Intel Core i7-8665U, 4 cores/8 logical processors, CPU-only (CUDA unavailable), 4 PyTorch threads. Software: Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6.

## Results (mean ± sample SD across seeds)

| Model | Params | Val loss (nats/byte) ↓ | Val perplexity ↓ | Byte accuracy ↑ | Train time (s) | Train throughput (target bytes/s) ↑ | Inference throughput (bytes/s) ↑ | Peak process RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RNN | 13,792 | 3.105 ± 0.059 | 22.34 ± 1.32 | 0.1944 ± 0.0279 | 6.71 ± 0.28 | 75827 ± 3185 | 455545 ± 3864 | 301.1 ± 0.5 |
| GRU | 13,056 | 3.183 ± 0.060 | 24.15 ± 1.48 | 0.1631 ± 0.0086 | 14.94 ± 0.26 | 34014 ± 577 | 194194 ± 9271 | 302.4 ± 0.0 |
| TRANSFORMER | 13,808 | 3.028 ± 0.029 | 20.66 ± 0.59 | 0.2055 ± 0.0096 | 4.22 ± 0.30 | 120765 ± 8783 | 279264 ± 22811 | 315.6 ± 1.3 |

![M09 baseline graph](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M09-TINY-SHAKESPEARE-BYTE-LM-V01_20261205_115225.svg)

## Interpretation

- Best held-out loss was TRANSFORMER. This is evidence the small Transformer was the strongest of these three baselines at this short budget; it is not evidence against recurrent models in general.
- Transformer was fastest to train in this CPU run, but RNN had higher measured inference throughput. Inference timing includes this implementation’s full-context forward pass and should not be generalized beyond the tested CPU and batch shape.
- All three models produced mostly noisy/garbled byte samples after only 250 updates. Training loss/sample quality and a larger held-out evaluation are needed before treating this as useful language generation.
- No new relational neuron / BRN method was compared. The existing structured-memory results use a different task and are not a fair baseline here.
- This is a tiny causal byte-level LM experiment, not a modern LLM: corpus is small, vocabulary is raw bytes, model has ~13k parameters, and only ~0.5M target bytes were trained per seed.

## What was tested / learned

1. Ran RNN, GRU, and causal Transformer with identical corpus, chronological split, seeds, update count, target-byte count, context, optimizer, and batch size.
2. Parameter counts were closely matched.
3. Transformer had the lowest mean held-out loss and highest training throughput; recurrent models were slower on training, while RNN inference throughput was higher.
4. No continual learning or relational memory was tested. There is no win claim for our method versus these models.

## Reproduction and artifacts

- Config: `experiment_configs/m09_tiny_shakespeare_byte_lm_v01.json`
- Runner: `scripts/run_m09_tiny_shakespeare_byte_lm_v01.py`
- Raw per-seed metrics and generated samples: `results/raw/M09-TINY-SHAKESPEARE-BYTE-LM-V01_20261205_115225.json`
- Graph: `results/plots/M09-TINY-SHAKESPEARE-BYTE-LM-V01_20261205_115225.svg`
- Leaderboard: `results/leaderboard/language_model_byte.csv`
- Checkpoints: `checkpoints/M09-TINY-SHAKESPEARE-BYTE-LM-V01/20261205_115225/`
- Re-run: `.venv\Scripts\python.exe scripts\run_m09_tiny_shakespeare_byte_lm_v01.py`

## Limitations / next decision

- Validation uses random overlapping contexts from the final chronological tenth; it is not an independent source or domain test.
- Three seeds are a small initial sample; the 250-update budget is intentionally a feasibility run.
- Full-sequence long-context behavior, calibration, decoding quality, and robust text generalization are untested.
- Next: extend the same-byte-budget training curve at 1k/5k updates and add LSTM as required control; then integrate the best decoder with a learned byte-to-relation memory route and compare same-budget Transformer-only, Transformer+BRN, and Transformer+simple key-value memory. Pre-register the memory-task data split and measure language loss, retention, tokens/s, parameters and peak RSS.
