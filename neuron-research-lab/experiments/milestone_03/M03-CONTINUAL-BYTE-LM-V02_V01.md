# M03-CONTINUAL-BYTE-LM-V02 — sequential multi-document byte language learning

- **Question:** Does episodic replay reduce forgetting when one byte-GRU learns three books sequentially?
- **Protocol:** Five seeds, three rotated domain orders; each book has a chronological 90/10 train/validation split. Same 24-unit byte-GRU, AdamW, 150 updates per stage, batch 16, context 96.
- **Routes:** sequential fine-tuning and cumulative reservoir replay. Replay uses half the minibatch for stored windows from all previously seen books and half for the current book; update count and tokens per update are identical. Capacity is 4,096 windows, allocated evenly across learned books (1,365 per book at the final stage).
- **Evaluation:** Complete held-out tail of every seen book after each stage. Stage 3 metrics are paired across all five seeds and the same domain order for both routes. Retention is measured relative to each book's first post-learning score.
- **Environment:** Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6, CPU, 2 threads.

## Final-stage results

| Route | Corpus | NLL mean ± SD | Perplexity | Byte accuracy |
|---|---|---:|---:|---:|
| sequential_finetune | shakespeare | 2.9495 ± 0.1707 (n=5) | 19.32 | 0.2528 |
| sequential_finetune | frankenstein | 2.6331 ± 0.0629 (n=5) | 13.94 | 0.2920 |
| sequential_finetune | alice | 2.6495 ± 0.1162 (n=5) | 14.22 | 0.3296 |
| reservoir_replay_50pct | shakespeare | 2.8373 ± 0.0154 (n=5) | 17.07 | 0.2619 |
| reservoir_replay_50pct | frankenstein | 2.5937 ± 0.0238 (n=5) | 13.38 | 0.2930 |
| reservoir_replay_50pct | alice | 2.5841 ± 0.0339 (n=5) | 13.26 | 0.3290 |

Paired replay-minus-sequential final NLL: Shakespeare -0.1121 ± 0.1758; Frankenstein -0.0394 ± 0.0403; Alice -0.0654 ± 0.0965 nats/byte. Negative favors replay. Each contrast has five matched seeds; the effects vary substantially by seed and are not treated as a reliable replay win.

## Cost

| Route | Parameters | Total train time mean ± SD (s) | Peak process RSS mean ± SD (MB) | Replay raw payload |
|---|---:|---:|---:|---:|
| sequential_finetune | 18,768 | 25.2 ± 5.6 | 360.3 ± 9.0 | 0 B |
| reservoir_replay_50pct | 18,768 | 21.2 ± 0.9 | 365.7 ± 7.2 | 397,215 B |

![Full-tail language quality over learning stages](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M03-CONTINUAL-BYTE-LM-V02_V01.svg)

## Retention and interpretation

- sequential_finetune, shakespeare: final minus first post-learning NLL -0.0857 ± 0.0898 nats/byte, n=3 (negative means later training helped).
- sequential_finetune, frankenstein: final minus first post-learning NLL -0.2089 ± 0.0818 nats/byte, n=4 (negative means later training helped).
- sequential_finetune, alice: final minus first post-learning NLL -0.1196 ± 0.2545 nats/byte, n=3 (negative means later training helped).
- reservoir_replay_50pct, shakespeare: final minus first post-learning NLL -0.3473 ± 0.1418 nats/byte, n=3 (negative means later training helped).
- reservoir_replay_50pct, frankenstein: final minus first post-learning NLL -0.2901 ± 0.0810 nats/byte, n=4 (negative means later training helped).
- reservoir_replay_50pct, alice: final minus first post-learning NLL -0.2705 ± 0.2385 nats/byte, n=3 (negative means later training helped).

This schedule did **not** produce catastrophic forgetting: average NLL improved on every book after subsequent training, even for sequential fine-tuning. The three public-domain books share style/vocabulary, so this is compatible with positive cross-domain transfer and does not establish robustness to conflicting information or unrelated distributions. Replay effects on final NLL were mixed within seeds: its paired effect SD was larger than the mean on all three corpora. The hypothesis that replay would clearly reduce forgetting is therefore **inconclusive**, and the experiment does not yet earn the language-model retention gate.

The cumulative replay buffer reached 4,095 windows × 97 bytes = 397,215 raw payload bytes, before Python object overhead. Peak RSS reflects the whole Python/PyTorch process and is not attributable solely to the replay buffer.

## Limitations and next experiment

Small models, short training budgets, three related corpora, only three fixed order rotations, and one replay ratio. The benchmark tests continual language modeling but no relational-neuron memory. Next use less-related domains or controlled conflicting document facts, increase order crossing, and compare a replay buffer with a persistent associative-memory route while reporting complete text quality and costs.

## Reproduction

`.venv\Scripts\python.exe scripts/run_m03_continual_byte_lm_v01.py`; fixed configuration: `experiment_configs/m03_continual_byte_lm_v01.json`. Raw all-stage records: `results/raw/M03-CONTINUAL-BYTE-LM-V02_V01.json`.
