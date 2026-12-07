# Benchmark definitions

## M00 independent next-symbol v1

Alphabet size K=8; independent uniform tokens; sequence length L=32. Predict each token from its preceding token, with a fixed train/test split generated from separate seeds. The optimal marginal token rate is 1/K. The experiment checks reproducibility and Markov fitting, not long-range recall.


## M08 synthetic templated text-to-relational-memory v1

Each episode initializes 64 `(context, subject, relation)` slots with one of 32 values, emits 160 updates, then asks a delayed query for every slot. Revision probability is 0.25 and observation-noise probability is 0.15. An update either revises the latent truth, emits a random incorrect value, or repeats the true value. Four familiar fact templates and four familiar query templates are used for parser training and in-template evaluation. Two different paraphrase templates are held out from parser training. The parser sees 12,000 independently generated utterances per seed. Three seeds are evaluated, with 48 episodes per seed and condition. Exact-value query accuracy, field-level parse accuracy, parser training/inference cost, memory state estimate, and online processing are reported separately. This is a synthetic text interface benchmark, not natural language modeling.


## M08 synthetic templated text-to-relational-memory v2

The V02 memory stream matches the V22 scale: 4 contexts × 12 subjects × 3 relations = 144 slots, 64 values, 720 update observations and final queries for all slots. Revision probability is 0.25; observation noise shifts from 0.15 to 0.40 halfway through the stream. Three seeds and 32 episodes/seed are used. The GRU parser trains on 16,000 utterances/seed and six fact plus six query templates; two different templates are held out. Memory comparisons include last-write, sparse BRN v0.11, and full score-gradient BRN v0.8. The exact parser is a diagnostic ceiling.


## M08 Transformer text/memory v1

The stream is generated as in M08 V02: 144 relation slots, 64 values, 720 updates, revision probability 0.25, and observation noise shifts 0.15→0.40 halfway through. Three seeds; eight test episodes per seed and wording, with 24 sampled final queries/episode shared across methods. A sentence-level Transformer parses all 720 update sentences and sampled queries; its predicted relation events feed last-write, sparse BRN, or full score-gradient BRN. A separately supervised direct QA Transformer sees only the most recent 96 text updates plus one query; its training uses 12 generated episodes and 24 sampled questions/episode. Its test context is shorter than the memory path, and repeated per-query attention is CPU-expensive. A latest-window oracle and chance 1/64 are reported. The first all-query attempt was stopped before generating results; the reported experiment is the reduced paired-query run.
