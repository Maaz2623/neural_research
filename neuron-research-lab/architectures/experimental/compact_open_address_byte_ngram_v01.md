# Compact open-address byte n-gram memory V0.1

## Purpose

Provide a low-overhead causal byte-context memory for a byte-level language model. Unlike the entity-string arena, the indexed keys are 1–4 byte contexts and each context stores a sparse count distribution over next bytes.

## Mathematical definition

For context order `n`, map context `c=(b[t-n],...,b[t-1])` to counts `N(c,b)` for target byte `b[t]`. At query time, return normalized counts `p_mem(b|c)=N(c,b)/sum_b N(c,b)`. During training, subtract the current target occurrence once to avoid copying the answer from its own index entry. If the order-4 context has no remaining evidence, query orders 3, 2, then 1. A fixed mixture produces `p=(1-α)p_GRU+α p_mem` on hits; current experiment uses `α=0.93`.

Contexts use packed unsigned integer keys and open addressing over arrays. Each context row points into flat target-byte and count arrays. Hash-table hits compare the full packed key, so collisions do not alias contexts. This is an exact count-memory layer; the GRU remains a 16,192-parameter learned generator.

## Complexity

With `C_n` distinct contexts and `S_n` distinct successor bytes across contexts at order n, the compact tables use O(sum C_n) slots and O(sum S_n) outcome records. Expected lookup is O(1) under well-distributed keys; linear probing can degrade with clustering. Querying a probability vector costs O(number of successor bytes for the selected context + 256 output entries). Building uses temporary counters and is O(corpus bytes × maximum order); current implementation frees the temporary dictionaries after flattening.

## Experiment V17/V18

Tiny Shakespeare, chronological 90/10 train/validation split, five seeds [2401, 2407, 2411, 2417, 2423], order 4 with 1–3 fallback, same GRU, optimizer, and routes. V18 reran the previous Python dictionary-count index in the same software environment as V17. Both used training-only context statistics and subtract the current target occurrence for training positions.

Validation NLL was identical seed by seed for the GRU-only, fixed retrieval, and backoff retrieval routes. Means: GRU-only 3.3900 nats/byte, fixed retrieval 1.7661, backoff retrieval 1.7341. Thus compact storage preserved this retrieval model’s result; it did not improve quality over the dictionary-index retrieval route.

For the retrieval routes, compact estimated index state was 2,953,827 B vs 10,384,496 B (−71.6%); measured build RSS delta was 10,608,640 B vs 22,720,512 B (−53.3%). It built in 4.98 s vs 3.55 s (+40.5%). Backoff-route training averaged 8.52 s vs 7.00 (+21.7%), and validation inference 7.26 s vs 6.30 (+15.2%). This is a memory/time tradeoff, not a Pareto win. Process RSS includes allocator behavior; exact NLL equivalence only demonstrates this corpus/split/model/budget.

## Limits and next work

The fixed 0.93 memory mixture is not learned or adaptive. Four-byte contexts are brittle, counts do not encode semantic relationships, and this single small public-domain text corpus does not demonstrate open-domain language competence or continuing updates. The compact index is a retrieval component, not a new neuron and not the final architecture.

Next test learned fusion, faster batched table queries, a second corpus, and causal online updates. Keep held-out text loss, memory, training/inference throughput, and update cost separate. If memory lowers state but harms throughput, report the Pareto tradeoff.

## Reproduction

Architecture: `compact_open_address_byte_ngram_v01.py`; shared model runner: `../../scripts/run_natural_text_gated_retrieval_lm_v01.py`; configs for V17 and V18 under `../../experiment_configs/`. Reports and raw results are in `../../experiments/milestone_08/` and `../../results/raw/`.


Second-corpus check V19 on Frankenstein reproduced the stored packed-index NLL to within 1.5e-9 nats/byte across five seeds (with a Python/NumPy version difference, so this is not an efficiency comparison). Backoff NLL was 1.5038 vs 3.1528 for GRU-only. This adds a second corpus result but still uses the same fixed retrieval mixture and is not a novel learned architecture.
