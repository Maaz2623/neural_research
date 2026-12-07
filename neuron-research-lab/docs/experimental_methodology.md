# Experimental methodology

Configurations are recorded per run; each seed writes raw metrics and metadata. The initial task samples uniform symbols independently, presents a prefix, and evaluates next-symbol prediction. Train and test are independently generated under the same distribution. Markov training estimates P(next symbol | previous symbol) with add-one smoothing. Report token accuracy, parameter-like state size, train time, and inference time. This is a diagnostic weak-memory reference, not a sequence-memory solution.

## Effective neural training settings

Delayed-copy training uses AdamW with configured learning rate (0.003 in recorded configs), PyTorch AdamW default weight decay 0.01, gradient-norm clipping at 1.0, shuffled minibatches with a seed-specific DataLoader generator, dropout 0, and cross-entropy on decode positions only. PyTorch and NumPy are seeded before initialization and data generation. The test data seed is the training seed + 100000. Current peak resident memory is sampled every eighth batch and after inference; this approximation may miss short peaks. Each model's final state dict is written to `checkpoints/<experiment_id>/<run_timestamp>/<architecture>_seed_<seed>.pt`.
