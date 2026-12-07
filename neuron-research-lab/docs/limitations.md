# Limitations

## Environment and measurement

- Current environment is CPU-only; GPU/CUDA tooling is unavailable. Neural baselines have been run in other synthetic sequence/classification experiments, but RNN, GRU, and LSTM were not evaluated on the current switched-noise relational-memory event stream.
- The recent relational-memory candidates are deterministic Python/NumPy state machines with no trainable parameters, so training duration is not applicable. Processing time is measured on CPU per episode.
- Reported state bytes are estimates of model arrays or containers, not peak process RSS. Common Python runtime/object overhead is not included consistently, so these estimates should be interpreted as relative model-state size.
- The current comparisons use a small number of random seeds (five) and synthetic streams. Paired seed differences are reported; confidence should not be generalized beyond the tested settings.

## Benchmark scope

- The switching-noise task uses a finite, preallocated set of relation slots. It does not test open-ended concept creation or network-level communication.
- V22 corrupts update-observation key fields only; initial bindings and final query keys are clean. It therefore does not establish robustness to noisy initial memory, noisy queries, or open-world key discovery.
- The generator supplies revision probability, and adaptive BRN candidates estimate observation-noise probability. The models do not infer every aspect of the data-generating process.
- The top-two sparse BRN assumes untracked values share probability uniformly. It reduces model state and computation, but can lose information when probability among untracked values is not uniform.
- The simple AEM two-observation confirmation rule performs poorly when legitimate changes arrive as single observations.
- V20 and V21 show an accuracy improvement over last-write at a substantial processing-time cost. V21 is consistently below full score-gradient BRN in accuracy. The current evidence is a Pareto tradeoff for relational memory, not an all-dimensions win.
- No language modeling, multi-document retention, continual-learning benchmark with replay, or direct recurrent baseline comparison has validated these relational-memory candidates.

## Novelty

Bayesian filtering, online approximate posterior updates, and sparse posterior truncation have prior literature. The project's specific top-two/residual representation and shared score-gradient noise estimator are experimental combinations; their novelty and broader usefulness are not established.


### Trainable baselines on V22 noisy-key delayed recall

RNN/GRU/LSTM runs with 128 training episodes, 12 epochs and terminal-only supervision remained at 1.50-1.61% accuracy for 64 values, near 1/64 chance. This is a failure of the measured training setup, not proof the architectures cannot learn the task. V23 also used a different held-out seed offset; V24 corrected it and the sparse-BRN control exactly reproduced V22 per-seed accuracies. V24 compares online state-learning rules to models trained between episodes, so it is descriptive rather than a compute-matched architecture verdict.
