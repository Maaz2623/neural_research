# Neuron Research Lab

A reproducible CPU-first laboratory for testing computational representations. Runs use JSON configurations and preserve per-seed raw results.

Start with [`research.md`](research.md) for the current method, measured findings, reproduction steps, limitations, and next research steps. `CURRENT_STATUS.md` remains the operational resume point; dated reports and raw JSON files remain the authoritative experiment records.

## Environment and setup

Inspected for M09 on 2026-12-05: project-local `.venv` uses Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6, and psutil; Intel Core i7-8665U (4 cores/8 logical), CPU only, CUDA unavailable. Earlier environment notes may describe the separate Python 3.13 runtime; use the project-local environment for reproduction. Activate with `.venv\Scripts\Activate.ps1` or invoke `.venv\Scripts\python.exe` directly. For a fresh compatible environment, install `requirements-cpu.txt`.

## Reproduce

From this directory, run a Markov diagnostic with `.venv\Scripts\python.exe scripts/run_experiment.py --config experiment_configs/m00_markov_next_symbol.json`, or the trainable suite with `.venv\Scripts\python.exe scripts/run_neural_baselines.py --config experiment_configs/m00_delayed_copy_matched_v3.json`. Each execution writes a new raw JSON record and report; neural runs also write per-seed checkpoints in timestamped folders. `.venv\Scripts\python.exe scripts/aggregate_neural_results.py` rebuilds separate neural leaderboard rows and SVG plots from preserved raw records. Raw results and checkpoints are retained across runs.

The first trainable suite includes vanilla RNN, GRU, LSTM, and compact causal Transformer baselines. Experiments currently cover synthetic delayed copy only. CPU measurements should not be extrapolated to GPU or language workloads.

## Fast-weight memory experiments V27–V30

These runs compare additive, delta, and covariance-preconditioned fast weights on synthetic key-value recall, then test static, residual, and prequential memory over byte-GRU states. The covariance-preconditioned direction is an implementation of published IA-DeltaNet, not a novel update rule. Each runner accepts a JSON config and writes timestamped raw results, a report, and an SVG summary; the byte-GRU runs also save checkpoints. Report/plot renderers can be rerun against preserved raw JSON.

The V27–V30 raw records were generated with Python 3.13.4, PyTorch 2.15.0+cpu, and NumPy 2.3.0 on an 8-logical-CPU Windows host. Use a matching environment when comparing measured timings; the older project `.venv` noted above is not the interpreter recorded in these runs.

```powershell
python scripts/run_m02_fast_weight_interference_v27.py --config experiment_configs/m02_fast_weight_interference_v27_pilot.json
python scripts/run_m02_fast_weight_interference_v27.py --config experiment_configs/m02_fast_weight_interference_v27r1_rank_feasible.json
python scripts/run_m02_fast_weight_interference_v27.py --config experiment_configs/m02_fast_weight_interference_v27r2_fresh_seed_replication.json
python scripts/run_m02_fast_weight_natural_text_v28.py --config experiment_configs/m02_fast_weight_natural_text_v28.json
python scripts/run_m02_fast_weight_residual_memory_v29.py --config experiment_configs/m02_fast_weight_residual_memory_v29.json
python scripts/run_m02_online_residual_memory_v30.py --config experiment_configs/m02_online_residual_memory_v30.json
```

See `CURRENT_STATUS.md` for the current decision and roadmap estimate, `RESEARCH_LOG.md` for the full research record, and the dated experiment reports for measured limitations.

## First language bridge

The Milestone 8 synthetic text bridge trains bidirectional-GRU event parsers and sends their predictions to online memory. Reproduce the initial pilot with `.venv\Scripts\python.exe scripts/run_m08_synthetic_text_memory_v01.py` and the denser, shifting-noise follow-up with `.venv\Scripts\python.exe scripts/run_m08_synthetic_text_memory_v02.py`. Runs write timestamped reports, raw records and graphs; `results/leaderboard/language_bridge.csv` accumulates comparisons. These are synthetic-template interface experiments, not natural-language or LLM results. See the versioned parser descriptions under `architectures/experimental/`.


The next run, `M08-TRANSFORMER-TEXT-MEMORY-V01`, compares direct context-window QA with Transformer event extraction feeding last-write, sparse BRN, or full score-gradient memory. Its direct QA Transformer remained near chance under the small CPU training budget and 96-update context; it is not evidence against Transformer architectures generally. See the dated M08 report, raw results, and graph.


## Full-context Transformer diagnostic

M08 Transformer V02–V04 compare a learned full-history reader with last-write, sparse BRN, and full score-gradient BRN controls on identical synthetic streams. Cumulative results are in `results/leaderboard/language_bridge_full_context.csv`. V04's structured-event Transformer stayed near chance despite nearly perfect familiar parsing; the current next step is to diagnose supervision/optimization rather than claim a model-family result. See `CURRENT_STATUS.md` and `architectures/experimental/structured_event_transformer_v01.md`. Reproduce the structured V04 run with `.venv\Scripts\python.exe scripts\run_m08_transformer_structured_memory_v04.py --config experiment_configs\m08_transformer_memory_v04.json`.


## Recurrent learning diagnostic

The corrected M08 V02 probe-curriculum experiment uses equal supervision counts and final-only delayed-query evaluation. It found no measured improvement over terminal-only GRU training. V01 is retained as an exploratory pilot but had unequal label budgets and is excluded from the conclusion. See `architectures/experimental/probe_supervised_recurrent_v01.md`, `results/leaderboard/language_bridge_recurrent_curriculum.csv`, and `CURRENT_STATUS.md`. Reproduce with `.venv\Scripts\python.exe scripts\run_m08_recurrent_probe_v02.py`.


## Learned addressable state

The M08 addressable-memory result passed its predeclared criterion against the same-budget GRU and replicated on fresh seeds. A 24-epoch follow-up still remained below sparse BRN and full BRN, and nearly tied last-write; more training did not close the gap. This is a synthetic structured-recall result, not an LLM result. See `architectures/experimental/addressable_gru_memory_v01.md`, `CURRENT_STATUS.md`, and `results/leaderboard/language_bridge_addressable.csv`. Reproduce V01 with `.venv\Scripts\python.exe scripts\run_m08_addressable_memory_v01.py --config experiment_configs\m08_addressable_memory_v01.json`; fresh-seed replication uses `experiment_configs\m08_addressable_memory_v02.json`.

## BRN decoder bridge (synthetic prototype)

The first causal decoder + online memory comparison is documented in `experiments/milestone_08/M08-BRN-LANGUAGE-BRIDGE-V02_20261203_175857.md`, with raw data, graph, and reproducible configuration. On structured synthetic events, sparse BRN reached 15.39% answer accuracy, last-write 15.97%, and the same decoder without memory 4.05% across three seeds. The predeclared BRN criterion failed. These are not natural-language or LLM results. See `architectures/experimental/brn_causal_decoder_bridge_v02.md` and `CURRENT_STATUS.md` before extending the work.

## Confirmed decoder-memory interface improvement

A trainable copy path adds a retrieved value to the corresponding answer logit. Across two disjoint five-seed blocks, BRN+copy improved over plain BRN on all ten seeds (+16.42 ± 12.44 percentage points paired). Last-write+copy improved similarly; BRN did not beat last-write. This is a synthetic structured-recall result, not an LLM benchmark. Read the independent report `docs/reports/2026-12-03_Learning-to-Copy-from-Relational-Memory.md`; the next step is confidence-aware retrieval routing.


## Current research finding and objective

The project goal is to build a trainable model that generates language. A confidence-aware BRN-to-decoder route has a fresh-seed synthetic relational-recall win over last-write+global-copy; details, baseline graph, and limits are in `docs/reports/2026-12-04_Confidence-Aware-Relational-Memory-Routing.md`. It is an intermediate memory result, not yet a language-generation model.


## First real-text byte language model baseline

M09 V02 trained byte-level RNN, GRU, LSTM and causal Transformer baselines on Tiny Shakespeare with about 12–14k parameters each. The Transformer had the best held-out cross-entropy after 250 updates, while the LSTM trained and ran inference fastest on this CPU. Samples remained garbled, and the relational memory was not integrated. This is a working small next-byte training path, not a capable language model. See `CURRENT_STATUS.md`, `experiments/milestone_08/M09-TINY-SHAKESPEARE-BYTE-LM-V02_20261205_115856.md`, and the associated raw results/graph for exact metrics and reproduction.
