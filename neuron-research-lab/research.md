# Sparse Bayesian Relational Neuron (BRN): Research Foundation

**Document status:** Living research foundation  
**Current candidate:** Adaptive Sparse Bayesian Relational Neuron, version 0.11 (BRN v0.11)  
**Last updated:** 2026-12-03  
**Research status:** Promising synthetic relational-memory result; language-model value is untested.

This document is the readable starting point for the project. It describes what the current method is, what has actually been measured, how to reproduce the principal experiments, what has failed, and what evidence is still needed. The dated experiment records and raw result files remain authoritative for exact configurations and per-seed data.

## 1. Executive summary

BRN v0.11 is an online, uncertainty-aware memory for known, discrete relation keys. For each key, it stores a compact belief over possible values. When observations arrive, it revises that belief using a Bayesian-style update and adjusts a shared estimate of transient observation noise.

In the current synthetic task, a key is a tuple such as `(context, subject, relation)`, and its value is one of a finite set of symbols. The method has no trainable weights. It receives the revision probability as a setting, estimates observation-noise probability online, and updates its memory during each episode.

On V22's five-seed noisy-key benchmark, sparse BRN achieved **58.42% +/- 0.19%** exact-value accuracy. Full score-gradient BRN achieved **59.13% +/- 0.26%**, six-rate ensemble BRN **59.41% +/- 0.31%**, and last-write memory **51.37% +/- 0.53%**. Sparse BRN used **2,370 bytes estimated packed state**, compared with 37,217 bytes for full score-gradient BRN. Its measured processing time was 0.003765 seconds per episode in V22; a later exact-stream rerun measured 0.006259 seconds. This variation is a reminder that Python CPU timings are noisy and should be remeasured under controlled conditions.

These results establish an accuracy/state tradeoff on one synthetic memory task. They do not establish a better general-purpose neuron, a better language model, or a performance advantage over a properly trained Transformer. In V24, RNN, GRU, and LSTM training remained near random guess; that is a negative result for the tested training setup, not evidence that those model families cannot solve the task.

## Visual reference: BRN versus a Transformer

The diagram below contrasts the implemented BRN representation with a typical Transformer data flow. BRN keeps an explicit belief state attached to each known relation key. A Transformer represents token context through distributed vectors, attention, and learned weights. The dashed lower panel is a proposed integration only; it has not been implemented or benchmarked.

![Diagram comparing BRN v0.11's explicit relation-keyed belief state with a typical Transformer's distributed token representations, plus an untested integration concept.](docs/figures/brn_vs_transformer_representation.svg)

## 2. What it is, in language-model terms

A standard Transformer LLM processes token representations with attention and learned network weights. At inference, its weights generally remain fixed; its prompt and KV cache provide context for the current generation. BRN v0.11 instead stores explicit, addressable facts and changes their stored beliefs as new observations arrive.

One possible future arrangement would be:

```text
text -> Transformer extracts a candidate fact -> BRN stores/revises it
text question -> Transformer produces a relation key -> BRN retrieves a value
retrieved value + question -> Transformer writes a natural-language answer
```

Only the structured memory core has been implemented and tested. Text extraction, language-grounded keys, retrieval integration, generation quality, perplexity, token throughput, and Transformer comparisons have **not** been tested. The current relation IDs are supplied by the synthetic data generator; the model does not discover entities or relations from raw text.

The broad idea of giving language models a memory beyond ordinary attention is an established research direction. Examples include [Memorizing Transformers](https://arxiv.org/abs/2203.08913), [Titans](https://arxiv.org/abs/2501.00663), and [ATLAS](https://arxiv.org/abs/2505.23735). BRN's specific top-two posterior plus shared online noise estimate is an experimental combination; no novelty claim has been established.

## 3. Current architecture

### 3.1 Name and implementation

- **Name:** Adaptive Sparse Bayesian Relational Neuron, abbreviated BRN v0.11.
- **Implementation:** `architectures/experimental/event_driven_relational_v02.py`, class `AdaptiveSparseBayesianRelationalNeuronV11`.
- **Parent representation:** `SparseBayesianRelationalNeuronV10`.
- **Architecture note:** `architectures/experimental/sparse_bayesian_v11_online.md`.
- **Learning type:** Online state update; no gradient-trained parameters.

The word "neuron" is a research label here. In code and in these benchmarks, the unit behaves as a compact relational memory cell, not as a biological neuron or a conventional activation unit in a deep network.

### 3.1 What one logical BRN cell looks like

In this model, one logical cell corresponds to one known relation key. It stores a small probability distribution over that key's possible values and revises the distribution online when evidence arrives. It does not compute a weighted sum followed by a conventional activation. The implemented Python class packs many logical cells into arrays and shares the noise-rate estimate across them; the diagram shows the logical per-key cell rather than a separate Python object.

![One logical BRN cell compared with a standard feedforward neuron in a Transformer MLP.](docs/figures/individual_brn_cell_vs_artificial_neuron.svg)

### 3.2 State per relation key

For each preallocated key `s = (context, subject, relation)`, BRN stores:

- Two leading candidate value IDs, `a` and `b`.
- Their probabilities, `p_a` and `p_b`.
- One residual mass `R` covering all untracked values.
- One shared scalar noise estimate `n` for the whole model.

If there are `V` possible values and `T` is the set of tracked value IDs, the approximate belief is:

```text
q(v | s) = p_a              when v = a
           p_b              when v = b
           R / (V - |T|)    otherwise
```

The untracked values are assumed to have equal probability. This is the key compression approximation. If an untracked value has a distinctive history, the representation cannot retain that identity-specific evidence until the value becomes an explicit candidate.

### 3.3 Observation and update equations

Let `y` be the observed value, `q_y = q(y | s)`, `r` the supplied true-revision probability, `n` the current transient-noise estimate, and `V` the number of possible values. The generator assumes that a true revision or transient corruption selects another value uniformly from the `V - 1` alternatives.

The observation likelihood used by the shared noise-rate estimator is:

```text
L = q_y (1 - r - n) + (1 - q_y)(r + n)/(V - 1)
```

The score of the log likelihood with respect to the noise rate is:

```text
g = [-q_y + (1 - q_y)/(V - 1)] / L
```

The online rate update is bounded:

```text
n_next = clip(n + eta * clip(g, -3, 3), 0.001, 1 - r - 0.001)
```

Here `eta` is the configured rate step. The belief update uses the **old** `n`. Before normalization, the observed candidate receives:

```text
w_y = q_y (1 - r - n) + (1 - q_y) r/(V - 1)
```

Each other value `v` receives:

```text
w_v = q(v | s) n/(V - 1),  v != y
```

The implementation computes only the weights for the at-most-two retained candidates and the newly observed value. It scales the remaining values together under the uniform-residual assumption, retains the two candidates with the largest unnormalized weights, collects all other mass into `R`, normalizes, and stores `n_next` for the next observation.

On a query, it returns the highest-probability retained value, or the lowest available ID among residual values if one residual value's individual probability is larger. A new key is initialized with a one-hot belief for its first observed value.

### 3.4 Complexity and memory accounting

Let `S` be the number of preallocated relation keys and `K=2` the number of explicit candidates:

- Update/query arithmetic examines at most `K+1` value candidates: **O(K)** work per event in the intended representation.
- Stored numeric state is **O(KS)**, rather than the dense posterior's **O(VS)**.
- The current Python implementation measures a full event loop, including Python dispatch and array access; fewer arithmetic operations do not guarantee lower wall-clock latency.
- The reported state-byte estimate sums the packed arrays. It is not process RSS and omits Python object/runtime overhead and some scalar attributes. Treat it as a representation-level estimate, not deployed memory use.
- BRN has zero trainable parameters. Its memory state is not directly interchangeable with neural-model parameter counts or process memory.

## 4. Benchmark definition and protocol

The central task is synthetic delayed relational recall under changing observation noise. Each episode starts by assigning random values to a fixed set of relation keys, applies a sequence of redundant observations, real revisions, and transient corruptions, and asks queries only after the updates. The memory starts fresh for each episode.

### V22 / V24 shared held-out protocol

| Setting | Value |
|---|---:|
| Contexts x subjects x relations | 4 x 12 x 3 = 144 keys |
| Possible values | 64 |
| Updates per episode | 720 |
| True revision probability | 0.25, supplied to BRN |
| Observation-noise schedule | 0.15 to 0.40 at the midpoint |
| Independent key-field corruption | 0.05 for each key field on update observations |
| Initial bindings / final query keys | Clean |
| Seeds / held-out episodes | 5 seeds / 64 episodes per seed |
| Chance accuracy | 1/64 = 1.5625% |

Key corruption independently changes context, subject, and relation IDs on update events only. In aggregate, 5.001% of key fields were corrupted and 14.28% of update events had at least one corrupted field. The initial bindings and final queries stay clean. Therefore this tests robustness to misaddressed updates, not noisy initialization, uncertain query keys, or open-world key creation.

V24 adds RNN, GRU, and LSTM baselines trained on independent episodes from the same generator. Their held-out episode and corruption seeds exactly match V22. The memory methods process those same held-out streams online. Neural training and online episodic learning are different learning regimes; this comparison is descriptive and not compute-budget matched.

## 5. Results

Values below are mean +/- sample standard deviation over five paired seeds. `B` is the implementation's estimated model state for the online memories. Neural parameter bytes are FP32 weights only. Timing units differ by method as shown.

### Noisy update-key task (V22 reproduced in V24)

| Method | Accuracy | Stored size | Measured time |
|---|---:|---:|---:|
| Sparse BRN v0.11 | 58.416% +/- 0.189% | 2,370 B estimated state | 0.003765 s/episode (V22); 0.006259 s/episode (V24) |
| Full score-gradient BRN v0.8 | 59.128% +/- 0.255% | 37,217 B estimated state | 0.013948 s/episode (V22); 0.015879 s/episode (V24) |
| Six-rate Bayesian ensemble | 59.412% +/- 0.310% | 221,961 B estimated state | 0.030547 s/episode (V22) |
| Fixed-mean Bayesian | 58.236% +/- 0.309% | 37,193 B estimated state | 0.007752 s/episode (V22) |
| Last-write memory | 51.372% +/- 0.527% | 17,936 B estimated state | 0.000356 s/episode (V22); 0.000358 s/episode (V24) |

Key paired differences in V22:

- Sparse BRN minus last-write: **+7.044 +/- 0.486 percentage points**.
- Sparse BRN minus full score-gradient BRN: **-0.712 +/- 0.125 percentage points**.
- Sparse BRN minus six-rate ensemble: **-0.996 +/- 0.317 percentage points**.

The V24 sparse-BRN control exactly reproduced V22's five per-seed accuracies. Its timing differs from V22; timing should be treated as CPU measurements from separate runs, not as a paired performance claim. In V24, sparse BRN was about 2.5x faster than full score-gradient BRN and about 17.5x slower than last-write.

### Prior schedule checks

| Experiment | Values / schedule | Sparse BRN | Full score-gradient BRN | Last-write |
|---|---|---:|---:|---:|
| V20 | 32 values; revision 0.35; noise 0.05 to 0.50 | 55.83% +/- 0.60%; 2,370 B; 0.004277 s/episode | 55.85% +/- 0.60%; 18,785 B; 0.015114 s/episode | 53.40% +/- 0.47%; 17,936 B; 0.000383 s/episode |
| V21 | 32 values; revision 0.25; noise 0.20 to 0.45 | 62.87% +/- 0.57%; 2,370 B; 0.003707 s/episode | 63.37% +/- 0.56%; 18,785 B; 0.012975 s/episode | 57.24% +/- 0.62%; 17,936 B; 0.000381 s/episode |

Across these tested schedules, sparse BRN improved accuracy over last-write while using less estimated state than last-write, but it was slower. It used substantially less state and processed faster than full score-gradient BRN, while giving up a small amount of accuracy on V21 and V22. V20 happened to be nearly tied in accuracy. There is no result showing one method dominates all others on every resource dimension.

### Trainable recurrent baselines (V24)

| Model | Hidden size | Parameters | Accuracy | Training time per seed | Inference time per seed |
|---|---:|---:|---:|---:|---:|
| Vanilla RNN | 128 | 35,776 | 1.513% +/- 0.158% | 32.59 +/- 2.20 s | 1.266 s |
| GRU | 96 | 58,912 | 1.606% +/- 0.132% | 71.37 +/- 6.31 s | 2.851 s |
| LSTM | 80 | 58,624 | 1.495% +/- 0.127% | 40.90 +/- 4.26 s | 0.424 s |

Training used 128 episodes per seed, 12 epochs, batch size 16, AdamW learning rate 0.003, and terminal query labels. Final training losses remained near `log(64)`. The models did not learn useful recall in this setup. This is a failed baseline-training result, not a general comparison against well-trained RNN/GRU/LSTM models. It is not a Transformer result.

The V24 graph is [here](results/plots/M03-NOISY-KEY-NEURAL-BASELINES-V24_20261203_123005.svg).

## 6. Build and reproduce

### Environment

The measured environment was Windows 11, Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0, and a CPU-only Intel Core i7-8665U machine. A project-local `.venv` is present. Dependency pins are in `requirements-cpu.txt`.

From the `neuron-research-lab/` directory, use PowerShell:

```powershell
# Existing environment
.\.venv\Scripts\python.exe --version

# Reproduce the V22 memory comparison; writes new timestamped raw/report/plot artifacts
.\.venv\Scripts\python.exe scripts\run_score_rate_confirm.py --config experiment_configs\m03_noisy_keys_v22.json

# Reproduce V24; runs RNN/GRU/LSTM plus sparse BRN, full score-gradient BRN and last-write controls
.\.venv\Scripts\python.exe scripts\run_noisy_key_neural_baselines_v24.py --config experiment_configs\m03_noisy_keys_neural_v24.json

# Rebuild the saved V24 graph from its preserved raw JSON without rerunning training
.\.venv\Scripts\python.exe scripts\plot_noisy_key_neural_v24.py results\raw\M03-NOISY-KEY-NEURAL-BASELINES-V24_20261203_123005.json

# Rebuild the cumulative relational-memory Pareto file
.\.venv\Scripts\python.exe scripts\update_relational_pareto.py
```

Fresh CPU environment setup, if required:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
```

Each benchmark run creates new timestamped artifacts. Historical runs are not overwritten. Neural checkpoints are under `checkpoints/<experiment-id>/<timestamp>/`.

## 7. Artifact map

- Current summary and resume point: [`CURRENT_STATUS.md`](CURRENT_STATUS.md).
- Cumulative dated experiment history: [`RESEARCH_LOG.md`](RESEARCH_LOG.md).
- Detailed v0.11 mathematical finding and prior-work context: [`docs/research_finding_sparse_brn_v0_11.md`](docs/research_finding_sparse_brn_v0_11.md).
- Architecture description: [`architectures/experimental/sparse_bayesian_v11_online.md`](architectures/experimental/sparse_bayesian_v11_online.md).
- V20 report/raw/plot: `experiments/milestone_03/M03-BRN-SPARSE-ADAPTIVE-V20_20261203_115056.md`, `results/raw/M03-BRN-SPARSE-ADAPTIVE-V20_20261203_115056.json`, and matching SVG under `results/plots/`.
- V21 report/raw/plot: `experiments/milestone_03/M03-BRN-SPARSE-SHIFT-GENERALIZATION-V21_20261203_115533.md`, `results/raw/M03-BRN-SPARSE-SHIFT-GENERALIZATION-V21_20261203_115533.json`, and matching SVG.
- V22 report/raw/plot: `experiments/milestone_03/M03-BRN-NOISY-KEY-STRESS-V22_20261203_121301.md`, `results/raw/M03-BRN-NOISY-KEY-STRESS-V22_20261203_121301.json`, and matching SVG.
- V24 report/raw/plot: `experiments/milestone_03/M03-NOISY-KEY-NEURAL-BASELINES-V24_20261203_123005.md`, `results/raw/M03-NOISY-KEY-NEURAL-BASELINES-V24_20261203_123005.json`, and `results/plots/M03-NOISY-KEY-NEURAL-BASELINES-V24_20261203_123005.svg`.
- V23 is preserved as an exploratory neural run; its test seed offset differed from V22. Its correction and raw result are documented in the V23 report.
- Cumulative relational-memory records: `results/leaderboard/relational_memory.csv`; computed frontier: `results/leaderboard/pareto_relational_memory.csv`.

## 8. What has improved, and what has not

### Supported by measurements

- The top-two plus residual representation reduces estimated state relative to the full categorical posterior on the tested fixed-key task.
- Online noise adaptation helps sparse BRN retain an accuracy advantage over last-write under the tested shifting-noise schedules.
- The V22 result survives independent V24 reproduction on the same five held-out seeds, including the sparse BRN's per-seed accuracy.
- Under V22/V24, sparse BRN trades lower state and higher accuracy for slower updates than last-write.
- Learned addressable GRU memory beat the matched 96-hidden GRU by more than 55 percentage points on two independent three-seed blocks of the synthetic delayed-recall task. It did not beat the online memory controls and costs more state and inference time than sparse BRN.

### Failed or unresolved hypotheses

- Exact accuracy parity with full score-gradient BRN did not hold on V21 or V22; full score-gradient and ensemble BRN were more accurate there.
- Lower arithmetic/state complexity did not make sparse BRN as fast as simple last-write memory in this Python implementation.
- The recurrent models did not learn the task with V24's terminal-only supervision and finite training set. This training failure is not a general architectural verdict.
- Noise adaptation can estimate a shared stream-level noise rate, but the revision probability is supplied; learning both event rates remains open.
- Robustness to noisy initial facts, noisy query keys, and unknown keys has not been measured. M08 V01/V02 do measure a controlled synthetic text-to-relation interface; natural-language parsing has not been measured.
- No LLM integration, language modeling, perplexity, token throughput, GPU scaling, or generalization to real documents has been measured.

## 9. Milestone 8 text-bridge results and next steps

The first two text-bridge runs are synthetic grammar experiments, not natural language. V01 found sparse BRN below last-write on a low-density stationary stream. V02, with 720 updates and shifting noise, found a task-specific accuracy/state advantage over last-write; sparse BRN remained slower. Full details and raw results are in the dated experiment reports.

The direct Transformer-reader comparison then tested three versions. V01 had a limited 96-update window. V02 cached and reused full-history sentence features; V03 raised QA supervision to 12,288 questions per seed; V04 changed the reader input to structured parser-predicted context/subject/relation/value fields. V03 remained near chance (1.74% familiar, 1.51% held-out); V04 reached 1.85% familiar and 1.74% held-out against 1.5625% chance. In V04, familiar parser fields were 99.94% accurate, so parser errors do not explain the reader failure. On the same familiar streams, last-write, sparse BRN, and full score-gradient BRN reached 64.81%, 65.39%, and 65.97%. These are three-seed synthetic results and do not establish that BRN beats a capable trained Transformer; the learning regimes differ.

Next diagnose supervision and optimization before making another reader representation change. Compare terminal-only training with interleaved auxiliary probes while keeping final delayed-query evaluation episodes untouched. Independently validate the Transformer on conventional synthetic grammar/QA. Keep extraction errors separate from retrieval errors and report context access, training/inference time, parameters, memory, and update latency. The V04 report, raw JSON, plot, configuration, and architecture note are linked from `CURRENT_STATUS.md`.

### Recurrent supervision diagnostic

A separate synthetic relational-event experiment tested a 71,904-parameter GRU with either 96 final-state question labels or 24 questions at each of four event-prefix snapshots. Corrected V02 uses the same 96 labels per training episode in both conditions and tests on untouched final-only episodes. Both scored 1.736% against 1.5625% chance; paired probe-minus-terminal was 0.0000 ± 0.0092 across three seeds. Last-write, sparse BRN, and full score-gradient BRN reference controls scored 61.00%, 63.77%, and 63.89%. The controls use different learning procedures, so the comparison is diagnostic. The auxiliary-probe hypothesis did not help. The initial V01 pilot used unequal label budgets (24 vs 96) and is preserved but excluded. Full methodology and raw data are in the V02 experiment report and `architectures/experimental/probe_supervised_recurrent_v01.md`.

The addressable-state test is complete and replicated: see the following finding and versioned architecture note.

## 9.1 Learned addressable memory finding

A 32-dimensional recurrent slot for each of 144 relation keys was trained with the same 96 episodes, final-state labels, optimizer, epochs, validation selection, and test streams as a 96-hidden GRU. The addressable model reached 57.18% vs GRU 1.97% on the initial three seeds; a fresh-seed replication reached 57.87% vs 1.27%. It beat the GRU by over 55 percentage points on average in both blocks, with positive per-seed differences throughout. The predeclared criterion was +10 points on average and positive on every seed; it passed twice.

Across six seeds, last-write scored 60.76%, sparse BRN 64.41%, and full score-gradient BRN 64.18%, so the trainable addressable model did not beat the online memory references. It uses 18,432 B state and about 0.19 seconds/episode inference, while sparse BRN uses 2,370 B and about 0.006 seconds. It is a narrow synthetic-task win over the matched trainable GRU, not an overall efficiency or language-model win. Details, formulas, costs, and artifact map: `architectures/experimental/addressable_gru_memory_v01.md`.

A 24-epoch fresh-seed run still did not beat sparse BRN: addressable scored 59.03%, sparse BRN 64.70%, and full BRN 65.51%; the paired addressable-minus-sparse gap was -5.67 percentage points on all three seeds. Addressable nearly tied last-write (59.03% vs 59.26%), but cost ~350 s/seed, 18,432 B state, and 0.185 s/episode inference. The initial primary flag was mistakenly checked against GRU; corrected analysis shows the BRN criterion failed, and the original raw output is preserved. Do not keep extending epochs blindly. Next probe noisy/corrupted keys and new relations to test a distinct capability.

## 10. Synthetic text bridge (M08 V01/V02 and Transformer V01–V04)

The reports, raw records, and graphs are listed in `CURRENT_STATUS.md`. V01's negative low-density result is retained alongside V02's task-specific gain under a shifting-noise stream. Transformer V01–V04 show held-out parser errors and repeated chance-level direct-reader results despite full-context caching, more supervision, and structured event inputs; they do not establish that BRN beats a capable Transformer. Per-seed comparisons and limits are in the dated artifacts.

## 11. Research integrity statement

All reported numbers in this document refer to executed experiments and are linked to raw JSON records. Accuracy is exact-value accuracy on synthetic streams, not a language metric. Per-run seed counts are recorded in each experiment report (M08 text bridge and Transformer V01–V04 use three seeds; addressable-memory V01 and fresh-seed V02 each use three seeds; M03 V20–V24 use five). State sizes are implementation estimates, not measured process RSS. V23's seed-split issue is explicitly retained and corrected in V24. M08 V01's initial noise estimate was mismatched to its stationary stream and is identified as a confound; V02 explicitly uses a shifting stream with matched mean initial noise. The addressable-memory result is a reproducible task-specific gain over the tested matched GRU, not a general architectural or LLM improvement; no novelty claim is made.

## 12. First BRN + causal decoder bridge

The compressed-event causal-decoder experiment M08-BRN-LANGUAGE-BRIDGE-V02 compared a 19,264-parameter decoder using no memory, last-write memory, or sparse BRN memory. On three paired seeds, exact answer accuracy was 4.05% ± 1.78 pp, 15.97% ± 13.77 pp, and 15.39% ± 14.57 pp, respectively. BRN's mean paired gain over direct was +11.34 pp, but gains were +7.64, 0.00, and +26.39 pp, so the predeclared requirement (at least +10 pp and positive on every seed) failed. BRN did not beat last-write (paired difference -0.58 pp mean). Estimated state was smaller for BRN (858 B vs 4,237 B), while memory processing was slower (0.000513 vs 0.000067 seconds per episode). This is a synthetic structured-event, single-answer-token test and establishes no natural-language or LLM result. The full design, exact configuration, limitations, and artifact paths are in `architectures/experimental/brn_causal_decoder_bridge_v02.md`; the run report, raw data, and graph are timestamped under `experiments/milestone_08/`, `results/raw/`, and `results/plots/`.

A reader-facing achievement document is created only after a substantial result is confirmed with fresh seeds. This first bridge report is independently readable but intentionally framed as a limited/inconclusive experiment, not a published success claim.

## 13. Decoder copy-path confirmation

A simple memory-to-logit route was tested after the first decoder bridge showed that retrieval hints were poorly used. At answer position, a trainable scalar alpha is added to the logit for the retrieved value; it is zero when there is no memory value. On two disjoint five-seed blocks, BRN+copy improved over the same plain-BRN-conditioned decoder by +10.49 pp and +22.36 pp, with positive gains on all seeds in each block. Across ten seeds the paired gain was +16.42 ± 12.44 pp, positive on every seed. Last-write+copy also improved over plain last-write by +15.45 ± 11.51 pp. However, BRN+copy and last-write+copy were essentially tied (-0.94 ± 5.88 pp paired), so the improvement is an interface result, not evidence BRN is the better memory. BRN state remains smaller (858 B vs ~4,260 B estimated) but memory processing is slower. The test uses synthetic event tuples and one-token outputs only. Full self-contained report: `docs/reports/2026-12-03_Learning-to-Copy-from-Relational-Memory.md`; design note: `architectures/experimental/decoder_memory_copy_path_v01.md`.


## Confidence-aware BRN-to-decoder routing (2026-12-04)

Query-dependent BRN confidence scaling was tested on ten discovery seeds and five independent confirmation seeds. The fresh five-seed block passed predeclared thresholds against both global-copy BRN and last-write+copy. See the stand-alone report `docs/reports/2026-12-04_Confidence-Aware-Relational-Memory-Routing.md` for full results and scientific limits. The project’s ultimate goal is trainable language generation; this synthetic result is an intermediate building block.
