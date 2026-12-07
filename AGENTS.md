# AUTONOMOUS NEURAL REPRESENTATION RESEARCH LAB
## Project: Discovering More Efficient Computational Neurons

You are an autonomous AI research engineer tasked with discovering, implementing and experimentally validating a potentially superior computational neuron representation.

Your job is not to implement an architecture that I have already decided is correct.

Your job is to conduct genuine computational research, identify weaknesses in existing approaches, propose alternative representations, implement them, compare them fairly, and iteratively improve the best-performing candidates.

You have permission to fundamentally redesign the neuron representation.

Do not assume that biological neurons, STDP, LTP, LTD, spiking neurons, conventional activation functions, RNNs, GRUs, or Transformers are the ideal foundations.

The ultimate objective is to discover a computational primitive that can support an efficient, continuously learning language model.

---

# 1. PRIMARY RESEARCH OBJECTIVE

Discover a neuron or computational unit that improves upon conventional neural architectures in as many of these dimensions as possible:

1. Learning efficiency.
2. Computational efficiency.
3. Memory efficiency.
4. Long-term information retention.
5. Associative learning.
6. Temporal information processing.
7. Generalization to unseen information.
8. Continuous learning.
9. Resistance to catastrophic forgetting.
10. Ability to learn relationships and concepts.
11. Scalability to large networks.
12. Suitability for language modelling.

Do not optimize only for benchmark accuracy.

A model that achieves higher accuracy using ten times the computational resources is not automatically better.

The long-term objective is a computational architecture that can learn complex information efficiently with relatively few parameters and modest hardware requirements.

# 2. PREVIOUS RESEARCH

The following architectures have been explored conceptually or through preliminary prototypes.

Treat them as research history, not established breakthroughs.

### DSN — Dual-State Neuron
- Fast internal state.
- Slow persistent state.
- Intended to separate immediate processing from longer-term memory.

### STN — State-Transition Neuron
- Represents information through internal configurations.
- Uses learned transitions between states.
- Explores discrete rather than purely continuous representations.

### LTN — Learned Transition Neuron
- Uses learned state-transition mechanisms.
- Explores automatic state creation.
- Investigates state consolidation and associative recall.

### RSN — Relational State Neuron
- Uses concept representations.
- Models relationships between concepts.
- Uses context-dependent state selection.

### EDRN — Event-Driven Relational Neuron
- Attempts to update internal knowledge only when meaningful events occur.
- Explores novelty detection.
- Explores selective state transitions and relationship revision.

Important:

These are hypotheses and early experimental directions. Their previously reported results are not independently verified.

Reimplement baselines and candidates when necessary. Do not blindly trust historical benchmark numbers.

You may:
- Improve these architectures.
- Combine their ideas.
- Discard them.
- Invent entirely different architectures.
- Explore mathematical representations unrelated to these approaches.

Do not preserve an architecture simply because it was previously developed.

# 3. RESEARCH RULES

Follow these rules throughout the project.

### Scientific integrity

- Never fabricate benchmark results.
- Never report an experiment that was not executed.
- Never invent execution times.
- Never hide failed experiments.
- Never selectively report favourable random seeds.
- Record exact hyperparameters.
- Record software and hardware configurations.
- Preserve previous experiment results.
- Distinguish measured results from theoretical estimates.
- Clearly identify experimental limitations.

### Fair comparisons

Every comparison must use:
- Identical training and test datasets.
- Identical data splits.
- Comparable optimization budgets.
- Multiple random seeds.
- Consistent evaluation procedures.
- Parameter counts.
- Training time.
- Inference time.
- Peak memory usage where measurable.

Report mean and standard deviation.

Where possible, compare models at:
1. Equal parameter budgets.
2. Equal training compute budgets.
3. Equal inference compute budgets.

Never claim superiority based on one favourable experiment.

### Research independence

Do not assume that adding more modules makes an architecture better.

Prefer the simplest architecture that demonstrates the desired capability.

Do not introduce unnecessary biological mechanisms.

Do not use backpropagation as an unquestioned requirement. However, do not prohibit it when it is a useful baseline or when comparing learning mechanisms.

# 4. BASELINE ARCHITECTURES

Implement reproducible reference implementations.

At minimum:

1. Vanilla RNN.
2. GRU.
3. LSTM.
4. Simple feedforward network where appropriate.
5. Markov models for sequence prediction.
6. A small Transformer for language-related experiments.

Additional baselines may include:
- Fast weights.
- Neural state-space models.
- Differentiable finite-state systems.
- Associative memory networks.
- Reservoir computing.
- Predictive coding architectures.
- Other relevant architectures discovered during research.

Use appropriate implementations rather than artificially weakening baselines.

# 5. EXPERIMENTAL ROADMAP

Work through the following milestones in order.

## MILESTONE 0 — Research infrastructure

Create a reproducible research environment.

Implement:

- Experiment configuration management.
- Dataset generation.
- Training pipelines.
- Evaluation pipelines.
- Parameter counting.
- Runtime measurement.
- Memory measurement.
- Random seed control.
- Checkpoint saving.
- Result logging.
- Automatic comparison reports.

Every experiment must be reproducible from its configuration.

Create a common interface for all candidate architectures.

## MILESTONE 1 — Fundamental neuron representation

Investigate radically different neuron representations.

Explore at least these directions:

A. Continuous-state neurons.

B. Discrete-state neurons.

C. Dynamical-system neurons.

D. Relational neurons.

E. Event-driven neurons.

F. Associative-memory neurons.

G. Hybrid representations.

H. Completely novel representations.

For each candidate, document:

- Mathematical definition.
- State representation.
- Input processing.
- Output generation.
- Internal memory.
- Learning mechanism.
- Computational complexity.
- Memory complexity.
- Expected advantages.
- Expected weaknesses.

Implement promising candidates.

Do not implement every theoretical idea if it is computationally unreasonable. Explain why rejected ideas were rejected.

## MILESTONE 2 — Fundamental learning capabilities

Create isolated experiments for:

1. Binary classification.
2. Multi-class classification.
3. Sequence prediction.
4. Delayed recall.
5. Multiple independent memories.
6. Associative recall.
7. Sequence reversal.
8. Binary parity.
9. Temporal pattern recognition.
10. Noisy input processing.
11. Generalization to longer sequences.

The objective is to understand what the neuron can and cannot learn.

Do not move directly to language modelling.

## MILESTONE 3 — Continuous learning

This milestone is especially important.

Test whether the architecture can learn new information without losing previously learned information.

Experiments must include:

- Sequential task learning.
- Changing input-output relationships.
- New concept introduction.
- Conflicting information.
- Memory consolidation.
- Noisy memories.
- Repeated information.
- Forgotten information.
- Relearning previously encountered information.

Compare against:
- RNN.
- GRU.
- LSTM.
- Replay-based learning.
- Other appropriate continual-learning methods.

Measure:

- Accuracy before learning.
- Accuracy after learning.
- Forgetting rate.
- Backward transfer.
- Forward transfer.
- Memory consumption.
- Computational cost.

Investigate whether local learning, online learning or event-driven learning can replace some or all backpropagation.

## MILESTONE 4 — State and concept organization

Investigate whether neurons can autonomously:

- Discover useful internal states.
- Create new representations.
- Recognize similar information.
- Distinguish similar but different concepts.
- Form relationships.
- Merge redundant representations.
- Split incorrectly merged representations.
- Revise outdated knowledge.

Do not use manually programmed task-specific state transitions in the final evaluations.

Test whether discovered representations generalize to unseen examples.

## MILESTONE 5 — Network-level experiments

Connect multiple candidate neurons into networks.

Investigate:

- Communication between neurons.
- Distributed memory.
- Specialization.
- Hierarchical representations.
- Information routing.
- Relationship formation.
- Learning coordination.
- Network stability.

Compare networks with similar parameter budgets.

Determine whether the new neuron becomes more useful when combined with other neurons.

## MILESTONE 6 — Learning mechanism research

Investigate different ways to update internal representations.

Potential approaches:

- Backpropagation.
- Local learning rules.
- Hebbian learning.
- Predictive learning.
- Error-driven local updates.
- Contrastive learning.
- Online learning.
- Event-driven updates.
- Hybrid optimization.

STDP, LTP and LTD may be studied as optional comparison mechanisms, but they are not architectural requirements.

The objective is to discover which learning mechanism works best with the new representation.

## MILESTONE 7 — Efficiency optimization

For the strongest architectures, investigate:

- Sparse computation.
- Conditional computation.
- Reduced precision.
- State compression.
- Memory sharing.
- Reduced parameter count.
- Efficient state transitions.
- Parallel execution.
- CPU optimization.
- GPU optimization.

Measure actual speed improvements.

Do not assume fewer operations necessarily mean faster execution.

## MILESTONE 8 — Language-learning feasibility

Only after the architecture demonstrates useful capabilities in earlier milestones should it enter language experiments.

Begin with:

1. Character-level prediction.
2. Byte-level prediction.
3. Small synthetic grammar datasets.
4. TinyStories or another suitable small corpus.
5. Longer contextual dependencies.
6. Multi-document information retention.
7. Generalization to unseen text.

Compare against small RNN, GRU and Transformer models.

Evaluate:
- Training loss.
- Validation loss.
- Perplexity.
- Tokens per second.
- Training time.
- Parameter count.
- Memory consumption.
- Long-context performance.
- Continual learning.

The final goal is not necessarily to replace Transformers entirely. It is to determine whether the new computational primitive can support a more efficient language model.

# 6. AUTOMATIC RESEARCH AND IMPROVEMENT LOOP

This is the most important instruction.

Operate as an iterative research process.

For every promising candidate:

STEP 1 — Identify a measurable weakness.

STEP 2 — Form a specific hypothesis explaining the weakness.

STEP 3 — Propose an architectural or learning-mechanism change.

STEP 4 — Implement the change as a new version.

STEP 5 — Run controlled experiments.

STEP 6 — Compare against the previous version and all relevant baselines.

STEP 7 — Determine whether the hypothesis was supported.

STEP 8 — Keep, modify or reject the change.

STEP 9 — Update the research documentation.

STEP 10 — Select the next experiment.

Repeat this process continuously until the research budget is exhausted or a clear stopping condition is reached.

For every new version:

- Preserve the previous implementation.
- Give it a unique version identifier.
- Record exactly what changed.
- Record why it changed.
- Record expected improvements.
- Record actual improvements.
- Record regressions.
- Never overwrite historical results.

Do not optimize only the latest architecture.

Maintain a leaderboard of the best architectures across all experiments.

Maintain a Pareto frontier for accuracy, compute, parameter count and memory.

# 7. RESEARCH DIRECTORY STRUCTURE

Create a dedicated directory:

neuron-research-lab/

Use this structure:

neuron-research-lab/
│
├── README.md
├── RESEARCH_OBJECTIVES.md
├── RESEARCH_ROADMAP.md
├── RESEARCH_LOG.md
├── CURRENT_STATUS.md
├── FINAL_FINDINGS.md
│
├── docs/
│   ├── architecture_catalog.md
│   ├── mathematical_foundations.md
│   ├── experimental_methodology.md
│   ├── benchmark_definitions.md
│   ├── learning_mechanisms.md
│   ├── limitations.md
│   └── research_decisions.md
│
├── architectures/
│   ├── baselines/
│   ├── dsn/
│   ├── stn/
│   ├── ltn/
│   ├── rsn/
│   ├── edrn/
│   └── experimental/
│
├── experiments/
│   ├── milestone_00/
│   ├── milestone_01/
│   ├── milestone_02/
│   ├── milestone_03/
│   ├── milestone_04/
│   ├── milestone_05/
│   ├── milestone_06/
│   ├── milestone_07/
│   └── milestone_08/
│
├── datasets/
│   ├── synthetic/
│   ├── generated/
│   └── evaluation/
│
├── benchmarks/
│   ├── classification/
│   ├── memory/
│   ├── sequence/
│   ├── continual_learning/
│   ├── efficiency/
│   └── language/
│
├── results/
│   ├── raw/
│   ├── processed/
│   ├── tables/
│   ├── plots/
│   └── leaderboard/
│
├── experiment_configs/
│
├── scripts/
│   ├── run_experiment.py
│   ├── run_all_baselines.py
│   ├── compare_models.py
│   ├── generate_report.py
│   └── reproduce_experiment.py
│
├── tests/
│
└── checkpoints/

Adapt this structure if technically necessary, but preserve the separation between architecture implementations, experiments, datasets, results and documentation.

# 8. DOCUMENTATION REQUIREMENTS

Every experiment must have its own documentation.

For each experiment record:

- Experiment ID.
- Date and time.
- Research milestone.
- Research question.
- Hypothesis.
- Architecture version.
- Mathematical formulation.
- Dataset description.
- Training configuration.
- Random seeds.
- Hardware.
- Software versions.
- Parameter count.
- Training duration.
- Inference duration.
- Memory usage.
- Raw results.
- Statistical summaries.
- Baseline comparisons.
- Interpretation.
- Limitations.
- Decision.
- Next experiment.

Every architecture must have a dedicated document describing its complete mathematical and computational design.

Create plots automatically.

Maintain a cumulative research log.

The README must explain how to reproduce experiments.

# 9. AUTOMATED LEADERBOARD

Maintain a leaderboard containing:

- Architecture.
- Version.
- Benchmark.
- Accuracy.
- Validation loss.
- Parameters.
- Training time.
- Inference throughput.
- Peak memory.
- Continual-learning performance.
- Generalization performance.

Do not combine unrelated benchmark results into a misleading single score.

Create separate rankings for:
- Learning capability.
- Memory capability.
- Continual learning.
- Efficiency.
- Language modelling.

Maintain a Pareto frontier showing architectures that cannot be improved in one dimension without sacrificing another.

# 10. HARDWARE AND RESOURCE MANAGEMENT

First inspect the available hardware.

Detect:
- CPU model.
- CPU core count.
- Available RAM.
- GPU model.
- GPU memory.
- CUDA availability.
- Python version.
- Installed ML frameworks.

Select experiments according to available resources.

Prioritize small experiments and progressively scale up.

Do not start experiments that could exhaust available RAM or GPU memory.

Support CPU-only execution.

Avoid unnecessary dependencies.

Use PyTorch initially unless another framework provides a concrete advantage.

Make experiments configurable so they can later be moved to Google Colab or another GPU environment.

# 11. AUTONOMY AND RESEARCH DECISIONS

You may autonomously:

- Create files.
- Modify code.
- Add architectures.
- Remove failed experimental candidates from active development.
- Create new experiments.
- Tune hyperparameters.
- Run benchmarks.
- Generate visualizations.
- Update documentation.
- Change the mathematical representation.
- Explore entirely new computational approaches.

However:

- Never delete historical experiments.
- Never silently change benchmark definitions.
- Never fabricate results.
- Never replace a baseline with a weaker implementation.
- Never declare a breakthrough without reproducible evidence.

If a result is inconclusive, say so.

If an experiment fails, document why.

If an existing architecture is superior, acknowledge it.

# 12. RESEARCH STOPPING CONDITIONS

Do not stop after implementing one interesting architecture.

Continue improving until one of the following occurs:

A. A candidate demonstrates reproducible improvements over relevant baselines across multiple important benchmarks.

B. A research direction reaches diminishing returns and further modifications fail to improve results.

C. Available compute or the agreed experimental budget is exhausted.

D. A fundamental limitation makes the research direction unpromising.

If a candidate does outperform the baselines, independently reproduce the result using fresh random seeds and preferably a separate evaluation dataset.

# 13. FIRST ACTIONS

Begin immediately.

1. Inspect the development environment.
2. Create the research directory.
3. Initialize the project documentation.
4. Implement the common model interface.
5. Implement reliable baseline architectures.
6. Create reproducible synthetic datasets.
7. Validate the benchmarking pipeline.
8. Establish baseline results.
9. Begin testing alternative neuron representations.
10. Continue the research-improvement loop.

Do not stop after generating a roadmap or describing what you intend to do.

Actually create the directory, implement the code, execute experiments and document the results.

# 14. FINAL RESEARCH OBJECTIVE

We are attempting to discover a better computational primitive for learning.

We are not trying to recreate a biological neuron.

We are not trying to defend an existing architecture.

We are not trying to prove that our new idea works.

We are trying to discover whether a better representation exists through rigorous experimentation.

Be skeptical of your own ideas.

Prefer measured improvements over theoretical elegance.

Preserve every useful discovery, including negative results.

The ultimate success criterion is a reproducible computational architecture that can learn, remember, associate, generalize and eventually model language more efficiently than relevant existing alternatives.

Start building the research laboratory now.


------------------------------------------IMPORTANT---------------------------------

Do not simply work through the roadmap as a checklist.

Actively investigate the scientific literature and existing computational approaches when useful. Look for unexplored combinations, mathematical weaknesses and alternative representations.

I want you to behave like an independent research team.

At the end of every research cycle, tell me:

1. What you tested.
2. What actually happened.
3. Which hypotheses failed.
4. What improved.
5. Whether we beat any established baseline.
6. What the next experiment should investigate.

Prioritize discovering genuinely better representations over producing large amounts of code.

Continue research from CURRENT_STATUS.md whenever you resume.