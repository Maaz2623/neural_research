# Continuation checkpoint — 2026-12-14

## Resume here

No experiment is running. The goal remains a more efficient, continuously learning language model; no open-ended language breakthrough has been demonstrated.

**Roadmap: 42.0% complete; 58.0% remains.** Weighted evidence estimate, not capability or probability. No percentage change from the latest retrieval screens.

## Latest cycle: document memory retrieval, M10 V06R1/V07

- V02 previously established exact copying only when the correct payload was explicitly supplied: 26/26 on each of five seeds vs 0/26 no-memory; ordinary text NLL worsened.
- V06 initial implementation incorrectly broadcast all candidate payload positions into each output step. Preserve its raw/report as superseded and do not interpret it.
- Corrected V06R1 tested mean-pooled question-to-utterance retrieval across 13 candidates on 3 seeds. Held-out retrieval was **0/13 each seed**, exact answer generation 0%, and byte NLL worsened **+0.0118 ± 0.0111** against no-memory.
- V07 used speaker labels as explicit memory keys paired with utterance values. Retrieval still **0/13 per seed**, exact answer generation 0%; held-out byte NLL worsened **+0.0238 ± 0.0084**.

Interpretation: copying is solved conditionally on correct payload, current mean-pooled retrieval is not. This is a failed address-learning approach, not proof that memory cannot work. No established LM baseline was beaten. Reports: [V06R1](experiments/milestone_08/M10-DOCUMENT-RETRIEVAL-SELECTOR-V06R1_20261214_201508.md), [V07](experiments/milestone_08/M10-DOCUMENT-KEY-VALUE-RETRIEVAL-V07_20261214_201910.md). Full results in `CURRENT_STATUS.md` and `RESEARCH_LOG.md`.

## Next experiment

Implement a token-level query/key retriever with shared embeddings and cross-attention, trained directly to rank the correct candidate. Track train and held-out retrieval separately; include exact-key oracle, shuffled-key control, and chance baseline (1/13). Predeclared gate: held-out retrieval beats chance in at least three fresh seeds before reintegrating the byte-copy decoder. Then report exact answer generation, ordinary held-out byte NLL, runtime and memory separately. If retrieval still fails, stop this address formulation and return to joint learned address construction rather than tuning the pointer loss.

Workspace: `D:\projects\NEURAL_RESEARCH\neuron-research-lab`; CPU PyTorch, four threads.
