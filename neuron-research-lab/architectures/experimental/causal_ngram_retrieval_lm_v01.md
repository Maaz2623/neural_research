# Causal N-gram Retrieval LM V01

## Design

A byte GRU produces next-byte distribution `p_θ(y_t | x_<t)`. A separate count index stores `C(c,y)` for each order-4 byte context `c`. The normalized retrieval distribution is `p_R(y|c)=C(c,y)/Σ_j C(c,j)`. Fixed routes use `p(y)=(1−λ)p_θ(y)+λp_R(y)` when a match exists, otherwise `p(y)=p_θ(y)`. The learned route predicts `λ_t=σ(g_φ(h_t, log(1+n_c), H(p_R), max(p_R), available))`; it has 16,673 parameters vs 16,192 in the plain GRU.

Training uses only the chronological training split. At each training position, the observed current target count is subtracted from that context before constructing the retrieval distribution. Validation retrieves only from the training index, with causal validation prefixes. The validation target is never included in retrieval lookup.

## Complexity and tradeoffs

The neural update cost is the GRU cost plus a 256-way mixture per byte. Index construction is O(T) count updates for sequence length T. Lookup uses a Python dictionary over exact four-byte keys and returns a 256-element distribution; storage scales with unique contexts and their observed successors. This is not a compact neuron state and the index consumes external RAM. Exact keys are brittle under context edits and unseen sequences.

## Evidence and decision

On Tiny Shakespeare, five-seed replication showed a large NLL gain over a matched GRU, but V02 found learned gating was slightly worse than fixed λ=.93 on every seed (+0.00306 ± 0.00236 nats/byte). On the 3,800-byte evaluated slice of an Alice chronological holdout, fixed λ=.93 improved NLL over plain GRU by 1.71331 ± 0.02083 nats/byte (5/5 seeds); learned gating beat fixed λ=.93 by 0.01250 ± 0.00532 (5/5). This reversal across corpora is preliminary. Retrieval raised training wall time about 5.2× and cut validation throughput about 3.9× relative to the plain GRU on Alice.

**Decision:** retain as a useful retrieval-augmented baseline, not as evidence for a superior neuron or end-to-end efficiency. Next evaluate complete holdouts, a third corpus, and variable-order/backoff indexes while keeping the plain GRU and fixed interpolation controls.

## Reproduction

Run `.venv\Scripts\python.exe scripts\run_natural_text_gated_retrieval_lm_v01.py --config experiment_configs\natural_text_retrieval_lm_alice_transfer_v01.json`. Results: `experiments/milestone_08/NATURAL-TEXT-RETRIEVAL-LM-ALICE-TRANSFER-V01_20261210_130456.md`.
