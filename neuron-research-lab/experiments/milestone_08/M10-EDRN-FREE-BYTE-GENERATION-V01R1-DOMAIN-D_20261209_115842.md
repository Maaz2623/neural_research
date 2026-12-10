# M10-EDRN-FREE-BYTE-GENERATION-V01R1-DOMAIN-D — unconstrained byte generation with relational memory

- **Research question:** Does stability-confidence EDRN improve factual answers when the byte decoder generates autoregressively without answer candidates?
- **Hypothesis:** A pending-revision signal will help the decoder decide when to copy retrieved bytes; BRN-confidence remains the reference.
- **Predeclared criterion:** On five paired fresh seeds with held-out parser field accuracy >=95%, EDRN stability-confidence improves normalized exact free-generation match over EDRN-global by >=5 percentage points on average and on at least 4/5 seeds. Report direct, BRN-confidence and all other controls.
- **Seeds:** [69501, 69507, 69513, 69519, 69529]; all conditions share parser, generated episodes, byte batches, decoder initialization, and optimizer schedule within each seed.
- **Training:** each update has one answer-span batch and one Tiny Shakespeare next-byte batch (250 paired updates; CPU PyTorch 2.15.0+cpu, 4 threads). Parser predictions, never gold tuples, drive memory writes/reads.
- **Memory route:** retrieved value is rendered as a position-wise byte hint. During free generation, the decoder receives the hint byte for the current output position and feeds its own previous output back as input. No answer candidate list is exposed to the generator.
- **Conditions:** direct/no memory; last-write + global scalar; BRN + global scalar/confidence gate; EDRN V0.4 + global scalar; EDRN V0.4 + learned decoder gate conditioned on a state-derived stability hint (1.0 with no live pending revision, 0.5 with a live pending revision; 0 when no value is available). This two-level confidence is a hand-designed uncertainty proxy, not a calibrated probability.
- **Evaluation split:** generated held-out queries in `second generated domain with new entities, contexts, relation labels, and 48 disjoint categorical values; parser training retains the matched balanced role-marker paraphrases` with template family `ledger_v2`. Greedy answer generation is capped at 24 bytes and stops at newline. The prior 48-candidate ranking metric is secondary only and does not guide free generation.

## Results (mean ± sample SD across seeds)

| Condition | Free exact match | Character similarity | Newline stop rate | Candidate diagnostic | Shakespeare PPL | Train s/seed | Generation queries/s | State B |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct | 0.000 ± 0.000 | 0.244 | 1.000 | 0.023 | 12.32 ± 0.30 | 35.0 | 1967.0 | 0 |
| last write | 0.001 ± 0.003 | 0.260 | 0.988 | 0.047 | 12.23 ± 0.30 | 35.9 | 1361.0 | 17856 |
| brn global | 0.001 ± 0.003 | 0.259 | 0.988 | 0.046 | 12.21 ± 0.31 | 42.3 | 1345.2 | 2370 |
| brn confidence | 0.159 ± 0.016 | 0.433 | 0.926 | 0.302 | 11.99 ± 0.27 | 39.0 | 1300.1 | 2370 |
| edrn v04 global | 0.001 ± 0.002 | 0.264 | 0.991 | 0.044 | 12.24 ± 0.31 | 35.7 | 1599.2 | 1426 |
| edrn v04 stability confidence | 0.241 ± 0.028 | 0.468 | 0.924 | 0.359 | 11.60 ± 0.23 | 35.9 | 1354.2 | 1426 |

![Unconstrained generation exact-match comparison.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M10-EDRN-FREE-BYTE-GENERATION-V01R1-DOMAIN-D_20261209_115842.svg)

## Paired effects

- **free EDRN stability-confidence minus EDRN global:** +24.05 ± 2.96 percentage points; positive on 5/5 seeds; per-seed `[27.43, 20.02, 25.69, 25.0, 22.11]`
- **free EDRN stability-confidence minus direct:** +24.14 ± 2.80 percentage points; positive on 5/5 seeds; per-seed `[27.43, 20.49, 25.69, 25.0, 22.11]`
- **free EDRN stability-confidence minus BRN confidence:** +8.19 ± 3.73 percentage points; positive on 5/5 seeds; per-seed `[10.3, 2.89, 11.46, 10.65, 5.67]`
- **candidate-ranking diagnostic: EDRN stability-confidence minus EDRN global:** +31.53 ± 2.91 percentage points; positive on 5/5 seeds; per-seed `[34.38, 30.21, 27.31, 31.71, 34.03]`

Free-generation criterion met: **True**. EDRN stability-confidence free exact match averaged 24.14% ± 2.80%; EDRN-global was 0.09%; BRN-confidence was 15.95%. Paired improvement over EDRN-global was +24.05 ± 2.96 pp, positive on 5/5 seeds. Parser field accuracy averaged 99.65%. Both EDRN conditions use identical retrieved values; this isolates state-confidence routing during generation.

EDRN state was 1426 B vs 2370 B for BRN. Free-generation throughput for EDRN stability-confidence was 1354.2 queries/s; this measures prompts/answers per second in this small task, not token or byte throughput for an LLM. Parser training averaged 42.2 s/seed and was common to all conditions.

Free exactness and character similarity measure controlled fact-answer generation; Shakespeare PPL measures ordinary prose prediction. They are separate capabilities. This is still a small synthetic domain and byte-GRU decoder, not a comparison against a Transformer language model.

## Reproduction

- Config: `experiment_configs\m10_edrn_free_byte_generation_v01r1.json`
- Runner: `scripts/run_m10_edrn_free_byte_generation_v01.py`
- Raw per-seed result: `results/raw/M10-EDRN-FREE-BYTE-GENERATION-V01R1-DOMAIN-D_20261209_115842.json`
- Re-run: `.venv\Scripts\python.exe scripts\run_m10_edrn_free_byte_generation_v01.py --config experiment_configs\m10_edrn_free_byte_generation_v01r1.json`
