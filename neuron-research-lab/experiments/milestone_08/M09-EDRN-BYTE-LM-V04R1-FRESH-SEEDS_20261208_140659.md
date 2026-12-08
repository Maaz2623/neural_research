# M09-EDRN-BYTE-LM-V04R1-FRESH-SEEDS — byte decoder and relational memory integration

- **Research question:** Does a state-derived stability-confidence hint improve EDRN V0.4 memory routing in a causal byte decoder, compared with EDRN's binary/global route, BRN, last-write, and no-memory controls?
- **Hypothesis:** Event confirmation may offer a compact memory with useful retrieval, but single-stream revisions and noise may reduce its answer quality. BRN confidence routing is retained as the strongest prior reference.
- **Predeclared criterion:** Reproduce a positive exact-answer-selection gain for EDRN stability-confidence over EDRN global routing across five fresh seeds, preserve held-out Shakespeare perplexity within 2%, and compare with BRN confidence. This is a fresh-seed reproduction; domain/templates match the discovery run.
- **Seeds:** [69101, 69107, 69113, 69119, 69129]; all conditions share parser, generated episodes, byte batches, decoder initialization, and optimizer schedule within each seed.
- **Training:** each update has one answer-span batch and one Tiny Shakespeare next-byte batch (250 paired updates; CPU PyTorch 2.15.0+cpu, 4 threads). Parser predictions, never gold tuples, drive memory writes/reads.
- **Memory route:** retrieved value is rendered as its answer bytes. At answer positions, a learned scalar or confidence-conditioned logit bias is applied to the retrieved candidate byte. No memory route is used for ordinary Shakespeare bytes.
- **Conditions:** direct/no memory; last-write + global scalar; BRN + global scalar/confidence gate; EDRN V0.4 + global scalar; EDRN V0.4 + learned decoder gate conditioned on a state-derived stability hint (1.0 with no live pending revision, 0.5 with a live pending revision; 0 when no value is available). This two-level confidence is a hand-designed uncertainty proxy, not a calibrated probability.
- **Evaluation split:** chronological 90/10 Tiny Shakespeare bytes; generated held-out question templates and fresh episodes for controlled QA. Fact domain: `independent entities and facts: assigned instrument, shift weekday, delivery method`; text lexicon: `experiment_configs/m09_brn_domain_b.json`; held-out template variant: `ledger_v2`. Exact answer selection ranks all 48 candidate strings by length-normalized causal byte log-likelihood. Metrics are separated because the synthetic QA and prose streams test different capabilities.

## Results (mean ± sample SD across seeds)

| Condition | Exact answer selection | QA byte accuracy | QA byte NLL | Shakespeare byte perplexity | Total params | Train s/seed | Sampled training RSS MB | State B |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct | 0.023 ± 0.003 | 0.514 | 1.692 | 12.36 ± 0.16 | 97,283 | 34.0 | 365.7 | 0 |
| last write | 0.049 ± 0.028 | 0.557 | 1.616 | 12.24 ± 0.13 | 97,284 | 44.7 | 366.3 | 17675 |
| brn global | 0.053 ± 0.031 | 0.559 | 1.610 | 12.23 ± 0.13 | 97,284 | 41.0 | 370.7 | 2370 |
| brn confidence | 0.243 ± 0.084 | 0.603 | 1.530 | 12.01 ± 0.12 | 97,285 | 52.4 | 369.4 | 2370 |
| edrn v04 global | 0.050 ± 0.030 | 0.548 | 1.629 | 12.27 ± 0.14 | 97,284 | 38.6 | 368.9 | 1426 |
| edrn v04 stability confidence | 0.248 ± 0.089 | 0.573 | 1.599 | 11.62 ± 0.07 | 97,285 | 42.1 | 369.2 | 1426 |

![Five-seed answer-byte comparison.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M09-EDRN-BYTE-LM-V04R1-FRESH-SEEDS_20261208_140659.svg)

## Paired effects

- **confidence minus BRN global:** +18.98 ± 7.61 percentage points; positive on 5/5 seeds; per-seed `[27.89, 16.32, 21.18, 21.99, 7.52]`
- **confidence minus last-write:** +19.38 ± 7.48 percentage points; positive on 5/5 seeds; per-seed `[27.89, 16.55, 21.53, 22.8, 8.1]`
- **confidence minus no-memory:** +21.94 ± 8.46 percentage points; positive on 5/5 seeds; per-seed `[27.89, 20.25, 23.15, 29.98, 8.45]`
- **EDRN V0.4 minus confidence BRN:** -19.31 ± 7.49 percentage points; positive on 0/5 seeds; per-seed `[-27.89, -16.32, -21.64, -22.57, -8.1]`
- **EDRN V0.4 minus BRN global:** -0.32 ± 0.30 percentage points; positive on 0/5 seeds; per-seed `[0.0, 0.0, -0.46, -0.58, -0.58]`
- **EDRN V0.4 minus last-write:** +0.07 ± 0.16 percentage points; positive on 2/5 seeds; per-seed `[0.0, 0.23, -0.12, 0.23, 0.0]`
- **EDRN V0.4 minus no-memory:** +2.64 ± 3.08 percentage points; positive on 4/5 seeds; per-seed `[0.0, 3.94, 1.5, 7.41, 0.35]`
- **EDRN stability-confidence minus EDRN global:** +19.84 ± 8.29 percentage points; positive on 5/5 seeds; per-seed `[29.63, 17.59, 22.8, 21.99, 7.18]`
- **EDRN stability-confidence minus BRN confidence:** +0.53 ± 1.20 percentage points; positive on 3/5 seeds; per-seed `[1.74, 1.27, 1.16, -0.58, -0.93]`

BRN confidence replication criterion met: **True**. The prior EDRN-global non-inferiority gate against BRN confidence: **False**. New EDRN stability-confidence criterion met: **True** (mean paired gain +19.84 pp, positive on 5/5 seeds; mean prose-perplexity ratio vs EDRN-global 0.947; parser threshold 96.19%). BRN retrieved the correct relation value on 43.52% of test queries. EDRN global and stability-confidence routes use identical memory retrievals; the gain tests decoder routing from a pending-revision signal.

Confidence routing's estimated state was 2370 B vs 17675 B for last-write. Confidence decoder training averaged 52.4 s/seed vs 41.0 s for BRN-global; candidate-ranking inference averaged 4.04 s/test set vs 4.10 s. There is no total speed win. RSS is process RSS sampled periodically during decoder training, not a per-model isolated peak. Parser training averaged 42.8 s/seed and was common to all conditions.

Shakespeare byte perplexity measures ordinary prose prediction; answer-byte accuracy/NLL and constrained candidate selection measure controlled fact recall. They are separate capabilities. Confidence BRN's prose perplexity was 12.01 ± 0.12; its paired difference from BRN-global was -0.213 ± 0.029. This descriptive difference is not a preregistered prose-improvement claim. This is evidence for memory-assisted answer generation in a closed-vocabulary synthetic setting, not unrestricted generation, general language understanding, or overall LM superiority. The historical Tiny Shakespeare baseline used smaller decoders and a different target-byte budget, so it is context rather than a matched external comparison.

## Reproduction

- Config: `experiment_configs\m09_edrn_byte_lm_v04r1_fresh_seeds.json`
- Runner: `scripts/run_m09_edrn_byte_lm_v01.py`
- Raw per-seed result: `results/raw/M09-EDRN-BYTE-LM-V04R1-FRESH-SEEDS_20261208_140659.json`
- Re-run: `.venv\Scripts\python.exe scripts\run_m09_edrn_byte_lm_v01.py --config experiment_configs\m09_edrn_byte_lm_v04r1_fresh_seeds.json`
