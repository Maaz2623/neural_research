# M09-EDRN-BYTE-LM-V04-STABILITY-CONFIDENCE — byte decoder and relational memory integration

- **Research question:** Does a state-derived stability-confidence hint improve EDRN V0.4 memory routing in a causal byte decoder, compared with EDRN's binary/global route, BRN, last-write, and no-memory controls?
- **Hypothesis:** Event confirmation may offer a compact memory with useful retrieval, but single-stream revisions and noise may reduce its answer quality. BRN confidence routing is retained as the strongest prior reference.
- **Predeclared criterion:** The stability-confidence EDRN condition improves exact answer selection over EDRN global routing on at least 4 of 5 paired seeds and improves mean accuracy, while ordinary Shakespeare byte perplexity does not regress by more than 2% relative to EDRN global. BRN confidence remains the performance reference.
- **Seeds:** [69001, 69007, 69013, 69019, 69029]; all conditions share parser, generated episodes, byte batches, decoder initialization, and optimizer schedule within each seed.
- **Training:** each update has one answer-span batch and one Tiny Shakespeare next-byte batch (250 paired updates; CPU PyTorch 2.15.0+cpu, 4 threads). Parser predictions, never gold tuples, drive memory writes/reads.
- **Memory route:** retrieved value is rendered as its answer bytes. At answer positions, a learned scalar or confidence-conditioned logit bias is applied to the retrieved candidate byte. No memory route is used for ordinary Shakespeare bytes.
- **Conditions:** direct/no memory; last-write + global scalar; BRN + global scalar/confidence gate; EDRN V0.4 + global scalar; EDRN V0.4 + learned decoder gate conditioned on a state-derived stability hint (1.0 with no live pending revision, 0.5 with a live pending revision; 0 when no value is available). This two-level confidence is a hand-designed uncertainty proxy, not a calibrated probability.
- **Evaluation split:** chronological 90/10 Tiny Shakespeare bytes; generated held-out question templates and fresh episodes for controlled QA. Fact domain: `independent entities and facts: assigned instrument, shift weekday, delivery method`; text lexicon: `experiment_configs/m09_brn_domain_b.json`; held-out template variant: `ledger_v2`. Exact answer selection ranks all 48 candidate strings by length-normalized causal byte log-likelihood. Metrics are separated because the synthetic QA and prose streams test different capabilities.

## Results (mean ± sample SD across seeds)

| Condition | Exact answer selection | QA byte accuracy | QA byte NLL | Shakespeare byte perplexity | Total params | Train s/seed | Sampled training RSS MB | State B |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct | 0.021 ± 0.002 | 0.515 | 1.713 | 12.29 ± 0.25 | 97,283 | 34.4 | 365.2 | 0 |
| last write | 0.033 ± 0.022 | 0.560 | 1.623 | 12.19 ± 0.24 | 97,284 | 51.5 | 365.9 | 17752 |
| brn global | 0.032 ± 0.019 | 0.563 | 1.617 | 12.18 ± 0.24 | 97,284 | 47.5 | 370.4 | 2370 |
| brn confidence | 0.223 ± 0.046 | 0.637 | 1.484 | 11.97 ± 0.16 | 97,285 | 43.8 | 370.1 | 2370 |
| edrn v04 global | 0.029 ± 0.016 | 0.554 | 1.634 | 12.21 ± 0.24 | 97,284 | 43.1 | 369.4 | 1426 |
| edrn v04 stability confidence | 0.296 ± 0.080 | 0.617 | 1.528 | 11.60 ± 0.13 | 97,285 | 39.5 | 370.4 | 1426 |

![Five-seed answer-byte comparison.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M09-EDRN-BYTE-LM-V04-STABILITY-CONFIDENCE_20261208_133648.svg)

## Paired effects

- **confidence minus BRN global:** +19.10 ± 4.70 percentage points; positive on 5/5 seeds; per-seed `[21.99, 11.92, 23.26, 21.53, 16.78]`
- **confidence minus last-write:** +19.03 ± 4.86 percentage points; positive on 5/5 seeds; per-seed `[22.34, 11.92, 23.26, 21.53, 16.09]`
- **confidence minus no-memory:** +20.21 ± 4.56 percentage points; positive on 5/5 seeds; per-seed `[23.15, 12.27, 23.26, 21.53, 20.83]`
- **EDRN V0.4 minus confidence BRN:** -19.37 ± 4.55 percentage points; positive on 0/5 seeds; per-seed `[-22.34, -12.27, -23.26, -21.53, -17.48]`
- **EDRN V0.4 minus BRN global:** -0.28 ± 0.29 percentage points; positive on 0/5 seeds; per-seed `[-0.35, -0.35, 0.0, 0.0, -0.69]`
- **EDRN V0.4 minus last-write:** -0.35 ± 0.60 percentage points; positive on 0/5 seeds; per-seed `[0.0, -0.35, 0.0, 0.0, -1.39]`
- **EDRN V0.4 minus no-memory:** +0.83 ± 1.45 percentage points; positive on 2/5 seeds; per-seed `[0.81, 0.0, 0.0, 0.0, 3.36]`
- **EDRN stability-confidence minus EDRN global:** +26.67 ± 8.38 percentage points; positive on 5/5 seeds; per-seed `[35.42, 17.01, 34.84, 26.04, 20.02]`
- **EDRN stability-confidence minus BRN confidence:** +7.29 ± 4.70 percentage points; positive on 5/5 seeds; per-seed `[13.08, 4.75, 11.57, 4.51, 2.55]`

BRN confidence replication criterion met: **True**. The prior EDRN-global non-inferiority gate against BRN confidence: **False**. New EDRN stability-confidence criterion met: **True** (mean paired gain +26.67 pp, positive on 5/5 seeds; mean prose-perplexity ratio vs EDRN-global 0.950; parser threshold 97.69%). BRN retrieved the correct relation value on 52.20% of test queries. EDRN global and stability-confidence routes use identical memory retrievals; the gain tests decoder routing from a pending-revision signal.

Confidence routing's estimated state was 2370 B vs 17752 B for last-write. Confidence decoder training averaged 43.8 s/seed vs 47.5 s for BRN-global; candidate-ranking inference averaged 4.09 s/test set vs 4.30 s. There is no total speed win. RSS is process RSS sampled periodically during decoder training, not a per-model isolated peak. Parser training averaged 46.7 s/seed and was common to all conditions.

Shakespeare byte perplexity measures ordinary prose prediction; answer-byte accuracy/NLL and constrained candidate selection measure controlled fact recall. They are separate capabilities. Confidence BRN's prose perplexity was 11.97 ± 0.16; its paired difference from BRN-global was -0.211 ± 0.077. This descriptive difference is not a preregistered prose-improvement claim. This is evidence for memory-assisted answer generation in a closed-vocabulary synthetic setting, not unrestricted generation, general language understanding, or overall LM superiority. The historical Tiny Shakespeare baseline used smaller decoders and a different target-byte budget, so it is context rather than a matched external comparison.

## Reproduction

- Config: `experiment_configs\m09_edrn_byte_lm_v04_stability_confidence.json`
- Runner: `scripts/run_m09_edrn_byte_lm_v01.py`
- Raw per-seed result: `results/raw/M09-EDRN-BYTE-LM-V04-STABILITY-CONFIDENCE_20261208_133648.json`
- Re-run: `.venv\Scripts\python.exe scripts\run_m09_edrn_byte_lm_v01.py --config experiment_configs\m09_edrn_byte_lm_v04_stability_confidence.json`
