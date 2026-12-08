# M09-EDRN-BYTE-LM-V03-INDEPENDENT-DOMAIN-PILOT — byte decoder and relational memory integration

- **Research question:** Does parser-derived confidence-aware BRN help a trainable causal byte decoder answer delayed fact questions, while preserving ordinary prose next-byte quality?
- **Hypothesis:** Confidence-conditioned retrieval can improve byte-sequence answer selection when the base decoder is uncertain, while leaving Shakespeare prose prediction approximately unchanged.
- **Predeclared criterion:** Across five fresh paired seeds, confidence BRN improves exact answer selection over BRN global-copy by at least 3 percentage points with positive gains on at least 4/5 seeds and parser field accuracy of at least 95%. Separately, EDRN is a candidate for decoder integration only if it is within 3 percentage points of confidence BRN in exact answer selection, has lower memory state, and parser accuracy is at least 95%.
- **Seeds:** [62003]; all conditions share parser, generated episodes, byte batches, decoder initialization, and optimizer schedule within each seed.
- **Training:** each update has one answer-span batch and one Tiny Shakespeare next-byte batch (2 paired updates; CPU PyTorch 2.15.0+cpu, 4 threads). Parser predictions, never gold tuples, drive memory writes/reads.
- **Memory route:** retrieved value is rendered as its answer bytes. At answer positions, a learned scalar or confidence-conditioned logit bias is applied to the retrieved candidate byte. No memory route is used for ordinary Shakespeare bytes.
- **Conditions:** direct/no memory; last-write + global scalar; BRN + global scalar; BRN + confidence gate; EDRN V0.4 + global scalar. EDRN has no learned retrieval confidence, so the comparison uses a binary available/not-available hint.
- **Evaluation split:** chronological 90/10 Tiny Shakespeare bytes; generated held-out question templates and fresh episodes for controlled QA. Fact domain: `independent entities and facts: assigned instrument, shift weekday, delivery method`; text lexicon: `experiment_configs/m09_brn_domain_b.json`; held-out template variant: `ledger_v2`. Exact answer selection ranks all 48 candidate strings by length-normalized causal byte log-likelihood. Metrics are separated because the synthetic QA and prose streams test different capabilities.

## Results (mean ± sample SD across seeds)

| Condition | Exact answer selection | QA byte accuracy | QA byte NLL | Shakespeare byte perplexity | Total params | Train s/seed | Sampled training RSS MB | State B |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct | 0.056 ± 0.000 | 0.016 | 5.451 | 242.67 ± 0.00 | 97,283 | 0.1 | 319.0 | 0 |
| last write | 0.056 ± 0.000 | 0.016 | 5.451 | 242.67 ± 0.00 | 97,284 | 0.1 | 321.6 | 904 |
| brn global | 0.056 ± 0.000 | 0.016 | 5.451 | 242.67 ± 0.00 | 97,284 | 0.1 | 323.1 | 2370 |
| brn confidence | 0.049 ± 0.000 | 0.051 | 5.417 | 242.67 ± 0.00 | 97,285 | 0.1 | 323.2 | 2370 |
| edrn v04 global | 0.056 ± 0.000 | 0.016 | 5.451 | 242.67 ± 0.00 | 97,284 | 0.1 | 323.5 | 1426 |

![Five-seed answer-byte comparison.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M09-EDRN-BYTE-LM-V03-INDEPENDENT-DOMAIN-PILOT_20261208_131004.svg)

## Paired effects

- **confidence minus BRN global:** -0.69 ± nan percentage points; positive on 0/1 seeds; per-seed `[-0.69]`
- **confidence minus last-write:** -0.69 ± nan percentage points; positive on 0/1 seeds; per-seed `[-0.69]`
- **confidence minus no-memory:** -0.69 ± nan percentage points; positive on 0/1 seeds; per-seed `[-0.69]`
- **EDRN V0.4 minus confidence BRN:** +0.69 ± nan percentage points; positive on 1/1 seeds; per-seed `[0.69]`
- **EDRN V0.4 minus BRN global:** +0.00 ± nan percentage points; positive on 0/1 seeds; per-seed `[0.0]`

BRN confidence replication criterion met: **False**. Separate EDRN non-inferiority gate met: **False** (EDRN within 3.0 percentage points of confidence BRN and lower state). Parser field exact match averaged 30.97%; BRN retrieved the correct relation value on 4.17% of test queries. Confidence BRN and BRN-global have identical read accuracy, so their difference comes from confidence-conditioned logit routing. EDRN receives no learned confidence; its hint is binary and its global bias is trainable.

Confidence routing's estimated state was 2370 B vs 904 B for last-write. Confidence decoder training averaged 0.1 s/seed vs 0.1 s for BRN-global; candidate-ranking inference averaged 1.04 s/test set vs 0.99 s. There is no total speed win. RSS is process RSS sampled periodically during decoder training, not a per-model isolated peak. Parser training averaged 0.0 s/seed and was common to all conditions.

Shakespeare byte perplexity measures ordinary prose prediction; answer-byte accuracy/NLL and constrained candidate selection measure controlled fact recall. They are separate capabilities. Confidence BRN's prose perplexity was 242.67 ± 0.00; its paired difference from BRN-global was +0.002 ± nan. This descriptive difference is not a preregistered prose-improvement claim. This is evidence for memory-assisted answer generation in a closed-vocabulary synthetic setting, not unrestricted generation, general language understanding, or overall LM superiority. The historical Tiny Shakespeare baseline used smaller decoders and a different target-byte budget, so it is context rather than a matched external comparison.

## Reproduction

- Config: `experiment_configs\m09_edrn_byte_lm_v03.json`
- Runner: `scripts/run_m09_brn_byte_lm_v01.py`
- Raw per-seed result: `results/raw/M09-EDRN-BYTE-LM-V03-INDEPENDENT-DOMAIN-PILOT_20261208_131004.json`
- Re-run: `.venv\Scripts\python.exe scripts\run_m09_brn_byte_lm_v01.py --config experiment_configs\m09_edrn_byte_lm_v03.json`
