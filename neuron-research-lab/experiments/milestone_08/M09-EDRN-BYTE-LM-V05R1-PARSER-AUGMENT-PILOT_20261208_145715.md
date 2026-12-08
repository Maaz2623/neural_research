# M09-EDRN-BYTE-LM-V05R1-PARSER-AUGMENT-PILOT — byte decoder and relational memory integration

- **Research question:** Does a state-derived stability-confidence hint improve EDRN V0.4 memory routing in a causal byte decoder, compared with EDRN's binary/global route, BRN, last-write, and no-memory controls?
- **Hypothesis:** Event confirmation may offer a compact memory with useful retrieval, but single-stream revisions and noise may reduce its answer quality. BRN confidence routing is retained as the strongest prior reference.
- **Predeclared criterion:** First run a parser-only gate on the new fact domain: mean held-out field accuracy >=95%, with context, subject, and relation each >=90%. If the gate passes, run the matched six-condition decoder comparison over five seeds; require EDRN confidence to improve over EDRN-global on at least 4/5 seeds and >=5 pp mean, and compare honestly with BRN confidence.
- **Seeds:** [62003]; all conditions share parser, generated episodes, byte batches, decoder initialization, and optimizer schedule within each seed.
- **Training:** each update has one answer-span batch and one Tiny Shakespeare next-byte batch (2 paired updates; CPU PyTorch 2.15.0+cpu, 4 threads). Parser predictions, never gold tuples, drive memory writes/reads.
- **Memory route:** retrieved value is rendered as its answer bytes. At answer positions, a learned scalar or confidence-conditioned logit bias is applied to the retrieved candidate byte. No memory route is used for ordinary Shakespeare bytes.
- **Conditions:** direct/no memory; last-write + global scalar; BRN + global scalar/confidence gate; EDRN V0.4 + global scalar; EDRN V0.4 + learned decoder gate conditioned on a state-derived stability hint (1.0 with no live pending revision, 0.5 with a live pending revision; 0 when no value is available). This two-level confidence is a hand-designed uncertainty proxy, not a calibrated probability.
- **Evaluation split:** chronological 90/10 Tiny Shakespeare bytes; generated held-out question templates and fresh episodes for controlled QA. Fact domain: `new entity names, contexts, three new relation labels, and 48 new categorical values; training-only diversified sentence and role-marker paraphrases`; text lexicon: `experiment_configs/m09_edrn_domain_c.json`; held-out template variant: `fieldnotes_v04`. Exact answer selection ranks all 48 candidate strings by length-normalized causal byte log-likelihood. Metrics are separated because the synthetic QA and prose streams test different capabilities.

## Results (mean ± sample SD across seeds)

| Condition | Exact answer selection | QA byte accuracy | QA byte NLL | Shakespeare byte perplexity | Total params | Train s/seed | Sampled training RSS MB | State B |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct | 0.014 ± 0.000 | 0.002 | 5.467 | 243.70 ± 0.00 | 98,243 | 0.1 | 323.0 | 0 |
| last write | 0.014 ± 0.000 | 0.002 | 5.467 | 243.70 ± 0.00 | 98,244 | 0.2 | 323.3 | 2564 |
| brn global | 0.014 ± 0.000 | 0.002 | 5.467 | 243.70 ± 0.00 | 98,244 | 0.3 | 325.5 | 2370 |
| brn confidence | 0.007 ± 0.000 | 0.044 | 5.441 | 243.70 ± 0.00 | 98,245 | 1.2 | 325.0 | 2370 |
| edrn v04 global | 0.014 ± 0.000 | 0.002 | 5.467 | 243.70 ± 0.00 | 98,244 | 0.3 | 325.2 | 1426 |
| edrn v04 stability confidence | 0.028 ± 0.000 | 0.049 | 5.435 | 243.70 ± 0.00 | 98,245 | 0.3 | 325.4 | 1426 |

![Five-seed answer-byte comparison.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M09-EDRN-BYTE-LM-V05R1-PARSER-AUGMENT-PILOT_20261208_145715.svg)

## Paired effects

- **confidence minus BRN global:** -0.69 ± nan percentage points; positive on 0/1 seeds; per-seed `[-0.69]`
- **confidence minus last-write:** -0.69 ± nan percentage points; positive on 0/1 seeds; per-seed `[-0.69]`
- **confidence minus no-memory:** -0.69 ± nan percentage points; positive on 0/1 seeds; per-seed `[-0.69]`
- **EDRN V0.4 minus confidence BRN:** +0.69 ± nan percentage points; positive on 1/1 seeds; per-seed `[0.69]`
- **EDRN V0.4 minus BRN global:** +0.00 ± nan percentage points; positive on 0/1 seeds; per-seed `[0.0]`
- **EDRN V0.4 minus last-write:** +0.00 ± nan percentage points; positive on 0/1 seeds; per-seed `[0.0]`
- **EDRN V0.4 minus no-memory:** +0.00 ± nan percentage points; positive on 0/1 seeds; per-seed `[0.0]`
- **EDRN stability-confidence minus EDRN global:** +1.39 ± nan percentage points; positive on 1/1 seeds; per-seed `[1.39]`
- **EDRN stability-confidence minus BRN confidence:** +2.08 ± nan percentage points; positive on 1/1 seeds; per-seed `[2.08]`

BRN confidence replication criterion met: **False**. The prior EDRN-global non-inferiority gate against BRN confidence: **False**. New EDRN stability-confidence criterion met: **False** (mean paired gain +1.39 pp, positive on 1/1 seeds; mean prose-perplexity ratio vs EDRN-global 1.000; parser threshold 36.11%). BRN retrieved the correct relation value on 0.69% of test queries. EDRN global and stability-confidence routes use identical memory retrievals; the gain tests decoder routing from a pending-revision signal.

Confidence routing's estimated state was 2370 B vs 2564 B for last-write. Confidence decoder training averaged 1.2 s/seed vs 0.3 s for BRN-global; candidate-ranking inference averaged 3.26 s/test set vs 3.67 s. There is no total speed win. RSS is process RSS sampled periodically during decoder training, not a per-model isolated peak. Parser training averaged 0.0 s/seed and was common to all conditions.

Shakespeare byte perplexity measures ordinary prose prediction; answer-byte accuracy/NLL and constrained candidate selection measure controlled fact recall. They are separate capabilities. Confidence BRN's prose perplexity was 243.70 ± 0.00; its paired difference from BRN-global was +0.001 ± 0.000. This descriptive difference is not a preregistered prose-improvement claim. This is evidence for memory-assisted answer generation in a closed-vocabulary synthetic setting, not unrestricted generation, general language understanding, or overall LM superiority. The historical Tiny Shakespeare baseline used smaller decoders and a different target-byte budget, so it is context rather than a matched external comparison.

## Reproduction

- Config: `experiment_configs\m09_edrn_byte_lm_v05r1_parser_augment.json`
- Runner: `scripts/run_m09_edrn_byte_lm_v01.py`
- Raw per-seed result: `results/raw/M09-EDRN-BYTE-LM-V05R1-PARSER-AUGMENT-PILOT_20261208_145715.json`
- Re-run: `.venv\Scripts\python.exe scripts\run_m09_edrn_byte_lm_v01.py --config experiment_configs\m09_edrn_byte_lm_v05r1_parser_augment.json`
