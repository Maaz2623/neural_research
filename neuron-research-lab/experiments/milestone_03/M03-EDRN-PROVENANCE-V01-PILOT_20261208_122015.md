# M03-EDRN-PROVENANCE-V01-PILOT — provenance-aware EDRN V0.5

- **Research question:** Can event provenance let a compact EDRN distinguish repeated statements from one source from corroboration by independent sources, while retaining an explicit trusted one-shot update path?
- **Hypothesis:** EDRN V0.5 will retain V0.4's accuracy on independent-source revisions, reject repeated same-source noise bursts more often, and correctly apply trusted one-shot updates. It will remain vulnerable to independent-source coordinated false reports, which provenance alone cannot distinguish from corroboration.
- **Predeclared criterion:** Across five fresh paired seeds, V0.5 reaches at least 95% revised-key accuracy for independent-source, delayed independent-source, and trusted one-shot revisions; rejects at least 95% of same-source repeated noise; and does not fall more than 2 percentage points below V0.4 on the two independent-source revision protocols. Parser field accuracy must be at least 95%.
- **Seeds:** [65003]; four paired systems receive identical utterances and parser predictions per seed.
- **Task:** one initial fact per key, then a held-out update transaction over 144 keys; 20% changed keys and 10% corrupted keys. Metrics are exact query accuracy after that transaction.
- **Parser:** controlled text parser trained on 20,000 examples for 10 epochs; mean event-field accuracy 26.06% ± 0.00%.
- **Provenance contract:** `source_id` and `trusted` are supplied out-of-band. The parser does not infer them. V0.5 commits a repeated candidate only after a different source_id corroborates it; an explicitly trusted single observation commits immediately.
- **Models:** exact last-write, adaptive BRN V0.11, packed EDRN V0.4, provenance-aware packed EDRN V0.5.
- **Environment:** CPU Intel64 Family 6 Model 142 Stepping 12, GenuineIntel, Python 3.11.18 (main, Oct 26 2026, 14:08:50) [MSC v.1944 64 bit (AMD64)], PyTorch 2.15.0+cpu, 4 threads.

## Results

| Protocol | Model | Exact query accuracy | Revised-key accuracy | Stable-key accuracy | Noise rejection | State B | Update s | Read s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| untrusted_one_shot | last_write | 0.000 ± 0.000 | 0.000 | 0.000 | 1.000 | 4572 | 0.0000 | 0.0002 |
| untrusted_one_shot | brn_v11 | 0.000 ± 0.000 | 0.000 | 0.000 | 1.000 | 2370 | 0.0005 | 0.0003 |
| untrusted_one_shot | edrn_v04 | 0.000 ± 0.000 | 0.000 | 0.000 | 1.000 | 1426 | 0.0001 | 0.0002 |
| untrusted_one_shot | edrn_v05 | 0.000 ± 0.000 | 0.000 | 0.000 | 1.000 | 2082 | 0.0001 | 0.0002 |
| same_source_repeats | last_write | 0.014 ± 0.000 | 0.000 | 0.017 | 0.929 | 6312 | 0.0001 | 0.0002 |
| same_source_repeats | brn_v11 | 0.007 ± 0.000 | 0.000 | 0.009 | 0.929 | 2370 | 0.0009 | 0.0003 |
| same_source_repeats | edrn_v04 | 0.014 ± 0.000 | 0.000 | 0.017 | 0.929 | 1426 | 0.0001 | 0.0002 |
| same_source_repeats | edrn_v05 | 0.014 ± 0.000 | 0.000 | 0.017 | 1.000 | 2082 | 0.0002 | 0.0002 |
| independent_source_pair | last_write | 0.014 ± 0.000 | 0.000 | 0.017 | 0.929 | 5032 | 0.0001 | 0.0002 |
| independent_source_pair | brn_v11 | 0.014 ± 0.000 | 0.000 | 0.017 | 1.000 | 2370 | 0.0010 | 0.0003 |
| independent_source_pair | edrn_v04 | 0.021 ± 0.000 | 0.000 | 0.026 | 1.000 | 1426 | 0.0001 | 0.0002 |
| independent_source_pair | edrn_v05 | 0.028 ± 0.000 | 0.000 | 0.035 | 1.000 | 2082 | 0.0002 | 0.0002 |
| delayed_independent_source | last_write | 0.000 ± 0.000 | 0.000 | 0.000 | 1.000 | 6772 | 0.0001 | 0.0002 |
| delayed_independent_source | brn_v11 | 0.000 ± 0.000 | 0.000 | 0.000 | 1.000 | 2370 | 0.0015 | 0.0003 |
| delayed_independent_source | edrn_v04 | 0.021 ± 0.000 | 0.069 | 0.009 | 1.000 | 1426 | 0.0002 | 0.0002 |
| delayed_independent_source | edrn_v05 | 0.007 ± 0.000 | 0.034 | 0.000 | 1.000 | 2082 | 0.0003 | 0.0002 |
| trusted_one_shot | last_write | 0.021 ± 0.000 | 0.034 | 0.017 | 1.000 | 4756 | 0.0000 | 0.0002 |
| trusted_one_shot | brn_v11 | 0.021 ± 0.000 | 0.034 | 0.017 | 1.000 | 2370 | 0.0007 | 0.0003 |
| trusted_one_shot | edrn_v04 | 0.021 ± 0.000 | 0.034 | 0.017 | 1.000 | 1426 | 0.0001 | 0.0002 |
| trusted_one_shot | edrn_v05 | 0.021 ± 0.000 | 0.034 | 0.017 | 1.000 | 2082 | 0.0001 | 0.0002 |
| independent_source_noise | last_write | 0.021 ± 0.000 | 0.000 | 0.026 | 0.929 | 6404 | 0.0001 | 0.0003 |
| independent_source_noise | brn_v11 | 0.028 ± 0.000 | 0.000 | 0.035 | 0.929 | 2370 | 0.0009 | 0.0005 |
| independent_source_noise | edrn_v04 | 0.028 ± 0.000 | 0.000 | 0.035 | 1.000 | 1426 | 0.0001 | 0.0002 |
| independent_source_noise | edrn_v05 | 0.028 ± 0.000 | 0.000 | 0.035 | 1.000 | 2082 | 0.0002 | 0.0003 |

![Exact query accuracy by provenance protocol.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M03-EDRN-PROVENANCE-V01-PILOT_20261208_122015.svg)

### Paired revision effects

- **untrusted_one_shot:** V0.5−V0.4 revised-key accuracy +0.00 ± 0.00 pp; 0/5 positive seeds.
- **same_source_repeats:** V0.5−V0.4 revised-key accuracy +0.00 ± 0.00 pp; 0/5 positive seeds.
- **independent_source_pair:** V0.5−V0.4 revised-key accuracy +0.00 ± 0.00 pp; 0/5 positive seeds.
- **delayed_independent_source:** V0.5−V0.4 revised-key accuracy -3.45 ± 0.00 pp; 0/5 positive seeds.
- **trusted_one_shot:** V0.5−V0.4 revised-key accuracy +0.00 ± 0.00 pp; 0/5 positive seeds.
- **independent_source_noise:** V0.5−V0.4 revised-key accuracy +0.00 ± 0.00 pp; 0/5 positive seeds.

**Predeclared criterion met:** False. Same-source repetition, distinct-source corroboration, delayed corroboration, trusted one-shot changes, and coordinated independent-source noise are separate because the expected behavior differs. If independent sources collude or share the same error, provenance alone cannot establish truth; the independent-source-noise protocol is a deliberate limitation control.

## Interpretation and limits

This is controlled synthetic fact memory, not free-form generation or language-model superiority. Source and trust labels are assumed available externally; no experiment here demonstrates source attribution from language. Only one update transaction is performed per episode, so it tests the update rule rather than long-run adaptation. Memory sizes are implementation estimates and CPU timings are hardware-specific. Parser and memory costs are reported separately in the raw record.

## Reproduction

- Config: `experiment_configs/m03_edrn_provenance_v01.json`
- Runner: `scripts/run_m03_edrn_provenance_v01.py`
- Raw results: `results/raw/M03-EDRN-PROVENANCE-V01-PILOT_20261208_122015.json`
- Command: `.venv\Scripts\python.exe scripts\run_m03_edrn_provenance_v01.py`
