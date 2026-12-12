# M03-PER-FACT-EVIDENCE-DELAY-V02 — delayed corroboration across interleaved facts

- **Question:** Does per-fact evidence aging preserve a delayed valid revision better than matched fixed-window gates, while retaining stable facts under isolated noise?
- **Design:** five seeds, 64 facts, 16 values, four stages, 25% true revisions per stage, 10% one-off false reports among unchanged facts. Sources 1 and 2 own alternating facts and receive four rounds of correct evidence before revisions. A valid change receives matching reports from a fresh source and the established owner source in randomized order.
- **Delay:** corroborating revision reports are separated by 0, 128, 768, or 3,072 truthful observations on non-revised facts. All fixed-window EDRN baselines use a 512-event window except the explicit V1.0-2048 control.
- **Evaluation:** final-stage exact/revision/stable accuracy averages stages 2–4 within each seed. Prequential accuracy is scored immediately after each true revision report and one-off noise report. Results report mean ± sample SD across five seeds. Runtime includes observations and event-time queries; state is implementation estimate.
- **Environment:** Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6, CPU.

## Final-stage results

| Delay events | Model | Accuracy | Revision accuracy | Stable accuracy | State bytes | Seconds/stream |
|---:|---|---:|---:|---:|---:|---:|
| 0 | last_write | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 8152 | 0.0011 |
| 0 | edrn_v04 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 786 | 0.0013 |
| 0 | edrn_v05 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1122 | 0.0016 |
| 0 | edrn_v08 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2321 | 0.0051 |
| 0 | edrn_v10_512 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2321 | 0.0036 |
| 0 | edrn_v10_2048 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2321 | 0.0030 |
| 0 | edrn_v11_per_fact | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2993 | 0.0045 |
| 0 | brn_v06 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 4345 | 0.0097 |
| 128 | last_write | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 8152 | 0.0198 |
| 128 | edrn_v04 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 786 | 0.0239 |
| 128 | edrn_v05 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1122 | 0.0279 |
| 128 | edrn_v08 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2321 | 0.0779 |
| 128 | edrn_v10_512 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2321 | 0.0540 |
| 128 | edrn_v10_2048 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2321 | 0.0488 |
| 128 | edrn_v11_per_fact | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2993 | 0.0698 |
| 128 | brn_v06 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 4345 | 0.1723 |
| 768 | last_write | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 8152 | 0.1241 |
| 768 | edrn_v04 | 0.767 ± 0.002 | 0.067 ± 0.009 | 1.000 ± 0.000 | 786 | 0.1483 |
| 768 | edrn_v05 | 0.451 ± 0.014 | 0.042 ± 0.033 | 0.588 ± 0.025 | 1122 | 0.1774 |
| 768 | edrn_v08 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2321 | 0.4955 |
| 768 | edrn_v10_512 | 0.451 ± 0.014 | 0.042 ± 0.033 | 0.588 ± 0.025 | 2321 | 0.2990 |
| 768 | edrn_v10_2048 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2321 | 0.3122 |
| 768 | edrn_v11_per_fact | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2993 | 0.4446 |
| 768 | brn_v06 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 4345 | 1.1201 |
| 3072 | last_write | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 8152 | 0.5060 |
| 3072 | edrn_v04 | 0.771 ± 0.004 | 0.083 ± 0.015 | 1.000 ± 0.000 | 786 | 0.6042 |
| 3072 | edrn_v05 | 0.457 ± 0.023 | 0.079 ± 0.031 | 0.583 ± 0.034 | 1122 | 0.7313 |
| 3072 | edrn_v08 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2321 | 2.0448 |
| 3072 | edrn_v10_512 | 0.457 ± 0.023 | 0.079 ± 0.031 | 0.583 ± 0.034 | 2321 | 1.2461 |
| 3072 | edrn_v10_2048 | 0.457 ± 0.023 | 0.079 ± 0.031 | 0.583 ± 0.034 | 2321 | 1.1211 |
| 3072 | edrn_v11_per_fact | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2993 | 1.8626 |
| 3072 | brn_v06 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 4345 | 4.5483 |

![Delayed revision results](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M03-PER-FACT-EVIDENCE-DELAY-V02_V01.svg)

## Immediate prediction after incoming reports

| Delay events | Model | True revision reports | One-off false reports |
|---:|---|---:|---:|
| 0 | last_write | 1.000 ± 0.000 | 0.000 ± 0.000 |
| 0 | edrn_v04 | 0.500 ± 0.000 | 1.000 ± 0.000 |
| 0 | edrn_v05 | 0.500 ± 0.000 | 1.000 ± 0.000 |
| 0 | edrn_v08 | 0.731 ± 0.029 | 1.000 ± 0.000 |
| 0 | edrn_v10_512 | 0.500 ± 0.000 | 1.000 ± 0.000 |
| 0 | edrn_v10_2048 | 0.500 ± 0.000 | 1.000 ± 0.000 |
| 0 | edrn_v11_per_fact | 0.500 ± 0.000 | 1.000 ± 0.000 |
| 0 | brn_v06 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| 128 | last_write | 1.000 ± 0.000 | 0.000 ± 0.000 |
| 128 | edrn_v04 | 0.500 ± 0.000 | 1.000 ± 0.000 |
| 128 | edrn_v05 | 0.500 ± 0.000 | 1.000 ± 0.000 |
| 128 | edrn_v08 | 0.750 ± 0.054 | 1.000 ± 0.000 |
| 128 | edrn_v10_512 | 0.500 ± 0.000 | 1.000 ± 0.000 |
| 128 | edrn_v10_2048 | 0.500 ± 0.000 | 1.000 ± 0.000 |
| 128 | edrn_v11_per_fact | 0.500 ± 0.000 | 1.000 ± 0.000 |
| 128 | brn_v06 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| 768 | last_write | 1.000 ± 0.000 | 0.000 ± 0.000 |
| 768 | edrn_v04 | 0.004 ± 0.009 | 1.000 ± 0.000 |
| 768 | edrn_v05 | 0.025 ± 0.017 | 0.567 ± 0.099 |
| 768 | edrn_v08 | 0.767 ± 0.024 | 1.000 ± 0.000 |
| 768 | edrn_v10_512 | 0.025 ± 0.017 | 0.567 ± 0.099 |
| 768 | edrn_v10_2048 | 0.500 ± 0.000 | 1.000 ± 0.000 |
| 768 | edrn_v11_per_fact | 0.500 ± 0.000 | 1.000 ± 0.000 |
| 768 | brn_v06 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| 3072 | last_write | 1.000 ± 0.000 | 0.000 ± 0.000 |
| 3072 | edrn_v04 | 0.021 ± 0.015 | 1.000 ± 0.000 |
| 3072 | edrn_v05 | 0.054 ± 0.019 | 0.600 ± 0.025 |
| 3072 | edrn_v08 | 0.746 ± 0.052 | 1.000 ± 0.000 |
| 3072 | edrn_v10_512 | 0.054 ± 0.019 | 0.600 ± 0.025 |
| 3072 | edrn_v10_2048 | 0.054 ± 0.019 | 0.600 ± 0.025 |
| 3072 | edrn_v11_per_fact | 0.500 ± 0.000 | 1.000 ± 0.000 |
| 3072 | brn_v06 | 1.000 ± 0.000 | 0.000 ± 0.000 |

Raw per-event, per-seed records: `results/raw/M03-PER-FACT-EVIDENCE-DELAY-V02_V01.json`.

## Interpretation and limits

The per-fact-age hypothesis is supported against fixed global windows on long delays: at 3,072 unrelated events, V1.1 retained 1.000 ± 0.000 final revision accuracy, while fixed V1.0 windows 512 and 2,048 scored 0.079 ± 0.031; stable accuracy was 1.000 for V1.1. At delay 768, fixed V1.0-512 scored 0.042 ± 0.033 revision accuracy, while V1.0-2048 and V1.1 scored 1.000. V1.1 kept 1.000 immediate accuracy on one-off false reports at every delay. Its immediate revision-report accuracy was 0.500 because it waits for the second matching report; V0.8 committed earlier when its established source reported first and had 0.746 ± 0.052 immediate accuracy at delay 3,072.

This is a narrow mechanistic improvement over the tested fixed-window conservative gate, not a general dominance result: V0.8 tied V1.1 on final accuracy in this clean delayed-revision protocol, but V0.8 failed the separate source-turnover transient-accuracy test (0 after a newly false trusted source report), while V1.1 stayed at 1.000. V1.1 used 2,993 estimated bytes versus 2,321 for V0.8/V1.0 on 64 slots and 1.86 s per long stream versus 1.25 s for V1.0-512. It did not outperform last-write or Bayesian BRN on final accuracy here.

Fresh-seed transfer: V1.1 scored 0.994 ± 0.014 in four of five source-pattern schedules, including two-source collusion; at high change it was perfect on 4/5 seeds. In a separate five-seed reversal replication at each of two shift times, it scored 1.000 after the false report and after correction. V0.8 scored 0.000 immediately after the false report. These separate protocol families support a candidate that combines long-delay update retention with conservative transient handling, at added state and time. This is not yet a natural-language or language-model breakthrough.

This controlled protocol provides source IDs, uses a fixed synthetic trust pattern, and separates matching revision reports with truthful observations on other keys. The first report of a real revision changes benchmark truth immediately; a conservative memory that waits for corroboration is therefore scored wrong during the pending interval. A one-off false report does not change truth. Both immediate evidence and final corrected state are reported to expose this tradeoff. The test does not establish source extraction from natural text.

## Reproduction

Run `.venv\Scripts\python.exe scripts/run_m03_per_fact_evidence_delay_v02.py`; configuration `experiment_configs/m03_per_fact_evidence_delay_v02.json`.
