> **Superseded diagnostic run:** V0.4, V0.5, and V0.8 used a 100,000-event window, unlike the fixed-window V1.0 controls, and only final-stage accuracy was reported. V02 matches fixed windows and reports immediate predictions. Use V02 for comparisons. V01 is preserved as historical evidence.

# M03-PER-FACT-EVIDENCE-DELAY-V01 — delayed corroboration across interleaved facts

- **Question:** Does per-fact evidence aging preserve valid revisions separated by many unrelated observations?
- **Design:** five seeds, 64 facts, 16 values, four stages, 25% true revisions per stage, 10% one-off false reports among unchanged facts. Sources 1 and 2 own alternating facts and receive four rounds of correct evidence before revisions. A valid change receives matching reports from a fresh source and the established owner source in randomized order.
- **Delay:** corroborating revision reports are separated by 0, 128, or 768 truthful observations on non-revised facts.
- **Evaluation:** exact MAP accuracy, revision accuracy, and stable-fact accuracy averaged over stages 2–4 within each seed, then mean ± sample SD over five seeds. Runtime includes all observations and queries; state is implementation estimate.
- **Environment:** Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6, CPU.

## Results

| Delay events | Model | Accuracy | Revision accuracy | Stable accuracy | State bytes | Seconds/stream |
|---:|---|---:|---:|---:|---:|---:|
| 0 | last_write | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 8152 | 0.0011 |
| 0 | edrn_v04 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 786 | 0.0015 |
| 0 | edrn_v05 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1122 | 0.0017 |
| 0 | edrn_v08 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2321 | 0.0052 |
| 0 | edrn_v10_512 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2321 | 0.0048 |
| 0 | edrn_v10_2048 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2321 | 0.0035 |
| 0 | edrn_v11_per_fact | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2993 | 0.0069 |
| 0 | brn_v06 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 4345 | 0.0112 |
| 128 | last_write | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 8152 | 0.0098 |
| 128 | edrn_v04 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 786 | 0.0126 |
| 128 | edrn_v05 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1122 | 0.0155 |
| 128 | edrn_v08 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2321 | 0.0557 |
| 128 | edrn_v10_512 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2321 | 0.0408 |
| 128 | edrn_v10_2048 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2321 | 0.0371 |
| 128 | edrn_v11_per_fact | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2993 | 0.0517 |
| 128 | brn_v06 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 4345 | 0.1112 |
| 768 | last_write | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 8152 | 0.0679 |
| 768 | edrn_v04 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 786 | 0.0847 |
| 768 | edrn_v05 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1122 | 0.1041 |
| 768 | edrn_v08 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2321 | 0.3797 |
| 768 | edrn_v10_512 | 0.451 ± 0.014 | 0.042 ± 0.033 | 0.588 ± 0.025 | 2321 | 0.2361 |
| 768 | edrn_v10_2048 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2321 | 0.2567 |
| 768 | edrn_v11_per_fact | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2993 | 0.3535 |
| 768 | brn_v06 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 4345 | 0.7981 |
| 3072 | last_write | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 8152 | 0.2656 |
| 3072 | edrn_v04 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 786 | 0.3250 |
| 3072 | edrn_v05 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1122 | 0.4083 |
| 3072 | edrn_v08 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2321 | 1.5019 |
| 3072 | edrn_v10_512 | 0.457 ± 0.023 | 0.079 ± 0.031 | 0.583 ± 0.034 | 2321 | 0.9274 |
| 3072 | edrn_v10_2048 | 0.457 ± 0.023 | 0.079 ± 0.031 | 0.583 ± 0.034 | 2321 | 0.8589 |
| 3072 | edrn_v11_per_fact | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 2993 | 1.3979 |
| 3072 | brn_v06 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 4345 | 3.1230 |

Raw per-seed records: `results/raw/M03-PER-FACT-EVIDENCE-DELAY-V01_V01.json`.

## Interpretation and limitations

The benchmark provides source IDs and a clean, explicit update protocol. It tests the evidence-age mechanism rather than text parsing. Noise events are one-off and are followed by ordinary correct observations. Delayed revision pairs deliberately have no same-key old-value report between their two reports. Results therefore do not demonstrate natural-language source extraction or resistance to conflicting reports that revisit the key during the delay.

## Reproduction

Run `.venv\Scripts\python.exe scripts/run_m03_per_fact_evidence_delay_v01.py`; configuration `experiment_configs/m03_per_fact_evidence_delay_v01.json`.
