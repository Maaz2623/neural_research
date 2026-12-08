# M03-EDRN-REVISION-ROBUSTNESS-V01 — robustness of relational update rules

- **Question:** Does packed EDRN remain competitive with BRN and last-write when revision confirmations vary and contradictory noise arrives in bursts?
- **Hypothesis:** Packed EDRN V0.4 will be robust to spaced confirmations but fail on one-observation revisions and may falsely commit repeated noise.
- **Decision rule:** Report each protocol separately over five paired seeds; robustness requires packed EDRN within 2 percentage points of BRN on single-confirmation and clustered-noise protocols, and no more than 2 points below BRN on spaced confirmations.
- **Seeds:** [64001, 64007, 64013, 64019, 64029]; learned text parser shared across memory conditions per seed. Mean parser field accuracy 100.00% ± 0.00%.
- **Systems:** last-write, adaptive BRN V0.11, packed EDRN V0.4. Five documents; metrics average documents 4–5.
- **Protocols:** single revision confirmation; two adjacent confirmations; two confirmations with two complete shuffled observation rounds between; two identical wrong values as a clustered noise burst.
- **Environment:** CPU Intel64 Family 6 Model 142 Stepping 12, GenuineIntel; Python 3.11.18 (main, Oct 26 2026, 14:08:50) [MSC v.1944 64 bit (AMD64)]; PyTorch 2.15.0+cpu; 4 threads.

## Results

| Protocol | System | Late accuracy | Revision accuracy | Stable accuracy | False noise commit | State B | Update s/doc | Read s/doc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| single_confirmation | last_write | 0.903 ± 0.000 | 1.000 | 0.878 | 1.000 | 17936 | 0.0003 | 0.0003 |
| single_confirmation | brn_v11 | 0.903 ± 0.000 | 1.000 | 0.878 | 1.000 | 2370 | 0.0031 | 0.0007 |
| single_confirmation | edrn_v04_packed | 0.445 ± 0.017 | 0.010 | 0.555 | 0.057 | 1426 | 0.0004 | 0.0003 |
| adjacent_confirmation | last_write | 0.903 ± 0.000 | 1.000 | 0.878 | 1.000 | 17936 | 0.0004 | 0.0003 |
| adjacent_confirmation | brn_v11 | 0.903 ± 0.000 | 1.000 | 0.878 | 1.000 | 2370 | 0.0036 | 0.0007 |
| adjacent_confirmation | edrn_v04_packed | 1.000 ± 0.000 | 1.000 | 1.000 | 0.000 | 1426 | 0.0005 | 0.0004 |
| spaced_confirmation | last_write | 1.000 ± 0.000 | 1.000 | 1.000 | 0.000 | 17936 | 0.0006 | 0.0003 |
| spaced_confirmation | brn_v11 | 1.000 ± 0.000 | 1.000 | 1.000 | 0.000 | 2370 | 0.0056 | 0.0006 |
| spaced_confirmation | edrn_v04_packed | 0.783 ± 0.004 | 0.024 | 0.974 | 0.000 | 1426 | 0.0008 | 0.0003 |
| clustered_noise | last_write | 0.903 ± 0.000 | 1.000 | 0.878 | 1.000 | 17936 | 0.0004 | 0.0003 |
| clustered_noise | brn_v11 | 0.903 ± 0.000 | 1.000 | 0.878 | 1.000 | 2370 | 0.0034 | 0.0006 |
| clustered_noise | edrn_v04_packed | 0.776 ± 0.011 | 1.000 | 0.720 | 1.000 | 1426 | 0.0005 | 0.0003 |

![Late query accuracy under each update protocol.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M03-EDRN-REVISION-ROBUSTNESS-V01_20261208_115645.svg)

### Paired EDRN vs BRN V0.11

- **single_confirmation:** EDRN−BRN = -51.39 ± 2.20 pp; positive 0/5 seeds; per seed `[-52.08, -50.69, -54.86, -49.31, -50.0]`.
- **adjacent_confirmation:** EDRN−BRN = +9.72 ± 0.00 pp; positive 5/5 seeds; per seed `[9.72, 9.72, 9.72, 9.72, 9.72]`.
- **spaced_confirmation:** EDRN−BRN = -22.36 ± 1.58 pp; positive 0/5 seeds; per seed `[-23.61, -22.22, -20.83, -24.31, -20.83]`.
- **clustered_noise:** EDRN−BRN = -14.31 ± 1.16 pp; positive 0/5 seeds; per seed `[-14.58, -14.58, -13.19, -13.19, -15.97]`.

EDRN holds a conflicting value provisionally and commits it after a second matching observation within its evidence window; an observation matching stable state clears pending evidence. Thus one-event revisions stress its threshold, while repeated noise bursts stress false commitment. Protocols are reported separately; do not interpret an aggregate as a general win.

## Limitations and reproduction

Synthetic closed-vocabulary facts and controlled templates; not language generation. Parser inference is shared but excluded from per-memory timings. Estimated state and local CPU timings are implementation-specific. The 512-event evidence window allows distant confirmation and may also increase false-positive opportunities.

- Config: `experiment_configs/m03_edrn_robustness_v01.json`
- Runner: `scripts/run_m03_edrn_robustness_v01.py`
- Raw: `results/raw/M03-EDRN-REVISION-ROBUSTNESS-V01_20261208_115645.json`
- Re-run: `.venv\Scripts\python.exe scripts\run_m03_edrn_robustness_v01.py`
