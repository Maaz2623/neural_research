# M03-EDRN-REVISION-ROBUSTNESS-V01-PILOT — robustness of relational update rules

- **Question:** Does packed EDRN remain competitive with BRN and last-write when revision confirmations vary and contradictory noise arrives in bursts?
- **Hypothesis:** Packed EDRN V0.4 will be robust to spaced confirmations but fail on one-observation revisions and may falsely commit repeated noise.
- **Decision rule:** Report each protocol separately over five paired seeds; robustness requires packed EDRN within 2 percentage points of BRN on single-confirmation and clustered-noise protocols, and no more than 2 points below BRN on spaced confirmations.
- **Seeds:** [64001]; learned text parser shared across memory conditions per seed. Mean parser field accuracy 24.15% ± 0.00%.
- **Systems:** last-write, adaptive BRN V0.11, packed EDRN V0.4. Five documents; metrics average documents 4–5.
- **Protocols:** single revision confirmation; two adjacent confirmations; two confirmations with two complete shuffled observation rounds between; two identical wrong values as a clustered noise burst.
- **Environment:** CPU Intel64 Family 6 Model 142 Stepping 12, GenuineIntel; Python 3.11.18 (main, Oct 26 2026, 14:08:50) [MSC v.1944 64 bit (AMD64)]; PyTorch 2.15.0+cpu; 4 threads.

## Results

| Protocol | System | Late accuracy | Revision accuracy | Stable accuracy | False noise commit | State B | Update s/doc | Read s/doc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| single_confirmation | last_write | 0.010 ± 0.000 | 0.000 | 0.013 | 0.036 | 4296 | 0.0002 | 0.0002 |
| single_confirmation | brn_v11 | 0.024 ± 0.000 | 0.000 | 0.030 | 0.036 | 2370 | 0.0021 | 0.0005 |
| single_confirmation | edrn_v04_packed | 0.028 ± 0.000 | 0.000 | 0.035 | 0.036 | 1426 | 0.0003 | 0.0002 |
| adjacent_confirmation | last_write | 0.021 ± 0.000 | 0.000 | 0.026 | 0.000 | 4296 | 0.0002 | 0.0002 |
| adjacent_confirmation | brn_v11 | 0.035 ± 0.000 | 0.000 | 0.043 | 0.000 | 2370 | 0.0020 | 0.0004 |
| adjacent_confirmation | edrn_v04_packed | 0.031 ± 0.000 | 0.000 | 0.039 | 0.000 | 1426 | 0.0003 | 0.0002 |
| spaced_confirmation | last_write | 0.028 ± 0.000 | 0.052 | 0.022 | 0.036 | 4342 | 0.0004 | 0.0002 |
| spaced_confirmation | brn_v11 | 0.042 ± 0.000 | 0.052 | 0.039 | 0.036 | 2370 | 0.0042 | 0.0005 |
| spaced_confirmation | edrn_v04_packed | 0.031 ± 0.000 | 0.034 | 0.030 | 0.000 | 1426 | 0.0006 | 0.0003 |
| clustered_noise | last_write | 0.021 ± 0.000 | 0.034 | 0.017 | 0.000 | 4066 | 0.0003 | 0.0002 |
| clustered_noise | brn_v11 | 0.014 ± 0.000 | 0.017 | 0.013 | 0.036 | 2370 | 0.0029 | 0.0005 |
| clustered_noise | edrn_v04_packed | 0.007 ± 0.000 | 0.000 | 0.009 | 0.036 | 1426 | 0.0004 | 0.0003 |

![Late query accuracy under each update protocol.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M03-EDRN-REVISION-ROBUSTNESS-V01-PILOT_20261208_120616.svg)

### Paired EDRN vs BRN V0.11

- **single_confirmation:** EDRN−BRN = +0.35 ± 0.00 pp; positive 1/5 seeds; per seed `[0.35]`.
- **adjacent_confirmation:** EDRN−BRN = -0.35 ± 0.00 pp; positive 0/5 seeds; per seed `[-0.35]`.
- **spaced_confirmation:** EDRN−BRN = -1.04 ± 0.00 pp; positive 0/5 seeds; per seed `[-1.04]`.
- **clustered_noise:** EDRN−BRN = -0.69 ± 0.00 pp; positive 0/5 seeds; per seed `[-0.69]`.

EDRN holds a conflicting value provisionally and commits it after a second matching observation within its evidence window; an observation matching stable state clears pending evidence. Thus one-event revisions stress its threshold, while repeated noise bursts stress false commitment. Protocols are reported separately; do not interpret an aggregate as a general win.

## Limitations and reproduction

Synthetic closed-vocabulary facts and controlled templates; not language generation. Parser inference is shared but excluded from per-memory timings. Estimated state and local CPU timings are implementation-specific. The 512-event evidence window allows distant confirmation and may also increase false-positive opportunities.

- Config: `experiment_configs/m03_edrn_robustness_v01.json`
- Runner: `scripts/run_m03_edrn_robustness_v01.py`
- Raw: `results/raw/M03-EDRN-REVISION-ROBUSTNESS-V01-PILOT_20261208_120616.json`
- Re-run: `.venv\Scripts\python.exe scripts\run_m03_edrn_robustness_v01.py`
