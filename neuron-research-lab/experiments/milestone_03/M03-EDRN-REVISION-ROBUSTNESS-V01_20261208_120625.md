# M03-EDRN-REVISION-ROBUSTNESS-V01 — robustness of relational update rules

- **Question:** Does packed EDRN remain competitive with BRN and last-write when revision confirmations vary and contradictory noise arrives in bursts?
- **Hypothesis:** Packed EDRN V0.4 will be robust to spaced confirmations but fail on one-observation revisions and may falsely commit repeated noise.
- **Decision rule:** Report each protocol separately over five paired seeds; robustness requires packed EDRN within 2 percentage points of BRN on single-confirmation and clustered-noise protocols, and no more than 2 points below BRN on spaced confirmations.
- **Seeds:** [64001, 64007, 64013, 64019, 64029]; learned text parser shared across memory conditions per seed. Mean parser field accuracy 100.00% ± 0.00%.
- **Systems:** last-write, adaptive BRN V0.11, packed EDRN V0.4. Five documents; metrics average documents 4–5.
- **Protocols:** single revision confirmation; two adjacent confirmations; two confirmations with two complete shuffled observation rounds between; two identical wrong values as a clustered noise burst.
- **Environment:** CPU Intel64 Family 6 Model 142 Stepping 12, GenuineIntel; Python 3.11.18 (main, Oct 26 2026, 14:08:50) [MSC v.1944 64 bit (AMD64)]; PyTorch 2.15.0+cpu; 4 threads.

## Results

| Protocol | System | Late accuracy | Revision accuracy | Stable accuracy | Noise-answer rate | State B | Update s/doc | Read s/doc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| single_confirmation | last_write | 0.903 ± 0.000 | 1.000 | 0.878 | 1.000 | 17936 | 0.0002 | 0.0002 |
| single_confirmation | brn_v11 | 0.903 ± 0.000 | 1.000 | 0.878 | 1.000 | 2370 | 0.0024 | 0.0006 |
| single_confirmation | edrn_v04_packed | 0.799 ± 0.000 | 0.000 | 1.000 | 0.000 | 1426 | 0.0004 | 0.0003 |
| adjacent_confirmation | last_write | 0.903 ± 0.000 | 1.000 | 0.878 | 1.000 | 17936 | 0.0003 | 0.0002 |
| adjacent_confirmation | brn_v11 | 0.903 ± 0.000 | 1.000 | 0.878 | 1.000 | 2370 | 0.0027 | 0.0005 |
| adjacent_confirmation | edrn_v04_packed | 1.000 ± 0.000 | 1.000 | 1.000 | 0.000 | 1426 | 0.0004 | 0.0003 |
| spaced_confirmation | last_write | 0.903 ± 0.000 | 1.000 | 0.878 | 1.000 | 17936 | 0.0004 | 0.0003 |
| spaced_confirmation | brn_v11 | 0.903 ± 0.000 | 1.000 | 0.878 | 1.000 | 2370 | 0.0040 | 0.0006 |
| spaced_confirmation | edrn_v04_packed | 1.000 ± 0.000 | 1.000 | 1.000 | 0.000 | 1426 | 0.0006 | 0.0003 |
| clustered_noise | last_write | 0.903 ± 0.000 | 1.000 | 0.878 | 1.000 | 17936 | 0.0003 | 0.0003 |
| clustered_noise | brn_v11 | 0.903 ± 0.000 | 1.000 | 0.878 | 1.000 | 2370 | 0.0029 | 0.0006 |
| clustered_noise | edrn_v04_packed | 0.831 ± 0.008 | 1.000 | 0.788 | 1.000 | 1426 | 0.0005 | 0.0003 |

![Late query accuracy under each update protocol.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M03-EDRN-REVISION-ROBUSTNESS-V01_20261208_120625.svg)

### Paired EDRN vs BRN V0.11

- **single_confirmation:** EDRN−BRN = -10.42 ± 0.00 pp; positive 0/5 seeds; per seed `[-10.42, -10.42, -10.42, -10.42, -10.42]`.
- **adjacent_confirmation:** EDRN−BRN = +9.72 ± 0.00 pp; positive 5/5 seeds; per seed `[9.72, 9.72, 9.72, 9.72, 9.72]`.
- **spaced_confirmation:** EDRN−BRN = +9.72 ± 0.00 pp; positive 5/5 seeds; per seed `[9.72, 9.72, 9.72, 9.72, 9.72]`.
- **clustered_noise:** EDRN−BRN = -7.22 ± 0.83 pp; positive 0/5 seeds; per seed `[-6.25, -7.29, -7.64, -6.6, -8.33]`.

**Overall robustness rule met:** False. EDRN had to remain within 2 pp of BRN on single-confirmation and clustered-noise cases, and no more than 2 pp below it on spaced confirmations. The rule is intentionally conjunctive so strength on adjacent confirmations cannot mask failure elsewhere.

EDRN holds a conflicting value provisionally and commits it after a second matching observation within its evidence window; an observation matching stable state clears pending evidence. Thus one-event revisions stress its threshold, while repeated noise bursts stress false commitment. “Noise-answer rate” is the fraction of currently corrupted keys whose retrieved answer equals the injected wrong value; for exact last-write, this is expected to be high when noise is the final observation. Protocols are reported separately; do not interpret an aggregate as a general win.

## Limitations and reproduction

Synthetic closed-vocabulary facts and controlled templates; not language generation. Parser inference is shared but excluded from per-memory timings. Estimated state and local CPU timings are implementation-specific. The 512-event evidence window allows distant confirmation and may also increase false-positive opportunities.

**Audit trail:** run `20261208_115645` had a shared event counter that advanced once per model and shortened EDRN's effective evidence window. Run `20261208_120154` inserted same-key old-value statements as spacing fillers, which intentionally canceled pending changes rather than modeling unrelated delays. Both raw runs are preserved but excluded. Final run `20261208_120625` uses independent model clocks and only unrelated-key fillers. One-epoch/256-example pilots are also excluded.

- Config: `experiment_configs/m03_edrn_robustness_v01.json`
- Runner: `scripts/run_m03_edrn_robustness_v01.py`
- Raw: `results/raw/M03-EDRN-REVISION-ROBUSTNESS-V01_20261208_120625.json`
- Re-run: `.venv\Scripts\python.exe scripts\run_m03_edrn_robustness_v01.py`
