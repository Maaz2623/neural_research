# M03-REVISION-CONFIRMATION-SWEEP-V01 — confirmation and evidence-window sensitivity

- **Question:** Does EDRN's retention/adaptation gain survive valid revision evidence counts and temporal spacing that vary around its support rule?
- **Hypothesis:** EDRN will outperform last-write/BRN on stable retention when revisions have two or more confirmations, but will lag last-write when a true revision appears once or when evidence expires before its second confirmation.
- **Seeds:** [8301, 8307, 8311, 8317, 8323], paired across conditions. Each condition uses identical underlying truth trajectories, revised slots, and selected one-off stable-key conflict slots per seed.
- **Conditions:** 1, 2, or 4 observations of a revised mapping with EDRN threshold 2/window 512; plus 2 observations with window 8 to test interleaving/expiry. Each stage changes 25% of 32 relations; 10% stable-key conflicts and 5% observation label noise. Six stages, 12 values.
- **Models:** EDRN V0.4, last-write, BRN V0.6, online MLP, and 128-entry reservoir-replay MLP. Symbolic keys are supplied directly. Replay sees an extra example/update.
- **Environment:** Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6, CPU, 2 Torch threads.

## Late-stage results (stages 4–6 averaged within seed, mean ± sample SD across five seeds)

| Condition | Model | Overall accuracy | Stable retention | Revision accuracy | State bytes estimate |
|---|---|---:|---:|---:|---:|
| one_confirmation | edrn_v04_packed | 0.350 ± 0.080 | 0.436 ± 0.090 | 0.092 ± 0.075 | 530 |
| one_confirmation | last_write | 0.817 ± 0.028 | 0.761 ± 0.036 | 0.983 ± 0.037 | 4112 |
| one_confirmation | brn_v06 | 0.817 ± 0.028 | 0.761 ± 0.036 | 0.983 ± 0.037 | 1753 |
| one_confirmation | mlp_online | 0.510 ± 0.064 | 0.606 ± 0.079 | 0.225 ± 0.048 | 11568 |
| one_confirmation | mlp_replay | 0.406 ± 0.062 | 0.500 ± 0.071 | 0.125 ± 0.042 | 19816 |
| two_confirmations | edrn_v04_packed | 0.915 ± 0.063 | 0.911 ± 0.070 | 0.925 ± 0.054 | 530 |
| two_confirmations | last_write | 0.777 ± 0.028 | 0.719 ± 0.028 | 0.950 ± 0.035 | 4112 |
| two_confirmations | brn_v06 | 0.777 ± 0.028 | 0.719 ± 0.028 | 0.950 ± 0.035 | 1753 |
| two_confirmations | mlp_online | 0.673 ± 0.089 | 0.706 ± 0.105 | 0.575 ± 0.085 | 11568 |
| two_confirmations | mlp_replay | 0.640 ± 0.075 | 0.697 ± 0.070 | 0.467 ± 0.104 | 19816 |
| four_confirmations | edrn_v04_packed | 0.988 ± 0.017 | 0.983 ± 0.023 | 1.000 ± 0.000 | 530 |
| four_confirmations | last_write | 0.810 ± 0.039 | 0.756 ± 0.049 | 0.975 ± 0.023 | 4112 |
| four_confirmations | brn_v06 | 0.810 ± 0.039 | 0.756 ± 0.049 | 0.975 ± 0.023 | 1753 |
| four_confirmations | mlp_online | 0.679 ± 0.070 | 0.575 ± 0.095 | 0.992 ± 0.019 | 11568 |
| four_confirmations | mlp_replay | 0.715 ± 0.091 | 0.650 ± 0.099 | 0.908 ± 0.075 | 19816 |
| two_confirmations_window8 | edrn_v04_packed | 0.717 ± 0.125 | 0.742 ± 0.121 | 0.642 ± 0.152 | 530 |
| two_confirmations_window8 | last_write | 0.777 ± 0.028 | 0.719 ± 0.028 | 0.950 ± 0.035 | 4112 |
| two_confirmations_window8 | brn_v06 | 0.777 ± 0.028 | 0.719 ± 0.028 | 0.950 ± 0.035 | 1753 |
| two_confirmations_window8 | mlp_online | 0.673 ± 0.089 | 0.706 ± 0.105 | 0.575 ± 0.085 | 11568 |
| two_confirmations_window8 | mlp_replay | 0.640 ± 0.075 | 0.697 ± 0.070 | 0.467 ± 0.104 | 19816 |

![Late-stage accuracy by confirmation schedule](../../results/plots/M03-REVISION-CONFIRMATION-SWEEP-V01_V01.svg)

Per-seed contrasts, all per-stage rows, update times, and example counts are in `results/raw/M03-REVISION-CONFIRMATION-SWEEP-V01_V01.json`.

## Interpretation limits

EDRN's support count is directly stressed by this design, but it still uses symbolic input and a small key-value table. Four confirmations provide more training observations than one, so comparisons across confirmation conditions measure both evidence threshold and exposure amount; within each condition, model comparisons use identical streams. Replay processes more examples per optimizer step. No language or learned-parser claim follows.

## Reproduction

Run `python scripts/run_m03_revision_confirmation_sweep_v01.py` with the lab's CPU environment. The runner records configs, seeds, raw per-stage metrics, and across-seed summaries.
