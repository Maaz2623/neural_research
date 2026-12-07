# M09-BRN-BYTE-LM-V01 — resource-stopped attempts

Date: 2026-12-07 (Asia/Kolkata)

Two full-run attempts were stopped before the first per-condition result was saved. Neither produced benchmark scores or a complete raw record, so neither is evidence.

1. Initial attempt repeated the parser forward pass separately for every memory condition. It was stopped after CPU time exceeded 276 seconds without a checkpoint.
2. After optimizing candidate answer scoring, the runner still repeated parser passes per condition and split. It was stopped after more than 160 CPU seconds without reaching a saved model.

The failure identified duplicated parser inference as a major avoidable cost. The runner now parses each episode once and reuses the exact same predicted events across direct, last-write, BRN-global, and BRN-confidence conditions. Candidate scoring also shares the prompt's recurrent state across all 48 answer strings. A separate `--pilot` path checks plumbing only and is excluded from benchmark conclusions.

The full five-seed run was restarted after these changes. Resume from the active M09 Stage 3 record in `CURRENT_STATUS.md`; inspect the timestamped raw file and report when it completes. Preserve this stop record.
