# Correction to V2 comparison label

The run `M00-DELAYED-COPY-PARAMMATCHED-V2_20261202_181933.json` was not parameter matched across all models despite its experiment ID. Inspection of the recorded counts shows RNN=13,736, GRU=13,808, LSTM=13,848, but Transformer=52,232 parameters. The initial report should therefore be treated as a matched-optimizer-budget comparison with a 3.8× larger Transformer, not a matched-parameter comparison. Its raw result is preserved unchanged. Corrected matched-parameter configuration is `m00_delayed_copy_matched_v3.json`.
