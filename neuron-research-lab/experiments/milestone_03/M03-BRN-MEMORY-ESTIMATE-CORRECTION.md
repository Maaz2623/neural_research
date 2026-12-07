# Bayesian state-size estimate correction

The initial BRN V05 `state_bytes_estimate()` added both `sys.getsizeof(numpy_array)` and `array.nbytes`. On this environment, `sys.getsizeof()` already includes the NumPy data buffer, so this counted each probability buffer twice.

The implementation now counts each array once. Historical raw files are preserved unchanged. Corrected paired reruns are:

- `M03-BRN-BAYES-CONFIRM-V09_20261202_235358.json` and its dated report.
- `M03-BRN-BAYES-NOISE-SWEEP-V10_20261202_235412.json` and its dated report.
- V11 uses the corrected accounting directly.

The corrected V05 belief-map estimate is 10,960 B, not 14,416 B. Packed float32 V06 is 1,949 B. Accuracy was unchanged. This estimate remains Python object size, not process peak RSS.
