> **Superseded for this synthetic benchmark:** this version models revision followed by independent observation noise. The dataset generator instead selects mutually exclusive revision/noise/stable events. See corrected V04: `experiments/milestone_08/M08-EXCLUSIVE-PER-KEY-POSTERIOR-V04_20261205_113159.md`. Historical implementation, raw result, and measurements remain preserved for audit.

# Per-Key Relation HMM Compression V02

V02 keeps the HMM posterior equations from V01 and changes only storage.

## Encodings

- `hmm_fp32_known`: dense float32 posterior, 16 probabilities per key.
- `hmm_fp16_known`: dense float16 posterior, 16 probabilities per key.
- `hmm_top8_known`: eight uint8 value IDs, eight stored probabilities, one residual mass per key; omitted probability is uniform over omitted values.
- `hmm_top4_known`: same representation with four explicit values.

For sparse state reconstruction, explicit values retain their stored mass and each omitted value receives `residual/(V-m)`. The exact V01 transition/observation update is applied to this reconstructed distribution, then top-m values and the residual mass are stored. This is lossy after pruning and O(V log m) selection per event in the current NumPy implementation; despite less state, it runs slower on CPU than dense updates.

## Benchmark result

Under known phase rates and the V01 six-condition, ten-seed paired evaluation, float32 averaged72.24% at first-shift+512; float16 and top-8 matched at72.24%; top-4 was72.22%. Paired top-4 difference to float32 was−0.017±0.055 pp, positive1/10 seeds. Float16 used2,217 B vs4,265 B (−48%); top-8 used2,985 B (−30%); top-4 used1,705 B (−60%). Top-4 and top-8 took about110ms/episode vs39.51ms dense float32 because the implementation reconstructs and prunes on each event. None is smaller than compressed top-2's1,234 B. Known rates are oracle information.

See `experiments/milestone_08/M08-PER-KEY-RELATION-HMM-COMPRESSION-V02_20261204_235115.md` and raw JSON of matching experiment ID for details.
