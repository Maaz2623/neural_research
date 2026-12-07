# M08 Batched Exclusive Posterior V05 — larger-scale CPU update benchmark

- **Experiment ID:** M08-BATCHED-EXCLUSIVE-POSTERIOR-V05
- **Completed:** 2026-12-05T06:07:40Z
- **Question:** Can independent per-key exact posterior updates be batched within fixed-rate blocks for better CPU throughput?
- **Important scope:** every method receives the true rate in each phase. Batching reorders events across keys only while these rates remain fixed. This is a compute diagnostic, not online rate learning.

## Implementation and validation

Compared serial float32, batched float32, batched float16, direct sparse top-4, and phase-oracle top-2 on identical generated streams. Scale A: 64 keys, 16 values, 3,072 events/phase. Scale B: 256 keys, 64 values, 8,192 events/phase. Three profiles (noise shift, revision shift, combined shift), ten seeds/profile, one stream/seed/scale/profile. Measurements include the first shift+512 and final all-key accuracy, state estimate, elapsed episode time and throughput. Method order rotates by seed.

The batched kernel stable-sorts events by key, preserves the chronological order within each key, and vectorizes each key's next event across active keys. Because the posterior state for each key is conditionally independent and r/n are fixed inside a phase, cross-key updates commute. It must not be used unchanged with event-by-event shared online rate updates.

Corrected exclusive-event posterior formula error was 2.5e-08; sparse top-m check 3e-07; serial-vs-batched validation across 3900 mixed-key events had max posterior difference 0, 0 query mismatches. All passed.

## Results

| Scale | Method | Shift +512 accuracy | Final accuracy | Events/s | State bytes | ms/episode |
|---|---|---:|---:|---:|---:|---:|
| small_K64_V16 | dense_serial_f32 | 81.04% | 92.19% | 130961 | 4265 | 70.48 |
| small_K64_V16 | dense_batch_f32 | 81.04% | 92.19% | 625450 | 4265 | 14.77 |
| small_K64_V16 | dense_batch_f16 | 81.04% | 92.19% | 554610 | 2217 | 16.66 |
| small_K64_V16 | sparse_top4_direct | 81.04% | 92.19% | 25603 | 1817 | 360.75 |
| small_K64_V16 | top2_phase_oracle | 80.05% | 92.14% | 198239 | 1234 | 46.74 |
| large_K256_V64 | dense_serial_f32 | 83.76% | 91.78% | 143924 | 65897 | 182.51 |
| large_K256_V64 | dense_batch_f32 | 83.76% | 91.78% | 1094427 | 65897 | 23.21 |
| large_K256_V64 | dense_batch_f16 | 83.76% | 91.78% | 718089 | 33129 | 35.48 |
| large_K256_V64 | sparse_top4_direct | 83.78% | 91.78% | 28928 | 5849 | 889.50 |
| large_K256_V64 | top2_phase_oracle | 83.27% | 91.64% | 215978 | 4114 | 128.70 |


![Accuracy and throughput at two scales](D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M08-BATCHED-EXCLUSIVE-POSTERIOR-V05_20261205_113740.svg)

Float32 batching was **4.77× faster** than serial at `small_K64_V16` and **7.86× faster** at `large_K256_V64`, with exactly matching accuracy and posterior results. At the larger scale, throughput rose from 143924 to 1094427 events/s. Float16 cut dense posterior state about50% while matching the measured accuracy, but was slower than batched float32 on this CPU. Sparse top-4 used far less state, but was the slowest method; top-2 remained the smallest state and much faster than the sparse direct implementation.

## Decision

**A practical compute improvement was measured:** batch independent per-key updates during fixed-rate blocks. It preserves the exact serial float32 result and improves throughput at both scales. This improves implementation speed for the full posterior; it does not reduce its O(KV) state, learn the change rates, or show language-model gains. Sparse top-4's state savings still fail the speed test. Keep batched float32 as the current execution path for known/frozen-rate per-key full posterior; keep float16 as a compact option where state matters more than throughput.

Next integrate online rate inference carefully. Candidate: maintain an online posterior over rate hypotheses, but update/batch relation states only at bounded refresh points using the current rate estimate. Compare at equal update budgets against the exact rate bank, 512/128 refit, phase oracle and top-2. This introduces approximation from stale rate estimates; report recovery lag and accuracy. Longer term, connect the validated memory/update block to the learned text parser and actual byte-level language model. Language generation remains the project objective.

## Artifacts

- Raw: `results/raw/M08-BATCHED-EXCLUSIVE-POSTERIOR-V05_20261205_113740.json`
- Report: `experiments/milestone_08/M08-BATCHED-EXCLUSIVE-POSTERIOR-V05_20261205_113740.md`
- Plot: `results/plots/M08-BATCHED-EXCLUSIVE-POSTERIOR-V05_20261205_113740.svg`
- Leaderboard: `results/leaderboard/batched_exclusive_posterior.csv`
- Runner/config: `scripts/run_m08_batched_exclusive_posterior_v05.py`, `experiment_configs/m08_batched_exclusive_posterior_v05.json`
- Architecture: `architectures/experimental/per_key_exclusive_relation_posterior_v02.py`

CPU-only, synthetic relation memory. State bytes are architecture estimates and omit process overhead. Known phase rates are privileged; the experiment does not assess rate learning.
