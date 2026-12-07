# Stable-Plus-Provisional Event Memory Under Revision and Noise

## A controlled associative-recall comparison

**Research report · 4 December 2026**  
**Status:** Proposed threshold rule rejected as a general improvement; one narrow favorable regime observed

### Question

Can an event-driven memory maintain a stable key–value binding, hold a conflicting value as provisional evidence, and commit it after repeated support—thereby accepting persistent revisions while rejecting one-off corruption?

### Memory representation tested

The packed event-confirmation memory holds, per key, a stable value, candidate value, support count, and last-evidence step. A new key is stored immediately. An observation equal to the stable value clears a pending candidate. A differing value becomes pending; repeated matching observations increment support. Threshold 2 commits at the second matching observation; threshold 3 waits for a third. Evidence expires after 512 global stream steps. We also included the previously implemented Adaptive Event Memory V09, which adds a global revision-vs-noise evidence balance.

For comparison, sparse BRN V11 maintains a top-two categorical posterior and online noise estimate; last-write stores the latest observation. This is a memory-rule experiment: all methods get identical structured key/value event streams, with no decoder or learned text parser.

### Protocol

Each episode initializes 64 random keys to one of 16 values, then applies 512 events sampled uniformly across keys. An event either creates a persistent true revision, emits a transient incorrect observation, or repeats the current value. Five profiles vary the true revision and corruption rates. Each profile uses five seeds and 40 episodes per seed. All 64 final key values are queried, including any key never observed. The predeclared primary rule required threshold-2 memory to beat last-write by ≥5 percentage points in high-noise balanced-revision conditions on at least 4/5 seed means, while staying within five points under low noise.

### Results

Final exact key-value accuracy, mean ± sample SD across the five seed means:

| Event profile | Revision rate | Noise rate | Last-write | Sparse BRN | Event confirm t=2 | Event confirm t=3 | Adaptive event V09 |
|---|---:|---:|---:|---:|---:|---:|---:|
| low noise balanced revision | 0.25 | 0.05 | 94.80% ± 0.53 | 94.80% ± 0.53 | 73.28% ± 1.01 | 53.91% ± 1.36 | 94.80% ± 0.53 |
| moderate noise balanced revision | 0.25 | 0.20 | 79.84% ± 0.97 | 79.86% ± 0.95 | 63.85% ± 0.55 | 42.68% ± 1.14 | 79.84% ± 0.97 |
| high noise balanced revision | 0.25 | 0.40 | 60.87% ± 1.43 | 63.65% ± 0.36 | 47.53% ± 0.82 | 26.26% ± 0.86 | 59.84% ± 1.70 |
| high noise slow revision | 0.10 | 0.40 | 59.76% ± 1.03 | 75.56% ± 0.76 | 70.34% ± 0.81 | 52.09% ± 0.66 | 69.33% ± 0.89 |
| low noise frequent revision | 0.40 | 0.05 | 94.83% ± 0.31 | 94.83% ± 0.31 | 57.34% ± 0.69 | 35.39% ± 0.62 | 94.83% ± 0.31 |

![Memory accuracy by revision and noise profile, with standard deviation across seeds.](../../results/plots/M08-EVENT-CONFIRM-MEMORY-V01_20261204.svg)

The primary criterion **failed**. Under high noise with balanced revisions (revision 0.25, noise 0.40), threshold 2 reached 47.53% ± 0.82%, versus last-write 60.87% ± 1.43%; the paired difference was -13.34 points, negative on all five seeds. Under low noise (0.25 revision, 0.05 noise), it scored 73.28% versus 94.80%, a -21.52-point gap. Threshold 3 was worse in every profile.

AEM V09 tied last-write in low and moderate noise and was 1.03 points below last-write at high balanced noise. Sparse BRN was best at high balanced noise (63.65%), but remained below last-write at low noise (equal at 94.80%). In the high-noise, slow-revision profile (revision 0.10, noise 0.40), threshold 2 did beat last-write: 70.34% vs 59.76%, paired +10.59 points across five seeds. However, BRN reached 75.56% there, so event confirmation was not the top method.

### Category diagnosis

At high balanced noise, threshold-2 event memory got 44.9% on revised keys with clean final evidence, 46.3% on noisy-final keys, and 76.5% on unchanged clean keys. Last-write was 100% on both clean-final groups and 0% on noisy-final keys. Sparse BRN reached 81.9% revised-clean, 33.2% noisy-final, and 94.2% unchanged-clean. Thus the candidate rule rejected some isolated noise but its support threshold also delayed or lost true revisions; BRN represented the uncertainty tradeoff better in this setting.

At high noise with slow revisions, event confirmation was 61.1% on revised-clean keys and 67.1% on noisy-final keys; last-write was 100% and 0%, while BRN was 74.5% and 64.5%. This profile is where threshold-2's balanced tradeoff beats last-write overall, but BRN remains more accurate.

### Costs

State and update times are per-episode estimates/CPU measurements. Last-write averaged about 8,150 B state and 0.30 ms per 512-event episode. Sparse BRN used 1,250 B and about 3.1–3.6 ms. Threshold-2 event memory used 786 B and about 0.49–0.55 ms; threshold-3 used the same state and similar time. AEM V09 used 747 B and about 0.47–0.54 ms. State sizes are implementation estimates, not peak process memory.

### Decision

Reject the simple “commit after N matching observations” rule as a general memory improvement. Its delay makes it too slow to accept real revisions when a key is revisited infrequently or changes more than once. Keep the version and its negative result. The broader idea—separating stable belief from a provisional candidate—still has a narrow use when revisions are rare and corruption is high, but it did not beat BRN in any tested profile.

Next, test a revision-aware sequential evidence rule: accumulate likelihood for both persistent revision and transient corruption, account for the per-key revisit interval, and adapt the commit threshold. Use the same five profiles and retain BRN/last-write controls. Move to learned text only after the memory mechanism demonstrates a repeatable capability beyond these baselines.

### Reproduction

- Config: `experiment_configs/m08_event_confirm_memory_v01.json`
- Runner: `scripts/run_m08_event_confirm_memory_v01.py`
- Raw per-episode and per-seed results: `results/raw/M08-EVENT-CONFIRM-MEMORY-V01_20261204_123756.json`
- Graph: `results/plots/M08-EVENT-CONFIRM-MEMORY-V01_20261204.svg`
- Previous transfer diagnosis: `experiments/milestone_02/M08-BRN-ASSOCIATIVE-CONFIDENCE-V01_20261204.md`
