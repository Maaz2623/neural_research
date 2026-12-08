# Event-Driven Relational Neuron V0.5 — Provenance-Aware Confirmation

## Purpose

V0.4 uses a two-observation rule: a changed fact becomes stable after the same candidate appears twice within a bounded event window. This resists isolated errors, but it treats repeated copies from one source as independent evidence. It also cannot accept a reliable one-observation revision.

V0.5 retains the stable/candidate representation and adds the identity of the first source supporting a candidate. A matching observation from a different source commits the candidate. An explicitly trusted observation may commit immediately. The source and trust fields are supplied metadata; the neuron does not infer them from text.

## State

For each relational key `i=(context, subject, relation)`, V0.5 stores:

- `m_i`: stable value, encoded as value + 1; zero means uninitialized.
- `z_i`: provisional candidate, encoded as value + 1; zero means no candidate.
- `s_i`: source ID that first asserted `z_i`.
- `t_i`: event index when `z_i` was first observed.
- `c_i`: support marker, currently 0 or 1.

The implementation packs these fields in fixed-size arrays. With `K` keys, state is `O(K)`. The current array payload is approximately `12K` bytes before container overhead: 2 bytes per stable value, 1 candidate byte, 4 source-ID bytes, 4 timestamp bytes, and 1 support byte. At K=144, `state_bytes_estimate()` measured 2,082 B; V0.4 measured 1,426 B on the same slots.

## Update rule

Let `x` be an observed value, `r` its source ID, `q` its trust flag, `t` the current event index, and `W` the evidence window.

1. **Uninitialized slot:** set `m_i ← x`.
2. **Stable reaffirmation (`x=m_i`):** clear `z_i`, `s_i`, and `c_i`.
3. **Trusted change (`q=true`):** set `m_i ← x`; clear provisional state.
4. **New candidate (`z_i≠x`):** set `z_i ← x`, `s_i ← r`, `t_i ← t`, `c_i ← 1`.
5. **Repeated candidate from same source (`z_i=x`, `r=s_i`):** do not increase support; keep the candidate provisional.
6. **Matching candidate from another source (`z_i=x`, `r≠s_i`, `t−t_i≤W`):** commit `m_i ← x`; clear provisional state.
7. **Expired candidate (`t−t_i>W`):** discard it before considering new evidence.

This is a two-source corroboration rule, not a truth detector. Two independent sources can still share the same false information. `trusted=true` is an explicit policy override and creates its own false-update risk if the metadata is wrong.

## Input, output, and learning

Each event supplies a discrete relation key and value, plus `source_id` and `trusted`. Query events return `m_i−1` if initialized, else no value. The memory update itself is online and local: one slot is read and a bounded number of array entries are written. No gradient update or learned parameter is used by this memory block. In text experiments, a separately trained parser predicts the relation tuple; source and trust metadata are passed alongside it.

## Complexity

- Update: `O(1)` expected time per event.
- Query: `O(1)` time.
- Persistent memory: `O(K)` fixed-slot state.
- Trainable parameters: none in the memory rule; parser parameters are counted separately in experiments.

The measured runtime is Python/CPU-specific. Fewer arithmetic operations do not guarantee a faster implementation on every platform.

## Expected advantages

- Repeated same-source copies do not masquerade as independent confirmation.
- Delayed confirmation can commit if it arrives within the evidence window and the key was not reaffirmed as stable in between.
- Trusted metadata can authorize a one-shot change.
- Fixed-slot arrays keep state bounded and compact.

## Expected weaknesses

- An untrusted one-shot revision remains provisional and will not be learned without another source.
- Source identity and trust must be available externally and correct.
- Two distinct but correlated or malicious sources can still commit a false value.
- Source ID reuse/collision can suppress valid evidence; careless source rotation can make repeated claims appear independent.
- The rule does not by itself learn source reliability, resolve conflicts between multiple pending candidates, or infer provenance from language.

## Experimental status

In M03-EDRN-PROVENANCE-V01, five seeds and six controlled text protocols gave 100% parser field accuracy. V0.5 achieved 100% revised-key accuracy on independent-source, delayed independent-source, and trusted one-shot revisions, while rejecting 100% of same-source repeated noise. It did not update untrusted one-shot or same-source repeated revisions (0% revision accuracy). It accepted independent-source coordinated noise (0% noise rejection), as the rule predicts. The preregistered capability gate passed. This supports the metadata-conditioned update rule in the synthetic task, not general continuous learning or language modeling. Full report and raw results: `experiments/milestone_03/M03-EDRN-PROVENANCE-V01_20261208_122433.md` and `results/raw/M03-EDRN-PROVENANCE-V01_20261208_122433.json`.

## Next experiment

Run longer multi-document streams with changing source reliability, source-ID reuse, trusted-source mistakes, and multiple revisions per key. Then integrate V0.5 with the existing byte decoder and compare it with BRN under matched text inputs. Keep parser accuracy, provenance assumptions, memory-state size, query quality, and generation quality separate.
