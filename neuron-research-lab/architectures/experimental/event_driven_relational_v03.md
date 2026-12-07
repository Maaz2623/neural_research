# Event-driven relational neuron v0.3

## Motivation

EDRN v0.2 commits a changed relationship only after the same contradictory value appears on the immediately following event. M03 V04 found that this rejects single-event true changes almost as reliably as it rejects noise. The v0.3 hypothesis is that a provisional candidate with accumulated evidence can tolerate unrelated events while allowing the established relation to remain available for recall.

## Representation

For each exact slot `s=(context, subject, relation)`, retain:

- Stable memory `M[s] = value`.
- Optional provisional candidate `P[s] = (value, support_count, last_evidence_step)`.

Novel slots are stored immediately. If an observation matches the stable value, discard the candidate. If it matches the provisional value, increment support. If it contradicts the stable value and differs from the candidate, replace the candidate with support one. Expire a candidate when its most recent supporting observation is outside the configured evidence window. Commit the candidate to stable memory at a configured support threshold. Queries return stable memory.

Implementation: `architectures/experimental/event_driven_relational_v02.py`, class `EventDrivenRelationalNeuronV03`. Current validated setting: threshold 2, evidence window 24 input events. Complexity is expected O(1) dictionary work per event and O(number of active slots + pending candidates) memory. The implementation uses exact integer IDs and does not generalize to unseen entities.

## Expected trade-off

The evidence state can reject a one-off noise event when later observations support the old value, while accepting a persistent revision after corroboration. It adds per-slot transient state and revision latency. A real change that does not recur may never be committed. A repeated noise value can be falsely committed. The evidence policy is hand-designed and depends on stream statistics.

## Results

- V05, threshold 2/window 12, three seeds: accuracy 0.4321±0.0068 vs v0.2 0.3759±0.0063 and last-write 0.6710±0.0046. State estimate 9,907 B vs 5,648 B and 4,480 B, respectively.
- V06 tuning selected window 24 at threshold 2 (validation accuracy 0.4728±0.0021). This is tuning data, not held-out evidence.
- V07 fresh-seed confirmation (five seeds): v0.3 0.4729±0.0065; v0.2 0.3778±0.0040; last-write 0.6651±0.0051. RNN, GRU and LSTM scored 0.0815, 0.0825 and 0.0832 (near 1/12 chance) under the shared training budget, so those learned baselines did not learn this task and should not be presented as meaningful defeated competitors. v0.3's estimated state was 9,701 B and processing time 0.000134 s/episode vs last-write's 4,480 B and 0.000075 s/episode.

The candidate improved over v0.2 reproducibly but did not beat last-write on this task or efficiency. See the V05 and V07 reports/raw records and the V07 SVG comparison. Do not claim a general improvement.
