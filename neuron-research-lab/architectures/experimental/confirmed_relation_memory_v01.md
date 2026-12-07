# Confirmed Relation Memory V01

## Purpose

Test whether a per-key recurrence gate can suppress one-off relationship noise without preventing a real relation from changing.

## Mathematical and computational definition

Let a relation event be `(k, v)`, where `k` is a key and `v` a categorical value. A shared Bayesian event-likelihood bank maintains a posterior over revision/noise rates, updated for every event. Each key has a retained top-2 value support `S_k`, one pending value `p_k`, recurrence count `c_k`, age `a_k`, and stored rate estimate `(r_k,n_k)` from the pending event.

- If `k` is unseen or `v ∈ S_k`, write immediately and clear pending state.
- If `v ∉ S_k` and no pending value exists, store it as pending; do not write the categorical event.
- If `v=p_k`, increment support. At threshold `q`, replay held observations and current event to categorical memory, then clear pending state.
- If a different unsupported value arrives, replace the pending value.
- Pending state expires after eight subsequent observations of that key.

The tested thresholds were `q=2` and `q=3`. Rate evidence updates for every event. Queries use the collapsed bank's top-2 readout. The update cost is O(H) for H shared rate hypotheses plus O(1) pending bookkeeping per event. Extra state is O(K) for keys, including values, counters, ages, and two float arrays.

## Expected benefit and failure mode

Expected: reject isolated noisy out-of-support observations. Risk: genuine changes can look exactly like noise at first; gating delays adaptation and can reject changes that do not recur before timeout. Repeated noise can also pass the gate.

## Result

V01 failed its predeclared composite criterion. At first shift+512, threshold 2 gained 3.70 and 3.49 pp over collapsed memory in the two noise-shift cells, but lost 14.90 and 9.32 pp in revision-shift cells. Across all six cells it averaged 60.44% vs 66.85%; paired seed-level difference −6.41±1.75 pp (0/10 positive). Threshold 3 averaged 45.10%. Threshold 2 met state and runtime ratio caps but failed the accuracy criterion. Retain it as a negative-result baseline.

See `experiments/milestone_08/M08-CONFIRMED-RELATION-MEMORY-V01_20261204_182203.md` and raw `results/raw/M08-CONFIRMED-RELATION-MEMORY-V01_20261204_182203.json`.
