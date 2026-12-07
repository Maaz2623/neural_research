# Bayesian relational neuron v0.5

## Representation

Each relation slot stores a categorical belief distribution over its possible true values. Initial facts set a one-hot belief. On observation `y`, the update uses a known event-generation model: redundant observations report the unchanged truth; revisions choose a different value and make it the new truth; noise reports a different value while leaving truth unchanged.

Given prior belief `b`, value count `V`, and event rates `p_r`, `p_c`, `p_n`, unnormalized posterior mass is:

- For the observed value `y`: `b[y] * p_r + (1 - b[y]) * p_c / (V - 1)`.
- For each `z != y`: `b[z] * p_n / (V - 1)`.

Normalize, then answer queries with the maximum-posterior value. This is exact filtering under the synthetic generator's stated assumptions. The implemented prototype receives the event probabilities as configuration and uses a float64 NumPy vector per active relation slot.

## Complexity and trade-offs

For `V` possible values and `S` slots, updates cost O(V) and belief storage O(SV). This is more expressive than a stable value plus one provisional candidate, but costs more time and state. A packed belief array is the next implementation target. The inference rates must be supplied; online estimation is not yet implemented. The unit is exact-ID symbolic memory, not a language model neuron.

## Results

Corrected size accounting: NumPy `sys.getsizeof` already includes the data buffer, so earlier reports that added `nbytes` a second time were high. The corrected fresh-seed 35% noise / 35% revision result is 10,960 B estimated state for V05; packed float32 V06 uses 1,949 B while preserving predictions.

On the fresh-seed 35% noise / 35% revision stream, Bayesian filtering scored 0.6652±0.0023 vs last-write 0.6651±0.0051, an effective tie. Processing was about 0.000984 s/episode vs last-write 0.000049 s/episode.

In V10/V11, with revision rate fixed at 0.35 and the configured noise prior supplied to the filter, Bayesian v0.5/v0.6 matched last-write at noise rates 0.05 and 0.15, was essentially tied at 0.35, and scored 0.5601±0.0071 vs last-write 0.5262±0.0040 at noise 0.50. Packed V06 used 1,949 B and about 0.001004 s/episode at 50% noise, vs last-write 4,480 B and 0.000052 s/episode. Thus it uses less memory than last-write and gains 3.40 pp accuracy at high noise, but is about 19x slower there. These are synthetic known-prior results; no GRU/RNN rerun was made across this sweep.
