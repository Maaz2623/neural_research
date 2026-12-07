# Compressed Event-Posterior Memory V0.2

## Design

V0.2 approximates the exact event-posterior filter using K explicitly stored value probabilities and one aggregate residual mass per key. Values outside the retained set are assumed to share posterior mass uniformly. The latent transition and observation emission remain those of Exact Event-Posterior Memory V0.1.

For each value z, prediction uses:

q(z) = (1-r)p(z) + r/(V-1) * (1-p(z)).

The observed value receives likelihood 1-n; other values receive n/(V-1). Values in the retained top-K set are updated separately. The remaining values remain tied under the uniform-residual approximation. The updated top-K values and residual are renormalized together.

## Complexity

State is O(K) per key plus a seen flag. The current implementation still scans candidate values while updating, so compute is not yet O(K); it remains at least O(V) in this Python version.

## Measured result

On five fresh seeds of the high-noise/slow-revision associative benchmark:

- K=2: 76.88% ± 1.80 pp, 1,234 B, 5.58 ms/episode.
- K=4: 78.55% ± 2.04 pp, 1,874 B, 7.13 ms/episode.
- Exact V0.1: 78.60% ± 2.06 pp, 4,297 B, 5.52 ms/episode.
- Sparse BRN V10: 75.91% ± 1.79 pp, 1,250 B, 3.71 ms/episode.

Top-4 retains nearly exact accuracy with 56% less estimated state. It is slower in the current implementation. Top-2 uses approximately BRN state and has a small mean accuracy edge over BRN in this block (+0.19 pp), which is not decisive across five seeds. A separate check verified posterior mass conservation to <3e-8 on a short sequence.

Detailed protocol and raw result: experiments/milestone_03/M08-EXACT-POSTERIOR-CONFIRM-COMPRESS-V02_20261204.md.

## Limitations

Known synthetic rates, fixed keys and values, terminal recall only, Python CPU timings, and uniform residual assumption. No text or neural sequence baseline comparison.
