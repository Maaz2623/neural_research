# BRN late memory injection V01

## Definition

Let `m = tanh(Wv(c * E[v]))`. During prompt/query processing, the recurrent input is `[E(x_t); 0]`. At the answer boundary and for subsequent generated answer bytes, it is `[E(x_t); m]`. Training applies the same mask to answer-prediction positions. This changes when memory enters the recurrent state, not the parameterization.

## Hypothesis

Repeatedly supplying a retrieved value while the GRU reads the query may contaminate its query representation. Encode the prompt first and expose the value only when producing answer bytes.

## Learning and cost

Standard backpropagation through the same byte cross-entropy. No additional parameters or external state; one mask multiply per recurrent time step.

## Test and result

M13-BRN-LATE-MEMORY-INJECTION-V01 compared static vs late injection on Domain F / held-out `dispatch_v05`, 3 paired seeds. With actual retrieval, late injection scored 7.99% ± 3.76% vs 6.67% ± 4.12%, paired +1.31 ± 0.81 pp. With matched marked corruption, late injection scored 4.48% ± 3.65% vs 4.82% ± 2.96%, paired −0.35 ± 1.01 pp. The primary criterion failed; do not keep as a general improvement.

## Limitations

This assumes an explicit prompt/answer boundary, which is available in QA but differs from a continuous language stream. It has not been validated on natural text retrieval or long-context LM loss. See `experiments/milestone_08/M13-BRN-LATE-MEMORY-INJECTION-V01_20261210_121756.md`.
