# M01 protocol: random key-value recall

Each episode creates normalized random Gaussian keys and random categorical values. The model receives all bindings in order, then is queried with each stored key. Retrieval is argmax over value logits. Each seed and binding count is a separately generated episode; no manual transitions are encoded. Metrics: exact recall accuracy, episode setup time, read time, matrix-state size. This is an isolated capability probe, not a fair comparison against trained neural networks. Clean queries come first; noisy-query generalization is a later variation.
