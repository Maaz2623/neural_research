# Research objectives

## Ultimate objective

Develop a trainable language model that can generate coherent language, and rigorously test whether relational memory or a new computational primitive improves its learning, recall, continual learning, generalization, or efficiency. Language generation is the end goal; synthetic memory tasks are intermediate diagnostics, not the final product.

The path is staged: (1) make memory-to-decoder use reliable on controlled tasks; (2) connect text to structured memory through a learned parser; (3) train a small causal language model on a real text corpus; (4) evaluate generation quality, perplexity, throughput, memory, and continual learning against fair RNN, GRU, LSTM, Transformer, and memory-augmented baselines. Do not claim an LLM or a language-generation result before stage 3 and 4 have been executed.

Research evidence still requires comparable tasks, multiple seeds, and measured costs. Accuracy alone is insufficient.
