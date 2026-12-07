# Tiny Shakespeare byte-level dataset

Source: [karpathy/char-rnn Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt), fetched from the repository's raw `input.txt` on 2026-12-05. File size: 1,115,394 bytes. The benchmark treats UTF-8 bytes as tokens (fixed vocabulary 0–255); it does not tokenize words or subwords.

For M09-TINY-SHAKESPEARE-BYTE-LM-V01, data are kept in source order and split chronologically: first 90% for training, final 10% for validation. The source file is retained unmodified. This is a small corpus sanity benchmark, not a representative estimate of broad language ability.
