# Text Event Parser v0.2

V0.2 keeps the V0.1 model structure: whitespace tokenization, 48-dimensional embeddings, one bidirectional GRU layer with 48 units per direction, masked-mean pooling, and four categorical heads for context, subject, relation, and value. It has 41,507 trainable parameters at the V02 vocabulary and label dimensions.

The main change is supervised phrasing augmentation. Training draws from six fact templates and six query templates: the four original familiar forms plus two forms previously held out in V01. It uses 16,000 independently sampled utterances, AdamW at learning rate 0.002 and weight decay 0.01, batch size 128, and 10 epochs. The held-out V02 test uses two new templates that are not included in training vocabulary; unseen words map to the unknown-token embedding.

This separates memorizing a single fixed wording from recognizing the relation-bearing symbols across more sentence patterns. The grammar remains synthetic and provides no evidence about natural-language parsing. The V02 held-out templates also differ from V01's held-out templates; their field-accuracy numbers are descriptive across versions, not a paired causal estimate of augmentation benefit.

On the V02 dense shifted-noise memory benchmark, the parser achieved 100% field accuracy on the original familiar templates and 95.84% +/- 1.55% on the two new held-out templates. Exact answer accuracy on the held-out templates remained about 41%, showing that small field-error rates compound over a 144-slot recall episode. See the M08 V02 report for per-seed and paired results.
