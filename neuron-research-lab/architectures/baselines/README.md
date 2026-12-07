# Trainable sequence baselines

`pytorch_sequence.py` provides a vanilla tanh RNN, GRU, LSTM, and a compact causal Transformer. All consume token IDs and output per-position vocabulary logits, so the delayed-copy experiment uses the same inputs, target positions, optimizer, and batch schedule. Parameter counts are measured from trainable tensors. The Transformer uses learned absolute positions and a causal attention mask. These are reference implementations, not claimed optimal configurations.

Mathematical forms: vanilla RNN h_t=tanh(W_x x_t + W_h h_(t−1)+b); GRU/LSTM use PyTorch's documented standard gated cells; output logits are W_o h_t+b_o. Transformer blocks use pre-normalized multi-head causal self-attention plus GELU feed-forward residual layers.

`pytorch_classification.py` supplies a one-hidden-layer ReLU MLP and a linear classifier for static classification. The MLP's design is input 2 → 32 ReLU → 2 logits (162 trainable scalars in the XOR run); linear model is 2 → 2 logits (6 scalars).
