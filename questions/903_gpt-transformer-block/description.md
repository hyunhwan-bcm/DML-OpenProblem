Implement `transformer_block(x, p, n_head)`, the forward pass of one GPT-2 style block.

One pre-norm block maps `x` of shape (B, T, C) to the same shape:

1. `h = LN(x; ln1_g, ln1_b)`. `h @ W_qkv` is split along the last axis into Q, K, V, in that order, each (B, T, C). Each is split into `n_head` heads of size D = C / n_head: head j takes columns j*D to (j+1)*D.
2. Attention weights are `softmax(Q K^T / sqrt(D))` with a causal mask: position t only attends to positions <= t. The heads are concatenated in order and multiplied by `W_o`. `x = x + result`.
3. `h2 = LN(x; ln2_g, ln2_b)`, then `x = x + gelu(h2 @ W_1 + b_1) @ W_2 + b_2`.

`LN(x; g, b) = g * (x - mean) / sqrt(var + 1e-5) + b` over the last axis, with the population variance (divide by C). `gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x**3)))`. There is no dropout. Use float64.

`p` is a dict with `ln1_g`, `ln1_b`, `ln2_g`, `ln2_b` (C,), `W_qkv` (C, 3C), `W_o` (C, C), `W_1` (C, 4C), `b_1` (4C,), `W_2` (4C, C), `b_2` (C,). Do not modify the inputs.