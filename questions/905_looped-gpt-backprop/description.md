Implement `gpt_loss_and_grads(idx, targets, params, n_head, n_loops)` with NumPy only. Return `(loss, grads)`: `loss` is a float, the mean cross-entropy over all B*T positions, and `grads` has exactly the same structure and shapes as `params`. Compute the gradients analytically (finite differences are too inaccurate for the tests). Do not modify the inputs.

Looped blocks reuse their weights, so their gradients add up over the loops. `wte` is used for both input and output, so its gradient has two parts.

## Model

`x = wte[idx] + wpe[0..T-1]`. Then the whole list of blocks is applied in order, and that is repeated `n_loops` times with the same weights (a looped transformer; `n_loops=1` is an ordinary GPT). Finally `logits = LN(x; ln_f_g, ln_f_b) @ wte.T` (tied output weights, no bias).

`params` is a dict of NumPy arrays (V = vocabulary size, C = model width, L = maximum length):

- `wte` (V, C) token embeddings, `wpe` (L, C) position embeddings, `ln_f_g` and `ln_f_b` (C,) final LayerNorm gain and bias
- `blocks`: a list of dicts, each with `ln1_g`, `ln1_b`, `ln2_g`, `ln2_b` (C,), `W_qkv` (C, 3C), `W_o` (C, C), `W_1` (C, 4C), `b_1` (4C,), `W_2` (4C, C), `b_2` (C,)

## Block

One pre-norm block maps `x` of shape (B, T, C) to the same shape:

1. `h = LN(x; ln1_g, ln1_b)`. `h @ W_qkv` is split along the last axis into Q, K, V, in that order, each (B, T, C). Each is split into `n_head` heads of size D = C / n_head: head j takes columns j*D to (j+1)*D.
2. Attention weights are `softmax(Q K^T / sqrt(D))` with a causal mask: position t only attends to positions <= t. The heads are concatenated in order and multiplied by `W_o`. `x = x + result`.
3. `h2 = LN(x; ln2_g, ln2_b)`, then `x = x + gelu(h2 @ W_1 + b_1) @ W_2 + b_2`.

`LN(x; g, b) = g * (x - mean) / sqrt(var + 1e-5) + b` over the last axis, with the population variance (divide by C). `gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x**3)))`. There is no dropout. Use float64.
