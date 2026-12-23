Implement `recurrent_forward(idx, params, n_head, max_loops, state, tol)` and return `(logits, n_used)`: the logits of shape (B, T, V) and the number of loops that were run (an int).

This looped GPT has three groups of blocks: `prelude` (run once), `core` (looped, with the same weights each time) and `coda` (run once). Every loop sees the prelude output again, so the input is not forgotten when the loop runs many times. The structure follows Huginn (github.com/seal-rg/recurrent-pretraining), with a simpler block. Huginn starts from random noise; here the starting state is an argument, so the result is deterministic.

## Model

1. `e = wte[idx] + wpe[0..T-1]`, then apply the `prelude` blocks in order to `e`.
2. Start with `s = state`, shape (B, T, C).
3. Repeat at most `max_loops` times:
   - Mix the state with the input: `x = concat([s, e], last axis) @ W_adapt`, state first.
   - Apply the `core` blocks in order to `x`. There is no residual connection around the whole loop.
   - For each position compute the relative change `norm(x - s) / norm(x)`, with the Euclidean norm over the last axis. Then set `s = x`.
   - Stop if the **largest** change over all positions in the batch is strictly less than `tol`. The loop that was just run counts, and its result is kept.
4. `x = LN(s; ln_f_g, ln_f_b)`, then apply the `coda` blocks in order.
5. `logits = LN(x; ln_f_g, ln_f_b) @ wte.T`. The same LayerNorm weights are used before and after the coda.

With `tol = 0` all `max_loops` loops run. With `max_loops = 0` the state goes directly to step 4. Do not modify the inputs.

## Parameters

`idx` is an integer array of shape (B, T). `params` is a dict (V = vocabulary size, C = model width, L = maximum length):

- `wte` (V, C) token embeddings, `wpe` (L, C) position embeddings, `ln_f_g` and `ln_f_b` (C,) LayerNorm gain and bias
- `W_adapt` (2C, C): the matrix that mixes state and input
- `prelude`, `core`, `coda`: lists of dicts (possibly empty), each with `ln1_g`, `ln1_b`, `ln2_g`, `ln2_b` (C,), `W_qkv` (C, 3C), `W_o` (C, C), `W_1` (C, 4C), `b_1` (4C,), `W_2` (4C, C), `b_2` (C,)

## Block

One pre-norm block maps `x` of shape (B, T, C) to the same shape:

1. `h = LN(x; ln1_g, ln1_b)`. `h @ W_qkv` is split along the last axis into Q, K, V, in that order, each (B, T, C). Each is split into `n_head` heads of size D = C / n_head: head j takes columns j*D to (j+1)*D.
2. Attention weights are `softmax(Q K^T / sqrt(D))` with a causal mask: position t only attends to positions <= t. The heads are concatenated in order and multiplied by `W_o`. `x = x + result`.
3. `h2 = LN(x; ln2_g, ln2_b)`, then `x = x + gelu(h2 @ W_1 + b_1) @ W_2 + b_2`.

`LN(x; g, b) = g * (x - mean) / sqrt(var + 1e-5) + b` over the last axis, with the population variance (divide by C). `gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x**3)))`. There is no dropout. Use float64.
