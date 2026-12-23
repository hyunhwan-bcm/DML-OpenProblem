A looped GPT applies the same blocks several times. Here every loop produces a prediction, and a small gate decides at which loop each token can stop. This follows the Ouro models (Scaling Latent Reasoning via Looped Language Models, arXiv 2510.25741), with a simpler block.

## Model

Start with `x = wte[idx] + wpe[0..T-1]`. In each loop t = 1 .. n_loops:

1. Apply the whole list of blocks in order (the same weights in every loop).
2. Apply the final LayerNorm: `x = LN(x; ln_f_g, ln_f_b)`. This normalized `x` is the hidden state `h_t`, **and it is also the input of the next loop**.
3. The logits of this loop are `h_t @ wte.T` (no second LayerNorm).
4. The gate is `lam_t = sigmoid(h_t @ gate_w + gate_b)`, one number per token position.

## Exit probabilities

The probability that a position exits at loop t is `p_t = lam_t * (1 - lam_1) * ... * (1 - lam_(t-1))` for t < n_loops. The last loop takes all the remaining probability, `p_n = (1 - lam_1) * ... * (1 - lam_(n-1))`, and its own gate is ignored. The probabilities of each position sum to 1.

## Functions

`looped_loss(idx, targets, params, n_head, n_loops, beta)` returns a dict:

- `exit_probs`: array of shape (n_loops, B, T)
- `loop_losses`: list of n_loops floats, the plain mean cross-entropy of each loop over all B*T positions
- `loss`: the mean over all positions of `sum_t p_t * CE_t - beta * H`, where `CE_t` is the cross-entropy of that position at loop t and `H = -sum_t p_t * ln(p_t)`, with `0 * ln(0) = 0`

`early_exit(idx, params, n_head, n_loops, q)` returns `(logits, exit_loop)`. For each position, `exit_loop` (integers, shape (B, T)) is the first loop, counted from 1, at which `p_1 + ... + p_t >= q`. At the last loop this sum is exactly 1, so every position exits by then. `logits` (B, T, V) takes each position from its own exit loop. All loops still run for all positions, so attention is not affected by exits.

## Parameters

`idx` and `targets` are integer arrays of shape (B, T). `params` is a dict (V = vocabulary size, C = model width, L = maximum length):

- `wte` (V, C) token embeddings, `wpe` (L, C) position embeddings, `ln_f_g` and `ln_f_b` (C,) LayerNorm gain and bias
- `gate_w` (C,) and `gate_b` (a float): the exit gate
- `blocks`: a list of dicts, each with `ln1_g`, `ln1_b`, `ln2_g`, `ln2_b` (C,), `W_qkv` (C, 3C), `W_o` (C, C), `W_1` (C, 4C), `b_1` (4C,), `W_2` (4C, C), `b_2` (C,)

## Block

One pre-norm block maps `x` of shape (B, T, C) to the same shape:

1. `h = LN(x; ln1_g, ln1_b)`. `h @ W_qkv` is split along the last axis into Q, K, V, in that order, each (B, T, C). Each is split into `n_head` heads of size D = C / n_head: head j takes columns j*D to (j+1)*D.
2. Attention weights are `softmax(Q K^T / sqrt(D))` with a causal mask: position t only attends to positions <= t. The heads are concatenated in order and multiplied by `W_o`. `x = x + result`.
3. `h2 = LN(x; ln2_g, ln2_b)`, then `x = x + gelu(h2 @ W_1 + b_1) @ W_2 + b_2`.

`LN(x; g, b) = g * (x - mean) / sqrt(var + 1e-5) + b` over the last axis, with the population variance (divide by C). `gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x**3)))`. There is no dropout. Use float64.
