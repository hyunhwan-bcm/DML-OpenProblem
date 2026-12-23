Implement fast text generation for a GPT (one sequence, no batch axis).

- `prefill(ids, params, n_head)` processes the prompt and returns `(logits, cache)`: the logits (V,) at the last position, and a cache in any format you like.
- `decode_step(token, cache, params, n_head)` processes one more token at the next position and returns `(logits, cache)`. It must reuse the cached keys and values and must not recompute earlier positions (the tests check this).
- `sample_token(logits, u, temperature, top_k, top_p)` returns an int.
- `generate(ids, params, n_head, uniforms, temperature, top_k, top_p)` returns the prompt ids plus one new token per entry of `uniforms`, as a list of ints.

## Sampling (deterministic: the random number `u` in [0, 1) is given)

1. If `temperature == 0`, return the argmax (lowest id on ties).
2. Sort the ids by logit, highest first, with the lower id first on ties. If `top_k > 0`, keep the first `top_k`.
3. Compute softmax(logits / temperature) over the kept ids.
4. If `top_p < 1`, keep the shortest prefix whose cumulative probability is >= `top_p`, then renormalize.
5. In the same order, return the first id whose cumulative probability is greater than `u`.

## Model

`x = wte[ids] + wpe[positions]`, then each block once in order, then `logits = LN(x; ln_f_g, ln_f_b) @ wte.T`.

`params` is a dict of NumPy arrays (V = vocabulary size, C = model width, L = maximum length):

- `wte` (V, C) token embeddings, `wpe` (L, C) position embeddings, `ln_f_g` and `ln_f_b` (C,) final LayerNorm gain and bias
- `blocks`: a list of dicts, each with `ln1_g`, `ln1_b`, `ln2_g`, `ln2_b` (C,), `W_qkv` (C, 3C), `W_o` (C, C), `W_1` (C, 4C), `b_1` (4C,), `W_2` (4C, C), `b_2` (C,)

### Block

One pre-norm block maps `x` of shape (B, T, C) to the same shape:

1. `h = LN(x; ln1_g, ln1_b)`. `h @ W_qkv` is split along the last axis into Q, K, V, in that order, each (B, T, C). Each is split into `n_head` heads of size D = C / n_head: head j takes columns j*D to (j+1)*D.
2. Attention weights are `softmax(Q K^T / sqrt(D))` with a causal mask: position t only attends to positions <= t. The heads are concatenated in order and multiplied by `W_o`. `x = x + result`.
3. `h2 = LN(x; ln2_g, ln2_b)`, then `x = x + gelu(h2 @ W_1 + b_1) @ W_2 + b_2`.

`LN(x; g, b) = g * (x - mean) / sqrt(var + 1e-5) + b` over the last axis, with the population variance (divide by C). `gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x**3)))`. There is no dropout. Use float64.
