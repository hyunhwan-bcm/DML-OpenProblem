Implement `train_tiny_gpt(text, prompt, n_new, cfg)` with NumPy only: train a BPE tokenizer on `text`, train a looped GPT on the encoded text, then continue `prompt` greedily.

Return a dict with `losses` (list of floats, one per step), `text` (the decoded prompt plus `n_new` generated tokens) and `n_tokens` (length of the encoded training text).

## 1. Tokenizer

Start from the UTF-8 bytes of the text (ids 0-255). Repeat up to `num_merges` times:

1. Count every adjacent pair of ids. Overlapping pairs all count, so `[97, 97, 97]` contains the pair (97, 97) twice.
2. Pick the pair with the highest count. Break ties by the smallest pair in tuple order (first id, then second id).
3. Stop early if there is no pair or the highest count is below 2.
4. The k-th merge (from 0) creates id 256 + k. Replace the pair from left to right without overlap, so `[97, 97, 97]` becomes `[256, 97]`.

The text is not split into words first.

Encode any text by applying the merges in order to its UTF-8 bytes. Decode with `errors="replace"`. The vocabulary size is V = 256 + the number of merges actually learned (at most `cfg["num_merges"]`).

## 2. Initial weights (no random numbers)

All biases (`ln*_b`, `b_1`, `b_2`) are 0 and all gains (`ln*_g`) are 1. The matrices are numbered k = 1, 2, 3, ... in this order: `wte`, `wpe`, then for each block `W_qkv`, `W_o`, `W_1`, `W_2`. Matrix k has entries `0.1 * sin(0.37 * j**2 + k)`, where j = 1, 2, 3, ... runs over its entries in row-major order. The maximum length L is `block_size`.

## 3. Model

`x = wte[idx] + wpe[0..T-1]`. Then the whole list of blocks is applied in order, and that is repeated `n_loops` times with the same weights (a looped transformer; `n_loops=1` is an ordinary GPT). Finally `logits = LN(x; ln_f_g, ln_f_b) @ wte.T` (tied output weights, no bias).

`params` is a dict of NumPy arrays (V = vocabulary size, C = model width, L = maximum length):

- `wte` (V, C) token embeddings, `wpe` (L, C) position embeddings, `ln_f_g` and `ln_f_b` (C,) final LayerNorm gain and bias
- `blocks`: a list of dicts, each with `ln1_g`, `ln1_b`, `ln2_g`, `ln2_b` (C,), `W_qkv` (C, 3C), `W_o` (C, C), `W_1` (C, 4C), `b_1` (4C,), `W_2` (4C, C), `b_2` (C,)

### Block

One pre-norm block maps `x` of shape (B, T, C) to the same shape:

1. `h = LN(x; ln1_g, ln1_b)`. `h @ W_qkv` is split along the last axis into Q, K, V, in that order, each (B, T, C). Each is split into `n_head` heads of size D = C / n_head: head j takes columns j*D to (j+1)*D.
2. Attention weights are `softmax(Q K^T / sqrt(D))` with a causal mask: position t only attends to positions <= t. The heads are concatenated in order and multiplied by `W_o`. `x = x + result`.
3. `h2 = LN(x; ln2_g, ln2_b)`, then `x = x + gelu(h2 @ W_1 + b_1) @ W_2 + b_2`.

`LN(x; g, b) = g * (x - mean) / sqrt(var + 1e-5) + b` over the last axis, with the population variance (divide by C). `gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x**3)))`. There is no dropout. Use float64.

The loss is the mean cross-entropy over all positions in the batch.

## 4. Training

For step t = 0 .. steps-1:

1. **Batch.** Row i (0 .. batch_size-1) starts at `s = ((t * batch_size + i) * block_size) % (len(tokens) - block_size)`. `x[i] = tokens[s : s+block_size]`, `y[i] = tokens[s+1 : s+block_size+1]`.
2. **Loss and gradients** at the current parameters. Record the loss (before the update).
3. **Clipping.** If the global L2 norm over all gradients is greater than `clip`, multiply every gradient by `clip / norm`.
4. **Learning rate.** If t < warmup: `lr_max * (t+1) / warmup`. Otherwise `lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(pi * (t - warmup) / max(1, steps - warmup)))`.
5. **AdamW.** Moments start at 0, with bias correction using t+1. `p = p - lr * weight_decay * p - lr * m_hat / (sqrt(v_hat) + eps)`, where both terms use the old p. Weight decay applies only to arrays with 2 or more dimensions.

`cfg` keys: `steps, batch_size, block_size, lr_max, lr_min, warmup, betas, eps, weight_decay, clip`.

`cfg` also has `num_merges, n_layer, n_loops, n_head, n_embd`.

## 5. Generation

Encode the prompt. Repeat `n_new` times: run the model on the last `block_size` ids (positions start at 0) and append the argmax of the logits at the last position (the lowest id on ties).