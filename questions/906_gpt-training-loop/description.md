Implement a deterministic language-model training loop.

- `lr_at(step, cfg)` returns the learning rate for a step.
- `get_batch(tokens, step, batch_size, block_size)` returns `(x, y)`, two integer arrays of shape (batch_size, block_size).
- `train(params, loss_and_grads, tokens, cfg)` returns `(new_params, losses)`. `params` is a flat dict of arrays, `loss_and_grads(params, x, y)` returns `(loss, grads)` with the same keys, and `losses` is a list of floats. Do not modify `params`.

For step t = 0 .. steps-1:

1. **Batch.** Row i (0 .. batch_size-1) starts at `s = ((t * batch_size + i) * block_size) % (len(tokens) - block_size)`. `x[i] = tokens[s : s+block_size]`, `y[i] = tokens[s+1 : s+block_size+1]`.
2. **Loss and gradients** at the current parameters. Record the loss (before the update).
3. **Clipping.** If the global L2 norm over all gradients is greater than `clip`, multiply every gradient by `clip / norm`.
4. **Learning rate.** If t < warmup: `lr_max * (t+1) / warmup`. Otherwise `lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(pi * (t - warmup) / max(1, steps - warmup)))`.
5. **AdamW.** Moments start at 0, with bias correction using t+1. `p = p - lr * weight_decay * p - lr * m_hat / (sqrt(v_hat) + eps)`, where both terms use the old p. Weight decay applies only to arrays with 2 or more dimensions.

`cfg` keys: `steps, batch_size, block_size, lr_max, lr_min, warmup, betas, eps, weight_decay, clip`.
