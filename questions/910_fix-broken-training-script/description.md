A colleague wrote `train_lm`, a small NumPy script that trains a next-token model. It runs without errors, but the results are wrong. The starter code contains several bugs. Find and fix all of them, and keep the function signature and the returned keys.

## What the script should do

- Use the first 80% of `tokens` (`int(0.8 * len(tokens))`) for training and the rest for validation.
- The model is `logits = tanh(E[x]) @ U` with softmax cross-entropy, averaged over all positions; the target is the next token.
- At each step, build a batch of `batch_size` windows of `block_size` tokens from the training split, starting at `(step * batch_size + i) * block_size % (len(train) - block_size)`.
- Take one step of SGD with momentum: `v = momentum * v + grad`, `p = p - lr * v`, using only the gradient of the current batch. The learning rate decays linearly: `lr * (1 - step / steps)`.
- `train_losses` holds the batch loss before each update. `val_losses` holds the loss over the whole validation split after each update.
- `best_step` is the step with the lowest validation loss (the first one on ties), and `best_params` holds the parameters right after that step.
- The caller's `params` must not change.