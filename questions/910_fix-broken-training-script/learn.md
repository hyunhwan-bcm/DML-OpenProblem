The script has eight bugs, all common in real training code:

1. Validation uses the training split.
2. The caller's arrays are updated in place (`dict(params)` is a shallow copy).
3. The softmax normalizes over the batch instead of the vocabulary.
4. Gradients are never reset between steps.
5. Targets are not shifted, so the model learns to copy its input.
6. `grads[x] += dh` drops repeated tokens; use `np.add.at`.
7. The tanh derivative is `1 - h**2`, not `(1 - h)**2`.
8. `best_params` points at the live arrays, so it always ends up as the last step.

None of them raises an error, and the loss can still go down with most of them.
