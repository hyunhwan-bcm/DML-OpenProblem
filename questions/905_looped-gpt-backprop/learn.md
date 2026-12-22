Backpropagation runs the recorded steps in reverse. Useful pieces:

- Softmax with cross-entropy: `dL/dlogits = (p - onehot) / (B*T)`.
- LayerNorm with `n = (x - mean) * s`: `dx = s * (e - mean(e) - n * mean(e * n))`, where e is the gradient at n.
- Attention weights a: `ds = a * (da - sum(da * a))`.

Reused weights add up their gradients. That applies to the looped blocks and to `wte`, which is both the input embedding and the output layer. Use `np.add.at` for the embedding because `g[idx] += d` drops repeated ids.

Check your work with central finite differences: `(L(w+h) - L(w-h)) / 2h`.
