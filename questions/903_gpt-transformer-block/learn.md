A pre-norm block computes `x + attention(LN(x))` and then `x + mlp(LN(x))`. The residual path stays free of normalization, which keeps gradients healthy in deep models.

**Pitfalls**
- Scale by the head size, `sqrt(C / n_head)`, not by `sqrt(C)`.
- Move the head axis back before reshaping, or the heads get mixed up.
- Subtract the maximum before `exp` in the softmax to avoid overflow.
