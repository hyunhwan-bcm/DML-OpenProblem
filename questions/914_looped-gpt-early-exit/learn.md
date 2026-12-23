Ouro trains one stack of blocks that runs several times. Every loop gives a prediction, so the loss can weight all loops by the probability of stopping there.

**Pitfalls**
- The normalized state feeds the next loop. Applying the final LayerNorm only once, after all loops, gives a different model.
- The last loop takes whatever probability is left, or the probabilities do not sum to 1.
- The entropy is subtracted: it rewards spreading the exits. Without it, the gate tends to collapse onto one depth.
- When a gate saturates, some probabilities are exactly 0, and `0 * log(0)` gives NaN unless it is handled.

This version runs all loops and then picks one per position, which is easy to check. A real system saves time by skipping the loops that are not needed.
