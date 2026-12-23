Without a cache, generating n tokens recomputes all earlier positions every time. Keys and values of earlier positions never change in a causal model, so they can be stored, and each new token needs only its own query.

The usual bug is the position: a new token's position embedding is the current cache length, not 0.

Top-k keeps a fixed number of candidates. Top-p keeps as many as are needed to cover the probability mass, so it adapts to how certain the model is. Renormalize after each cut.
