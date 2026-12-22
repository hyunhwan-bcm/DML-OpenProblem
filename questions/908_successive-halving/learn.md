Successive halving gives every config a small budget, keeps the best 1/eta, and multiplies the budget by eta. Most of the compute goes to promising configs. Hyperband runs several of these with different starting budgets.

The risk is that a config that starts slowly but ends best is dropped early. Low learning rates often look like this. A larger `min_budget` reduces the risk.

Handle NaN explicitly: comparisons with NaN are always false, so sorting silently gives a wrong order.
