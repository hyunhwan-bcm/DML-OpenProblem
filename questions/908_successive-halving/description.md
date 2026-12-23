Implement deterministic hyperparameter tuning.

`make_grid(space)` takes a dict that maps each name to a list of values and returns the list of all config dicts. The last name varies fastest.

`successive_halving(configs, evaluate, min_budget, max_budget, eta)`: start with all configs and `budget = min_budget`, then repeat:

1. Call `evaluate(config, budget)` once for each surviving config; it returns a loss (lower is better). NaN counts as infinity.
2. Rank the survivors by loss, breaking ties by the lower original index.
3. Stop if only one config was evaluated in this round or `budget >= max_budget`.
4. Otherwise keep the best `max(1, n // eta)` of the n survivors and set `budget = min(budget * eta, max_budget)`.

Return a dict with `best_index` (original index of the winner), `best_config`, `best_loss` (its loss in the last round), `history` (one `(budget, ranked_indices)` tuple per round, best first) and `total_cost` (the sum of the budgets over all calls to `evaluate`).