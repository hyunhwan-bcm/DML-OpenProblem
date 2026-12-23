Implement `rank_configs(lines, min_seeds)`, which reads the JSON-lines log of a hyperparameter sweep and ranks the configs.

## Log lines

- Start: `{"run": "a1", "config": {"lr": 0.1}, "seed": 0}`
- Metric: `{"run": "a1", "step": 10, "val_loss": 2.5}` (the loss may be `NaN`, `Infinity` or `null`)
- End: `{"run": "a1", "status": "done"}` or `"failed"`

## Rules

1. Skip lines that are not valid JSON objects (such as truncated lines) or have no `run`. Skip metric and end lines for a run that has not started.
2. If a run name starts again, the new start replaces everything logged for it before. If a step is logged twice, the later line wins. If there are several end lines, the last one wins.
3. A run counts only if its status is `done`, it has at least one metric, and the loss at its **highest step** is a finite number. Otherwise it crashed or diverged.
4. The score of a run is its lowest finite loss over all steps.
5. Configs are the same if they are equal as dicts (key order does not matter). If several counting runs have the same config and seed, use the one that started last.
6. Drop configs with fewer than `min_seeds` different seeds.

Return a list of dicts with `config`, `mean`, `std` (population standard deviation of the scores over seeds) and `seeds` (sorted list), ordered by lowest `mean`. Break exact ties by `json.dumps(config, sort_keys=True)`.