import itertools, math

def make_grid(space):
    return [dict(zip(space, v)) for v in itertools.product(*space.values())]

def successive_halving(configs, evaluate, min_budget, max_budget, eta):
    alive, b, hist, cost = list(range(len(configs))), min_budget, [], 0
    while True:
        res = {}
        for i in alive:
            l = float(evaluate(configs[i], b)); cost += b
            res[i] = math.inf if math.isnan(l) else l
        order = sorted(alive, key=lambda i: (res[i], i)); hist.append((b, order))
        if len(order) == 1 or b >= max_budget:
            return {"best_index": order[0], "best_config": configs[order[0]], "best_loss": res[order[0]], "history": hist, "total_cost": cost}
        alive = order[:max(1, len(order) // eta)]; b = min(b * eta, max_budget)
