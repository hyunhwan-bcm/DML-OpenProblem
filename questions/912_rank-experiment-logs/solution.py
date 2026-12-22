import json, math

def rank_configs(lines, min_seeds=2):
    runs = {}
    for ln in lines:
        try:
            e = json.loads(ln)
        except ValueError:
            continue
        if not isinstance(e, dict) or "run" not in e:
            continue
        if "config" in e:
            runs.pop(e["run"], None)
            runs[e["run"]] = {"config": e["config"], "seed": e["seed"], "loss": {}, "status": None}
        elif e["run"] in runs:
            q = runs[e["run"]]
            if "val_loss" in e:
                q["loss"][e["step"]] = e["val_loss"]
            if "status" in e:
                q["status"] = e["status"]
    ok = lambda v: v is not None and math.isfinite(v)
    latest = {}
    for q in runs.values():
        if q["status"] == "done" and q["loss"] and ok(q["loss"][max(q["loss"])]):
            latest[json.dumps(q["config"], sort_keys=True), q["seed"]] = q
    groups = {}
    for (c, s), q in latest.items():
        groups.setdefault(c, {})[s] = min(v for v in q["loss"].values() if ok(v))
    out = []
    for c, g in groups.items():
        if len(g) >= min_seeds:
            v = list(g.values()); m = sum(v) / len(v)
            out.append((m, c, {"config": json.loads(c), "mean": m, "std": math.sqrt(sum((a - m) ** 2 for a in v) / len(v)), "seeds": sorted(g)}))
    return [o[2] for o in sorted(out, key=lambda o: o[:2])]
