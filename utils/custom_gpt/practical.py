"""Practical problems 909-913; imported by gen.py."""
def build(FWD, BLOCKSPEC, PARAMS, MK, BIGRAM, r):
    KV = FWD + '''
def _run(ids, params, n_head, cache):
    n0 = 0 if cache is None else cache[0][0].shape[1]; T = len(ids)
    x = params["wte"][np.asarray(ids)] + params["wpe"][n0:n0 + T]; C = x.shape[1]; D = C // n_head; new = []
    for i, p in enumerate(params["blocks"]):
        h = _ln(x, p["ln1_g"], p["ln1_b"])[0] @ p["W_qkv"]
        q, k, v = [t.reshape(T, n_head, D).transpose(1, 0, 2) for t in np.split(h, 3, axis=-1)]
        if cache is not None:
            k = np.concatenate([cache[i][0], k], 1); v = np.concatenate([cache[i][1], v], 1)
        new.append((k, v))
        s = q @ k.transpose(0, 2, 1) / np.sqrt(D)
        a = _softmax(np.where(np.tril(np.ones((T, n0 + T), bool), n0), s, -np.inf))
        x = x + (a @ v).transpose(1, 0, 2).reshape(T, C) @ p["W_o"]
        x = x + _gelu(_ln(x, p["ln2_g"], p["ln2_b"])[0] @ p["W_1"] + p["b_1"]) @ p["W_2"] + p["b_2"]
    return _ln(x, params["ln_f_g"], params["ln_f_b"])[0][-1] @ params["wte"].T, new

def prefill(ids, params, n_head):
    return _run(ids, params, n_head, None)

def decode_step(token, cache, params, n_head):
    return _run([token], params, n_head, cache)

def sample_token(logits, u, temperature=1.0, top_k=0, top_p=1.0):
    z = np.asarray(logits, float)
    if temperature == 0:
        return int(np.argmax(z))
    order = np.argsort(-z, kind="stable")
    if top_k > 0:
        order = order[:top_k]
    p = _softmax(z[order] / temperature)
    if top_p < 1:
        n = int(np.argmax(np.cumsum(p) >= top_p)) + 1; order, p = order[:n], p[:n] / p[:n].sum()
    c = np.cumsum(p)
    return int(order[min(int((c <= u).sum()), len(order) - 1)])

def generate(ids, params, n_head, uniforms, temperature=1.0, top_k=0, top_p=1.0):
    ids = list(ids); logits, cache = prefill(ids, params, n_head)
    for j, u in enumerate(uniforms):
        ids.append(sample_token(logits, u, temperature, top_k, top_p))
        if j + 1 < len(uniforms):
            logits, cache = decode_step(ids[-1], cache, params, n_head)
    return ids
'''
    FIX = '''import numpy as np

def train_lm(tokens, vocab_size, params, cfg):
    tokens = np.asarray(tokens)
    n_train = int(0.8 * len(tokens))
    train, val = tokens[:n_train], tokens[n_train:]
    params = {k: v.copy() for k, v in params.items()}
    B, T = cfg["batch_size"], cfg["block_size"]
    train_losses, val_losses = [], []
    best = {"val": float("inf"), "step": -1, "params": None}

    def forward(x, y):
        h = np.tanh(params["E"][x])
        logits = h @ params["U"]
        p = np.exp(logits - logits.max(axis=-1, keepdims=True))
        p = p / p.sum(axis=-1, keepdims=True)
        loss = -np.log(p[np.arange(len(x)), y]).mean()
        return loss, h, p

    vel = {k: np.zeros_like(v) for k, v in params.items()}
    for step in range(cfg["steps"]):
        lr = cfg["lr"] * (1 - step / cfg["steps"])
        grads = {k: np.zeros_like(v) for k, v in params.items()}
        starts = [(step * B + i) * T % (len(train) - T) for i in range(B)]
        x = np.concatenate([train[s:s + T] for s in starts])
        y = np.concatenate([train[s + 1:s + T + 1] for s in starts])
        loss, h, p = forward(x, y)
        train_losses.append(float(loss))

        d = p.copy()
        d[np.arange(len(x)), y] -= 1
        d /= len(x)
        grads["U"] += h.T @ d
        dh = (d @ params["U"].T) * (1 - h ** 2)
        np.add.at(grads["E"], x, dh)

        for k in params:
            vel[k] = cfg["momentum"] * vel[k] + grads[k]
            params[k] -= lr * vel[k]

        val_loss = float(forward(val[:-1], val[1:])[0])
        val_losses.append(val_loss)
        if val_loss < best["val"]:
            best = {"val": val_loss, "step": step, "params": {k: v.copy() for k, v in params.items()}}
    return {"train_losses": train_losses, "val_losses": val_losses, "best_step": best["step"], "best_params": best["params"]}
'''
    BUGS = [('train, val = tokens[:n_train], tokens[n_train:]', 'train, val = tokens[:n_train], tokens[:n_train]'),
            ('params = {k: v.copy() for k, v in params.items()}\n    B', 'params = dict(params)\n    B'),
            ('p.sum(axis=-1, keepdims=True)', 'p.sum(axis=0, keepdims=True)'),
            ('        grads = {k: np.zeros_like(v) for k, v in params.items()}\n        starts', '        starts'),
            ('train[s + 1:s + T + 1]', 'train[s:s + T]'), ('np.add.at(grads["E"], x, dh)', 'grads["E"][x] += dh'), ('(1 - h ** 2)', '(1 - h) ** 2'),
            ('"params": {k: v.copy() for k, v in params.items()}}', '"params": params}')]
    buggy = FIX
    for a, b in BUGS:
        assert buggy.count(a) == 1, a
        buggy = buggy.replace(a, b)
    buggy = buggy.replace('    vel = {', '    grads = {k: np.zeros_like(v) for k, v in params.items()}\n    vel = {')
    FIXT = '''import numpy as np
P = {"E": 0.5 * np.sin(np.arange(1, 25.) ** 2).reshape(6, 4), "U": 0.5 * np.cos(np.arange(1, 25.) ** 2).reshape(4, 6)}
tok = [(i * i + i // 5) % 6 for i in range(100)]
cfg = dict(steps=25, batch_size=3, block_size=5, lr=0.5, momentum=0.8)
'''
    TRAINER = '''
import numpy as np

class Trainer:
    def __init__(self, params, loss_and_grads, cfg):
        self.f, self.cfg, self.step = loss_and_grads, cfg, 0
        self.params = {k: np.array(v, dtype=float) for k, v in params.items()}
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}

    def run(self, get_micro_batch, n_steps):
        c, out = self.cfg, []; b1, b2 = c["betas"]
        for _ in range(n_steps):
            tot, n, g = 0.0, 0, {k: np.zeros_like(v) for k, v in self.params.items()}
            for i in range(c["accum"]):
                l, gi, ni = self.f(self.params, *get_micro_batch(self.step, i)); tot += l; n += ni
                for k in g:
                    g[k] += gi[k]
            n = max(n, 1); self.step += 1; t = self.step
            for k in g:
                gk = g[k] / n
                self.m[k] = b1 * self.m[k] + (1 - b1) * gk; self.v[k] = b2 * self.v[k] + (1 - b2) * gk ** 2
                self.params[k] = self.params[k] - c["lr"] * (self.m[k] / (1 - b1 ** t)) / (np.sqrt(self.v[k] / (1 - b2 ** t)) + c["eps"])
            out.append(float(tot / n))
        return out

    def save(self, path):
        with open(path, "wb") as f:
            np.savez(f, step=self.step, **{f"{n}:{k}": a for n, d in (("p", self.params), ("m", self.m), ("v", self.v)) for k, a in d.items()})

    def load(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.step = int(z["step"])
            for n, d in (("p", self.params), ("m", self.m), ("v", self.v)):
                for k in d:
                    d[k] = z[f"{n}:{k}"].copy()
'''
    TRT = '''import numpy as np, os, tempfile
def lg(p, x, y, mask):
    z = p["W"][x] + p["b"]; e = np.exp(z - z.max(1, keepdims=True)); q = e / e.sum(1, keepdims=True); i = np.arange(len(x))
    loss = -(np.log(q[i, y]) * mask).sum(); q[i, y] -= 1; q *= mask[:, None]; g = np.zeros_like(p["W"]); np.add.at(g, x, q)
    return loss, {"W": g, "b": q.sum(0)}, int(mask.sum())
P = {"W": 0.5 * np.sin(np.arange(25.) ** 2).reshape(5, 5), "b": 0.5 * np.cos(np.arange(5.))}
def mb(s, i):
    a = np.arange(6) + 6 * i + 13 * s; return (a * a + a // 3) % 5, ((a + 1) ** 2 + (a + 1) // 3) % 5, (np.arange(6) < (6 if i == 0 else 1 + s % 3)).astype(float)
cfg = dict(lr=0.05, betas=(0.9, 0.99), eps=1e-8, accum=3)
'''
    DATA = '''
import hashlib
import numpy as np

def prepare_dataset(docs, encode, eos, block_size, val_fraction):
    seen, split = set(), {"train": [], "val": []}
    for d in docs:
        d = " ".join(d.split())
        if not d or d in seen:
            continue
        seen.add(d)
        h = int(hashlib.sha256(d.encode("utf-8")).hexdigest(), 16) % 1000
        split["val" if h < round(val_fraction * 1000) else "train"] += list(encode(d)) + [eos]
    out = {}
    for name, t in split.items():
        n = max(0, (len(t) - 1) // block_size); a = np.array(t[:n * block_size + 1] if n else [0], dtype=np.int64)
        x, y = a[:-1].reshape(n, block_size), a[1:].reshape(n, block_size)
        out[name] = {"x": x, "y": y, "mask": (x != eos).astype(np.int64)}
    return out
'''
    LOGS = '''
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
'''
    LG = '''import json
L = []
def run(name, cfg, seed, losses, status="done"):
    L.append(json.dumps({"run": name, "config": cfg, "seed": seed}))
    for s, v in losses: L.append(json.dumps({"run": name, "step": s, "val_loss": v}))
    if status: L.append(json.dumps({"run": name, "status": status}))
def show(o): print([(json.dumps(x["config"], sort_keys=True), round(x["mean"], 4), round(x["std"], 4), x["seeds"]) for x in o])
'''
    kv_api = 'import numpy as np\n\ndef prefill(ids: list, params: dict, n_head: int):\n    pass\n\ndef decode_step(token: int, cache, params: dict, n_head: int):\n    pass\n\ndef sample_token(logits: np.ndarray, u: float, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0) -> int:\n    pass\n\ndef generate(ids: list, params: dict, n_head: int, uniforms: list, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0) -> list:\n    pass\n'
    probs = [
     dict(id='909', slug='kv-cache-sampling', title='GPT Inference with KV Cache and Sampling', difficulty='hard', category='Practical GPT', sol=KV, starter=kv_api,
      desc='Implement fast text generation for a GPT (one sequence, no batch axis).\n\n- `prefill(ids, params, n_head)` processes the prompt and returns `(logits, cache)`: the logits (V,) at the last position, and a cache in any format you like.\n- `decode_step(token, cache, params, n_head)` processes one more token at the next position and returns `(logits, cache)`. It must reuse the cached keys and values and must not recompute earlier positions (the tests check this).\n- `sample_token(logits, u, temperature, top_k, top_p)` returns an int.\n- `generate(ids, params, n_head, uniforms, temperature, top_k, top_p)` returns the prompt ids plus one new token per entry of `uniforms`, as a list of ints.\n\n## Sampling (deterministic: the random number `u` in [0, 1) is given)\n\n1. If `temperature == 0`, return the argmax (lowest id on ties).\n2. Sort the ids by logit, highest first, with the lower id first on ties. If `top_k > 0`, keep the first `top_k`.\n3. Compute softmax(logits / temperature) over the kept ids.\n4. If `top_p < 1`, keep the shortest prefix whose cumulative probability is >= `top_p`, then renormalize.\n5. In the same order, return the first id whose cumulative probability is greater than `u`.\n\n## Model\n\n`x = wte[ids] + wpe[positions]`, then each block once in order, then `logits = LN(x; ln_f_g, ln_f_b) @ wte.T`.\n\n' + PARAMS + '\n### Block\n\n' + BLOCKSPEC,
      why='The probabilities are 0.5, 0.3 and 0.2, and u = 0.6 falls in the second interval.',
      tests=['import numpy as np\nprint(sample_token(np.log([0.3, 0.5, 0.2]), 0.6))', 'import numpy as np\nz = np.log([0.1, 0.4, 0.05, 0.3, 0.15])\nprint([sample_token(z, u, 1.0, 0, 0.8) for u in (0.0, 0.4, 0.5, 0.8, 0.84, 0.99)], [sample_token(z, u, 0.5, 2) for u in (0.6, 0.66, 0.99)], [sample_token(z, u, 2.0, 4, 0.75) for u in (0.3, 0.41, 0.7, 0.99)], sample_token(np.array([1., 3., 3.]), 0.9, 0), sample_token(np.array([1., 1., 1.]), 0.2, 1.0, 2))',
             MK + 'P = gpt(7, 10, 8, 2); a, c = prefill([1, 4, 2], P, 2); b, c = decode_step(6, c, P, 2); d, c = decode_step(0, c, P, 2)\nprint(np.round(a, 4).tolist(), np.round(b, 4).tolist(), np.round(d, 4).tolist())\nprint(np.allclose(b, prefill([1, 4, 2, 6], P, 2)[0]), np.allclose(d, prefill([1, 4, 2, 6, 0], P, 2)[0]))',
             MK + 'P = gpt(7, 10, 8, 2); full = prefill([1, 4, 2, 6], P, 2)[0]; _, c = prefill([1, 4, 2], P, 2); P["wpe"] = P["wpe"].copy(); P["wpe"][:3] = 99.0\nprint("cache is used:", np.allclose(decode_step(6, c, P, 2)[0], full))',
             MK + 'P = gpt(7, 12, 8, 2); U = [(0.37 * j * j + 0.11) % 1 for j in range(8)]\nprint(generate([1, 4, 2], P, 4, U), generate([1, 4, 2], P, 4, U, 0.7, 3), generate([1, 4, 2], P, 4, U, 1.3, 0, 0.6), generate([3], P, 4, U, 0))']),
     dict(id='910', slug='fix-broken-training-script', title='Fix a Broken Training Script', difficulty='hard', category='Practical GPT', sol=FIX, starter=buggy, bugs=BUGS,
      desc='A colleague wrote `train_lm`, a small NumPy script that trains a next-token model. It runs without errors, but the results are wrong. The starter code contains several bugs. Find and fix all of them, and keep the function signature and the returned keys.\n\n## What the script should do\n\n- Use the first 80% of `tokens` (`int(0.8 * len(tokens))`) for training and the rest for validation.\n- The model is `logits = tanh(E[x]) @ U` with softmax cross-entropy, averaged over all positions; the target is the next token.\n- At each step, build a batch of `batch_size` windows of `block_size` tokens from the training split, starting at `(step * batch_size + i) * block_size % (len(train) - block_size)`.\n- Take one step of SGD with momentum: `v = momentum * v + grad`, `p = p - lr * v`, using only the gradient of the current batch. The learning rate decays linearly: `lr * (1 - step / steps)`.\n- `train_losses` holds the batch loss before each update. `val_losses` holds the loss over the whole validation split after each update.\n- `best_step` is the step with the lowest validation loss (the first one on ties), and `best_params` holds the parameters right after that step.\n- The caller\'s `params` must not change.',
      why='The first loss is computed before any update.',
      tests=[FIXT + 'o = train_lm(tok, 6, P, dict(cfg, steps=1))\nprint(np.round(o["train_losses"], 4).tolist(), np.round(o["val_losses"], 4).tolist(), o["best_step"])', FIXT + 'o = train_lm(tok, 6, P, cfg)\nprint(np.round(o["train_losses"], 4).tolist())\nprint(np.round(o["val_losses"], 4).tolist())\nprint(o["best_step"])',
             FIXT + 'o = train_lm(tok, 6, P, dict(cfg, lr=6.0))\nprint(o["best_step"], np.round(o["best_params"]["E"], 4).tolist(), np.round(o["best_params"]["U"], 4).tolist())', FIXT + 'P0 = {k: v.copy() for k, v in P.items()}; a = train_lm(tok, 6, P, cfg); b = train_lm(tok, 6, P, cfg)\nprint(all((P[k] == P0[k]).all() for k in P), a["train_losses"] == b["train_losses"])']),
     dict(id='911', slug='checkpoint-resume-accumulation', title='Trainer with Gradient Accumulation and Exact Resume', difficulty='medium', category='Practical GPT', sol=TRAINER,
      starter='import numpy as np\n\nclass Trainer:\n    def __init__(self, params: dict, loss_and_grads, cfg: dict):\n        pass\n\n    def run(self, get_micro_batch, n_steps: int) -> list[float]:\n        pass\n\n    def save(self, path: str) -> None:\n        pass\n\n    def load(self, path: str) -> None:\n        pass\n',
      desc='Implement a `Trainer` that accumulates gradients over micro-batches and can stop and resume with bit-identical results.\n\n- `Trainer(params, loss_and_grads, cfg)`: copy `params` (a dict of arrays) into `self.params` as float64. `self.step` starts at 0. `cfg` has `lr, betas, eps, accum`.\n- `run(get_micro_batch, n_steps)` does `n_steps` updates and returns one loss per update. For each update, call `get_micro_batch(self.step, i)` for i = 0 .. accum-1; it returns a tuple of arguments. `loss_and_grads(params, *args)` returns `(loss_sum, grad_sums, n_tokens)`: **sums** over the unmasked tokens, not means. The micro-batches have different token counts, so the update must use the total gradient divided by the total token count, and the reported loss is the total loss divided by the total token count. If the total count is 0, divide by 1.\n- The update is Adam with bias correction, where t = 1 for the first update: `p = p - lr * m_hat / (sqrt(v_hat) + eps)`. `self.step` increases by 1 after each update.\n- `save(path)` writes everything needed to resume to exactly that path. `load(path)` restores it into a new `Trainer` built with the same arguments. Continuing after a load must give exactly the same numbers as never having stopped.',
      why='Losses are averaged over all unmasked tokens of the three micro-batches.',
      tests=[TRT + 'print(np.round(Trainer(P, lg, cfg).run(mb, 3), 4).tolist())', TRT + 't = Trainer(P, lg, cfg); l = t.run(mb, 20)\nprint(t.step, np.round(l, 4).tolist(), np.round(t.params["W"], 4).tolist(), np.round(t.params["b"], 4).tolist())',
             TRT + '''a = Trainer(P, lg, cfg); la = a.run(mb, 12)
b = Trainer(P, lg, cfg); lb = b.run(mb, 5)
with tempfile.TemporaryDirectory() as d:
    f = os.path.join(d, "last.ckpt"); b.save(f); print(os.listdir(d)); b.run(mb, 2); c = Trainer(P, lg, cfg); c.load(f)
print(c.step); lb += c.run(mb, 7)
print(la == lb, all((a.params[k] == c.params[k]).all() for k in P), c.step)''', TRT + 'P0 = {k: v.copy() for k, v in P.items()}; t = Trainer(P, lg, cfg)\nl = t.run(lambda s, i: mb(s, i)[:2] + (np.zeros(6),), 2)\nprint(l, all((P[k] == P0[k]).all() for k in P), all(np.isfinite(v).all() for v in t.params.values()))']),
     dict(id='912', slug='rank-experiment-logs', title='Pick the Best Hyperparameters from Messy Logs', difficulty='medium', category='Practical Tuning', sol=LOGS,
      starter='def rank_configs(lines: list[str], min_seeds: int = 2) -> list[dict]:\n    pass\n',
      desc='Implement `rank_configs(lines, min_seeds)`, which reads the JSON-lines log of a hyperparameter sweep and ranks the configs.\n\n## Log lines\n\n- Start: `{"run": "a1", "config": {"lr": 0.1}, "seed": 0}`\n- Metric: `{"run": "a1", "step": 10, "val_loss": 2.5}` (the loss may be `NaN`, `Infinity` or `null`)\n- End: `{"run": "a1", "status": "done"}` or `"failed"`\n\n## Rules\n\n1. Skip lines that are not valid JSON objects (such as truncated lines) or have no `run`. Skip metric and end lines for a run that has not started.\n2. If a run name starts again, the new start replaces everything logged for it before. If a step is logged twice, the later line wins. If there are several end lines, the last one wins.\n3. A run counts only if its status is `done`, it has at least one metric, and the loss at its **highest step** is a finite number. Otherwise it crashed or diverged.\n4. The score of a run is its lowest finite loss over all steps.\n5. Configs are the same if they are equal as dicts (key order does not matter). If several counting runs have the same config and seed, use the one that started last.\n6. Drop configs with fewer than `min_seeds` different seeds.\n\nReturn a list of dicts with `config`, `mean`, `std` (population standard deviation of the scores over seeds) and `seeds` (sorted list), ordered by lowest `mean`. Break exact ties by `json.dumps(config, sort_keys=True)`.',
      why='Both configs have two seeds, and lr 0.1 has the lower mean of best losses.',
      tests=[LG + 'run("a", {"lr": 0.1}, 0, [(1, 2.0), (2, 1.0)]); run("b", {"lr": 0.1}, 1, [(1, 2.0), (2, 1.5)]); run("c", {"lr": 1}, 0, [(1, 3.0)]); run("d", {"lr": 1}, 1, [(1, 2.0)])\nshow(rank_configs(L))',
             LG + '''run("a", {"lr": 0.1, "wd": 0}, 0, [(1, 2.0), (2, 1.0), (3, 1.4)]); run("b", {"wd": 0, "lr": 0.1}, 1, [(1, 2.0), (2, 1.2)])
run("c", {"lr": 1, "wd": 0}, 0, [(1, 0.2), (2, float("nan"))]); run("d", {"lr": 1, "wd": 0}, 1, [(1, 0.3)]); run("e", {"lr": 1, "wd": 0}, 2, [(1, 0.1)], "failed"); run("f", {"lr": 1, "wd": 0}, 3, [(1, 0.1)], None)
L += ['{"run": "a", "step": 4, "val_lo', "", "[1, 2]", "null", '{"step": 1, "val_loss": 0.0}', '{"run": "ghost", "step": 1, "val_loss": 0.0}', '{"run": "ghost", "status": "done"}']
show(rank_configs(L)); show(rank_configs(L, 1))''',
             LG + '''run("a", {"x": 9}, 7, [(1, 0.5), (2, 0.4)]); run("a", {"x": 1}, 0, [(1, 0.9)]); run("b", {"x": 1}, 1, [(1, 0.1), (1, 0.7)]); run("c", {"x": 1}, 1, [(1, 0.8)]); run("c2", {"x": 1}, 1, [(1, 0.01)], "failed"); run("c3", {"x": 1}, 2, [(1, 0.02)]); L.append(json.dumps({"run": "c3", "status": "failed"}))
run("d", {"x": 2}, 5, [(2, 0.6), (1, None)]); run("e", {"x": 2}, 3, [(1, float("inf")), (2, 0.8)]); run("f", {"x": 3}, 5, [(1, 0.6)]); run("g", {"x": 3}, 3, [(1, 0.8)]); L.append(json.dumps({"run": "g", "status": "failed"})); L.append(json.dumps({"run": "g", "status": "done"}))
show(rank_configs(L))''',
             'print(rank_configs([]), rank_configs(["oops"], 1))']),
     dict(id='913', slug='prepare-lm-dataset', title='Prepare a Language-Model Dataset', difficulty='medium', category='Practical GPT', sol=DATA,
      starter='import numpy as np\n\ndef prepare_dataset(docs: list[str], encode, eos: int, block_size: int, val_fraction: float) -> dict:\n    pass\n',
      desc='Implement `prepare_dataset(docs, encode, eos, block_size, val_fraction)`, which turns raw documents into training arrays.\n\n1. Clean each document: replace every run of whitespace with one space and strip the ends (like `" ".join(doc.split())`). Drop empty documents and exact duplicates of an earlier cleaned document.\n2. Assign each cleaned document to a split by its content, so the split never changes when documents are added or reordered: `h = int(sha256(doc as UTF-8).hexdigest(), 16) % 1000`; it goes to `val` if `h < round(val_fraction * 1000)`, otherwise to `train`.\n3. For each split, concatenate `encode(doc) + [eos]` over its documents in order.\n4. Cut each stream into rows: row r has `x = stream[r*block_size : (r+1)*block_size]` and `y` = the same window shifted by one. Keep only rows where both are complete.\n5. `mask` is 0 where `x == eos` (the next token belongs to an unrelated document) and 1 elsewhere.\n\nReturn `{"train": {"x", "y", "mask"}, "val": {"x", "y", "mask"}}` as int64 arrays of shape (rows, block_size); with no rows the shape is (0, block_size).',
      why='The duplicate is dropped, and the target after the eos token (0) is masked.',
      tests=['e = lambda s: [ord(c) - 96 if c != " " else 27 for c in s]\nfor k, v in prepare_dataset(["ab  c", " ab c\\n", "", "de"], e, 0, 3, 0.0).items(): print(k, v["x"].tolist(), v["y"].tolist(), v["mask"].tolist(), v["x"].shape)',
             'e = lambda s: list(s.encode())\nD = [f"document {i * i % 17}  number\\t{i % 13}" for i in range(60)]\no = prepare_dataset(D, e, 256, 16, 0.25)\nfor k in ("train", "val"): v = o[k]; print(k, v["x"].shape, str(v["x"].dtype), int(v["x"].sum()), int((v["y"] * v["mask"]).sum()), int(v["mask"].sum()), v["x"][-1].tolist())',
             'e = lambda s: list(s.encode())\nD = [f"text {i}" for i in range(30)]\nf = lambda d: {bytes(r).decode() for r in " ".join(d)}\na = prepare_dataset(D, e, 0, 1, 0.3); b = prepare_dataset(D[::-1] + ["new one"], e, 0, 1, 0.3)\ng = lambda o, k: sorted(bytes(o[k]["x"].ravel().tolist()).split(b"\\0"))\nprint(len(g(a, "val")), set(g(a, "val")[1:]) - set(g(b, "val")) , set(g(a, "val")) & set(g(a, "train")))'.replace('f = lambda d: {bytes(r).decode() for r in " ".join(d)}\n', ''),
             'e = lambda s: list(range(1, len(s) + 1))\nfor n in (3, 4, 5): o = prepare_dataset(["abcd"], e, 9, n, 0.0)["train"]; print(o["x"].tolist(), o["y"].tolist(), o["x"].shape)'])]
    mutants = {'909': [('min(int((c <= u).sum()), len(order) - 1)', '-1'), ('kind="stable"', 'kind="stable")[::1]; order = np.lexsort((-np.arange(len(z)), -z)'), ('p[:n] / p[:n].sum()', 'p[:n]'), ('>= top_p)) + 1', '>= top_p))'), ('params["wpe"][n0:n0 + T]', 'params["wpe"][:T]'), ('_softmax(z[order] / temperature)', '_softmax(z[order])'), ('np.concatenate([cache[i][1], v], 1)', 'np.concatenate([v, cache[i][1]], 1)')],
     '910': BUGS[:3] + BUGS[4:], '911': [('g[k] / n', 'g[k] / c["accum"]'), ('n = max(n, 1)', 'pass'), ('self.step = int(z["step"])', 'pass'), ('("p", self.params), ("m", self.m), ("v", self.v)):\n', '("p", self.params), ("m", self.m)):\n'), ('with open(path, "wb") as f:\n            np.savez(f', 'if 1:\n            np.savez(path')],
     '912': [('runs.pop(e["run"], None)', 'if e["run"] in runs: continue'), ('ok(q["loss"][max(q["loss"])])', 'True'), ('q["status"] == "done" and ', ''), ('sort_keys=True), q["seed"]', 'sort_keys=False), q["seed"]'), ('/ len(v)), "seeds"', '/ max(1, len(v) - 1)), "seeds"'), ('min(v for v in q["loss"].values() if ok(v))', 'q["loss"][max(q["loss"])]'), ('except ValueError', 'except KeyError'), ('q["status"] = e["status"]', 'q["status"] = q["status"] or e["status"]')],
     '913': [('or d in seen', ''), ('(x != eos)', '(y != eos)'), ('(len(t) - 1) // block_size', 'len(t) // block_size - 1'), ('h < round', 'h <= -1 + 0 * round'), ('+ [eos]', ''), ('" ".join(d.split())', 'd.strip()')]}
    return probs, mutants
