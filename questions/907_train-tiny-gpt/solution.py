def bpe_train(text, num_merges):
    ids = list(text.encode("utf-8")); merges = []
    for k in range(num_merges):
        counts = {}
        for p in zip(ids, ids[1:]):
            counts[p] = counts.get(p, 0) + 1
        if not counts:
            break
        best = min(counts, key=lambda p: (-counts[p], p))
        if counts[best] < 2:
            break
        merges.append(best)
        ids = _merge(ids, best, 256 + k)
    return merges

def _merge(ids, pair, new):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new); i += 2
        else:
            out.append(ids[i]); i += 1
    return out

def bpe_encode(text, merges):
    ids = list(text.encode("utf-8"))
    for k, pair in enumerate(merges):
        ids = _merge(ids, tuple(pair), 256 + k)
    return ids

def bpe_decode(ids, merges):
    vocab = {i: bytes([i]) for i in range(256)}
    for k, (a, b) in enumerate(merges):
        vocab[256 + k] = vocab[a] + vocab[b]
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")

import numpy as np
_A = np.sqrt(2 / np.pi)

def _gelu(x):
    return 0.5 * x * (1 + np.tanh(_A * (x + 0.044715 * x ** 3)))

def _ln(x, g, b):
    c = x - x.mean(-1, keepdims=True)
    s = 1 / np.sqrt((c ** 2).mean(-1, keepdims=True) + 1e-5)
    n = c * s
    return n * g + b, (n, s, g)

def _softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

def _block(x, p, n_head):
    B, T, C = x.shape; D = C // n_head
    h, c1 = _ln(x, p["ln1_g"], p["ln1_b"])
    q, k, v = [t.reshape(B, T, n_head, D).transpose(0, 2, 1, 3) for t in np.split(h @ p["W_qkv"], 3, axis=-1)]
    s = q @ k.transpose(0, 1, 3, 2) / np.sqrt(D)
    a = _softmax(np.where(np.tril(np.ones((T, T), bool)), s, -np.inf))
    y = (a @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
    x = x + y @ p["W_o"]
    h2, c2 = _ln(x, p["ln2_g"], p["ln2_b"])
    u = h2 @ p["W_1"] + p["b_1"]; m = _gelu(u)
    return x + m @ p["W_2"] + p["b_2"], (h, c1, q, k, v, a, y, h2, c2, u, m)

def _ln_back(d, c):
    n, s, g = c; e = d * g
    return s * (e - e.mean(-1, keepdims=True) - n * (e * n).mean(-1, keepdims=True)), (d * n).sum((0, 1)), d.sum((0, 1))

def _outer(a, b):
    return a.reshape(-1, a.shape[-1]).T @ b.reshape(-1, b.shape[-1])

def _block_back(d, p, c, g, n_head):
    h, c1, q, k, v, a, y, h2, c2, u, m = c
    B, T, C = d.shape; D = C // n_head
    g["W_2"] += _outer(m, d); g["b_2"] += d.sum((0, 1))
    t = np.tanh(_A * (u + 0.044715 * u ** 3))
    du = (d @ p["W_2"].T) * (0.5 * (1 + t) + 0.5 * u * (1 - t ** 2) * _A * (1 + 3 * 0.044715 * u ** 2))
    g["W_1"] += _outer(h2, du); g["b_1"] += du.sum((0, 1))
    dx, gg, gb = _ln_back(du @ p["W_1"].T, c2); g["ln2_g"] += gg; g["ln2_b"] += gb
    d = d + dx
    g["W_o"] += _outer(y, d)
    dy = (d @ p["W_o"].T).reshape(B, T, n_head, D).transpose(0, 2, 1, 3)
    dv = a.transpose(0, 1, 3, 2) @ dy
    da = dy @ v.transpose(0, 1, 3, 2)
    ds = a * (da - (da * a).sum(-1, keepdims=True)) / np.sqrt(D)
    dq, dk = ds @ k, ds.transpose(0, 1, 3, 2) @ q
    dh = np.concatenate([z.transpose(0, 2, 1, 3).reshape(B, T, C) for z in (dq, dk, dv)], -1)
    g["W_qkv"] += _outer(h, dh)
    dx, gg, gb = _ln_back(dh @ p["W_qkv"].T, c1); g["ln1_g"] += gg; g["ln1_b"] += gb
    return d + dx

def gpt_loss_and_grads(idx, targets, params, n_head, n_loops=1):
    idx, targets = np.asarray(idx), np.asarray(targets); B, T = idx.shape
    g = {k: np.zeros_like(v, dtype=float) for k, v in params.items() if k != "blocks"}
    g["blocks"] = [{k: np.zeros_like(v, dtype=float) for k, v in p.items()} for p in params["blocks"]]
    x = params["wte"][idx] + params["wpe"][:T]; tape = []
    for _ in range(n_loops):
        for j, p in enumerate(params["blocks"]):
            x, c = _block(x, p, n_head); tape.append((j, c))
    f, cf = _ln(x, params["ln_f_g"], params["ln_f_b"])
    pr = _softmax(f @ params["wte"].T)
    b, t = np.arange(B)[:, None], np.arange(T)[None]
    loss = float(-np.log(pr[b, t, targets]).mean())
    pr[b, t, targets] -= 1; pr /= B * T
    g["wte"] += _outer(pr, f)
    d, g["ln_f_g"], g["ln_f_b"] = _ln_back(pr @ params["wte"], cf)
    for j, c in reversed(tape):
        d = _block_back(d, params["blocks"][j], c, g["blocks"][j], n_head)
    np.add.at(g["wte"], idx, d); g["wpe"][:T] += d.sum(0)
    return loss, g


def lr_at(step, cfg):
    w, n = cfg["warmup"], cfg["steps"]
    if step < w:
        return cfg["lr_max"] * (step + 1) / w
    return cfg["lr_min"] + 0.5 * (cfg["lr_max"] - cfg["lr_min"]) * (1 + np.cos(np.pi * (step - w) / max(1, n - w)))

def get_batch(tokens, step, batch_size, block_size):
    tokens = np.asarray(tokens)
    s = [((step * batch_size + i) * block_size) % (len(tokens) - block_size) for i in range(batch_size)]
    return np.stack([tokens[j:j + block_size] for j in s]), np.stack([tokens[j + 1:j + block_size + 1] for j in s])

def train(params, loss_and_grads, tokens, cfg):
    p = {k: np.array(v, dtype=float) for k, v in params.items()}
    m = {k: np.zeros_like(v) for k, v in p.items()}; v2 = {k: np.zeros_like(v) for k, v in p.items()}
    b1, b2 = cfg["betas"]; losses = []
    for t in range(cfg["steps"]):
        x, y = get_batch(tokens, t, cfg["batch_size"], cfg["block_size"])
        loss, g = loss_and_grads(p, x, y); losses.append(float(loss))
        norm = np.sqrt(sum((g[k] ** 2).sum() for k in p))
        sc = cfg["clip"] / norm if norm > cfg["clip"] else 1.0
        lr = lr_at(t, cfg)
        for k in p:
            gr = g[k] * sc
            m[k] = b1 * m[k] + (1 - b1) * gr; v2[k] = b2 * v2[k] + (1 - b2) * gr ** 2
            wd = cfg["weight_decay"] if p[k].ndim >= 2 else 0.0
            p[k] = p[k] - lr * wd * p[k] - lr * (m[k] / (1 - b1 ** (t + 1))) / (np.sqrt(v2[k] / (1 - b2 ** (t + 1))) + cfg["eps"])
    return p, losses

def init_params(V, T, C, n_layer):
    k = [0]
    def w(*shape):
        k[0] += 1
        return 0.1 * np.sin(np.arange(1, int(np.prod(shape)) + 1) ** 2 * 0.37 + k[0]).reshape(shape)
    P = {"wte": w(V, C), "wpe": w(T, C), "blocks": []}
    for _ in range(n_layer):
        P["blocks"].append({"ln1_g": np.ones(C), "ln1_b": np.zeros(C), "W_qkv": w(C, 3 * C), "W_o": w(C, C), "ln2_g": np.ones(C), "ln2_b": np.zeros(C),
                            "W_1": w(C, 4 * C), "b_1": np.zeros(4 * C), "W_2": w(4 * C, C), "b_2": np.zeros(C)})
    P["ln_f_g"], P["ln_f_b"] = np.ones(C), np.zeros(C)
    return P

def _flat(P):
    d = {k: v for k, v in P.items() if k != "blocks"}
    for i, b in enumerate(P["blocks"]):
        d.update({f"{i}/{k}": v for k, v in b.items()})
    return d

def _tree(d, n):
    P = {k: v for k, v in d.items() if "/" not in k}
    P["blocks"] = [{k.split("/")[1]: v for k, v in d.items() if k.startswith(f"{i}/")} for i in range(n)]
    return P

def train_tiny_gpt(text, prompt, n_new, cfg):
    merges = bpe_train(text, cfg["num_merges"]); tokens = bpe_encode(text, merges); n = cfg["n_layer"]
    P = init_params(256 + len(merges), cfg["block_size"], cfg["n_embd"], n)
    def f(d, x, y):
        loss, g = gpt_loss_and_grads(x, y, _tree(d, n), cfg["n_head"], cfg["n_loops"])
        return loss, _flat(g)
    d, losses = train(_flat(P), f, tokens, cfg); P = _tree(d, n)
    ids = bpe_encode(prompt, merges)
    for _ in range(n_new):
        c = np.array([ids[-cfg["block_size"]:]]); x = P["wte"][c] + P["wpe"][:c.shape[1]]
        for _l in range(cfg["n_loops"]):
            for p in P["blocks"]:
                x, _c = _block(x, p, cfg["n_head"])
        ids.append(int(np.argmax((_ln(x, P["ln_f_g"], P["ln_f_b"])[0] @ P["wte"].T)[0, -1])))
    return {"losses": losses, "text": bpe_decode(ids, merges), "n_tokens": len(tokens)}
