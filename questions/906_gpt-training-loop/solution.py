import numpy as np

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
