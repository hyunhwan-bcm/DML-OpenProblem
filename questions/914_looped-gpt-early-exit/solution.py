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

def _loops(idx, params, n_head, n_loops):
    """Per loop: normalized hidden states and exit gates; then the exit probabilities (n_loops, B, T)."""
    idx = np.asarray(idx)
    x = params["wte"][idx] + params["wpe"][:idx.shape[1]]; hs, ps = [], []
    left = np.ones(idx.shape)
    for t in range(n_loops):
        for p in params["blocks"]:
            x, _c = _block(x, p, n_head)
        x = _ln(x, params["ln_f_g"], params["ln_f_b"])[0]
        lam = 1 / (1 + np.exp(-np.clip(x @ params["gate_w"] + params["gate_b"], -700, 700)))
        if t == n_loops - 1:
            lam = np.ones_like(lam)
        hs.append(x); ps.append(left * lam); left = left * (1 - lam)
    return np.stack(hs), np.stack(ps)

def looped_loss(idx, targets, params, n_head, n_loops, beta):
    hs, ps = _loops(idx, params, n_head, n_loops)
    z = hs @ params["wte"].T; z = z - z.max(-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    B, T = np.shape(idx)
    ce = -logp[:, np.arange(B)[:, None], np.arange(T)[None], np.asarray(targets)]
    ent = -(ps * np.log(np.where(ps > 0, ps, 1.0))).sum(0)
    return {"loss": float(((ps * ce).sum(0) - beta * ent).mean()), "loop_losses": [float(c.mean()) for c in ce], "exit_probs": ps}

def early_exit(idx, params, n_head, n_loops, q):
    hs, ps = _loops(idx, params, n_head, n_loops)
    done = np.cumsum(ps, 0) >= q; done[-1] = True
    t = done.argmax(0)
    B, T = t.shape
    return hs[t, np.arange(B)[:, None], np.arange(T)[None]] @ params["wte"].T, t + 1
