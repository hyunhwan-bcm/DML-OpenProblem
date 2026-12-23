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
