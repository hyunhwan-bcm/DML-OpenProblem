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

def recurrent_forward(idx, params, n_head, max_loops, state, tol=0.0):
    idx = np.asarray(idx)
    e = params["wte"][idx] + params["wpe"][:idx.shape[1]]
    for p in params["prelude"]:
        e, _c = _block(e, p, n_head)
    s = np.array(state, dtype=float); n = 0
    while n < max_loops:
        x = np.concatenate([s, e], -1) @ params["W_adapt"]
        for p in params["core"]:
            x, _c = _block(x, p, n_head)
        change = (np.linalg.norm(x - s, axis=-1) / np.linalg.norm(x, axis=-1)).max()
        s = x; n += 1
        if change < tol:
            break
    x = _ln(s, params["ln_f_g"], params["ln_f_b"])[0]
    for p in params["coda"]:
        x, _c = _block(x, p, n_head)
    return _ln(x, params["ln_f_g"], params["ln_f_b"])[0] @ params["wte"].T, n
