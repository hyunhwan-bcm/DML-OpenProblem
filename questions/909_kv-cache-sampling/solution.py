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
