"""Builds questions/901-915 (same format as the Deep-ML repo). Expected outputs come from the reference solutions,
which verify.py checks independently (PyTorch, hand-worked cases, mutants)."""
import io, json, contextlib, shutil
from pathlib import Path
H = Path(__file__).resolve().parent; Q = H.parent.parent / 'questions' if H.parent.name == 'utils' else H / 'questions'

BPE = '''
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
'''
CODEC = '''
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
'''
MERGE = BPE[BPE.index('def _merge'):]
FWD = '''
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
'''
BLOCK = FWD + '''
def transformer_block(x, p, n_head):
    return _block(np.asarray(x, float), p, n_head)[0]
'''
GPT = FWD + '''
def gpt_forward(idx, params, n_head, n_loops=1):
    idx = np.asarray(idx)
    x = params["wte"][idx] + params["wpe"][:idx.shape[1]]
    for _ in range(n_loops):
        for p in params["blocks"]:
            x, _c = _block(x, p, n_head)
    return _ln(x, params["ln_f_g"], params["ln_f_b"])[0] @ params["wte"].T
'''
GRAD = FWD + '''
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
'''
TRAIN = '''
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
'''
E2E = BPE + CODEC + GRAD + TRAIN.replace('import numpy as np\n', '') + '''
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
'''
TUNE = '''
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
'''
PARAMS = '''`params` is a dict of NumPy arrays (V = vocabulary size, C = model width, L = maximum length):

- `wte` (V, C) token embeddings, `wpe` (L, C) position embeddings, `ln_f_g` and `ln_f_b` (C,) final LayerNorm gain and bias
- `blocks`: a list of dicts, each with `ln1_g`, `ln1_b`, `ln2_g`, `ln2_b` (C,), `W_qkv` (C, 3C), `W_o` (C, C), `W_1` (C, 4C), `b_1` (4C,), `W_2` (4C, C), `b_2` (C,)
'''
BLOCKSPEC = '''One pre-norm block maps `x` of shape (B, T, C) to the same shape:

1. `h = LN(x; ln1_g, ln1_b)`. `h @ W_qkv` is split along the last axis into Q, K, V, in that order, each (B, T, C). Each is split into `n_head` heads of size D = C / n_head: head j takes columns j*D to (j+1)*D.
2. Attention weights are `softmax(Q K^T / sqrt(D))` with a causal mask: position t only attends to positions <= t. The heads are concatenated in order and multiplied by `W_o`. `x = x + result`.
3. `h2 = LN(x; ln2_g, ln2_b)`, then `x = x + gelu(h2 @ W_1 + b_1) @ W_2 + b_2`.

`LN(x; g, b) = g * (x - mean) / sqrt(var + 1e-5) + b` over the last axis, with the population variance (divide by C). `gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x**3)))`. There is no dropout. Use float64.
'''
LOOP = '''`x = wte[idx] + wpe[0..T-1]`. Then the whole list of blocks is applied in order, and that is repeated `n_loops` times with the same weights (a looped transformer; `n_loops=1` is an ordinary GPT). Finally `logits = LN(x; ln_f_g, ln_f_b) @ wte.T` (tied output weights, no bias).
'''
BPESPEC = '''Start from the UTF-8 bytes of the text (ids 0-255). Repeat up to `num_merges` times:

1. Count every adjacent pair of ids. Overlapping pairs all count, so `[97, 97, 97]` contains the pair (97, 97) twice.
2. Pick the pair with the highest count. Break ties by the smallest pair in tuple order (first id, then second id).
3. Stop early if there is no pair or the highest count is below 2.
4. The k-th merge (from 0) creates id 256 + k. Replace the pair from left to right without overlap, so `[97, 97, 97]` becomes `[256, 97]`.

The text is not split into words first.
'''
TRAINSPEC = '''For step t = 0 .. steps-1:

1. **Batch.** Row i (0 .. batch_size-1) starts at `s = ((t * batch_size + i) * block_size) % (len(tokens) - block_size)`. `x[i] = tokens[s : s+block_size]`, `y[i] = tokens[s+1 : s+block_size+1]`.
2. **Loss and gradients** at the current parameters. Record the loss (before the update).
3. **Clipping.** If the global L2 norm over all gradients is greater than `clip`, multiply every gradient by `clip / norm`.
4. **Learning rate.** If t < warmup: `lr_max * (t+1) / warmup`. Otherwise `lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(pi * (t - warmup) / max(1, steps - warmup)))`.
5. **AdamW.** Moments start at 0, with bias correction using t+1. `p = p - lr * weight_decay * p - lr * m_hat / (sqrt(v_hat) + eps)`, where both terms use the old p. Weight decay applies only to arrays with 2 or more dimensions.

`cfg` keys: `steps, batch_size, block_size, lr_max, lr_min, warmup, betas, eps, weight_decay, clip`.
'''
MK = '''import numpy as np
def W(k, *s): return 0.5 * np.sin(np.arange(1, int(np.prod(s)) + 1) ** 2 * 0.37 + k).reshape(s)
def blk(k, C): return {"ln1_g": 1 + W(k, C), "ln1_b": W(k+1, C), "W_qkv": W(k+2, C, 3*C), "W_o": W(k+3, C, C), "ln2_g": 1 + W(k+4, C), "ln2_b": W(k+5, C), "W_1": W(k+6, C, 4*C), "b_1": W(k+7, 4*C), "W_2": W(k+8, 4*C, C), "b_2": W(k+9, C)}
def gpt(V, L, C, n): return {"wte": W(1, V, C), "wpe": W(2, L, C), "ln_f_g": 1 + W(3, C), "ln_f_b": W(4, C), "blocks": [blk(10 * i + 5, C) for i in range(n)]}
'''
BIGRAM = '''import numpy as np
def lg(p, x, y):
    x, y = x.ravel(), y.ravel(); z = p["W"][x] + p["b"]; e = np.exp(z - z.max(1, keepdims=True)); q = e / e.sum(1, keepdims=True)
    loss = -np.log(q[np.arange(len(x)), y]).mean(); q[np.arange(len(x)), y] -= 1; q /= len(x)
    g = np.zeros_like(p["W"]); np.add.at(g, x, q); return loss, {"W": g, "b": q.sum(0)}
P = {"W": 0.5 * np.sin(np.arange(25.) ** 2).reshape(5, 5), "b": 0.5 * np.cos(np.arange(5.))}
tok = [(i * i + i // 3) % 5 for i in range(41)]
cfg = dict(steps=30, batch_size=2, block_size=4, lr_max=0.1, lr_min=0.01, warmup=5, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.1, clip=0.5)
'''
SIM = '''def ev(c, b): return (c["lr"] - 0.3) ** 2 + 0.1 * c["wd"] + 1.0 / b
'''
E2ECFG = '''cfg = dict(num_merges=12, n_layer=1, n_loops=2, n_head=2, n_embd=16, steps=60, batch_size=4, block_size=8, lr_max=0.02, lr_min=0.002, warmup=5, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.01, clip=1.0)
text = "the cat sat on the mat. the dog sat on the log. " * 6
'''
def r(e, n=4): return f'print(np.round({e}, {n}).tolist())'

PROBLEMS = [
 dict(id='901', slug='bpe-train', title='Train a Byte-Level BPE Tokenizer', difficulty='medium', category='GPT',
  desc='Implement `bpe_train(text, num_merges)`, which learns byte-pair-encoding merges and returns them as a list of `(id, id)` tuples in the order they were learned.\n\n' + BPESPEC,
  starter='def bpe_train(text: str, num_merges: int) -> list[tuple[int, int]]:\n    pass\n', sol=BPE,
  why='"ab" occurs 3 times and is merged first into 256. Then (256, 32) and (32, 256) both occur 2 times, and (32, 256) is the smaller tuple. After that no pair occurs twice.',
  tests=['print(bpe_train("ab ab ab", 5))', 'print(bpe_train("aaaa aaa aa", 3))', 'print(bpe_train("low lower lowest newer newest wider", 10))', 'print(bpe_train("한국어 한국말 한국", 8))',
         'print(bpe_train("", 3), bpe_train("a", 3), bpe_train("abc", 3), bpe_train("abab", 0))', 'print(bpe_train("zyzy abab zyzy abab", 4))',
         't = "".join(chr(97 + (i * i + i // 7) % 11) for i in range(3000))\nm = bpe_train(t, 60)\nprint(len(m), m[:8], m[-4:])']),
 dict(id='902', slug='bpe-encode-decode', title='BPE Encode and Decode', difficulty='medium', category='GPT',
  desc='Implement `bpe_encode(text, merges)` and `bpe_decode(ids, merges)` for a byte-level BPE tokenizer.\n\n`merges` is a list of id pairs; the k-th merge (from 0) creates id 256 + k. To encode, start from the UTF-8 bytes and apply the merges in order, k = 0, 1, 2, ..., each time replacing every occurrence of the pair from left to right without overlap. To decode, concatenate the bytes of all ids and decode them as UTF-8 with `errors="replace"`.',
  starter='def bpe_encode(text: str, merges: list[tuple[int, int]]) -> list[int]:\n    pass\n\ndef bpe_decode(ids: list[int], merges: list[tuple[int, int]]) -> str:\n    pass\n', sol=MERGE + CODEC,
  why='"ab" becomes 256, then (256, 256) becomes 257.',
  tests=['print(bpe_encode("ababab", [(97, 98), (256, 256)]))', 'print(bpe_encode("aaaaa", [(97, 97), (256, 256), (257, 97)]))', 'print(repr(bpe_decode([257, 256, 33], [(97, 98), (256, 99)])))',
         'M = [(98, 99), (97, 98), (97, 256)]\nprint(bpe_encode("abc ab bc", M), bpe_encode("", M), repr(bpe_decode([], M)))', 'M = [(237, 149), (256, 156)]\ns = "한국 한 é🙂"\ne = bpe_encode(s, M)\nprint(e, bpe_decode(e, M) == s)',
         'print(ascii(bpe_decode([97, 237, 149, 98], [])))']),
 dict(id='903', slug='gpt-transformer-block', title='GPT Transformer Block', difficulty='medium', category='GPT',
  desc='Implement `transformer_block(x, p, n_head)`, the forward pass of one GPT-2 style block.\n\n' + BLOCKSPEC + '\n`p` is a dict with `ln1_g`, `ln1_b`, `ln2_g`, `ln2_b` (C,), `W_qkv` (C, 3C), `W_o` (C, C), `W_1` (C, 4C), `b_1` (4C,), `W_2` (4C, C), `b_2` (C,). Do not modify the inputs.',
  starter='import numpy as np\n\ndef transformer_block(x: np.ndarray, p: dict, n_head: int) -> np.ndarray:\n    pass\n', sol=BLOCK,
  why='With W_o and W_2 equal to zero, only the residual path and b_2 remain.',
  tests=[MK + 'p = blk(5, 4); p["W_o"] = np.zeros((4, 4)); p["W_2"] = np.zeros((16, 4)); p["b_2"] = np.array([0., 1., 0., -1.])\n' + r('transformer_block(np.ones((1, 2, 4)), p, 2)'),
         MK + r('transformer_block(W(3, 1, 3, 4), blk(5, 4), 1)'), MK + r('transformer_block(3 * W(3, 2, 4, 6), blk(7, 6), 3)'),
         MK + 'x = W(3, 1, 5, 8); a = transformer_block(x, blk(5, 8), 2); z = x.copy(); z[0, 3:] += 5; b = transformer_block(z, blk(5, 8), 2)\nprint(np.allclose(a[0, :3], b[0, :3]), np.allclose(a[0, 3:], b[0, 3:]))',
         MK + 'x = W(3, 1, 3, 4); p = blk(5, 4); p["W_qkv"] = p["W_qkv"] * 2000\n' + r('transformer_block(x, p, 2)'), MK + r('transformer_block(0.004 * W(3, 1, 3, 4), dict(blk(5, 4), ln1_b=np.zeros(4), b_2=np.zeros(4)), 2)')]),
 dict(id='904', slug='looped-gpt-forward', title='Looped GPT Forward Pass', difficulty='hard', category='GPT',
  desc='Implement `gpt_forward(idx, params, n_head, n_loops)`. It takes integer ids of shape (B, T) and returns logits of shape (B, T, V).\n\n' + LOOP + '\n' + PARAMS + '\n## Block\n\n' + BLOCKSPEC,
  starter='import numpy as np\n\ndef gpt_forward(idx: np.ndarray, params: dict, n_head: int, n_loops: int = 1) -> np.ndarray:\n    pass\n', sol=GPT,
  why='With no blocks, the logits are the normalized embeddings times wte.T.',
  tests=[MK + r('gpt_forward(np.array([[0, 2]]), gpt(3, 4, 4, 0), 2, 1)'), MK + r('gpt_forward(np.array([[1, 4, 2]]), gpt(5, 6, 4, 2), 2, 1)'), MK + r('gpt_forward(np.array([[1, 4, 2], [0, 0, 3]]), gpt(5, 6, 4, 2), 2, 3)'),
         MK + 'P = gpt(5, 6, 4, 1); Q2 = dict(P, blocks=P["blocks"] * 3); i = np.array([[3, 1, 0, 2]])\nprint(np.allclose(gpt_forward(i, P, 1, 3), gpt_forward(i, Q2, 1, 1)), gpt_forward(i, P, 1, 3).shape)',
         MK + 'P = gpt(5, 6, 4, 2); a = gpt_forward(np.array([[3, 1, 0, 2]]), P, 2, 2); b = gpt_forward(np.array([[3, 1, 4, 4]]), P, 2, 2)\nprint(np.allclose(a[0, :2], b[0, :2]), np.allclose(a[0, 2:], b[0, 2:]))']),
 dict(id='905', slug='looped-gpt-backprop', title='Looped GPT Loss and Gradients', difficulty='hard', category='GPT',
  desc='Implement `gpt_loss_and_grads(idx, targets, params, n_head, n_loops)` with NumPy only. Return `(loss, grads)`: `loss` is a float, the mean cross-entropy over all B*T positions, and `grads` has exactly the same structure and shapes as `params`. Compute the gradients analytically (finite differences are too inaccurate for the tests). Do not modify the inputs.\n\nLooped blocks reuse their weights, so their gradients add up over the loops. `wte` is used for both input and output, so its gradient has two parts.\n\n## Model\n\n' + LOOP + '\n' + PARAMS + '\n## Block\n\n' + BLOCKSPEC,
  starter='import numpy as np\n\ndef gpt_loss_and_grads(idx: np.ndarray, targets: np.ndarray, params: dict, n_head: int, n_loops: int = 1) -> tuple[float, dict]:\n    pass\n', sol=GRAD,
  why='The loss is the mean cross-entropy, and with no blocks only the embeddings and the final LayerNorm have gradients.',
  tests=[MK + 'l, g = gpt_loss_and_grads(np.array([[0, 2]]), np.array([[2, 1]]), gpt(3, 4, 4, 0), 2, 1)\nprint(round(l, 4), np.round(g["ln_f_g"], 4).tolist(), sorted(g))'] + [
         MK + f'l, g = gpt_loss_and_grads(np.array({i}), np.array({t}), gpt(5, 6, 4, {n}), {h}, {lo})\nprint(round(l, 4))\nfor k in ("wte", "wpe", "ln_f_g", "ln_f_b"): print(k, np.round(100 * g[k], 3).tolist())' for i, t, n, h, lo in [('[[1, 4, 2]]', '[[4, 2, 0]]', 1, 1, 1), ('[[1, 4, 2], [0, 0, 3]]', '[[4, 2, 2], [0, 3, 1]]', 2, 2, 3)]] + [
         MK + 'l, g = gpt_loss_and_grads(np.array([[1, 4, 2], [0, 0, 3]]), np.array([[4, 2, 2], [0, 3, 1]]), gpt(5, 6, 4, 2), 2, 2)\nfor b in g["blocks"]:\n    for k in sorted(b): print(k, b[k].shape, round(1000 * float(np.sqrt((b[k] ** 2).sum())), 3), round(1000 * float((b[k].ravel() * np.cos(np.arange(b[k].size))).sum()), 3))',
         MK + '''P = gpt(5, 6, 4, 1); i, t = np.array([[3, 1, 0, 2]]), np.array([[1, 0, 2, 2]]); _, g = gpt_loss_and_grads(i, t, P, 2, 2); worst = 0
for d, gd in [(P, g), (P["blocks"][0], g["blocks"][0])]:
    for k in d:
        if k == "blocks": continue
        for j in range(0, d[k].size, 7):
            v = d[k].flat[j]; e = 1e-5; d[k].flat[j] = v + e; a = gpt_loss_and_grads(i, t, P, 2, 2)[0]; d[k].flat[j] = v - e; b = gpt_loss_and_grads(i, t, P, 2, 2)[0]; d[k].flat[j] = v
            worst = max(worst, abs((a - b) / (2 * e) - gd[k].flat[j]))
print(worst < 1e-6)''']),
 dict(id='906', slug='gpt-training-loop', title='Training Loop with AdamW, Warmup, Cosine Decay and Clipping', difficulty='hard', category='GPT',
  desc='Implement a deterministic language-model training loop.\n\n- `lr_at(step, cfg)` returns the learning rate for a step.\n- `get_batch(tokens, step, batch_size, block_size)` returns `(x, y)`, two integer arrays of shape (batch_size, block_size).\n- `train(params, loss_and_grads, tokens, cfg)` returns `(new_params, losses)`. `params` is a flat dict of arrays, `loss_and_grads(params, x, y)` returns `(loss, grads)` with the same keys, and `losses` is a list of floats. Do not modify `params`.\n\n' + TRAINSPEC,
  starter='import numpy as np\n\ndef lr_at(step: int, cfg: dict) -> float:\n    pass\n\ndef get_batch(tokens, step: int, batch_size: int, block_size: int):\n    pass\n\ndef train(params: dict, loss_and_grads, tokens, cfg: dict):\n    pass\n', sol=TRAIN,
  why='Warmup rises linearly to lr_max, then the cosine starts at lr_max.',
  tests=['c = dict(steps=10, warmup=4, lr_max=1.0, lr_min=0.1)\nprint([round(float(lr_at(t, c)), 4) for t in range(10)])', 'for t in (0, 1, 2):\n    x, y = get_batch(list(range(10)), t, 2, 4); print(x.tolist(), y.tolist())',
         'c = dict(steps=3, warmup=0, lr_max=1.0, lr_min=0.0)\nprint([round(float(lr_at(t, c)), 4) for t in range(3)])',
         BIGRAM + 'q, l = train(P, lg, tok, cfg)\nprint(len(l), np.round(l, 4).tolist())', BIGRAM + 'q, l = train(P, lg, tok, cfg)\nprint(np.round(q["W"], 4).tolist(), np.round(q["b"], 4).tolist())',
         BIGRAM + 'P0 = {k: v.copy() for k, v in P.items()}; cfg.update(clip=1e9, weight_decay=0.5, steps=12)\na = train(P, lg, tok, cfg); b = train(P, lg, tok, cfg)\nprint(a[1] == b[1], all((P[k] == P0[k]).all() for k in P), np.round(a[0]["W"], 4).tolist(), np.round(a[0]["b"], 4).tolist())', BIGRAM + 'cfg.update(clip=0.12, betas=(0.5, 0.6))\nq, l = train(P, lg, tok, cfg)\nprint(np.round(l, 4).tolist(), np.round(q["b"], 4).tolist())']),
 dict(id='907', slug='train-tiny-gpt', title='Train a Tiny Looped GPT End to End', difficulty='hard', category='GPT',
  desc='Implement `train_tiny_gpt(text, prompt, n_new, cfg)` with NumPy only: train a BPE tokenizer on `text`, train a looped GPT on the encoded text, then continue `prompt` greedily.\n\nReturn a dict with `losses` (list of floats, one per step), `text` (the decoded prompt plus `n_new` generated tokens) and `n_tokens` (length of the encoded training text).\n\n## 1. Tokenizer\n\n' + BPESPEC + '\nEncode any text by applying the merges in order to its UTF-8 bytes. Decode with `errors="replace"`. The vocabulary size is V = 256 + the number of merges actually learned (at most `cfg["num_merges"]`).\n\n## 2. Initial weights (no random numbers)\n\nAll biases (`ln*_b`, `b_1`, `b_2`) are 0 and all gains (`ln*_g`) are 1. The matrices are numbered k = 1, 2, 3, ... in this order: `wte`, `wpe`, then for each block `W_qkv`, `W_o`, `W_1`, `W_2`. Matrix k has entries `0.1 * sin(0.37 * j**2 + k)`, where j = 1, 2, 3, ... runs over its entries in row-major order. The maximum length L is `block_size`.\n\n## 3. Model\n\n' + LOOP + '\n' + PARAMS + '\n### Block\n\n' + BLOCKSPEC + '\nThe loss is the mean cross-entropy over all positions in the batch.\n\n## 4. Training\n\n' + TRAINSPEC + '\n`cfg` also has `num_merges, n_layer, n_loops, n_head, n_embd`.\n\n## 5. Generation\n\nEncode the prompt. Repeat `n_new` times: run the model on the last `block_size` ids (positions start at 0) and append the argmax of the logits at the last position (the lowest id on ties).',
  starter='import numpy as np\n\ndef train_tiny_gpt(text: str, prompt: str, n_new: int, cfg: dict) -> dict:\n    pass\n', sol=E2E,
  why='No training steps: only the tokenizer matters.',
  tests=['import numpy as np\n' + E2ECFG + 'cfg["steps"] = 0\no = train_tiny_gpt(text, "the", 0, cfg)\nprint(o["losses"], o["n_tokens"], repr(o["text"]))',
         'import numpy as np\n' + E2ECFG + 'cfg["steps"] = 6\nprint(np.round(train_tiny_gpt(text, "the", 0, cfg)["losses"], 4).tolist())',
         'import numpy as np\n' + E2ECFG + 'o = train_tiny_gpt(text, "the cat", 12, cfg)\nprint(np.round(o["losses"][::10], 4).tolist(), o["losses"][-1] < 0.5, repr(o["text"]))',
         'import numpy as np\n' + E2ECFG + 'cfg.update(n_layer=2, n_loops=1, n_head=4)\na = train_tiny_gpt(text, "the dog", 12, cfg); b = train_tiny_gpt(text, "the dog", 12, cfg)\nprint(a == b, a["losses"][-1] < 0.5, repr(a["text"]))']),
 dict(id='908', slug='successive-halving', title='Hyperparameter Tuning with Successive Halving', difficulty='medium', category='Hyperparameter Tuning',
  desc='Implement deterministic hyperparameter tuning.\n\n`make_grid(space)` takes a dict that maps each name to a list of values and returns the list of all config dicts. The last name varies fastest.\n\n`successive_halving(configs, evaluate, min_budget, max_budget, eta)`: start with all configs and `budget = min_budget`, then repeat:\n\n1. Call `evaluate(config, budget)` once for each surviving config; it returns a loss (lower is better). NaN counts as infinity.\n2. Rank the survivors by loss, breaking ties by the lower original index.\n3. Stop if only one config was evaluated in this round or `budget >= max_budget`.\n4. Otherwise keep the best `max(1, n // eta)` of the n survivors and set `budget = min(budget * eta, max_budget)`.\n\nReturn a dict with `best_index` (original index of the winner), `best_config`, `best_loss` (its loss in the last round), `history` (one `(budget, ranked_indices)` tuple per round, best first) and `total_cost` (the sum of the budgets over all calls to `evaluate`).',
  starter='def make_grid(space: dict) -> list[dict]:\n    pass\n\ndef successive_halving(configs: list, evaluate, min_budget: int, max_budget: int, eta: int) -> dict:\n    pass\n', sol=TUNE,
  why='The last name varies fastest.',
  tests=['print(make_grid({"lr": [0.1, 0.01], "wd": [0, 1]}))', SIM + 'g = make_grid({"lr": [0.01, 0.1, 0.3, 1.0], "wd": [0.0, 0.1]})\no = successive_halving(g, ev, 1, 8, 2)\nprint(o["best_index"], o["best_config"], round(o["best_loss"], 4), o["history"], o["total_cost"])',
         'o = successive_halving([5, 3, 3, 9, 1], lambda c, b: float("nan") if c == 1 else c, 2, 100, 2)\nprint(o["best_index"], o["best_loss"], o["history"], o["total_cost"])',
         'o = successive_halving(list(range(9)), lambda c, b: abs(c - (2 if b < 9 else 3)), 3, 20, 3)\nprint(o["best_index"], o["history"], o["total_cost"])', 'o = successive_halving([1, 5, 3, 3], lambda c, b: float("nan") if c == 1 else c / b, 1, 2, 2)\nprint(o["best_index"], o["history"])', 'n = []\no = successive_halving([7], lambda c, b: n.append(b) or 1.5, 4, 64, 2)\nprint(o["history"], o["total_cost"], n)',
         BIGRAM + '''def ev(c, b):
    p = {k: v.copy() for k, v in P.items()}; x, y = np.array(tok[:-1]), np.array(tok[1:])
    for _ in range(b):
        l, g = lg(p, x, y); p = {k: p[k] - c["lr"] * (g[k] + c["wd"] * p[k]) for k in p}
    return lg(p, x, y)[0]
o = successive_halving(make_grid({"lr": [0.01, 0.1, 1.0, 3.0], "wd": [0.0, 0.01, 0.3]}), ev, 2, 50, 3)
print(o["best_config"], round(float(o["best_loss"]), 4), o["history"], o["total_cost"])''']),
]
import looped, practical
from learn import LEARN
_new, MUT = practical.build(FWD, BLOCKSPEC, PARAMS, MK, BIGRAM, r); PROBLEMS += _new
_new, _m = looped.build(FWD, BLOCKSPEC, MK); PROBLEMS += _new; MUT.update(_m)
def run(sol, test):
    b = io.StringIO()
    with contextlib.redirect_stdout(b): exec(compile(sol + '\nimport numpy as np\nimport math\n' + test, 'x', 'exec'), {'__name__': 'x'})
    return b.getvalue()
if __name__ == '__main__':
    for p in PROBLEMS:
        d = Q / f"{p['id']}_{p['slug']}"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True); w = lambda n, s: (d / n).write_text(s)
        T = [{'test': t, 'expected_output': run(p['sol'], t).strip()} for t in p['tests']]
        w('meta.json', json.dumps({**{k: p[k] for k in ('id', 'title', 'difficulty', 'category')}, 'video': '', 'likes': '0', 'dislikes': '0', 'contributor': [{'profile_link': 'https://github.com/hyunhwan-bcm', 'name': 'hyunhwan-bcm'}]}, indent=2)); w('description.md', p['desc']); w('learn.md', LEARN[p['id']] + '\n'); w('starter_code.py', p['starter']); w('solution.py', p['sol'].strip() + '\n')
        w('tests.json', json.dumps(T, indent=1, ensure_ascii=False)); w('example.json', json.dumps({'input': T[0]['test'], 'output': T[0]['expected_output'], 'reasoning': p['why']}, indent=1, ensure_ascii=False))
        print('##', d.name, len(T))
        for t in T: print('  ', t['expected_output'][:230].replace('\n', ' | '))
