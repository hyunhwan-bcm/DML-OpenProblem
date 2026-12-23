"""Problems 914 and 915, after two published looped models; imported by gen.py. Written from scratch, no code copied.
914: Ouro / LoopLM, https://arxiv.org/abs/2510.25741. 915: Huginn, https://github.com/seal-rg/recurrent-pretraining."""
def build(FWD, BLOCKSPEC, MK):
    OURO = FWD + '''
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
'''
    HUG = FWD + '''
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
'''
    BLK = '`ln1_g`, `ln1_b`, `ln2_g`, `ln2_b` (C,), `W_qkv` (C, 3C), `W_o` (C, C), `W_1` (C, 4C), `b_1` (4C,), `W_2` (4C, C), `b_2` (C,)'
    EMB = '- `wte` (V, C) token embeddings, `wpe` (L, C) position embeddings, `ln_f_g` and `ln_f_b` (C,) LayerNorm gain and bias\n'
    MO = MK + 'def ouro(V, L, C, n, b=-0.5): return dict(gpt(V, L, C, n), gate_w=2 * W(77, C), gate_b=b)\n'
    MH = MK + '''def hug(V, L, C, a, b, c, scale=1.0):
    P = gpt(V, L, C, 0); del P["blocks"]
    return dict(P, W_adapt=scale * W(88, 2 * C, C), prelude=[blk(10 * i + 5, C) for i in range(a)], core=[blk(10 * i + 105, C) for i in range(b)], coda=[blk(10 * i + 205, C) for i in range(c)])
'''
    show = 'print(round(o["loss"], 4), np.round(o["loop_losses"], 4).tolist(), np.round(o["exit_probs"], 4).tolist())'
    probs = [
     dict(id='914', slug='looped-gpt-early-exit', title='Looped GPT with Learned Early Exit (Ouro Style)', difficulty='hard', category='GPT', sol=OURO,
      starter='import numpy as np\n\ndef looped_loss(idx: np.ndarray, targets: np.ndarray, params: dict, n_head: int, n_loops: int, beta: float) -> dict:\n    pass\n\ndef early_exit(idx: np.ndarray, params: dict, n_head: int, n_loops: int, q: float) -> tuple[np.ndarray, np.ndarray]:\n    pass\n',
      desc='''A looped GPT applies the same blocks several times. Here every loop produces a prediction, and a small gate decides at which loop each token can stop. This follows the Ouro models (Scaling Latent Reasoning via Looped Language Models, arXiv 2510.25741), with a simpler block.

## Model

Start with `x = wte[idx] + wpe[0..T-1]`. In each loop t = 1 .. n_loops:

1. Apply the whole list of blocks in order (the same weights in every loop).
2. Apply the final LayerNorm: `x = LN(x; ln_f_g, ln_f_b)`. This normalized `x` is the hidden state `h_t`, **and it is also the input of the next loop**.
3. The logits of this loop are `h_t @ wte.T` (no second LayerNorm).
4. The gate is `lam_t = sigmoid(h_t @ gate_w + gate_b)`, one number per token position.

## Exit probabilities

The probability that a position exits at loop t is `p_t = lam_t * (1 - lam_1) * ... * (1 - lam_(t-1))` for t < n_loops. The last loop takes all the remaining probability, `p_n = (1 - lam_1) * ... * (1 - lam_(n-1))`, and its own gate is ignored. The probabilities of each position sum to 1.

## Functions

`looped_loss(idx, targets, params, n_head, n_loops, beta)` returns a dict:

- `exit_probs`: array of shape (n_loops, B, T)
- `loop_losses`: list of n_loops floats, the plain mean cross-entropy of each loop over all B*T positions
- `loss`: the mean over all positions of `sum_t p_t * CE_t - beta * H`, where `CE_t` is the cross-entropy of that position at loop t and `H = -sum_t p_t * ln(p_t)`, with `0 * ln(0) = 0`

`early_exit(idx, params, n_head, n_loops, q)` returns `(logits, exit_loop)`. For each position, `exit_loop` (integers, shape (B, T)) is the first loop, counted from 1, at which `p_1 + ... + p_t >= q`. At the last loop this sum is exactly 1, so every position exits by then. `logits` (B, T, V) takes each position from its own exit loop. All loops still run for all positions, so attention is not affected by exits.

## Parameters

`idx` and `targets` are integer arrays of shape (B, T). `params` is a dict (V = vocabulary size, C = model width, L = maximum length):

''' + EMB + '- `gate_w` (C,) and `gate_b` (a float): the exit gate\n- `blocks`: a list of dicts, each with ' + BLK + '\n\n## Block\n\n' + BLOCKSPEC,
      why='With one loop, all the exit probability is on that loop, so the loss is the plain cross-entropy.',
      tests=[MO + 'o = looped_loss(np.array([[0, 2]]), np.array([[2, 1]]), ouro(3, 4, 4, 1), 2, 1, 0.1)\n' + show,
             MO + 'o = looped_loss(np.array([[1, 4, 2]]), np.array([[4, 2, 0]]), ouro(5, 6, 4, 1), 1, 3, 0.0)\n' + show,
             MO + 'o = looped_loss(np.array([[1, 4, 2], [0, 0, 3]]), np.array([[4, 2, 2], [0, 3, 1]]), ouro(5, 6, 4, 2), 2, 4, 0.5)\n' + show + '\nprint(np.allclose(o["exit_probs"].sum(0), 1))',
             MO + 'a = looped_loss(np.array([[1, 4]]), np.array([[4, 2]]), ouro(5, 6, 4, 1, 100.0), 2, 3, 0.7); b = looped_loss(np.array([[1, 4]]), np.array([[4, 2]]), ouro(5, 6, 4, 1, -900.0), 2, 3, 0.7)\nfor o in (a, b): ' + show,
             MO + 'P = dict(ouro(5, 6, 4, 2, 1.0), gate_w=4 * W(59, 4)); i = np.array([[1, 4, 2, 2], [0, 0, 3, 1]])\nfor q in (0.0, 0.3, 0.6, 0.85, 1.0):\n    z, t = early_exit(i, P, 2, 4, q); print(np.asarray(t).tolist(), np.round(z[:, 1:3], 3).tolist())\nprint(np.asarray(early_exit(i, dict(P, gate_b=100.0), 2, 4, 1.0)[1]).tolist())']),
     dict(id='915', slug='looped-gpt-input-injection', title='Looped GPT with Input Injection (Huginn Style)', difficulty='hard', category='GPT', sol=HUG,
      starter='import numpy as np\n\ndef recurrent_forward(idx: np.ndarray, params: dict, n_head: int, max_loops: int, state: np.ndarray, tol: float = 0.0) -> tuple[np.ndarray, int]:\n    pass\n',
      desc='''Implement `recurrent_forward(idx, params, n_head, max_loops, state, tol)` and return `(logits, n_used)`: the logits of shape (B, T, V) and the number of loops that were run (an int).

This looped GPT has three groups of blocks: `prelude` (run once), `core` (looped, with the same weights each time) and `coda` (run once). Every loop sees the prelude output again, so the input is not forgotten when the loop runs many times. The structure follows Huginn (github.com/seal-rg/recurrent-pretraining), with a simpler block. Huginn starts from random noise; here the starting state is an argument, so the result is deterministic.

## Model

1. `e = wte[idx] + wpe[0..T-1]`, then apply the `prelude` blocks in order to `e`.
2. Start with `s = state`, shape (B, T, C).
3. Repeat at most `max_loops` times:
   - Mix the state with the input: `x = concat([s, e], last axis) @ W_adapt`, state first.
   - Apply the `core` blocks in order to `x`. There is no residual connection around the whole loop.
   - For each position compute the relative change `norm(x - s) / norm(x)`, with the Euclidean norm over the last axis. Then set `s = x`.
   - Stop if the **largest** change over all positions in the batch is strictly less than `tol`. The loop that was just run counts, and its result is kept.
4. `x = LN(s; ln_f_g, ln_f_b)`, then apply the `coda` blocks in order.
5. `logits = LN(x; ln_f_g, ln_f_b) @ wte.T`. The same LayerNorm weights are used before and after the coda.

With `tol = 0` all `max_loops` loops run. With `max_loops = 0` the state goes directly to step 4. Do not modify the inputs.

## Parameters

`idx` is an integer array of shape (B, T). `params` is a dict (V = vocabulary size, C = model width, L = maximum length):

''' + EMB + '- `W_adapt` (2C, C): the matrix that mixes state and input\n- `prelude`, `core`, `coda`: lists of dicts (possibly empty), each with ' + BLK + '\n\n## Block\n\n' + BLOCKSPEC,
      why='One loop mixes the zero state with the embeddings; there are no blocks in this example.',
      tests=[MH + 'z, n = recurrent_forward(np.array([[0, 2]]), hug(3, 4, 4, 0, 0, 0), 2, 1, np.zeros((1, 2, 4)))\nprint(np.round(z, 4).tolist(), n)',
             MH + 'z, n = recurrent_forward(np.array([[1, 4, 2], [0, 0, 3]]), hug(5, 6, 4, 1, 2, 1), 2, 3, W(9, 2, 3, 4))\nprint(np.round(z, 4).tolist(), n)',
             MH + 'P = hug(5, 6, 4, 1, 1, 2); i = np.array([[3, 1, 0, 2]]); s = W(9, 1, 4, 4); s0 = s.copy()\nfor m in (0, 1, 5): z, n = recurrent_forward(i, P, 1, m, s); print(np.round(z[0, -1], 4).tolist(), n)\nprint((s == s0).all())',
             MH + 'P = hug(5, 6, 4, 1, 1, 1, 0.2); i = np.array([[3, 1, 0, 2], [4, 4, 1, 0]])\nfor tol in (2.0, 0.3, 0.03, 1e-3, 1e-6):\n    z, n = recurrent_forward(i, P, 2, 60, 4 * W(9, 2, 4, 4), tol); print(n, np.round(z[:, -1], 3).tolist())',
             MH + 'P = hug(5, 6, 4, 1, 1, 1, 0.2); i = np.array([[3, 1, 0, 2]])\na, n = recurrent_forward(i, P, 2, 200, W(9, 1, 4, 4), 1e-10); b, m = recurrent_forward(i, P, 2, 200, 3 * W(5, 1, 4, 4), 1e-10); c, _ = recurrent_forward(np.array([[2, 1, 0, 2]]), P, 2, 200, W(9, 1, 4, 4), 1e-10)\nprint("same answer from another start:", np.allclose(a, b), "| input still matters:", not np.allclose(a, c, atol=1e-2), "| stopped early:", n < 200 and m < 200)'])]
    mutants = {
     '914': [('x = _ln(x, params["ln_f_g"], params["ln_f_b"])[0]\n        lam', 'x0 = x; x = _ln(x, params["ln_f_g"], params["ln_f_b"])[0]\n        lam'), ('if t == n_loops - 1:', 'if False:'), ('ps.append(left * lam)', 'ps.append(lam)'), ('- beta * ent', '+ beta * ent'), ('- beta * ent', ''),
             ('np.where(ps > 0, ps, 1.0)', 'ps'), ('>= q', '> q'), ('t + 1\n', 't\n'), ('np.cumsum(ps, 0)', 'ps'), ('float(c.mean()) for c in ce', 'float((c * w).mean()) for c, w in zip(ce, ps)'), ('hs[t, np.arange(B)[:, None], np.arange(T)[None]]', 'hs[-1]'), (' + params["gate_b"]', '')],
     '915': [('[s, e]', '[e, s]'), ('.max()\n        s = x', '.mean()\n        s = x'), ('/ np.linalg.norm(x, axis=-1)', '/ np.linalg.norm(s, axis=-1)'), ('/ np.linalg.norm(x, axis=-1)', ''), ('x = _ln(s, params["ln_f_g"], params["ln_f_b"])[0]', 'x = s'), ('n += 1', 'n += 1; e = x'),
             ('for p in params["prelude"]', 'for p in []'), ('params["coda"]', 'params["coda"][::-1]'), ('s = np.array(state, dtype=float)', 's = np.zeros_like(e)'), ('        s = x; n += 1\n        if change < tol:\n            break', '        if change < tol:\n            break\n        s = x; n += 1'), ('for p in params["core"]:\n            x, _c = _block(x, p, n_head)', 'for p in params["core"]:\n            x, _c = _block(x, p, n_head)\n        x = x + s')]}
    # the first 914 mutant must really feed the un-normalized state to the next loop
    a, b = mutants['914'][0]; mutants['914'][0] = (a + OURO.split(a)[1].split('left = left * (1 - lam)')[0] + 'left = left * (1 - lam)', b + OURO.split(a)[1].split('left = left * (1 - lam)')[0] + 'left = left * (1 - lam); x = x0')
    return probs, mutants
