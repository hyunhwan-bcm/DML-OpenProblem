"""Private tests for problems 901-915: same descriptions, new inputs derived from a secret seed.
  python privgen.py --seed-file SEED --out DIR     SEED: any file with at least 32 random characters; keep it and DIR out of git
Test inputs are drawn from the seed; expected outputs come from the reference solutions. Each test is self-contained."""
import argparse, hashlib, json, random, shutil
from pathlib import Path
import gen
SOL = {p['id']: p['sol'] for p in gen.PROBLEMS}
FIX = '''import numpy as np
G = np.random.default_rng(%d)
def W(*s, a=0.5): return a * G.standard_normal(s)
def blk(C): return {"ln1_g": 1 + W(C), "ln1_b": W(C), "W_qkv": W(C, 3*C), "W_o": W(C, C), "ln2_g": 1 + W(C), "ln2_b": W(C), "W_1": W(C, 4*C), "b_1": W(4*C), "W_2": W(4*C, C), "b_2": W(C)}
def gpt(V, L, C, n): return {"wte": W(V, C), "wpe": W(L, C), "ln_f_g": 1 + W(C), "ln_f_b": W(C), "blocks": [blk(C) for _ in range(n)]}
def R(a, n=4): return np.round(np.asarray(a, float), n).tolist()
def total(P): return round(sum(total(v) if isinstance(v, dict) else sum(total(b) for b in v) if isinstance(v, list) else float(np.sum(v)) for v in P.values()), 4)
'''
LM = '''def lg(p, x, y):
    x, y = np.asarray(x).ravel(), np.asarray(y).ravel(); z = p["W"][x] + p["b"]; e = np.exp(z - z.max(1, keepdims=True)); q = e / e.sum(1, keepdims=True)
    loss = -np.log(q[np.arange(len(x)), y]).mean(); q[np.arange(len(x)), y] -= 1; q /= len(x)
    g = np.zeros_like(p["W"]); np.add.at(g, x, q); return loss, {"W": g, "b": q.sum(0)}
'''
LGM = '''import os, tempfile
def lg(p, x, y, mask):
    z = p["W"][x] + p["b"]; e = np.exp(z - z.max(1, keepdims=True)); q = e / e.sum(1, keepdims=True); i = np.arange(len(x))
    loss = -(np.log(q[i, y]) * mask).sum(); q[i, y] -= 1; q *= mask[:, None]; g = np.zeros_like(p["W"]); np.add.at(g, x, q)
    return loss, {"W": g, "b": q.sum(0)}, int(mask.sum())
'''
SHOW = 'def show(o): print([(json.dumps(x["config"], sort_keys=True), round(x["mean"], 4), round(x["std"], 4), x["seeds"]) for x in o])\n'

def words(r, n, alphabet, lo=1, hi=5):
    return [''.join(r.choice(alphabet) for _ in range(r.randint(lo, hi))) for _ in range(n)]
def fix(r): return FIX % r.getrandbits(48)
def ids(r, B, T, V): return [[r.randrange(V) for _ in range(T)] for _ in range(B)]
def heads(r): return r.choice([(4, 1), (4, 2), (6, 2), (6, 3), (8, 2), (8, 4)])

def p901(r):
    out = []
    for alphabet, n in (('ab', 14), ('abc ', 16), ('xyz', 40), ('가나다 ', 14), ('éa🙂', 14), ('qr', 50)):
        w = words(r, 5, alphabet); out.append(f'print(bpe_train({" ".join(r.choice(w) for _ in range(n))!r}, {r.randint(4, 14)}))')
    c = r.choice('hkw'); a, b = r.sample('mnpstv', 2)
    out.append(f'print(bpe_train({c * r.randint(9, 23)!r}, 9), bpe_train({(a + b) * 3 + a * 5!r}, 6), bpe_train({a + b + c!r}, 4), bpe_train({(b + a) * 4!r}, 0), bpe_train("", 2))')
    out.append(fix(r) + f'm = bpe_train("".join(chr(97 + i) for i in G.integers(0, {r.randint(6, 12)}, 2500)), {r.randint(40, 70)})\nprint(len(m), m)')
    return out
def p902(r):
    out, tr = [], {}; exec(SOL['901'], tr)
    for alphabet in ('ab', 'abc ', '한국 a', 'é🙂z'):
        w = words(r, 5, alphabet); m = tr['bpe_train'](' '.join(r.choice(w) for _ in range(25)), r.randint(5, 12)); t = ' '.join(r.choice(w) for _ in range(9))
        out.append(f'M = {m}\ne = bpe_encode({t!r}, M)\nprint(e, ascii(bpe_decode(e, M)), ascii(bpe_decode({[r.randrange(256 + len(m)) if r.random() < .5 else 256 + r.randrange(len(m)) for _ in range(14)]}, M)))')
    a, b, c = r.sample(range(97, 123), 3); s = ''.join(chr(r.choice([a, b, c])) for _ in range(40)) + chr(a) * 7 + chr(a) + chr(b) + chr(c)
    for M in ([(b, c), (a, b), (a, 256), (a, a), (259, 259), (259, a)], [(a, b), (b, c), (256, c), (c, a), (257, a), (a, a)]):
        out.append(f'M = {M}\nprint(bpe_encode({s!r}, M), bpe_encode("", M), repr(bpe_decode([], M)), ascii(bpe_decode([261, 256, 257, 258, 195, 259, 260], M)))')
    return out
def p903(r):
    out = []
    for i in range(6):
        C, h = heads(r); B, T = r.randint(1, 2), r.randint(2, 5)
        tweak = {2: 'p["W_qkv"] = p["W_qkv"] * 3000\n', 3: 'x = 0.004 * x; p["ln1_b"] = np.zeros(%d); p["b_2"] = np.zeros(%d)\n' % (C, C)}.get(i, '')
        out.append(fix(r) + f'x = W({B}, {T}, {C}, a=1.0); p = blk({C})\n{tweak}y = transformer_block(x, p, {h})\nprint(R(y), round(float(x.sum()), 4), total(p))')
    return out
def p904(r):
    out = []
    for nb, lo in ((1, 1), (2, 3), (3, 2), (2, 1), (1, 5), (0, 2)):
        C, h = heads(r); V = r.randint(4, 8); T = r.randint(2, 6)
        out.append(fix(r) + f'P = gpt({V}, 7, {C}, {nb}); print(R(gpt_forward(np.array({ids(r, r.randint(1, 2), T, V)}), P, {h}, {lo})), total(P))')
    return out
def p905(r):
    out = []
    for nb, lo in ((1, 1), (2, 3), (2, 2), (3, 1), (1, 4)):
        C, h = heads(r); V = r.randint(4, 7); B, T = r.randint(1, 3), r.randint(3, 6)
        out.append(fix(r) + f'''P = gpt({V}, 7, {C}, {nb}); l, g = gpt_loss_and_grads(np.array({ids(r, B, T, V)}), np.array({ids(r, B, T, V)}), P, {h}, {lo})
print(round(float(l), 4), total(P))
for d in [g] + list(g["blocks"]):
    for k in sorted(d):
        if k != "blocks": a = np.asarray(d[k]); print(k, a.shape, round(1000 * float(np.sqrt((a ** 2).sum())), 2), round(1000 * float((a * G.standard_normal(a.shape)).sum()), 2))''')
    return out
def cfg906(r, **k):
    return dict(dict(steps=r.randint(15, 40), batch_size=r.randint(1, 4), block_size=r.randint(3, 6), lr_max=round(r.uniform(.05, .2), 3), lr_min=round(r.uniform(.001, .03), 4), warmup=r.randint(2, 7),
                     betas=(round(r.uniform(.6, .95), 2), round(r.uniform(.9, .999), 3)), eps=1e-8, weight_decay=round(r.uniform(.05, .4), 2), clip=round(r.uniform(.1, .4), 2)), **k)
def p906(r):
    out = ['for c in ' + repr([{k: v for k, v in cfg906(r, warmup=w, steps=s).items() if k in ('steps', 'warmup', 'lr_max', 'lr_min')} for w, s in ((r.randint(3, 6), 12), (0, 7), (5, 5), (4, 5))]) + ': print([round(1000 * float(lr_at(t, c)), 3) for t in range(c["steps"])])']
    n, B, T = r.randint(17, 40), r.randint(2, 4), r.randint(3, 7); tok = [r.randrange(50) for _ in range(n)]
    out.append(f'for t in (0, 1, 2, 5, {r.randint(9, 60)}):\n    x, y = get_batch({tok}, t, {B}, {T}); print(np.asarray(x).tolist(), np.asarray(y).tolist())')
    for k in ({}, {'clip': 1e9}, {'betas': (.5, .6)}, {'warmup': 0, 'weight_decay': 0.0}, {'batch_size': 3}):
        V = r.randint(4, 7); tok = [r.randrange(V) if r.random() < .4 else i % V for i in range(r.randint(35, 70))]
        out.append(fix(r) + LM + f'P = {{"W": W({V}, {V}), "b": W({V})}}\nq, l = train(P, lg, {tok}, {cfg906(r, **k)!r})\nprint(R(l), R(q["W"]), R(q["b"]), total(P))')
    return out
def p907(r):
    out = []
    for i in range(4):
        w = words(r, 6, 'abcdeghinorst', 2, 5); s = [' '.join(r.choice(w) for _ in range(5)) + '. ' for _ in range(3)]; text = ''.join(s) * 6
        C, h = [(16, 2), (8, 2), (12, 3), (16, 4)][i]
        cfg = dict(num_merges=r.randint(8, 18), n_layer=[1, 2, 1, 2][i], n_loops=[2, 1, 3, 2][i], n_head=h, n_embd=C, steps=[0, 8, 40, 30][i], batch_size=r.randint(2, 4), block_size=r.randint(6, 9), lr_max=.02, lr_min=.002, warmup=r.randint(2, 6), betas=(.9, .99), eps=1e-8, weight_decay=round(r.uniform(.005, .05), 3), clip=round(r.uniform(.6, 1.2), 2))
        prompt = s[0][:r.randint(14, 20)] if i % 2 else w[0]
        out.append(f'import numpy as np\no = train_tiny_gpt({text!r}, {prompt!r}, {[3, 6, 10, 10][i]}, {cfg!r})\nprint(np.round(o["losses"], 4).tolist(), o["n_tokens"], ascii(o["text"]))')
        cfg.update(steps=r.randint(12, 25), clip=round(r.uniform(.9, 1.6), 2)); ps = [''.join(r.sample(text, r.randint(20, 30))) for _ in range(5)]
        out.append(f'import numpy as np\nfor q in {ps!r}:\n    o = train_tiny_gpt({text!r}, q, 6, {cfg!r}); print(np.round(o["losses"], 4).tolist(), ascii(o["text"]))')
    return out
def p908(r):
    sp = {k: [round(r.uniform(0, 1), 2) for _ in range(r.randint(1, 3))] for k in r.sample(['lr', 'wd', 'beta', 'drop'], 3)}; out = [f'print(make_grid({sp}))']
    for n, lo, hi, eta in ((r.randint(9, 14), 1, r.randint(20, 40), 2), (r.randint(10, 20), 2, 50, 3), (17, 1, 64, 4), (6, 3, 3, 2), (1, 2, 40, 3), (5, 1, 200, 4), (30, 3, 20, 2), (28, 5, 33, 3)):
        tab = [[r.choice(['nan', *range(1, 7)]) if r.random() < .75 else r.randint(1, 20) for _ in range(8)] for _ in range(n)]
        out.append(f'nan = float("nan"); T = {str(tab).replace(chr(39), "")}; calls = []\ndef ev(c, b): calls.append((c["i"], b)); return T[c["i"]][b % 8]\no = successive_halving([{{"i": i}} for i in range({n})], ev, {lo}, {hi}, {eta})\nprint(o["best_index"], o["best_config"], o["best_loss"], o["history"], o["total_cost"], sorted(calls))')
    return out
def p909(r):
    out = []
    for V in (6, 9):
        c = [(round(r.random(), 4), t, k, p) for t, k, p in ((1.0, 0, 1.0), (.5, 0, 1.0), (2.0, 3, 1.0), (.7, 0, .7), (1.5, 4, .6), (0, 0, 1.0), (1.0, 1, .5), (.3, 0, .9)) for _ in range(5)]
        out.append(fix(r) + f'z = W({V}, a=1.2); t = np.round(W({V}, a=0.8))\nfor c in {c}: print(int(sample_token(z, *c)), int(sample_token(t + 0.0, c[0], c[1], c[2])))')
    C, h = heads(r)
    out.append(fix(r) + f'P = gpt(7, 12, {C}, 2); a, c = prefill({ids(r, 1, 4, 7)[0]}, P, {h}); print(R(a))\nfor t in {ids(r, 1, 5, 7)[0]}: a, c = decode_step(t, c, P, {h}); print(R(a))')
    C, h = heads(r)
    out.append(fix(r) + f'P = gpt(7, 12, {C}, 3); a, c = prefill({ids(r, 1, 5, 7)[0]}, P, {h}); P["wpe"] = P["wpe"].copy(); P["wpe"][:5] = 50 * W(5, {C})\nprint(R(decode_step({r.randrange(7)}, c, P, {h})[0]))')
    for t, k, p in ((1.0, 0, 1.0), (.6, 3, 1.0), (1.4, 0, .7), (0, 0, 1.0), (.8, 4, .8)):
        C, h = heads(r); out.append(fix(r) + f'P = gpt(9, 16, {C}, 2)\nprint([int(i) for i in generate({ids(r, 1, r.randint(1, 5), 9)[0]}, P, {h}, {[round(r.random(), 4) for _ in range(10)]}, {t}, {k}, {p})])')
    return out
def p910(r):
    out = []
    for lr, st in ((.5, 20), (3.0, 25), (.2, 12), (1.0, 30), (5.0, 20)):
        V, C = r.randint(5, 8), r.randint(3, 5); tok = [r.randrange(V) if r.random() < .5 else i * i % V for i in range(r.randint(80, 130))]
        out.append(fix(r) + f'P = {{"E": W({V}, {C}), "U": W({C}, {V})}}\no = train_lm({tok}, {V}, P, {dict(steps=st, batch_size=r.randint(2, 4), block_size=r.randint(4, 7), lr=lr, momentum=round(r.uniform(.5, .85), 2))})\nprint(R(o["train_losses"]), R(o["val_losses"]), o["best_step"], R(o["best_params"]["E"]), R(o["best_params"]["U"]), total(P))')
    return out
def p911(r):
    out = []
    for i in range(4):
        V = r.randint(4, 7); acc = r.randint(2, 4); n = r.randint(9, 16); k = r.randint(3, 6)
        head = fix(r) + LGM + f'''V = {V}; P = {{"W": W(V, V), "b": W(V)}}; X = G.integers(0, V, (40, {acc}, 8)); Y = G.integers(0, V, (40, {acc}, 8)); N = G.integers(1, 9, (40, {acc})); N[2] = 0
def mb(s, i): return X[s, i], Y[s, i], (np.arange(8) < N[s, i]).astype(float)
cfg = dict(lr={round(r.uniform(.02, .1), 3)}, betas=({round(r.uniform(.7, .95), 2)}, {round(r.uniform(.9, .999), 3)}), eps=1e-8, accum={acc})
'''
        out.append(head + (f't = Trainer(P, lg, cfg); l = t.run(mb, {n}); print(t.step, R(l), R(t.params["W"]), R(t.params["b"]), total(P))' if i < 2 else f'''a = Trainer(P, lg, cfg); la = a.run(mb, {n}); b = Trainer(P, lg, cfg); lb = b.run(mb, {k})
with tempfile.TemporaryDirectory() as d:
    f = os.path.join(d, "run.{r.randint(10, 99)}"); b.save(f); print([x == os.path.basename(f) for x in os.listdir(d)]); b.run(mb, 1); c = Trainer(P, lg, cfg); c.load(f)
print(c.step); lb += c.run(mb, {n - k}); print(R(lb), R(c.params["W"]), c.step, float(max(abs(a.params[k] - c.params[k]).max() for k in P)), float(np.abs(np.array(la) - np.array(lb)).max()))'''))
    return out
def p912(r):
    def log(r, loss):
        cfgs = [{'lr': a, 'wd': b} for a in (.1, .01) for b in (0, 1)] + [{'opt': 'sgd', 'lr': .5}]; L = []
        names = [f'r{i}' for i in range(20)]
        for _ in range(34):
            n = r.choice(names); c = dict(r.sample(list((q := r.choice(cfgs)).items()), len(q))); L.append(json.dumps({'run': n, 'config': c, 'seed': r.randrange(4)}))
            for s in r.sample(range(1, 9), r.randint(0, 5)): L.append(json.dumps({'run': n, 'step': s, 'val_loss': loss(r)}))
            for _ in range(r.choice([0, 1, 1, 1, 2, 2])): L.append(json.dumps({'run': n, 'status': r.choice(['done', 'done', 'done', 'failed'])}))
            if r.random() < .3: L.append(r.choice(['', '[1]', 'null', '{"run": "r1", "st', '{"step": 3, "val_loss": 0.0}', '{"run": "zz", "step": 1, "val_loss": 0.0}', '{"run": "zz", "status": "done"}', '7']))
            if r.random() < .25: L.append(json.dumps({'run': r.choice(names), 'step': r.randint(1, 9), 'val_loss': loss(r)}))
        return L
    val = lambda r: r.choice([float('nan'), float('inf'), None]) if r.random() < .12 else round(r.uniform(.1, 3), 6)
    out = ['import json\n' + SHOW + f'L = {log(r, val)!r}\nshow(rank_configs(L, {m}))' for m in (1, 1, 1, 2, 2, 2, 3)]
    a, b, c = sorted(round(r.uniform(.5, 2), 2) for _ in range(3)); L = []
    for i, (k, v) in enumerate(((3, b), (1, b), (2, a), (5, c), (4, b))): L += [json.dumps({'run': f'q{i}', 'config': {'x': k}, 'seed': i}), json.dumps({'run': f'q{i}', 'step': 1, 'val_loss': v}), json.dumps({'run': f'q{i}', 'status': 'done'})]
    return out + ['import json\n' + SHOW + f'show(rank_configs({L!r}, 1)); print(rank_configs([]), rank_configs({L!r}))']
def p913(r):
    out = []
    for n, bs, vf in ((8, 3, 0.0), (25, 7, .3), (40, 16, .15), (30, 5, .5), (12, 4, 1.0), (1, 60, .2)):
        base = [words(r, r.randint(1, 4), 'abcdefgh') for _ in range(n)]; D = []
        for w in base + r.sample(base, n // 3): D.append(r.choice(['', ' ', '\n']) + r.choice([' ', '  ', '\t', ' \n']).join(w) + r.choice(['', ' ']))
        D.insert(r.randint(0, n), ' \t'); e = r.randint(0, 3) + 300
        out.append(f'import numpy as np\ne = lambda s: [ord(c) for c in s]\nfor k, v in prepare_dataset({D!r}, e, {e}, {bs}, {vf}).items(): print(k, v["x"].shape, v["x"].tolist(), v["y"].tolist(), v["mask"].tolist(), str(v["x"].dtype))')
    return out
def p914(r):
    out = []
    for nb, lo, beta, gb in ((1, 1, .2, -.5), (1, 3, 0.0, -.4), (2, 4, .6, .3), (2, 3, .4, 80.0), (1, 4, .4, -900.0)):
        C, h = heads(r); V = r.randint(4, 8); B, T = r.randint(1, 2), r.randint(2, 5)
        out.append(fix(r) + f'P = dict(gpt({V}, 7, {C}, {nb}), gate_w=W({C}), gate_b={gb}); o = looped_loss(np.array({ids(r, B, T, V)}), np.array({ids(r, B, T, V)}), P, {h}, {lo}, {beta})\nprint(round(float(o["loss"]), 4), R(o["loop_losses"]), R(o["exit_probs"]))')
    for nb in (1, 2):
        C, h = heads(r); V = r.randint(4, 8)
        out.append(fix(r) + f'P = dict(gpt({V}, 7, {C}, {nb}), gate_w=W({C}), gate_b=-0.6); i = np.array({ids(r, 2, 5, V)})\nfor q in (0.0, {", ".join(str(round(r.uniform(a, a + .2), 3)) for a in (.2, .45, .7))}, 1.0):\n    z, t = early_exit(i, P, {h}, 5, q); print(np.asarray(t).tolist(), R(z, 3))\nprint(np.asarray(early_exit(i, dict(P, gate_b=100.0), {h}, 5, 1.0)[1]).tolist())')
    return out
def p915(r):
    H = '''def hug(V, L, C, a, b, c, scale=0.5):
    P = gpt(V, L, C, 0); del P["blocks"]
    return dict(P, W_adapt=W(2 * C, C, a=scale), prelude=[blk(C) for _ in range(a)], core=[blk(C) for _ in range(b)], coda=[blk(C) for _ in range(c)])
'''
    out = []
    for a, b, c, m in ((1, 2, 1, 3), (2, 1, 2, 2), (0, 1, 2, 4), (1, 0, 1, 2), (1, 1, 2, 0)):
        C, h = heads(r); V = r.randint(4, 7); B, T = r.randint(1, 2), r.randint(2, 5)
        out.append(fix(r) + H + f'P = hug({V}, 7, {C}, {a}, {b}, {c}); s = W({B}, {T}, {C}, a=1.0); z, n = recurrent_forward(np.array({ids(r, B, T, V)}), P, {h}, {m}, s)\nprint(R(z), int(n), round(float(s.sum()), 4))')
    for i in range(2):
        C, h = heads(r); V = r.randint(4, 7)
        out.append(fix(r) + H + f'P = hug({V}, 7, {C}, 1, 1, 1, 0.05); i = np.array({ids(r, 2, 4, V)}); s = W(2, 4, {C}, a=4.0)\nfor k in P["core"]: k["W_o"] = 0.1 * k["W_o"]; k["W_2"] = 0.1 * k["W_2"]\nfor tol in {[round(r.uniform(1.5, 2.5), 3), round(r.uniform(.5, 1.2), 3), *(round(r.uniform(a, 1.6 * a), 4) for a in (.32, .2, .12, .07)), round(r.uniform(.005, .05), 5), 1e-4, 1e-6]}:\n    z, n = recurrent_forward(i, P, {h}, 40, s, tol); print(int(n), R(z[:, -1], 3))')
    return out

def build(seed):
    """{problem id: [{test, expected_output}]}"""
    assert len(seed.strip()) >= 32, 'seed too short'
    out = {}
    for pid in SOL:
        r = random.Random(int(hashlib.sha256(f'{seed.strip()}:{pid}'.encode()).hexdigest(), 16))
        out[pid] = [{'test': t, 'expected_output': gen.run(SOL[pid], t).strip()} for t in globals()['p' + pid](r)]
    return out

if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--seed-file', required=True); a.add_argument('--out', required=True); a = a.parse_args()
    made = build(Path(a.seed_file).read_text())
    for p in gen.PROBLEMS:
        name = f"{p['id']}_{p['slug']}"; d = Path(a.out) / name; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
        for f in ('meta.json', 'description.md', 'starter_code.py', 'example.json'): shutil.copy(gen.Q / name / f, d / f)
        (d / 'tests.json').write_text(json.dumps(made[p['id']], indent=1, ensure_ascii=False))
    print(sum(map(len, made.values())), 'tests for', len(made), 'problems')
