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
