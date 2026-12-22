import numpy as np

def train_lm(tokens, vocab_size, params, cfg):
    tokens = np.asarray(tokens)
    n_train = int(0.8 * len(tokens))
    train, val = tokens[:n_train], tokens[n_train:]
    params = {k: v.copy() for k, v in params.items()}
    B, T = cfg["batch_size"], cfg["block_size"]
    train_losses, val_losses = [], []
    best = {"val": float("inf"), "step": -1, "params": None}

    def forward(x, y):
        h = np.tanh(params["E"][x])
        logits = h @ params["U"]
        p = np.exp(logits - logits.max(axis=-1, keepdims=True))
        p = p / p.sum(axis=-1, keepdims=True)
        loss = -np.log(p[np.arange(len(x)), y]).mean()
        return loss, h, p

    vel = {k: np.zeros_like(v) for k, v in params.items()}
    for step in range(cfg["steps"]):
        lr = cfg["lr"] * (1 - step / cfg["steps"])
        grads = {k: np.zeros_like(v) for k, v in params.items()}
        starts = [(step * B + i) * T % (len(train) - T) for i in range(B)]
        x = np.concatenate([train[s:s + T] for s in starts])
        y = np.concatenate([train[s + 1:s + T + 1] for s in starts])
        loss, h, p = forward(x, y)
        train_losses.append(float(loss))

        d = p.copy()
        d[np.arange(len(x)), y] -= 1
        d /= len(x)
        grads["U"] += h.T @ d
        dh = (d @ params["U"].T) * (1 - h ** 2)
        np.add.at(grads["E"], x, dh)

        for k in params:
            vel[k] = cfg["momentum"] * vel[k] + grads[k]
            params[k] -= lr * vel[k]

        val_loss = float(forward(val[:-1], val[1:])[0])
        val_losses.append(val_loss)
        if val_loss < best["val"]:
            best = {"val": val_loss, "step": step, "params": {k: v.copy() for k, v in params.items()}}
    return {"train_losses": train_losses, "val_losses": val_losses, "best_step": best["step"], "best_params": best["params"]}
