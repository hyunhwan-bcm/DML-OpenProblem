import hashlib
import numpy as np

def prepare_dataset(docs, encode, eos, block_size, val_fraction):
    seen, split = set(), {"train": [], "val": []}
    for d in docs:
        d = " ".join(d.split())
        if not d or d in seen:
            continue
        seen.add(d)
        h = int(hashlib.sha256(d.encode("utf-8")).hexdigest(), 16) % 1000
        split["val" if h < round(val_fraction * 1000) else "train"] += list(encode(d)) + [eos]
    out = {}
    for name, t in split.items():
        n = max(0, (len(t) - 1) // block_size); a = np.array(t[:n * block_size + 1] if n else [0], dtype=np.int64)
        x, y = a[:-1].reshape(n, block_size), a[1:].reshape(n, block_size)
        out[name] = {"x": x, "y": y, "mask": (x != eos).astype(np.int64)}
    return out
