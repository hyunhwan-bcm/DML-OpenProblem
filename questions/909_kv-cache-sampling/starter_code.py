import numpy as np

def prefill(ids: list, params: dict, n_head: int):
    pass

def decode_step(token: int, cache, params: dict, n_head: int):
    pass

def sample_token(logits: np.ndarray, u: float, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0) -> int:
    pass

def generate(ids: list, params: dict, n_head: int, uniforms: list, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0) -> list:
    pass
