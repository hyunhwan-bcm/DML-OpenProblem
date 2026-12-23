import numpy as np

class Trainer:
    def __init__(self, params: dict, loss_and_grads, cfg: dict):
        pass

    def run(self, get_micro_batch, n_steps: int) -> list[float]:
        pass

    def save(self, path: str) -> None:
        pass

    def load(self, path: str) -> None:
        pass
