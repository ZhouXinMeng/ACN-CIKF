from __future__ import annotations


class EarlyStopping:
    def __init__(self, patience: int, min_delta: float = 0.0):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best = float("inf")
        self.best_epoch = 0
        self.counter = 0
        self.stopped = False

    def step(self, value: float, epoch: int) -> bool:
        if value < self.best - self.min_delta:
            self.best = float(value)
            self.best_epoch = int(epoch)
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.stopped = True
        return False

