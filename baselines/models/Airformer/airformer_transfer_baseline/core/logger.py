from pathlib import Path


class TrainLogger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("w", encoding="utf-8")

    def log(self, message):
        self.handle.write(str(message) + "\n")
        self.handle.flush()
        print(message, flush=True)

    def close(self):
        if not self.handle.closed:
            self.handle.close()


class EarlyStopping:
    def __init__(self, patience, min_delta=0.0):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best = float("inf")
        self.best_epoch = 0
        self.counter = 0
        self.stopped = False

    def step(self, value, epoch):
        if value < self.best - self.min_delta:
            self.best = float(value)
            self.best_epoch = int(epoch)
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.stopped = True
        return False

