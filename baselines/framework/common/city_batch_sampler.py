from __future__ import annotations


class MultiCityRoundRobinLoader:
    def __init__(self, loaders: dict[str, object], max_batches: int = 0):
        self.loaders = loaders
        self.max_batches = int(max_batches)

    def __iter__(self):
        iters = {city: iter(loader) for city, loader in self.loaders.items()}
        finished = set()
        produced = 0
        while len(finished) < len(iters):
            for city in list(iters):
                if city in finished:
                    continue
                try:
                    batch = next(iters[city])
                except StopIteration:
                    finished.add(city)
                    continue
                yield city, batch
                produced += 1
                if self.max_batches and produced >= self.max_batches:
                    return

