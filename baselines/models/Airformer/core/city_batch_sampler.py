class MultiCityRoundRobinLoader:
    def __init__(self, loaders):
        self.loaders = dict(loaders)

    def __iter__(self):
        iterators = {city: iter(loader) for city, loader in self.loaders.items()}
        active = list(iterators)
        while active:
            next_active = []
            for city in active:
                try:
                    yield next(iterators[city])
                    next_active.append(city)
                except StopIteration:
                    pass
            active = next_active

    def __len__(self):
        return sum(len(loader) for loader in self.loaders.values())

