class MultiCityRoundRobinLoader:
    """Yield batches from one city at a time; never pads or mixes city nodes."""

    def __init__(self, city_loaders):
        self.city_loaders = list(city_loaders.items())
        if not self.city_loaders:
            raise ValueError("No city loaders were provided.")

    def __iter__(self):
        iterators = [(city, iter(loader)) for city, loader in self.city_loaders]
        active = list(iterators)
        while active:
            next_active = []
            for city, iterator in active:
                try:
                    batch = next(iterator)
                except StopIteration:
                    continue
                batch["city_name"] = city
                yield batch
                next_active.append((city, iterator))
            active = next_active

    def __len__(self):
        return sum(len(loader) for _, loader in self.city_loaders)

