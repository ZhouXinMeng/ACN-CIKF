from .utils import OfficialAdapterBase, import_official_class


class STONEKnowAirAdapter(OfficialAdapterBase):
    official_module = 'Knowair.model.STONE'
    official_class_name = 'STONE'

    def __init__(self, *args, **kwargs):
        cls, source = import_official_class('STONE', 'Knowair.model.STONE', 'STONE')
        self.official_source_file = source
        raise RuntimeError(
            'STONE KnowAir requires Frechet spatial semantic embeddings, observed/unobserved node split, and temporal/spatial semantic graphs. '
            'This adapter refuses zero/random semantic substitutes.'
        )
