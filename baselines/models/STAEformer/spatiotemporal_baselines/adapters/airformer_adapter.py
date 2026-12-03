from .utils import OfficialAdapterBase, import_official_class


class AirFormerAdapter(OfficialAdapterBase):
    official_module = 'src.models.airformer'
    official_class_name = 'AirFormer'

    def __init__(self, *args, **kwargs):
        cls, source = import_official_class('AirFormer', 'src.models.airformer', 'AirFormer')
        self.official_source_file = source
        raise RuntimeError(
            'AirFormer requires official local_partition assignment/mask and categorical air features generated from real station coordinates. '
            'This adapter intentionally refuses to run until preprocess/airformer outputs validate.'
        )
