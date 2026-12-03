class AirFormerTrainer:
    status = 'unsupported_missing_official_inputs'
    display_name = 'AirFormer-Transfer'
    reason = 'Missing generated official local_partition assignment/mask and categorical air-feature cache for each city.'
    def __init__(self, *args, **kwargs):
        raise RuntimeError(self.reason)
