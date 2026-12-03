class STONETrainer:
    status = 'unsupported_missing_official_inputs'
    display_name = 'STONE-Transfer'
    reason = 'Missing official Frechet spatial semantic embeddings, observed/unobserved node splits, and semantic graphs.'
    def __init__(self, *args, **kwargs):
        raise RuntimeError(self.reason)

class STONEOODTrainer(STONETrainer):
    display_name = 'STONE-OOD'
