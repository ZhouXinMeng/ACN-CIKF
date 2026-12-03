from pathlib import Path


class UnsupportedAirFormerProtocol(RuntimeError):
    pass


class BaseAirFormerTrainer:
    model_key = "airformer"
    display_name = "AirFormer-Adapted"
    status = "implementation_pending_paper_partition"

    def __init__(self, args):
        self.args = args
        self.run_dir = (
            Path(__file__).resolve().parents[1]
            / "results"
            / args.run_tag
            / self.model_key
        )

    def run(self):
        raise NotImplementedError
