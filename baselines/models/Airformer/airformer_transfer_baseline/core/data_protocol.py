from dataclasses import dataclass
from pathlib import Path



def _repo_root() -> "Path":
    """Locate the repository root (the folder that contains repo_paths.py)."""
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "repo_paths.py").is_file():
            return _cand
    raise RuntimeError("repository root not found above %s" % _here)


PROJECT_ROOT = _repo_root()


@dataclass(frozen=True)
class AirFormerProtocol:
    project_root: Path = PROJECT_ROOT
    data_root: Path = PROJECT_ROOT
    source_cities: tuple = ("\u5b9c\u5bbe", "\u4f26\u6566", "\u6b66\u6c49")
    target_city: str = "\u5317\u4eac"
    lag: int = 24
    pre_len: int = 24
    train_start_month: int = 1
    train_months: int = 8
    val_months: int = 1
    test_months: int = 3
    pollutants: tuple = ("PM2.5", "PM10", "O3", "NO2")
    met_features: tuple = (
        "Pressure",
        "Temperature",
        "Humidity",
        "Wind_dir",
        "Wind_speed",
        "era5_tp_mm",
        "era5_rh",
        "era5_u10",
        "era5_v10",
    )
    normalization: str = "source_global"
    seed: int = 2026
    pretrain_epochs: int = 50
    finetune_epochs: int = 50
    early_stop_patience: int = 10
    batch_size: int = 16
    ft_batch_size: int = 8
    dist_threshold: float = 60.0

    @property
    def features(self):
        wind_cols = {"era5_u10", "era5_v10"}
        return list(self.pollutants) + [
            feature for feature in self.met_features if feature not in wind_cols
        ] + ["era5_u10", "era5_v10"]

    @property
    def var_dim(self):
        return len(self.pollutants)


STATUS_UNSUPPORTED = "unsupported_missing_official_preprocessing_logic"
STATUS_PENDING = "implementation_pending_paper_partition"
STATUS_SUPPORTED = "supported_adapted_multisource_pretrain_finetune"

CONTINUOUS_FEATURE_COUNT = 13
RAW_OFFICIAL_INPUT_DIM = 17
CATEGORICAL_RAW_CHANNEL_COUNT = 4
CATEGORICAL_EMBEDDING_DIM = 15
MODEL_START_CONV_INPUT_DIM = 28
